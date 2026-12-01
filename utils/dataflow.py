#!/usr/bin/env python3
"""utils/dataflow.py · 模型执行图（DAG）— 重写版

**水平流式布局**（左→右），功能分块背景着色，大间距清晰连线。

生成方式（图从真实编译结果来）：
  1. compile_ops → 逐层算子 → 按形态去重（Dense/MoE-full/MoE-shared）
  2. ops/deps.py 声明建 DAG，上游未启用自动忽略
  3. 功能块分组 → 块内排序 → 水平布局 → 绘制
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import networkx as nx

from . import style

style.setup()

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from ops.deps import DAG_IN, DAG_OUT, derive_edges
from ops.stages import stage_of

# stage 配色
STAGE_COLORS = {
    "in": "#f1f5f9", "pre": "#dbeafe", "qproj": "#cffafe",
    "kvproj": "#a5f3fc", "compress": "#fef3c7", "attn": "#fecaca",
    "oproj": "#e9d5ff", "post": "#e2e8f0", "ffn_pre": "#dbeafe",
    "router": "#fed7aa", "ffn": "#bbf7d0", "out": "#f1f5f9",
    "comm": "#f3e8ff",
}

STAGE_LABEL_CN = {
    "in": "嵌入", "pre": "层前归一化", "qproj": "Q 投影", "kvproj": "KV 投影",
    "compress": "压缩 / 索引", "attn": "注意力核心", "oproj": "输出投影",
    "post": "残差 / HC", "ffn_pre": "FFN 前归一化", "router": "路由",
    "ffn": "FFN / 专家", "out": "输出头", "comm": "通信",
}

# 功能块分组（用于背景着色 + 组内排列）
_BLOCKS = [
    ("嵌入 / 层前",     ["attn_norm", "ffn_norm", "hc_pre_attn", "hc_pre_ffn"],
     "#f0f9ff", "#e0f2fe"),
    ("Q / KV 投影",     ["dsa_q_a_proj", "dsa_q_a_norm", "dsa_q_b_proj",
                          "q_lora_a", "q_lora_b", "q_proj", "qkv_proj",
                          "dsa_kv_a_proj", "dsa_kv_a_norm", "dsa_kv_b_proj",
                          "wkv_proj", "kv_lora_a", "kv_lora_b", "kda_qkv_proj",
                          "kda_conv1d", "kda_forget_gate", "kda_beta_proj"],
     "#ecfeff", "#cffafe"),
    ("索引 / 压缩",     ["dsa_indexer", "compressor", "indexer"],
     "#fffbeb", "#fef3c7"),
    ("注意力核心",       ["dsa_sparse_qk", "dsa_sparse_softmax", "dsa_sparse_v",
                          "sparse_attn_qk", "sparse_attn_softmax", "sparse_attn_v",
                          "attn_qk", "attn_softmax", "attn_v", "kda_core",
                          "kda_o_norm", "kda_gate"],
     "#fef2f2", "#fecaca"),
    ("输出投影",         ["dsa_o_proj", "o_proj", "o_lora_a", "o_lora_b",
                          "kda_o_proj"],
     "#faf5ff", "#e9d5ff"),
    ("HC 后 / FFN 前归一化", ["hc_post_attn"],
     "#f8fafc", "#e2e8f0"),
    ("FFN / MoE",       ["mlp_gate_up", "mlp_act", "mlp_down",
                          "glm_router", "glm_expert_mlp", "router", "expert_mlp",
                          "mlp_up"],
     "#f0fdf4", "#bbf7d0"),
    ("HC 后 / 残差",     ["hc_post_ffn"],
     "#f8fafc", "#e2e8f0"),
    ("通信",            ["allreduce", "all2all", "all_gather", "reduce_scatter"],
     "#fdf4ff", "#f3e8ff"),
]

# 节点 → 功能块编号
_NODE_BLOCK: dict[str, int] = {}
for _bi, (_bn, _ops_list, _, _) in enumerate(_BLOCKS):
    for _n in _ops_list:
        _NODE_BLOCK[_n] = _bi


def _block_of(name: str) -> int:
    """算子 → 功能块编号（未匹配归 -1）"""
    return _NODE_BLOCK.get(name, -1)


# ---------------------------------------------------------------------------
# 层形态提取
# ---------------------------------------------------------------------------
def layer_signatures(ops) -> list[dict]:
    """逐层算子按"形态"去重（形态 = 该层启用的算子集合）"""
    by_layer: dict[int, list[str]] = {}
    for o in ops:
        if o.phase != "prefill" or o.layer is None:
            continue
        by_layer.setdefault(o.layer, []).append(o.name)

    sig_map: OrderedDict[tuple, dict] = OrderedDict()
    for layer in sorted(by_layer):
        seen, uniq = set(), []
        for n in by_layer[layer]:
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        key = tuple(sorted(uniq))
        if key not in sig_map:
            sig_map[key] = {"layers": [], "ops": uniq}
        sig_map[key]["layers"].append(layer)
    return list(sig_map.values())


# ---------------------------------------------------------------------------
# 建 DAG（同旧版）
# ---------------------------------------------------------------------------
def build_dag(op_names: list[str]) -> nx.DiGraph:
    present = set(op_names)
    G = nx.DiGraph()
    for n in op_names:
        G.add_node(n)

    # 自动推导依赖边（从 stages + 子序 + 多输入标记 + 通信层尾）
    for u, v in derive_edges(op_names):
        G.add_edge(u, v)

    # 无上游 → @in
    for n in op_names:
        if G.in_degree(n) == 0:
            G.add_edge(DAG_IN, n)

    # 无下游 → @out
    sinks = [n for n in op_names if G.out_degree(n) == 0]
    for n in sinks:
        G.add_edge(n, DAG_OUT)

    if not nx.is_directed_acyclic_graph(G):
        cyc = nx.find_cycle(G)
        raise ValueError(f"算子依赖存在环: {cyc}")
    return G


# ---------------------------------------------------------------------------
# 水平布局：功能块 → 列，块内排序 → 行
# ---------------------------------------------------------------------------
def block_layout(G: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """水平布局（左→右）：x 由【stage 顺序】决定（与真实数据流一致）

    不用手写功能块表决定列位置——stage_index 就是数据流顺序，
    这样任何"反向边"都会自动消失。

    返回 pos = {node: (x, y)}
    """
    nodes = [n for n in G.nodes if n not in (DAG_IN, DAG_OUT)]

    # 1. 按 stage 顺序分列（stage_index 越小越靠左）
    #    comm 特殊：放到最后（层尾）
    from ops.stages import stage_index as _si
    def col_key(n):
        st = stage_of(n)
        if st == "comm":
            return 999  # 通信放最右
        return _si(st)

    col_ids = sorted(set(col_key(n) for n in nodes))
    col_of = {cid: float(ci) for ci, cid in enumerate(col_ids)}

    # 2. 同 stage 内的节点（按前驱重心排序）
    groups: dict[int, list[str]] = {}
    for n in nodes:
        groups.setdefault(col_key(n), []).append(n)

    pos: dict[str, tuple[float, float]] = {}
    placed: set[str] = set()

    for col_id in sorted(groups):
        ns = groups[col_id]
        # 列内拓扑排序（只看列内边）
        sub = [n for n in ns if all(
            col_key(p) == col_id for p in G.predecessors(n)
            if p not in (DAG_IN, DAG_OUT))]
        rest = [n for n in ns if n not in sub]

        # 已放置前驱的重心排序
        def bary(n):
            ys = [pos[p][1] for p in G.predecessors(n)
                  if p in pos and p not in (DAG_IN, DAG_OUT)]
            return sum(ys) / len(ys) if ys else 0.0

        all_in_block = sorted(set(sub + rest), key=lambda n: (bary(n), n))
        k = len(all_in_block)
        x = col_of[col_id]
        for i, n in enumerate(all_in_block):
            # y 从负到正（中心对称）
            y = (k - 1) / 2.0 - i
            pos[n] = (x, y)
            placed.add(n)

    # 3. @in / @out
    srcs = [n for n in G.nodes if G.in_degree(n) == 0
            and n not in (DAG_IN, DAG_OUT)]
    if srcs:
        y_avg = sum(pos[s][1] for s in srcs if s in pos) / len(srcs)
        pos[DAG_IN] = (-1.2, y_avg)
    sinks2 = [n for n in G.nodes if G.out_degree(n) == 0
              and n not in (DAG_OUT, DAG_IN)]
    if sinks2:
        y_avg = sum(pos[s][1] for s in sinks2 if s in pos) / len(sinks2)
        max_x = max(p[0] for p in pos.values() if p[0] >= 0)
        pos[DAG_OUT] = (max_x + 1.2, y_avg)

    return pos


# ---------------------------------------------------------------------------
# 绘制
# ---------------------------------------------------------------------------
def _render(ax, G, pos, time_by_op: dict[str, float], title: str) -> None:
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # 节点尺寸（宽为块间距的 65%，高固定）
    unique_x = sorted(set(x for x, _ in pos.values() if x >= 0))
    x_gap = unique_x[1] - unique_x[0] if len(unique_x) > 1 else 2.0
    node_w = x_gap * 0.68
    node_h = 0.72

    # 画布范围
    pad_x, pad_y = 1.4, 0.9
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(y_min - pad_y, y_max + pad_y)
    # 不用 equal——允许水平更宽

    total_t = sum(time_by_op.values()) or 1.0

    # --- 功能块背景 ---
    nodes_real = [(n, p) for n, p in pos.items()
                  if n not in (DAG_IN, DAG_OUT)]
    from ops.stages import stage_of as _so
    def _colid(n):
        return 999 if _so(n) == "comm" else __import__("ops.stages", fromlist=["stage_index"]).stage_index(_so(n))
    block_ids_present = sorted(set(_colid(n) for n, _ in nodes_real))
    for bid in block_ids_present:
        bn = [n for n, _ in nodes_real if _colid(n) == bid]
        if not bn:
            continue
        bx = [pos[n][0] for n in bn]
        by = [pos[n][1] for n in bn]
        cx = sum(bx) / len(bx)
        # 背景色块
        # 背景色按 stage 取
        rep = bn[0]
        st = _so(rep)
        if st == "comm":
            bg = "#f3e8ff"
            label = "通信（层尾）"
        else:
            bg = STAGE_COLORS.get(st, "#f8fafc")
            # 淡化成背景
            bg = bg + "66" if len(bg) == 7 else bg
            label = STAGE_LABEL_CN.get(st, st)
        rect = mpatches.FancyBboxPatch(
            (cx - node_w * 0.72, min(by) - node_h * 0.72),
            node_w * 1.44, (max(by) - min(by)) + node_h * 1.44,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=bg, edgecolor="none", alpha=0.5, zorder=1)
        ax.add_patch(rect)
        # 块标签（上方）
        ax.text(cx, max(by) + node_h * 0.82, label, ha="center", va="bottom",
                fontsize=6.2, color="#64748b", style="italic", zorder=2)

    # --- 边（正交连线 + 按源着色 + 大箭头）---
    edge_colors = {
        "in": "#64748b", "pre": "#3b82f6", "qproj": "#06b6d4", "kvproj": "#0891b2",
        "compress": "#f59e0b", "attn": "#ef4444", "oproj": "#8b5cf6",
        "post": "#64748b", "ffn_pre": "#3b82f6", "router": "#f97316",
        "ffn": "#22c55e", "ffn_post": "#64748b", "out": "#64748b", "comm": "#a855f7",
    }
    for u, v in G.edges():
        if u == DAG_IN or v == DAG_OUT:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        same_block = _colid(u) == _colid(v)
        st = stage_of(u)
        color = edge_colors.get(st, "#64748b")

        # 正交连线（L 形）：源→水平→垂直→水平→目标
        # 中间转折点在两块间隙
        mid_x = (x1 + node_w / 2 + x2 - node_w / 2) / 2.0
        # 是否跨列（可能穿过中间节点）
        x_gap = abs(x2 - x1)
        
        if same_block and abs(y1 - y2) < 0.05:
            # 同块同行且相邻：直线（不会穿过节点）
            ax.annotate("", xy=(x2 - node_w / 2, y2),
                        xytext=(x1 + node_w / 2, y1),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                        shrinkA=0, shrinkB=0,
                                        mutation_scale=14),
                        zorder=2.5)
        elif abs(y1 - y2) < 0.05 and x_gap <= 1:
            # 跨块但相邻列且同行：直线（不会穿过节点）
            ax.annotate("", xy=(x2 - node_w / 2, y2),
                        xytext=(x1 + node_w / 2, y1),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                        shrinkA=0, shrinkB=0,
                                        mutation_scale=14),
                        zorder=2.5)
        else:
            # 跨行 或 跨多列：必须走 L 形（避免穿过中间节点）
            # 如果 y 相同但跨多列 → 抬高/降低绕行
            if abs(y1 - y2) < 0.05:
                # 同行跨多列：偏移 y 绕过中间节点
                detour_y = y1 + 0.55 if y1 <= 0 else y1 - 0.55
                # 段1：源→水平一小段
                ax.plot([x1 + node_w / 2, mid_x], [y1, y1],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段2：垂直绕行
                ax.plot([mid_x, mid_x], [y1, detour_y],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段3：水平到目标列
                ax.plot([mid_x, x2 - node_w / 2 - 0.3], [detour_y, detour_y],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段4：垂直回到目标 y
                ax.plot([x2 - node_w / 2 - 0.3, x2 - node_w / 2 - 0.3], [detour_y, y2],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段5：箭头指向目标
                ax.annotate("", xy=(x2 - node_w / 2, y2),
                            xytext=(x2 - node_w / 2 - 0.3, y2),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                            shrinkA=0, shrinkB=0,
                                            mutation_scale=14),
                            zorder=2.5)
            else:
                # 不同 y：标准 L 形
                # 段1：源→水平到中点
                ax.plot([x1 + node_w / 2, mid_x], [y1, y1],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段2：垂直
                ax.plot([mid_x, mid_x], [y1, y2],
                        color=color, lw=1.4, zorder=2.5, solid_capstyle="round")
                # 段3：水平→目标（带箭头）
                ax.annotate("", xy=(x2 - node_w / 2, y2),
                            xytext=(mid_x, y2),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                            shrinkA=0, shrinkB=0,
                                            mutation_scale=14),
                            zorder=2.5)

        # 源端小圆点（标记起点）
        ax.plot(x1 + node_w / 2, y1, "o", color=color, markersize=3.5,
                zorder=3.5, markeredgecolor="white", markeredgewidth=0.5)

    # --- @in / @out ---
    for tag, xy in ((DAG_IN, pos.get(DAG_IN)), (DAG_OUT, pos.get(DAG_OUT))):
        if xy is None:
            continue
        x, y = xy
        ax.add_patch(mpatches.Circle((x, y), 0.28, facecolor="#0f172a",
                                     edgecolor="none", alpha=0.85, zorder=4))
        ax.text(x, y, "in" if tag == DAG_IN else "out", ha="center", va="center",
                fontsize=7, color="white", fontweight="bold", zorder=5)
        # 连边
        if tag == DAG_IN:
            targets = [(pos[n][0] - node_w / 2, pos[n][1]) for n in G.successors(tag)
                       if n in pos]
            for tx, ty in targets:
                ax.annotate("", xy=(tx, ty), xytext=(x + 0.28, y),
                            arrowprops=dict(arrowstyle="-|>", color="#334155",
                                            lw=1.2), zorder=2)
        else:
            sources = [(pos[n][0] + node_w / 2, pos[n][1]) for n in G.predecessors(tag)
                       if n in pos]
            for sx, sy in sources:
                ax.annotate("", xy=(x - 0.28, y), xytext=(sx, sy),
                            arrowprops=dict(arrowstyle="-|>", color="#334155",
                                            lw=1.2), zorder=2)

    # --- 节点 ---
    for n, (x, y) in pos.items():
        if n in (DAG_IN, DAG_OUT):
            continue
        color = STAGE_COLORS.get(stage_of(n), "#e2e8f0")
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - node_w / 2, y - node_h / 2), node_w, node_h,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor=color, edgecolor="#334155", linewidth=0.9, zorder=3))
        # 算子名
        display = n.replace("_", "\n") if len(n) > 12 else n
        ax.text(x, y + 0.09, display, ha="center", va="center", fontsize=6.0,
                color="#0f172a", zorder=4, linespacing=0.85)
        # 耗时
        t = time_by_op.get(n, 0.0)
        share = t / total_t * 100 if total_t else 0.0
        ax.text(x, y - 0.20, f"{t * 1e3:.0f}ms", ha="center", va="center",
                fontsize=5.0, color="#64748b", zorder=4)

    ax.set_title(title, fontsize=8.5, color="#0f172a", pad=4)
    ax.axis("off")


def draw(res: dict, path: str | Path, phase: str = "prefill") -> Path:
    """画模型执行图（DAG）→ 保存到 path"""
    path = Path(path)
    spec, ops, rows = res["model"], res["ops"], res["rows"]

    time_by_op: dict[str, float] = {}
    for r in rows:
        if r["phase"] != phase:
            continue
        time_by_op[r["op"]] = time_by_op.get(r["op"], 0.0) + r["time_s"]

    sigs = layer_signatures(ops)
    if not sigs:
        raise ValueError("编译结果中没有逐层算子")

    graphs = []
    for sg in sigs:
        G = build_dag(sg["ops"])
        graphs.append((sg, G, block_layout(G)))

    # 图幅：水平为主
    col_counts = []
    for _, _, pos in graphs:
        xs_ = [p[0] for p in pos.values()]
        ys_ = [p[1] for p in pos.values()]
        col_counts.append((max(xs_) - min(xs_), max(ys_) - min(ys_)))

    # 每列 1.55 英寸，每行 0.72 英寸
    fig_w = max(cc[0] * 1.55 + 2.0 for cc in col_counts) if col_counts else 12
    fig_h = sum(cc[1] * 0.72 + 2.2 for cc in col_counts) + 1.3
    fig_w = max(fig_w, 10)
    fig_h = max(fig_h, 4)

    fig, axs = plt.subplots(len(graphs), 1, figsize=(fig_w, fig_h), squeeze=False)

    for i, (sg, G, pos) in enumerate(graphs):
        layers = sg["layers"]
        main = [x for x in layers if x < spec.L]
        mtp = [x for x in layers if x >= spec.L]
        if len(main) == spec.L and not mtp:
            desc = f"全部 {len(main)} 层"
        else:
            parts = []
            if mtp:
                parts.append(f"MTP（第 {', '.join(str(x) for x in mtp)} 层）")
            if len(main) == 1:
                parts.append(f"第 {main[0]} 层")
            elif main:
                head = ", ".join(str(x) for x in main[:6])
                more = f" 等 {len(main)} 层" if len(main) > 6 else f"（共 {len(main)} 层）"
                parts.append(f"第 {head}{more}")
            desc = " + ".join(parts)

        n_real = G.number_of_nodes() - 2
        n_edges = sum(1 for u, v in G.edges() if u != DAG_IN and v != DAG_OUT)
        _render(axs[i][0], G, pos, time_by_op,
                f"层形态 {i + 1}：{desc}  ·  {n_real} 算子 / {n_edges} 条依赖")

    # 图例
    used = []
    for sg, _, _ in graphs:
        for n in sg["ops"]:
            st = stage_of(n)
            if st not in used:
                used.append(st)
    handles = [mpatches.Patch(facecolor=STAGE_COLORS.get(st, "#e2e8f0"),
                              edgecolor="#334155", label=STAGE_LABEL_CN.get(st, st))
               for st in used]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 8),
               fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 0.002))

    fig.suptitle(
        f"{spec.name} · 执行图 DAG（水平流式 · 功能分块）     "
        f"{phase} S={res['run'].S} · tp={res['run'].tp} · {spec.L} 层",
        fontsize=10.5, fontweight="bold", color="#0f172a", y=0.998)
    fig.tight_layout(rect=(0, 0.04, 1, 0.975))
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
