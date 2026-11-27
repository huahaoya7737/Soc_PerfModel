#!/usr/bin/env python3
"""utils/dataflow.py · 模型执行图（DAG）

形态对应 tt-polaris 的 `WorkloadGraph`：
  **op 为节点、张量依赖为边**的有向无环图（NetworkX DiGraph + 分层布局）。

生成方式（图从真实编译结果来，不是手画）：
  1. 取该模型逐层编译后的算子（compile_ops）
  2. 按启用的算子集合去重 → 得到若干"层形态"
     （DeepSeek-V4 的 ratio=0/4/128、GLM 的 KDA/DSA 各自成一种形态）
  3. 每种形态用 ops/deps.py 的依赖声明建 DAG
     - 上游算子若在该层未启用，自动忽略该边（逐层异构自动适配）
     - 无上游的算子接到层输入 @in；无下游的接到层输出 @out
  4. 最长路径分层（x）+ 重心排序（y）布局，绘制

该图可缓存（源 = model.yaml + 算子库指纹），源变化时自动重绘。
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import networkx as nx

from . import style

style.setup()

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from ops.deps import DAG_IN, DAG_OUT, consumes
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
# 建 DAG
# ---------------------------------------------------------------------------
def build_dag(op_names: list[str]) -> nx.DiGraph:
    """按 ops/deps.py 的依赖声明构建 DAG（含 @in / @out 虚拟节点）"""
    present = set(op_names)
    G = nx.DiGraph()
    for n in op_names:
        G.add_node(n)

    for n in op_names:
        ups = [u for u in consumes(n) if u in present]
        if not ups:
            G.add_edge(DAG_IN, n)
        for u in ups:
            if u != n:
                G.add_edge(u, n)

    # 汇点 → @out
    sinks = [n for n in op_names if G.out_degree(n) == 0]
    for n in sinks:
        G.add_edge(n, DAG_OUT)

    if not nx.is_directed_acyclic_graph(G):
        cyc = nx.find_cycle(G)
        raise ValueError(f"算子依赖存在环，无法画 DAG: {cyc}")
    return G


# ---------------------------------------------------------------------------
# 分层布局（最长路径 + 重心排序）
# ---------------------------------------------------------------------------
def layered_layout(G: nx.DiGraph) -> dict[str, tuple[float, float]]:
    order = list(nx.topological_sort(G))
    layer: dict[str, int] = {}
    for n in order:
        preds = list(G.predecessors(n))
        layer[n] = 0 if not preds else max(layer[p] for p in preds) + 1

    # 按层分组，层内用前驱重心排序（减少交叉）
    groups: dict[int, list[str]] = {}
    for n, ly in layer.items():
        groups.setdefault(ly, []).append(n)

    pos: dict[str, tuple[float, float]] = {}
    for ly in sorted(groups):
        nodes = groups[ly]
        if ly == 0:
            nodes.sort()
        else:
            def bary(n):
                ys = [pos[p][1] for p in G.predecessors(n) if p in pos]
                return sum(ys) / len(ys) if ys else 0.0
            nodes.sort(key=bary)
        k = len(nodes)
        for i, n in enumerate(nodes):
            pos[n] = (float(ly), (k - 1) / 2.0 - i)      # y 自上而下递增
    return pos


# ---------------------------------------------------------------------------
# 绘制
# ---------------------------------------------------------------------------
def _render(ax, G, pos, time_by_op: dict[str, float], title: str) -> None:
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    node_w, node_h = 1.42, 0.62

    ax.set_xlim(min(xs) - 0.95, max(xs) + 0.95)
    ax.set_ylim(min(ys) - 0.75, max(ys) + 0.75)
    ax.set_aspect("equal")          # 等比例，节点不被拉伸

    total_t = sum(time_by_op.values()) or 1.0

    # --- 边（先画，压在节点下）---
    for u, v in G.edges():
        if u == DAG_IN or v == DAG_OUT:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.annotate("", xy=(x2 - node_w / 2, y2),
                    xytext=(x1 + node_w / 2, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#94a3b8", lw=0.9,
                                    shrinkA=0, shrinkB=1,
                                    connectionstyle="arc3,rad=0.06"))

    # --- 层输入 / 输出 标记 ---
    for tag, xy in ((DAG_IN, pos.get(DAG_IN)), (DAG_OUT, pos.get(DAG_OUT))):
        if xy is None:
            continue
        x, y = xy
        ax.add_patch(mpatches.Circle((x, y), 0.24, facecolor="#0f172a",
                                     edgecolor="none", alpha=0.85))
        ax.text(x, y, "in" if tag == DAG_IN else "out", ha="center", va="center",
                fontsize=6.0, color="white", fontweight="bold")
        # 连到最近一层的节点
        others = [(x2, y2) for n, (x2, y2) in pos.items() if n not in (DAG_IN, DAG_OUT)]
        if not others:
            continue
        if tag == DAG_IN:
            tx = min(p[0] for p in others)
            cand = [p for p in others if abs(p[0] - tx) < 1e-6]
            tgt = min(cand, key=lambda p: abs(p[1] - y))
            ax.annotate("", xy=(tgt[0] - node_w / 2, tgt[1]), xytext=(x + 0.24, y),
                        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
        else:
            tx = max(p[0] for p in others)
            cand = [p for p in others if abs(p[0] - tx) < 1e-6]
            src = min(cand, key=lambda p: abs(p[1] - y))
            ax.annotate("", xy=(x - 0.24, y), xytext=(src[0] + node_w / 2, src[1]),
                        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))

    # --- 节点 ---
    for n, (x, y) in pos.items():
        if n in (DAG_IN, DAG_OUT):
            continue
        color = STAGE_COLORS.get(stage_of(n), "#e2e8f0")
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - node_w / 2, y - node_h / 2), node_w, node_h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=color, edgecolor="#334155", linewidth=1.0, zorder=3))
        ax.text(x, y + 0.10, n, ha="center", va="center", fontsize=6.6,
                color="#0f172a", zorder=4)
        t = time_by_op.get(n, 0.0)
        share = t / total_t * 100 if total_t else 0.0
        ax.text(x, y - 0.17, f"{t * 1e3:.1f}ms · {share:.0f}%", ha="center",
                va="center", fontsize=5.4, color="#475569", zorder=4)

    ax.set_title(title, fontsize=8.4, color="#0f172a", pad=5)
    ax.axis("off")


def draw(res: dict, path: str | Path, phase: str = "prefill") -> Path:
    """画模型执行图（DAG）→ 保存到 path"""
    path = Path(path)
    spec, ops, rows = res["model"], res["ops"], res["rows"]

    # 每个算子的耗时（跨层求和）
    time_by_op: dict[str, float] = {}
    for r in rows:
        if r["phase"] != phase:
            continue
        time_by_op[r["op"]] = time_by_op.get(r["op"], 0.0) + r["time_s"]

    sigs = layer_signatures(ops)
    if not sigs:
        raise ValueError("编译结果中没有逐层算子，无法生成执行图")

    graphs = []
    for sg in sigs:
        G = build_dag(sg["ops"])
        graphs.append((sg, G, layered_layout(G)))

    # 图幅：按各子图的实际跨度 + 固定"英寸/单位"换算，保证节点比例正常
    UNIT_IN = 1.05                       # 每个坐标单位对应的英寸数
    spans = []
    for _, _, pos in graphs:
        xs_ = [p[0] for p in pos.values()]
        ys_ = [p[1] for p in pos.values()]
        spans.append((max(xs_) - min(xs_) + 1.9, max(ys_) - min(ys_) + 1.5))
    fig_w = max(UNIT_IN * max(sp[0] for sp in spans) + 1.2, 9.0)
    fig_h = sum(UNIT_IN * sp[1] + 1.05 for sp in spans) + 1.15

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
                parts.append(f"MTP 层（第 {', '.join(str(x) for x in mtp)} 层）")
            if len(main) == 1:
                parts.append(f"第 {main[0]} 层")
            elif main:
                head = ", ".join(str(x) for x in main[:6])
                more = f" 等 {len(main)} 层" if len(main) > 6 else f"（共 {len(main)} 层）"
                parts.append(f"第 {head}{more}")
            desc = " + ".join(parts)
        _render(axs[i][0], G, pos, time_by_op,
                f"层形态 {i + 1}：{desc} · {G.number_of_nodes() - 2} 个算子 / "
                f"{G.number_of_edges() - sum(1 for u, v in G.edges() if u == DAG_IN or v == DAG_OUT)} 条张量依赖")

    # 图例（阶段配色）
    used = []
    for sg, _, _ in graphs:
        for n in sg["ops"]:
            st = stage_of(n)
            if st not in used:
                used.append(st)
    handles = [mpatches.Patch(facecolor=STAGE_COLORS.get(st, "#e2e8f0"),
                              edgecolor="#334155", label=STAGE_LABEL_CN.get(st, st))
               for st in used]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7),
               fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, -0.005))

    fig.suptitle(
        f"{spec.name} · 执行图 DAG（op 为节点 / 张量依赖为边）     "
        f"{phase} S={res['run'].S} · tp={res['run'].tp} · {spec.L} 层",
        fontsize=11, fontweight="bold", color="#0f172a", y=0.997)
    fig.tight_layout(rect=(0, 0.028, 1, 0.972))
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
