#!/usr/bin/env python3
"""utils/hw_flow.py · 逐算子的数据搬运流程图

**思路**：每行 = 一个算子（或同类算子组），展示它的数据从哪里来、
经过什么路、进哪个计算单元。从编译结果自动生成。

数据通路：读 eval_op 的 data_path（从 tile/GEMV/vector 实际计算结果推导）

  v3 管线（用户规定的互联拓扑）：
    B(权重)：HBF → L2(硬件cache) → L1 → 计算单元
    A/C(激活/输出)：LPDDR → L1 直达（不过 L2）

  GEMM（M ≥ 阵列 M 维）→ tile 搜索（含循环顺序）→ HBF→L2→L1 + LPDDR→L1→tensor
  GEMV（M < 阵列 M 维）→ vector 单元 → HBF→计算(L2 miss) 或 HBF→L2→L1→vector
  向量算子（norm/softmax）→ LPDDR→L1(直达)→vector
  通信（allreduce）→ LPDDR ↔ 链路
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from . import style
from sharding import is_shard_op

style.setup()

MIN_SHARE = 0.001

# 源/终点样式
BOX = {
    "HBF":   {"color": "#fef3c7", "label": "HBF",     "sub": "权重冷存储"},
    "LPDDR": {"color": "#bfdbfe", "label": "LPDDR",   "sub": "激活/KV"},
    "L2":    {"color": "#e9d5ff", "label": "L2",      "sub": "硬件cache"},
    "L1":    {"color": "#bbf7d0", "label": "L1",      "sub": "SMEM"},
    "LINK":  {"color": "#f3e8ff", "label": "链路",     "sub": "跨卡"},
    "tensor": {"color": "#93c5fd", "label": "Tensor",  "sub": "核心"},
    "vector": {"color": "#f9a8d4", "label": "Vector",  "sub": "核心"},
    "comm":   {"color": "#e9d5ff", "label": "通信",    "sub": ""},
}
BOUND_COLOR = {"compute": "#fca5a5", "memory": "#93c5fd", "comm": "#c4b5fd"}
BOUND_TEXT = {"compute": "#7f1d1d", "memory": "#1e3a8a", "comm": "#4c1d95"}


def _fb(b: float) -> str:
    for u, s in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= s:
            return f"{b / s:.2f}{u}"
    return f"{b:.0f}B"


def _fm(t: float) -> str:
    return f"{t * 1e3:.1f}ms" if t * 1e3 >= 0.1 else f"{t * 1e6:.0f}µs"


def _op_lane(r: dict) -> str:
    """判定算子的数据通路——读 eval_op 的 data_path（从实际计算结果推导）

    data_path 是 tile 搜索/GEMV/vector_tile 的真实输出：
      瓶颈、L2 命中率、分区策略 → 推导出实际经过的存储级
    后续管线改了（比如 GEMV 全走 HBF），这里自动跟着变。
    """
    # 优先读实际计算的 data_path
    dp = r.get("data_path", "")
    if dp:
        # 解析 data_path → 通路类型
        if "链路" in dp:
            return "LPDDR+REMOTE"
        if "L2 miss" in dp:
            # L2 miss（工作集冲刷）→ 直达 DRAM
            if "HBF" in dp:
                return "HBF→计算(L2miss)"
            return "LPDDR→计算(L2miss)"
        if "L2" in dp:
            # B(权重) HBF→L2→L1；A/C(激活) LPDDR→L1 直达（不过 L2）
            if "HBF" in dp:
                return "HBF→L2→L1 + LPDDR→L1"
            return "LPDDR→L2→L1"
        if "直达" in dp:
            return "LPDDR→L1"
        return dp  # 直接用

    # fallback：无 data_path 时按旧分类
    if r["bound"] == "comm":
        return "LPDDR+REMOTE"
    return "LPDDR→L2→L1"


def _lane_desc(op_name: str, srcs: str) -> str:
    """给通路一个人类可读的说明（v3 管线）"""
    if "REMOTE" in srcs:
        return "ring归约：LPDDR→链路→各卡环传→LPDDR"
    if "HBF" in srcs and "L2" in srcs:
        if "LPDDR" in srcs:
            return "B: HBF→L2 cache→L1；A/C: LPDDR→L1 直达（不过 L2）"
        return "GM(HBF权重)→L2 cache→L1 buffer→计算"
    if "LPDDR" in srcs and "L2" in srcs:
        return "GM(LPDDR激活)→L2 cache→L1 buffer→vector"
    if "LPDDR" in srcs:
        return "LPDDR→L1 直达（不过 L2）→ vector"
    if srcs == "L1":
        if is_shard_op(op_name):
            return "本地小数据（L1 容量内）→ L1 直接取"
        return "小工作集 → L1 命中"
    return srcs


def draw(res: dict, path: str | Path, phase: str = "prefill") -> Path:
    hw, rows, spec, run = res["hw"], res["rows"], res["model"], res["run"]
    rs = [r for r in rows if r["phase"] == phase]
    if not rs:
        raise ValueError(f"{phase} 阶段没有算子数据")
    path = Path(path)

    total_t = sum(r["time_s"] for r in rs) or 1.0

    # ---- 按算子名聚合（跨层求和）----
    op_agg: dict[str, dict] = {}
    for r in rs:
        name = r["op"]
        g = op_agg.setdefault(name, {
            "t": 0.0, "tc": 0.0, "tm": 0.0, "rd": 0.0, "wr": 0.0,
            "ch": r["channel"], "bound": r["bound"],
            "path": r.get("path", []), "op_r": r,
            "par_note": r.get("note", ""),
        })
        g["t"] += r["time_s"]
        g["tc"] += r["t_compute_s"]
        g["tm"] += r["t_memory_s"]
        g["rd"] += r["bytes_read"]
        g["wr"] += r["bytes_write"]

    items = [(name, g) for name, g in
             sorted(op_agg.items(), key=lambda kv: -kv[1]["t"])
             if g["t"] / total_t >= MIN_SHARE]
    n = len(items)

    # ---- 画布 ----
    LANE_H = 3.2
    HEADER_H = 2.8
    FOOTER_H = 1.8
    # 多源行（HBF+LPDDR / LPDDR+REMOTE）额外加宽
    lane_heights = []
    for _name, _g in items:
        _srcs = _op_lane(_g)
        _n_src = len(_srcs.split("+")) if isinstance(_srcs, str) else 1
        lane_heights.append(LANE_H + (0.8 if _n_src > 1 else 0.0))
    fig_h = sum(lane_heights) + HEADER_H + FOOTER_H
    fig_w = 20.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    # 布局
    X_NAME = 2.0         # 算子名列
    W_NAME = 22.0
    X_SRC_BASE = 28.0    # 源节点起始区
    SRC_GAP = 22.0       # 多源间距
    X_SINK = 105.0       # 计算单元
    X_BOUND = 135.0      # 瓶颈
    X_TIME = 155.0       # 耗时
    X_DESC = 165.0       # 通路说明
    NW = 19.0
    NH = 1.5

    # ---- 表头 ----
    yh = fig_h - 1.2
    headers = [
        (X_NAME, "算子"),
        (X_SRC_BASE + 10, "数据源"),
        (X_SINK, "计算单元"),
        (X_BOUND, "瓶颈"),
        (X_TIME, "耗时"),
        (X_DESC, "通路说明"),
    ]
    for x, h in headers:
        ax.text(x, yh, h, ha="left" if x == X_NAME else "center",
                va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.plot([0, 200], [yh - 0.25] * 2, color="#cbd5e1", lw=1.2)

    y_cursor = FOOTER_H
    for i, (name, g) in enumerate(items):
        lh = lane_heights[i]
        yc = fig_h - HEADER_H - y_cursor - lh / 2
        y_cursor += lh
        share = g["t"] / total_t
        r = g["op_r"]

        # ---- 算子名 + 占比 ----
        display = name.replace("_", "\n") if len(name) > 14 else name
        ax.text(X_NAME, yc + 0.3, display, ha="left", va="center",
                fontsize=7.5, fontweight="bold", color="#0f172a")
        # 占比条
        bar_w = 18.0
        ax.add_patch(mpatches.Rectangle((X_NAME, yc - 0.5), bar_w, 0.16,
                                        facecolor="#e2e8f0", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((X_NAME, yc - 0.5), bar_w * share, 0.16,
                                        facecolor="#64748b", edgecolor="none"))
        ax.text(X_NAME + bar_w + 0.5, yc - 0.42, f"{share*100:.1f}%",
                ha="left", va="center", fontsize=6.5, color="#64748b")

        # ---- 数据通路 ----
        srcs_str = _op_lane(g)
        if "REMOTE" in srcs_str:
            # 跨卡归约完整管线：
            # 其他卡(链路) → 本卡LPDDR → Vector(归约) → 本卡LPDDR → 链路广播回所有卡
            t_l3 = g.get("tm", 0.0)
            lane_w = 80.0  # 管线总宽

            # 5 个节点的 x 坐标
            x1 = X_SRC_BASE            # 源：本卡LPDDR（上）+ 其他卡（下）
            x2 = x1 + 22.0             # Vector(归约)
            x3 = x2 + 20.0             # 本卡 LPDDR（结果）
            x4 = x3 + 20.0             # 链路广播 → 所有卡

            # -- 源节点1：本卡 LPDDR（上） --
            sy1 = yc + 0.55
            ax.add_patch(mpatches.FancyBboxPatch(
                (x1 - NW / 2, sy1 - 0.45), NW, 0.9,
                boxstyle="round,pad=0.03,rounding_size=0.12",
                facecolor="#bfdbfe", edgecolor="#334155", lw=1.2, zorder=3))
            ax.text(x1, sy1 + 0.18, "本卡 LPDDR", ha="center",
                    va="center", fontsize=7.0, fontweight="bold",
                    color="#0f172a", zorder=4)
            ax.text(x1, sy1 - 0.12, f"{_fb(g['rd'])}", ha="center",
                    va="center", fontsize=5.5, color="#334155", zorder=4)

            # -- 源节点2：其他卡（下，虚线） --
            sy2 = yc - 0.55
            ax.add_patch(mpatches.FancyBboxPatch(
                (x1 - NW / 2, sy2 - 0.45), NW, 0.9,
                boxstyle="round,pad=0.03,rounding_size=0.12",
                facecolor="#e0e7ff", edgecolor="#6366f1", lw=1.5,
                linestyle=(0, (4, 2)), zorder=3))
            ax.text(x1, sy2 + 0.18, "其他卡", ha="center",
                    va="center", fontsize=7.0, fontweight="bold",
                    color="#3730a3", zorder=4)
            ax.text(x1, sy2 - 0.12, f"链路 {hw.link_bw_per_dir * hw.link_count / 1e9:.0f}GB/s",
                    ha="center", va="center", fontsize=5.5, color="#6366f1", zorder=4)

            # -- 节点3：Vector（归约，分布式） --
            ax.add_patch(mpatches.FancyBboxPatch(
                (x2 - NW / 2, yc - NH / 2), NW, NH,
                boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#f9a8d4", edgecolor="#334155", lw=1.2, zorder=3))
            ax.text(x2, yc + 0.28, "Vector", ha="center",
                    va="center", fontsize=7.5, fontweight="bold",
                    color="#0f172a", zorder=4)
            n_cards = hw.device_count // max(run.dp, 1)
            ax.text(x2, yc - 0.12, f"归约·每卡 1/{n_cards} 块(分布式)", ha="center",
                    va="center", fontsize=5.5, color="#334155", zorder=4)

            # -- 节点4：本卡 LPDDR（结果写回） --
            ax.add_patch(mpatches.FancyBboxPatch(
                (x3 - NW / 2, yc - NH / 2), NW, NH,
                boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#bfdbfe", edgecolor="#334155", lw=1.2, zorder=3))
            ax.text(x3, yc + 0.28, "本卡 LPDDR", ha="center",
                    va="center", fontsize=7.0, fontweight="bold",
                    color="#0f172a", zorder=4)
            ax.text(x3, yc - 0.12, "结果写回", ha="center",
                    va="center", fontsize=5.8, color="#334155", zorder=4)

            # -- 节点5：链路广播（回所有卡） --
            ax.add_patch(mpatches.FancyBboxPatch(
                (x4 - NW / 2, yc - NH / 2), NW, NH,
                boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor="#e0e7ff", edgecolor="#6366f1", lw=1.5,
                linestyle=(0, (4, 2)), zorder=3))
            ax.text(x4, yc + 0.28, "→ 所有卡", ha="center",
                    va="center", fontsize=7.0, fontweight="bold",
                    color="#3730a3", zorder=4)
            ax.text(x4, yc - 0.12, "广播", ha="center",
                    va="center", fontsize=5.8, color="#6366f1", zorder=4)

            # -- 箭头 --
            # 本卡LPDDR → Vector
            ax.add_patch(FancyArrowPatch(
                (x1 + NW / 2 + 0.5, sy1),
                (x2 - NW / 2 - 0.5, yc + 0.25),
                arrowstyle="-|>", mutation_scale=12,
                color="#3b82f6", lw=1.4, zorder=2.5))
            # 其他卡 → Vector
            ax.add_patch(FancyArrowPatch(
                (x1 + NW / 2 + 0.5, sy2),
                (x2 - NW / 2 - 0.5, yc - 0.25),
                arrowstyle="-|>", mutation_scale=12,
                color="#6366f1", lw=1.4, zorder=2.5))
            # Vector → 本卡LPDDR(结果)
            ax.add_patch(FancyArrowPatch(
                (x2 + NW / 2 + 0.5, yc),
                (x3 - NW / 2 - 0.5, yc),
                arrowstyle="-|>", mutation_scale=12,
                color="#f9a8d4", lw=1.4, zorder=2.5))
            # 本卡LPDDR → 链路广播
            ax.add_patch(FancyArrowPatch(
                (x3 + NW / 2 + 0.5, yc),
                (x4 - NW / 2 - 0.5, yc),
                arrowstyle="-|>", mutation_scale=12,
                color="#6366f1", lw=1.4, zorder=2.5))

        else:
            # 计算类：画各源 → 计算单元（多源垂直堆叠，箭头平行）
            src_list = srcs_str.split("+")
            n_srcs = len(src_list)
            # 垂直间距：多源时上下分开，单源居中
            src_dy = 1.05 if n_srcs > 1 else 0.0
            for k, src in enumerate(src_list):
                # 垂直排列：偶数在上，奇数在下
                sy_off = src_dy if k % 2 == 0 else -src_dy
                sx = X_SRC_BASE + 10  # 所有源同一 x
                sy = yc + sy_off
                st = BOX.get(src, {"color": "#e2e8f0", "label": src, "sub": ""})

                # 从实际 path 取该源的流量
                det_traffic = 0.0
                det_bw = 0.0
                for nm, bw, lt, tv in g["path"]:
                    cls = ("HBF" if nm.startswith("L3:hbf") else
                           "LPDDR" if nm.startswith("L3:lpddr") else "L1")
                    if cls == src:
                        det_traffic += lt
                        det_bw = max(det_bw, bw)

                # 源节点（高度压缩以适应堆叠）
                box_h = NH * 0.8 if n_srcs > 1 else NH
                ax.add_patch(mpatches.FancyBboxPatch(
                    (sx - NW / 2, sy - box_h / 2), NW, box_h,
                    boxstyle="round,pad=0.03,rounding_size=0.12",
                    facecolor=st["color"], edgecolor="#334155", lw=1.2, zorder=3))
                ax.text(sx, sy + 0.18, st["label"], ha="center",
                        va="center", fontsize=7.5, fontweight="bold",
                        color="#0f172a", zorder=4)
                sub_parts = []
                if det_bw > 0:
                    sub_parts.append(f"{det_bw/1e12:.1f}TB/s" if det_bw >= 1e12
                                     else f"{det_bw/1e9:.0f}GB/s")
                if det_traffic > 0:
                    sub_parts.append(_fb(det_traffic))
                ax.text(sx, sy - 0.12, " · ".join(sub_parts), ha="center",
                        va="center", fontsize=5.5, color="#334155", zorder=4)

                # 箭头：源 → 计算（水平右指，不穿越其他源）
                arrow_color = {"HBF": "#f59e0b", "LPDDR": "#3b82f6",
                               "L1": "#22c55e"}.get(src, "#64748b")
                # 多源时箭头稍微汇聚到计算单元
                target_y = yc if n_srcs == 1 else yc + (0.3 if k % 2 == 0 else -0.3)
                ax.add_patch(FancyArrowPatch(
                    (sx + NW / 2 + 0.5, sy),
                    (X_SINK - NW / 2 - 0.5, target_y),
                    arrowstyle="-|>", mutation_scale=13,
                    color=arrow_color, lw=1.5, zorder=2.5))

            # 计算单元节点
            ch = g["ch"] if g["ch"] != "—" else "comm"
            sn = BOX.get(ch, {"color": "#e2e8f0", "label": ch, "sub": ""})
            ax.add_patch(mpatches.FancyBboxPatch(
                (X_SINK - NW / 2, yc - NH / 2), NW, NH,
                boxstyle="round,pad=0.04,rounding_size=0.15",
                facecolor=sn["color"], edgecolor="#334155", lw=1.2, zorder=3))
            ax.text(X_SINK, yc + 0.28, sn["label"], ha="center",
                    va="center", fontsize=8, fontweight="bold", color="#0f172a", zorder=4)
            # 计算耗时 + 并行标注（本卡算多少）
            par = g.get("par_note", "")
            par_tag = ""
            if "tp÷" in par:
                par_tag = f"本卡 1/{run.tp}"
            elif "ep÷" in par:
                par_tag = f"本卡 E/{run.ep}"
            elif "dp÷" in par:
                par_tag = f"副本 1/{run.dp}"
            elif "SP÷" in par:
                par_tag = "全量(复制)"
            sub_parts = []
            if g["tc"] > 0:
                sub_parts.append(_fm(g["tc"]))
            if par_tag:
                sub_parts.append(par_tag)
            if sub_parts:
                ax.text(X_SINK, yc - 0.15, " · ".join(sub_parts), ha="center",
                        va="center", fontsize=5.8, color="#334155", zorder=4)

        # ---- 瓶颈 + 耗时 ----
        bd = g["bound"]
        bc = BOUND_COLOR.get(bd, "#e2e8f0")
        bt = BOUND_TEXT.get(bd, "#0f172a")
        bd_label = {"compute": "算力", "memory": "访存", "comm": "通信"}.get(bd, bd)
        ax.add_patch(mpatches.FancyBboxPatch(
            (X_BOUND - 7, yc - 0.35), 14, 0.7,
            boxstyle="round,pad=0.03,rounding_size=0.1",
            facecolor=bc, edgecolor=bt, lw=1.2, zorder=3))
        ax.text(X_BOUND, yc, bd_label, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=bt, zorder=4)

        ax.text(X_TIME, yc, _fm(g["t"]), ha="center", va="center",
                fontsize=7.0, color="#0f172a", zorder=4)

        # ---- 通路说明（右侧文字） ----
        desc = _lane_desc(name, srcs_str)
        ax.text(X_DESC, yc, desc, ha="left", va="center",
                fontsize=6.0, color="#475569", zorder=4)

        # 分隔线
        if i < n - 1:
            ax.plot([0, 200], [yc - lh / 2] * 2,
                    color="#e2e8f0", lw=0.5, zorder=1)

    # ---- 标题 ----
    ax.text(100, fig_h - 0.3,
            f"{spec.name} · 逐算子数据通路（{phase}）· {n} 个算子",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color="#0f172a")
    ax.text(100, fig_h - 0.8,
            f"总耗时 {_fm(total_t)}  ·  每行 = 一个算子：数据源 →（通路）→ 计算单元  ·  "
            f"箭头颜色 = 源介质  ·  右列 = 通路说明",
            ha="center", va="center", fontsize=8.0, color="#475569")

    # ---- 底部：通路规则 ----
    ax.text(100, 0.6,
            "通路规则：本地激活（分片区算子）→ L1  ·  跨卡/全量激活 → LPDDR 直达  ·  "
            "v2: GM→L2(cache)→L1(buffer)→计算  ·  GEMV 直达(L2 miss)  ·  通信 → 链路",
            ha="center", va="center", fontsize=7.0, color="#94a3b8", style="italic")

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
