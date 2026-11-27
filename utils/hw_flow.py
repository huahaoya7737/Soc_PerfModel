#!/usr/bin/env python3
"""utils/hw_flow.py · op → 硬件 数据流转（流程图）

每条路径画成一条**流程链**：数据每到一处就画一个节点、跳一次就画一个箭头。
节点数量随实际路径变化（不是固定四列）：

    数据装得进 L1  →  [L1] ─→ [计算]                                  2 个节点
    装得进 L2      →  [L2] ─→ [L1] ─→ [计算]                          3 个节点
    装不下片上     →  [DRAM] ─→ [L2] ─→ [L1] ─→ [计算]                4 个节点

算完之后沿原路写回，用回环箭头表示（终点回指起点）。

相同路径（存储序列 + 计算单元 + 瓶颈都一致）的算子合并为一条链；
不同路径各占一条链。

所有数字来自实际计算（memory_path 的逐级流量/耗时 + eval_op 的
channel / bound / bytes_read / bytes_write），换硬件换模型自动重排。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from . import style

style.setup()

MIN_SHARE = 0.002

LV_COLOR = {"L3": "#fcd34d", "L2": "#a7f3d0", "L1": "#86efac"}
CH_COLOR = {"tensor": "#93c5fd", "vector": "#f9a8d4"}
BOUND_COLOR = {"compute": "#fca5a5", "memory": "#93c5fd", "comm": "#c4b5fd"}
BOUND_TEXT = {"compute": "#7f1d1d", "memory": "#1e3a8a", "comm": "#4c1d95"}
BOUND_LABEL = {"compute": "算力受限", "memory": "访存受限", "comm": "通信受限"}
LV_TITLE = {"L3": "DRAM", "L2": "L2 SRAM", "L1": "L1/SMEM"}


def _fb(b: float) -> str:
    for u, s in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= s:
            return f"{b / s:.2f}{u}"
    return f"{b:.0f}B"


def _fm(t: float) -> str:
    return f"{t * 1e3:.2f}ms" if t * 1e3 >= 0.1 else f"{t * 1e6:.0f}µs"


def draw(res: dict, path: str | Path, phase: str = "prefill") -> Path:
    hw, rows = res["hw"], res["rows"]
    rs = [r for r in rows if r["phase"] == phase]
    if not rs:
        raise ValueError(f"{phase} 阶段没有算子数据")
    path = Path(path)

    total_t = sum(r["time_s"] for r in rs) or 1.0

    # ---- 按路径签名分组 ----
    groups: dict[tuple, dict] = {}
    for r in rs:
        seq = tuple(dict.fromkeys(
            "L3" if n.startswith("L3") else n
            for n, _b, _lt, _t in r.get("path", []))) or ("L1",)
        # 分组键 = 层级链 + 计算单元（tensor/vector 是不同终点，分开两行）
        key = (seq, r["channel"])
        g = groups.setdefault(key, {
            "t": 0.0, "rd": 0.0, "wr": 0.0, "tc": 0.0,
            "lvl": {}, "ops": set(), "eff": r.get("eff", 1.0),
            "bw_t": defaultdict(float),
        })
        g["t"] += r["time_s"]
        g["rd"] += r["bytes_read"]
        g["wr"] += r["bytes_write"]
        g["tc"] += r["t_compute_s"]
        for nm, bw, lt, tv in r.get("path", []):
            k = "L3" if nm.startswith("L3") else nm
            e = g["lvl"].setdefault(k, {"traffic": 0.0, "time": 0.0, "bw": bw})
            e["traffic"] += lt
            e["time"] += tv
        g["bw_t"][r["bound"]] += r["time_s"]
        g["ops"].add(r["op"])

    items = [(k, g) for k, g in sorted(groups.items(), key=lambda kv: -kv[1]["t"])
             if g["t"] / total_t >= MIN_SHARE]
    n = len(items)

    TOP_EXTRA = 2.75
    fig, ax = plt.subplots(figsize=(15.0, 1.75 * n + TOP_EXTRA))
    ax.set_xlim(0, 158)
    ax.set_ylim(0, n * 1.75 + TOP_EXTRA)
    ax.axis("off")

    NW, NH = 13.0, 0.74          # 节点宽/高
    X0, X_END = 40.0, 120.0      # 链条起止 x
    X_VERDICT = 140.0

    # ---- 表头 ----
    yh = n * 1.75 + 1.90
    ax.text(2, yh, "路径（算子） / 占用", ha="left", va="center",
            fontsize=9.4, fontweight="bold", color="#0f172a")
    ax.text(X0 - 8, yh, "数据流转：每到一处一个节点，每跳一次一个箭头",
            ha="left", va="center", fontsize=9.4, fontweight="bold", color="#0f172a")
    ax.text(X_VERDICT, yh, "结果", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#0f172a")
    ax.plot([0, 158], [yh - 0.22] * 2, color="#cbd5e1", lw=1.0)

    for i, ((seq, ch), g) in enumerate(items):
        # 主导瓶颈（按耗时加权）；混合时在结果格里标出各占比
        bd = max(g["bw_t"].items(), key=lambda kv: kv[1])[0] if g["bw_t"] else "memory"
        mixed = len([v for v in g["bw_t"].values() if v > 0]) > 1
        yc = (n - i - 1) * 1.75 + 1.15
        share = g["t"] / total_t

        # ---- 左：路径文本 + 算子 + 占比 ----
        chain_txt = " → ".join([LV_TITLE.get(s, s) for s in seq] + ["计算"])
        ax.text(2, yc + 0.42, f"{chain_txt}　{share * 100:.1f}%", ha="left",
                va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
        ops = sorted(g["ops"])
        ops_txt = ", ".join(ops[:4]) + (f" 等 {len(ops)} 个" if len(ops) > 4 else "")
        ax.text(2, yc + 0.02, ops_txt, ha="left", va="center", fontsize=6.3,
                color="#475569")
        ax.add_patch(mpatches.Rectangle((2, yc - 0.40), 30, 0.13,
                                        facecolor="#e2e8f0", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((2, yc - 0.40), 30 * share, 0.13,
                                        facecolor="#475569", edgecolor="none"))


        # ---- 链条：按实际经过的层级逐节点排布 ----
        nodes = list(seq) + ["CH"]
        cnt = len(nodes)
        xs = ([X0 + k * (X_END - X0) / (cnt - 1) for k in range(cnt)]
              if cnt > 1 else [X0])

        for k, name in enumerate(nodes):
            x = xs[k]
            if name == "CH":
                color = CH_COLOR.get(ch, "#e2e8f0")
                peak = (hw.tensor_peak.get("bf16", 0) if ch == "tensor"
                        else hw.vector_peak.get("bf16", 0))
                t1 = ch
                t2 = f"{peak * g['eff'] / 1e12:.0f}T · {_fm(g['tc'])}"
            else:
                info = g["lvl"].get(name, {"traffic": 0.0, "time": 0.0, "bw": 0})
                color = LV_COLOR.get(name, "#e2e8f0")
                bwv = info["bw"]
                t1 = f"{LV_TITLE.get(name, name)}  {bwv / 1e12:g}TB/s"
                # 倍数 = 该级流量 / 工作集流量：
                #   非 GEMM：供数层 ×1、中间层 ×2（一收一发）
                #   GEMM：L2/L1 因分块重排可达 ×数十（A 每个 N 块重读、B 每个 M 块重读）
                ws = (g["rd"] + g["wr"]) or 1.0
                mult_v = info["traffic"] / ws
                mark = f"×{mult_v:.0f} "
                t2 = f"{mark}{_fb(info['traffic'])} · {_fm(info['time'])}"
            ax.add_patch(mpatches.FancyBboxPatch(
                (x - NW / 2, yc - NH / 2), NW, NH,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=color, edgecolor="#334155", linewidth=1.0, zorder=3))
            ax.text(x, yc + 0.14, t1, ha="center", va="center", fontsize=6.4,
                    color="#0f172a", zorder=4)
            ax.text(x, yc - 0.16, t2, ha="center", va="center", fontsize=5.9,
                    color="#334155", zorder=4)

        # ---- 逐跳双向：读（→ 深色，上方）与写回（← 橙色虚线，下方）----
        # 每一跳都画两个方向：数据上去算（读），算完原路搬回来（写）。
        # 中间层因此一收一发 = 2× 流量，与节点上的 2× 标注一致。
        for k in range(cnt - 1):
            xa, xb = xs[k] + NW / 2 + 0.5, xs[k + 1] - NW / 2 - 0.5
            mid = (xs[k] + xs[k + 1]) / 2
            # 该跳流入下一级的字节（GEMM 分块重排后 L2/L1 跳远大于 DRAM 跳）
            nxt = nodes[k + 1]
            if nxt == "CH":
                wire = g["lvl"].get(nodes[k], {}).get("traffic", g["rd"])
            else:
                wire = g["lvl"].get(nxt, {}).get("traffic", g["rd"])
            # 读方向（→）
            ax.add_patch(FancyArrowPatch(
                (xa, yc + 0.14), (xb, yc + 0.14),
                arrowstyle="-|>", mutation_scale=11, color="#334155",
                linewidth=1.4, zorder=2))
            ax.text(mid, yc + 0.27, _fb(wire), ha="center",
                    va="bottom", fontsize=5.2, color="#334155")
            # 写回方向（←，逐级反向，跳过任何一级都不行）
            if g["wr"] > 0:
                ax.add_patch(FancyArrowPatch(
                    (xb, yc - 0.14), (xa, yc - 0.14),
                    arrowstyle="-|>", mutation_scale=11, color="#b45309",
                    linewidth=1.3, linestyle=(0, (3, 2)), zorder=2))
                ax.text(mid, yc - 0.27, f"写 {_fb(g['wr'])}", ha="center",
                        va="top", fontsize=5.2, color="#b45309")

        # ---- 右：结论 ----
        ax.add_patch(mpatches.FancyBboxPatch(
            (X_VERDICT - NW / 2, yc - NH / 2), NW, NH,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=BOUND_COLOR.get(bd, "#e2e8f0"), edgecolor="#0f172a",
            linewidth=1.6, zorder=3))
        vt = BOUND_TEXT.get(bd, "#0f172a")
        ax.text(X_VERDICT, yc + 0.20, BOUND_LABEL.get(bd, bd), ha="center",
                va="center", fontsize=6.8, fontweight="bold", color=vt, zorder=4)
        if mixed:
            gtot = g["t"] or 1.0
            parts = []
            for bk, bt in sorted(g["bw_t"].items(), key=lambda kv: -kv[1]):
                if bt / gtot >= 0.01:
                    mark = {"compute": "算力", "memory": "访存", "comm": "通信"}.get(bk, bk)
                    parts.append(f"{mark} {bt / gtot * 100:.0f}%")
            ax.text(X_VERDICT, yc - 0.02, " / ".join(parts), ha="center", va="center",
                    fontsize=5.5, color=vt, zorder=4)
            ax.text(X_VERDICT, yc - 0.26, _fm(g["t"]), ha="center", va="center",
                    fontsize=6.2, color=vt, zorder=4)
        else:
            ax.text(X_VERDICT, yc - 0.16, _fm(g["t"]), ha="center", va="center",
                    fontsize=6.2, color=vt, zorder=4)

    # ---- 标题 ----
    ax.text(79, n * 1.75 + 2.52,
            f"{res['model'].name} · 数据流转（{phase}）· {n} 条路径",
            ha="center", va="center", fontsize=13.5, fontweight="bold",
            color="#0f172a")
    ax.text(79, n * 1.75 + 2.30,
            f"总耗时 {total_t * 1e3:,.2f} ms　│　"
            f"按「层级链+计算单元」分行　上箭头=该跳字节数　下橙箭头=写回(←)　"
            f"节点×N=级流量/工作集（GEMM 分块重排使 L2/L1 达 ×数十）",
            ha="center", va="center", fontsize=7.6, color="#475569")

    fig.tight_layout()
    fig.savefig(path, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
