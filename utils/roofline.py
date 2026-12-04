#!/usr/bin/env python3
"""utils/roofline.py · 多介质 Roofline 图

每个存储介质都有自己的 roofline 约束（hierarchical roofline）：

    性能 = min( 计算峰值,  AI_介质 × 该介质带宽 )    ← 每介质一条斜线

画法（保证点精确落在自己的约束线上）：
    x = FLOPs ÷ **绑定介质自己的流量**
        绑定介质 = 该算子 path 中耗时最长的那级
        （GEMM 的 L2/L1 流量含分块重排，远大于 DRAM 流量——这正是
          单一 AI 口径下点会"脱线"的原因）
    y = FLOPs ÷ 实际耗时

分色：红 = 算力受限（贴计算屋顶）；其余颜色 = 绑定介质
    HBF 琥珀 / LPDDR 青 / L2 橙（重排）/ L1 绿

一眼读出：每个算子被哪个介质卡住；脱线即 bug。
"""
from __future__ import annotations

import math
from pathlib import Path

from . import style

style.setup()

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 绑定介质 → 点颜色
LEVEL_COLOR = {"L3:hbf": "#f59e0b", "L3:lpddr": "#06b6d4",
               "L2": "#f97316", "L1": "#22c55e"}
LEVEL_LABEL = {"L3:hbf": "HBF", "L3:lpddr": "LPDDR",
               "L2": "L2（重排）", "L1": "L1"}
COMP_COLOR = "#dc2626"

LINE_STYLES = [("--", "#94a3b8"), ("-.", "#38bdf8"),
               (":", "#f59e0b"), ((0, (5, 1, 1, 1)), "#ef4444")]


def nice_bound(v: float, up: bool) -> float:
    """把轴边界取整到 1/2/3/5/10 × 10^n"""
    if v <= 0:
        return 1.0
    exp = math.floor(math.log10(v))
    frac = v / 10 ** exp
    steps = (1, 2, 3, 5, 10)
    if up:
        for st in steps:
            if frac <= st:
                return st * 10 ** exp
        return 10 ** (exp + 1)
    for st in reversed(steps):
        if frac >= st:
            return st * 10 ** exp
    return 10 ** exp


def draw(res: dict, path: str | Path, phase: str = "prefill") -> Path:
    """画多介质 roofline → 保存到 path"""
    path = Path(path)
    hw, run = res["hw"], res["run"]
    rows = [r for r in res["rows"] if r["phase"] == phase
            and r["flops"] > 0 and r["time_s"] > 0]
    if not rows:
        raise ValueError(f"{phase} 阶段没有可绘制的算子")

    from hw_model import PRECISION_TABLE
    peak_key = PRECISION_TABLE[run.precision]["peak_key"]
    tensor_peak = hw.tensor_peak.get(peak_key, hw.matrix_flops)
    eff_default = hw.tensor_eff.get("default", 1.0)

    # ---- 绑定介质与流量（x 轴的依据）----
    bind = []          # [(level_name, traffic)]
    for r in rows:
        p = r.get("path") or []
        if p:
            b = max(p, key=lambda e: e[3])       # 耗时最长的那级
            bind.append((b[0], b[2]))
        else:
            bind.append(("", r["bytes"]))

    xs = [r["flops"] / tr if tr > 0 else 1.0 for r, (_n, tr) in zip(rows, bind)]
    ys = [r["flops"] / r["time_s"] for r in rows]

    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.set_xscale("log")
    ax.set_yscale("log")

    x_lo = nice_bound(min(xs) * 0.5, up=False)
    x_hi = nice_bound(max(xs) * 2.0, up=True)
    y_lo = nice_bound(min(ys) * 0.6, up=False)
    y_hi = nice_bound(max(max(ys) * 1.25, tensor_peak * 1.02), up=True)

    # ---- 带宽斜线：从计算的实际 path 输出推导（计算用了什么就画什么）----
    # 线色 = 该级的点色（LEVEL_COLOR）——线和点同色，视觉一一对应
    actual_levels: dict[str, float] = {}
    for r in rows:
        for n, bw, _lt, _t in r.get("path", []):
            if bw > 0:
                actual_levels[n] = bw          # 计算实际经过的级
    by_bw: dict[float, list[str]] = {}
    for n, bw in actual_levels.items():
        by_bw.setdefault(bw, []).append(n)
    for i, (bw, names) in enumerate(sorted(by_bw.items(), reverse=True)):
        # 线色：取该级在 LEVEL_COLOR 中的颜色（与点色一致）
        color = LEVEL_COLOR.get(names[0], LINE_STYLES[i % len(LINE_STYLES)][1])
        ls = "--"
        bw_label = f"{bw / 1e12:g} TB/s" if bw >= 1e12 else f"{bw / 1e9:g} GB/s"
        x_end = min(x_hi, y_hi / bw)
        ax.plot([x_lo, x_end], [bw * x_lo, min(y_hi, bw * x_end)],
                color=color, linestyle=ls, linewidth=1.6,
                label=f"{'/'.join(LEVEL_LABEL.get(n, n) for n in names)}  {bw_label}")

    # ---- 计算屋顶（tensor 峰值 + 各效率档 + vector 峰值）----
    ax.axhline(tensor_peak, color="#0f172a", linewidth=2.0,
               label=f"Tensor 峰值 {tensor_peak / 1e12:,.0f} TFLOPS")
    # tensor 各效率档（含 default——dsa_sparse_qk/v 等算子在 default 线上）
    for eff_name, eff_val in sorted(hw.tensor_eff.items(), key=lambda kv: -kv[1]):
        cap = tensor_peak * eff_val
        ax.axhline(cap, color="#64748b", linewidth=0.8, linestyle="--", alpha=0.6,
                   label=f"Tensor×{eff_name}({eff_val:g}) {cap / 1e12:.0f}T")
    # vector 峰值
    vector_peak = hw.vector_peak.get(peak_key, 0)
    if vector_peak > 0:
        ax.axhline(vector_peak, color="#db2777", linewidth=1.6, linestyle="-",
                   label=f"Vector 峰值 {vector_peak / 1e12:.1f} TFLOPS")
        ax.axhline(vector_peak * 0.5, color="#db2777", linewidth=0.8,
                   linestyle=":", alpha=0.7,
                   label=f"Vector×0.5 {vector_peak * 0.5 / 1e12:.1f}T")

    # ---- 散点：按绑定介质分色（计算受限 = 红）----
    for r, (bn, _tr), x, y in zip(rows, bind, xs, ys):
        c = COMP_COLOR if r["bound"] == "compute" else LEVEL_COLOR.get(bn, "#64748b")
        ax.scatter(x, y, s=40, color=c, alpha=0.8, edgecolor="white",
                   linewidth=0.6, zorder=5)

    # ---- 斜线图例（右下）----
    leg1 = ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax.add_artist(leg1)

    # ---- 绑定介质图例（左上）----
    used: dict[str, str] = {}
    for r, (bn, _tr) in zip(rows, bind):
        if r["bound"] == "compute":
            used["计算屋顶（算力受限）"] = COMP_COLOR
        elif bn:
            label = LEVEL_LABEL.get(bn, bn)
            color = LEVEL_COLOR.get(bn, "#64748b")
            used[label] = color
        else:
            # 空绑定（path 为空但有 flops）——兜底标注
            used["其他/无绑定"] = "#64748b"
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                      markersize=6, label=l) for l, c in used.items()]
    ax.legend(handles=handles, loc="upper left", fontsize=7.4,
              framealpha=0.92, title="绑定介质", title_fontsize=7.6)

    # ---- 标注耗时前列的算子 ----
    total_t = sum(r["time_s"] for r in rows) or 1.0
    agg: dict[str, dict] = {}
    for r, (bn, _tr), x, y in zip(rows, bind, xs, ys):
        e = agg.setdefault(r["op"], {"t": 0.0, "x": x, "y": y})
        e["t"] += r["time_s"]
        if r["time_s"] > 0 and not e.get("row"):
            e.update(row=r, x=x, y=y)
        if r["time_s"] > e.get("row", r)["time_s"]:
            e.update(row=r, x=x, y=y)
    top = sorted(agg.items(), key=lambda kv: -kv[1]["t"])[:6]
    y_top, y_bot = max(ys), min(ys)
    span = math.log10(y_top / y_bot) if y_top > y_bot else 1.0
    n = len(top)
    for k, (name, e) in enumerate(top):
        share = e["t"] / total_t * 100
        frac = 0.86 - k * (0.62 / max(n - 1, 1))
        ly = y_bot * (10 ** (span * frac))
        lx = x_lo * (x_hi / x_lo) ** 0.32
        ax.annotate(f"{name} {share:.0f}%", xy=(e["x"], e["y"]),
                    xytext=(lx, ly), textcoords="data",
                    fontsize=7.2, color="#0f172a", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1",
                              lw=0.6, alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6,
                                    shrinkA=2, shrinkB=3))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("算术强度  FLOPs / Byte（相对绑定介质自己的流量）", fontsize=10)
    ax.set_ylabel("达成算力  FLOPs / s", fontsize=10)
    ax.grid(True, which="both", alpha=0.18, linewidth=0.6)

    n_comp = sum(1 for r in rows if r["bound"] == "compute")
    ax.set_title(
        f"{res['model'].name} · 多介质 Roofline（{phase}）\n"
        f"BS={run.B} S={run.S} · {run.precision} · tp={run.tp} · "
        f"算力主导 {n_comp} / 访存主导 {len(rows) - n_comp}　"
        f"（点落在其绑定介质的斜线上）",
        fontsize=10.5, color="#0f172a", pad=10)

    ax.text(0.012, 0.025,
            "x = FLOPs ÷ 绑定介质流量（GEMM 的 L2/L1 含分块重排流量）\n"
            "点脱线 = 模型 bug（时间与流量不一致）",
            transform=ax.transAxes, fontsize=7.4, color="#475569",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#e2e8f0", lw=0.6))

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
