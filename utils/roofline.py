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
    """画 roofline → 保存到 path

    no-tile 口径（roofline_model.md）：
      斜线 = HBF / LPDDR 带宽线 + Tensor/Vector 峰值水平线
      x = FLOPs ÷ 绑定介质自己的流量（B→HBF、A+C→LPDDR、compute→总流量）
      y = FLOPs ÷ t_op
      点落在自己的约束线上（脱线 = bug）
    """
    path = Path(path)
    hw, run = res["hw"], res["run"]
    rows = [r for r in res["rows"] if r["phase"] == phase
            and r["flops"] > 0 and r["time_s"] > 0]
    if not rows:
        raise ValueError(f"{phase} 阶段没有可绘制的算子")

    hbf = hw.weights_level
    lpddr = hw.activations_level
    bw_hbf = hbf.bandwidth if hbf else 0
    bw_lpddr = lpddr.bandwidth if lpddr else 0

    from hw_model import PRECISION_TABLE
    peak_key = PRECISION_TABLE[run.precision]["peak_key"]
    tensor_peak = hw.tensor_peak.get(peak_key, 0)
    vec_peak = hw.vector_peak.get(peak_key, 0)

    # ---- 每行算绑定介质 + 该介质的流量（x 分母） ----
    pts = []
    for r in rows:
        fl, t = r["flops"], r["time_s"]
        y = fl / t
        if r["bound"] == "comm":
            # 通信行无 AI 语义（流量走链路不走介质）——x 设 None，不进轴范围
            pts.append((r, "comm", None, None, y))
            continue
        if r["bound"] == "compute":
            level, traffic = "compute", r.get("dram_traffic") or r.get("bytes", 0)
        else:
            g = r.get("gemm")
            if g:
                M, N, K = (int(x) for x in g)
                wb = r.get("weight_w_bytes", 2.0) or 2.0
                B = K * N * wb
                AC = M * K * 2.0 + M * N * 2.0
                t_hbf = B / bw_hbf if bw_hbf else 0
                t_lpddr = AC / bw_lpddr if bw_lpddr else 0
                if t_hbf >= t_lpddr:
                    level, traffic = "hbf", B
                else:
                    level, traffic = "lpddr", AC
            else:
                level, traffic = "lpddr", r.get("bytes", 0)
        if not traffic or traffic <= 0:
            # 零流量（softmax 等纯计算）——AI 无定义，x 设 None
            pts.append((r, "compute" if r["bound"] == "compute" else level,
                        traffic, None, y))
            continue
        pts.append((r, level, traffic, fl / traffic, y))

    # 轴范围只用有效 AI 点
    xs = [p[3] for p in pts if p[3] is not None and p[3] > 0]
    ys = [p[4] for p in pts]

    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.set_xscale("log"); ax.set_yscale("log")

    x_lo = nice_bound(min(xs) * 0.5, up=False)
    x_hi = nice_bound(max(xs) * 2.5, up=True)
    y_lo = nice_bound(min(ys) * 0.5, up=False)
    y_hi = nice_bound(max(max(ys) * 1.3, tensor_peak * 1.02), up=True)

    # ---- 斜线：HBF（琥珀）/ LPDDR（青）----
    for bw, color, label in [(bw_hbf, "#f59e0b", f"HBF {bw_hbf/1e9:.0f} GB/s"),
                              (bw_lpddr, "#06b6d4", f"LPDDR {bw_lpddr/1e9:.0f} GB/s")]:
        if bw <= 0:
            continue
        x_end = min(x_hi, y_hi / bw)
        ax.plot([x_lo, x_end], [bw * x_lo, min(y_hi, bw * x_end)],
                color=color, linestyle="--", linewidth=1.8, label=label)

    # ---- 计算屋顶 ----
    ax.axhline(tensor_peak, color="#0f172a", linewidth=2.0,
               label=f"Tensor 峰值 {tensor_peak/1e12:.0f} TFLOPS")
    if vec_peak > 0:
        ax.axhline(vec_peak, color="#db2777", linewidth=1.4, linestyle="-",
                   label=f"Vector 峰值 {vec_peak/1e12:.1f} TFLOPS")

    # ---- 散点 ----
    C = {"compute": "#dc2626", "hbf": "#f59e0b", "lpddr": "#06b6d4", "comm": "#8b5cf6"}
    for r, level, tr, x, y in pts:
        if x is None:
            continue
        c = C.get(level, "#64748b")
        ax.scatter(x, y, s=42, color=c, alpha=0.85, edgecolor="white",
                   linewidth=0.6, zorder=5)

    # ---- 标注前 6 耗时算子 ----
    import collections
    agg = collections.defaultdict(lambda: {"t": 0.0, "x": 0, "y": 0, "level": "compute"})
    total_t = sum(r["time_s"] for r in rows) or 1.0
    for r, level, tr, x, y in pts:
        e = agg[r["op"]]
        e["t"] += r["time_s"]
        if not e["x"] and x is not None:
            e.update(x=x, y=y, level=level)
    top = sorted(agg.items(), key=lambda kv: -kv[1]["t"])[:6]
    y_top, y_bot = max(ys), min(ys)
    span = math.log10(y_top / y_bot) if y_top > y_bot else 1.0
    for k, (name, e) in enumerate(top):
        share = e["t"] / total_t * 100
        frac = 0.88 - k * (0.66 / max(len(top) - 1, 1))
        ly = y_bot * (10 ** (span * frac))
        ax.annotate(f"{name} {share:.0f}%",
                    xy=(e["x"], e["y"]), xytext=(x_lo * (x_hi/x_lo)**0.35, ly),
                    textcoords="data", fontsize=7.2, color="#0f172a",
                    ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1",
                              lw=0.6, alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6))

    # ---- 图例 ----
    leg1 = ax.legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax.add_artist(leg1)

    used = {}
    for r, level, tr, x, y in pts:
        lbl = {"compute": "计算受限（Tensor/Vector 峰）", "hbf": "HBF 受限",
               "lpddr": "LPDDR 受限", "comm": "通信"}[level]
        used[lbl] = C[level]
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                      markersize=6, label=l) for l, c in used.items()]
    ax.legend(handles=handles, loc="upper left", fontsize=7.6,
              framealpha=0.92, title="瓶颈归属")

    ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("算术强度  FLOPs / Byte（x 分母 = 绑定介质自己的流量）", fontsize=10)
    ax.set_ylabel("达成算力  FLOPs / s", fontsize=10)
    ax.grid(True, which="both", alpha=0.18, linewidth=0.6)

    n_c = sum(1 for p in pts if p[1] == "compute")
    ax.set_title(f"{res['model'].name} · Roofline（{phase}）\n"
                 f"BS={run.B} S={run.S} · {run.precision} · tp={run.tp} · "
                 f"计算主导 {n_c} / 访存主导 {len(pts)-n_c}",
                 fontsize=10.5, color="#0f172a", pad=10)

    ax.text(0.012, 0.025,
            "x = FLOPs ÷ 绑定介质流量（B→HBF, A+C→LPDDR, compute→总流量）\n"
            "点落在其绑定介质的斜线上；脱线 = 模型 bug",
            transform=ax.transAxes, fontsize=7.4, color="#475569",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#e2e8f0", lw=0.6))

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
