#!/usr/bin/env python3
"""utils/hw_diagram.py · 硬件架构图（4 NPU 互联视图）

体现的硬件事实：
  - **4 张 NPU 并排互联**（FC 拓扑互联条），不是单卡视图
  - **L3 每卡私有**（HBF/LPDDR 各卡独立持有，互不共享）
  - 跨 NPU 数据通路：本卡 L3 → 链路 → 对端 L3（不过 L2、不能直接读别卡 L3）
  - 每卡内部：16 NPU 核（每核 tensor/vector/L1）→ L2（本阶段屏蔽）→ L3

可缓存（源 = config/hardware.yaml），源文件变化时自动重绘。
"""
from __future__ import annotations

from pathlib import Path

from . import style

style.setup()

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

C_COMP, C_MEM, C_L3, C_LINK = "#dbeafe", "#dcfce7", "#fef3c7", "#f3e8ff"
EDGE = "#334155"


def fmt_bw(bw: float) -> str:
    if bw <= 0:
        return "—"
    for unit, scale in (("PB/s", 1e15), ("TB/s", 1e12), ("GB/s", 1e9), ("MB/s", 1e6)):
        if bw >= scale:
            return f"{bw / scale:g} {unit}"
    return f"{bw:,.0f} B/s"


def fmt_cap(c: float) -> str:
    for unit, scale in (("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if c >= scale:
            return f"{c / scale:g} {unit}"
    return f"{c:,.0f} B"


def fmt_flops(f: float) -> str:
    if f <= 0:
        return "—"
    for unit, scale in (("PFLOPS", 1e15), ("TFLOPS", 1e12), ("GFLOPS", 1e9)):
        if f >= scale:
            return f"{f / scale:,.1f} {unit}"
    return f"{f:,.0f} FLOPS"


def draw(hw, path: str | Path) -> Path:
    path = Path(path)
    N = hw.device_count
    fig, ax = plt.subplots(figsize=(14.5, 9.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, color, title, lines, title_size=8.0, body_size=6.6,
            edge=EDGE, lw=1.0, tcolor="#0f172a"):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
            facecolor=color, edgecolor=edge, linewidth=lw))
        ax.text(x + w / 2, y + h - 1.7, title, ha="center", va="top",
                fontsize=title_size, fontweight="bold", color=tcolor)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 4.4 - i * 2.6, ln, ha="center", va="top",
                    fontsize=body_size, color="#1e293b")

    def v_arrow(x, y1, y2):
        ax.annotate("", xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.0,
                                    shrinkA=0, shrinkB=0))

    # ---- 标题 ----
    ax.text(50, 98.5, f"硬件架构：{hw.name}", ha="center", va="top",
            fontsize=15, fontweight="bold", color="#0f172a")
    ax.text(50, 94.8, f"{N} NPU · {hw.topology} 互联 · L3 每卡私有（互不共享）",
            ha="center", va="top", fontsize=10, color="#475569")

    # ---- 每卡规格条（4 卡相同）----
    t_pc = hw.tensor_peak_per_core
    bf16_pc = t_pc.get("bf16", 0)
    v_pc = hw.vector_peak_per_core.get("bf16", 0)
    l1 = hw.l1
    spec_lines = [
        f"NPU Core ×{hw.npu_core_count}/卡：Tensor {fmt_flops(bf16_pc)}/核"
        f"（聚合 {fmt_flops(bf16_pc * hw.npu_core_count)}）· "
        f"Vector {fmt_flops(v_pc)}/核 · 阵列 {hw.tensor_size[0]}×{hw.tensor_size[1]}×{hw.tensor_size[2]}",
        f"L1 每核私有 {fmt_cap(l1.per_core_capacity) if l1 else '—'}@{fmt_bw(l1.per_core_bandwidth) if l1 else '—'}"
        f"（聚合 ×{hw.npu_core_count}）· "
        f"GEMM：K≥{hw.gemm_min_k} 且 wave≥{hw.gemm_min_waves:g}"
        f"（wave = ceil(M/{hw.tensor_size[0]})×ceil(N/{hw.tensor_size[1]})÷{hw.npu_core_count}）",
    ]
    box(3, 82.5, 94, 10.5, "#ede9fe", "每卡规格（4 卡相同）", spec_lines,
        title_size=9.5, body_size=7.2, edge="#7c3aed")

    # ---- 4 张 NPU 卡 ----
    card_w = 22.0
    gap = (96 - N * card_w) / max(N - 1, 1) if N > 1 else 0
    x0 = (100 - (N * card_w + (N - 1) * gap)) / 2
    card_y, card_h = 26.0, 53.0

    for i in range(N):
        cx = x0 + i * (card_w + gap)
        # 卡外框
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx, card_y), card_w, card_h, boxstyle="round,pad=0.4,rounding_size=1.0",
            facecolor="none", edgecolor="#475569", linewidth=1.6))
        ax.text(cx + card_w / 2, card_y + card_h - 1.2, f"NPU {i}",
                ha="center", va="top", fontsize=10, fontweight="bold",
                color="#0f172a")
        # 16 核
        box(cx + 1.5, card_y + 43, card_w - 3, 7.0, C_COMP,
            f"{hw.npu_core_count} 核", [f"{fmt_flops(bf16_pc)}/核 bf16"], title_size=7.8)
        v_arrow(cx + card_w / 2, card_y + 43, card_y + 40.5)
        # L1
        box(cx + 1.5, card_y + 33.5, card_w - 3, 7.0, C_MEM, "L1（每核私有）",
            [f"{fmt_cap(l1.per_core_capacity) if l1 else '—'} ×{hw.npu_core_count} 核"],
            title_size=7.8)
        v_arrow(cx + card_w / 2, card_y + 33.5, card_y + 31)
        # L2（屏蔽）
        if hw.l2:
            ax.add_patch(mpatches.FancyBboxPatch(
                (cx + 1.5, card_y + 24.5), card_w - 3, 6.5,
                boxstyle="round,pad=0.3,rounding_size=0.8",
                facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=0.9,
                linestyle=(0, (3, 2))))
            ax.text(cx + card_w / 2, card_y + 29.5, "L2（本阶段屏蔽）", ha="center",
                    va="top", fontsize=7.2, fontweight="bold", color="#64748b")
            ax.text(cx + card_w / 2, card_y + 26.6,
                    f"{fmt_cap(hw.l2.capacity)} @ {fmt_bw(hw.l2.bandwidth)}",
                    ha="center", va="top", fontsize=6.0, color="#94a3b8")
        v_arrow(cx + card_w / 2, card_y + 24.5, card_y + 22)
        # L3 头
        ax.text(cx + card_w / 2, card_y + 21.5, "L3（每卡私有）", ha="center",
                va="top", fontsize=7.6, fontweight="bold", color="#92400e")
        # HBF
        w_lvl = hw.weights_level
        box(cx + 1.5, card_y + 11.5, card_w - 3, 8.8, C_L3,
            f"{w_lvl.type.upper() if w_lvl else 'HBF'} ← 权重",
            [f"{fmt_bw(w_lvl.bandwidth)} · {fmt_cap(w_lvl.capacity)}"]
            if w_lvl else [], title_size=7.4)
        # LPDDR
        a_lvl = hw.activations_level
        box(cx + 1.5, card_y + 1.5, card_w - 3, 8.8, C_L3,
            f"{a_lvl.type.upper() if a_lvl else 'LPDDR'} ← 激活/KV",
            [f"{fmt_bw(a_lvl.bandwidth)} · {fmt_cap(a_lvl.capacity)}"]
            if a_lvl else [], title_size=7.4)
        # 卡 → 互联
        v_arrow(cx + card_w / 2, card_y, card_y - 2.5)

    # ---- 互联条 ----
    ax.add_patch(mpatches.FancyBboxPatch(
        (5, 13.5), 90, 9.0, boxstyle="round,pad=0.4,rounding_size=1.2",
        facecolor=C_LINK, edgecolor="#7c3aed", linewidth=1.4))
    ax.text(50, 20.8, f"设备互联（{hw.topology}）：{hw.link_bw_per_dir / 1e9:g} GB/s/向"
            f" × {hw.link_count} 链路/卡 · 延迟 {hw.link_latency * 1e6:.2f} µs",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color="#4c1d95")
    ax.text(50, 16.8, "（跨 NPU 数据唯一通路：本卡 L3 ↔ 链路 ↔ 对端 L3）",
            ha="center", va="top", fontsize=7.6, color="#6b21a8")

    # ---- 底部要点 ----
    ax.text(50, 8.5, "L3 每卡私有（4×HBF+4×LPDDR 互不共享，不能直接读别卡的 L3）· "
            "跨 NPU 只能走互联（data_path: L3，不过 L2）",
            ha="center", va="top", fontsize=8.2, color="#334155",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1", lw=0.8))

    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
