#!/usr/bin/env python3
"""utils/style.py · 绘图统一配置

服务器无显示器 → 统一用 Agg 后端。
中文字体：按候选列表挑第一个可用的（macOS/服务器命名不同）。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, rcParams

# 中文字体候选（按优先顺序；不同系统命名不同）
CJK_CANDIDATES = (
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
    "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC",
    "Songti SC", "STHeiti", "Arial Unicode MS",
)


def setup() -> str:
    """配置绘图字体，返回实际选中的中文字体名（无则空串）"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [n for n in CJK_CANDIDATES if n in available]
    rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    rcParams["font.family"] = "sans-serif"
    rcParams["axes.unicode_minus"] = False      # 负号正常显示
    rcParams["figure.dpi"] = 120
    return chosen[0] if chosen else ""
