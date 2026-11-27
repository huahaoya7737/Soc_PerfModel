#!/usr/bin/env python3
"""utils · 产物生成（3 个交付物）

一次 pipeline 跑完产出：

    ⓪ 硬件架构图   artifacts/hw/<hw>.png                   可缓存 · 核对版本
    ① 模型执行图   artifacts/graph/<model>.png              可缓存 · 核对版本
    ② 硬件通路图   artifacts/hwflow/<model>_<phase>.png    可缓存 · 核对版本
    ③ Roofline 图  artifacts/roofline/<model>_<phase>.png  每次生成（两阶段各一张）
    ④ 最终报告     artifacts/report/<model>.md              每次生成

缓存策略（见 cache.py）：
  ① 的指纹 = 模型文件内容哈希 + 生成器版本 + 算子库指纹
  指纹未变 → 跳过生成，直接复用（提示"版本未变"）
  源文件或生成器变了 → 自动重绘
"""
from __future__ import annotations

from pathlib import Path

from . import cache as _cache_mod
from .cache import ArtifactCache, GENERATOR_VERSION
from . import dataflow, hw_flow, hw_diagram, roofline

__all__ = ["ArtifactCache", "GENERATOR_VERSION", "build_all"]


def build_all(res: dict, *,
              out_dir: str | Path = "artifacts",
              hw_path: str | Path | None = None,
              model_path: str | Path | None = None,
              cfg_path: str | Path | None = None,   # runtime（影响算子集/耗时，参与指纹）
              ops_module_version: str = "",
              report_md: str | None = None,
              phase: str | tuple[str, ...] = ("prefill", "decode"),
              log=print) -> dict[str, Path]:
    """生成全部产物，返回 {产物名: 路径}"""
    hw = res["hw"]
    spec = res["model"]
    run = res["run"]
    ops = res["ops"]

    cache = ArtifactCache(out_dir)
    out: dict[str, Path] = {}

    # ---- ⓪ 硬件架构图（可缓存；源 = hardware.yaml）----
    if hw_path is None:
        raise ValueError("生成硬件图需要 hw_path")
    fp_hw = cache.fingerprint([hw_path], GENERATOR_VERSION, "hw_diagram")
    p, _ = cache.ensure(
        key=f"hw/{_safe(hw.name)}", fingerprint=fp_hw, suffix=".png",
        build=lambda path: hw_diagram.draw(hw, path), log=log)
    out["hw_diagram"] = p

    # ---- ① 模型执行图（可缓存）----
    if model_path is None:
        raise ValueError("生成执行图需要 model_path")
    fp_g = cache.fingerprint([model_path] + ([cfg_path] if cfg_path else []),
                             GENERATOR_VERSION, "dataflow", ops_module_version)
    p, _ = cache.ensure(
        key=f"graph/{_safe(spec.name)}", fingerprint=fp_g, suffix=".png",
        build=lambda path: dataflow.draw(res, path, phase=phase), log=log)
    out["dataflow"] = p

    # ---- ② 硬件通路图（可缓存；按阶段各一张）----
    phases = (phase,) if isinstance(phase, str) else tuple(phase)
    flow_paths = []
    for ph in phases:
        if not any(r["phase"] == ph for r in res["rows"]):
            continue
        fp_flow = cache.fingerprint(
            [model_path, hw_path] + ([cfg_path] if cfg_path else []),
            GENERATOR_VERSION, "hw_flow", ph, ops_module_version)
        p_flow, _ = cache.ensure(
            key=f"hwflow/{_safe(spec.name)}_{ph}", fingerprint=fp_flow,
            suffix=".png", build=lambda pth, ph=ph: hw_flow.draw(res, pth, phase=ph),
            log=log)
        flow_paths.append(p_flow)
    out["hw_flow"] = flow_paths[0] if len(flow_paths) == 1 else flow_paths

    # ---- ③ Roofline（每次生成；缺省 prefill + decode 各一张）----
    roo_paths = []
    for ph in phases:
        if not any(r["phase"] == ph for r in res["rows"]):
            continue
        roo = Path(out_dir) / "roofline" / f"{_safe(spec.name)}_{ph}.png"
        roo.parent.mkdir(parents=True, exist_ok=True)
        roofline.draw(res, roo, phase=ph)
        roo_paths.append(roo)
        log(f"生成 {roo}")
    out["roofline"] = roo_paths[0] if len(roo_paths) == 1 else roo_paths

    # ---- ④ 报告（每次生成）----
    if report_md is not None:
        rep = Path(out_dir) / "report" / f"{_safe(spec.name)}.md"
        rep.parent.mkdir(parents=True, exist_ok=True)
        refs = "\n".join([
            "",
            "---",
            "",
            "## 产物",
            "",
            f"- 硬件架构图：`{out['hw_diagram']}`",
            f"- 模型执行图：`{out['dataflow']}`",
            *[f"- 硬件通路图（{ph}）：`{p}`" for ph, p in
              zip(phases, flow_paths if isinstance(out.get("hw_flow"), list) else [out["hw_flow"]])],
            *[f"- Roofline（{ph}）：`{p}`" for ph, p in
              zip(phases, roo_paths if isinstance(out.get("roofline"), list) else [out["roofline"]])],
            "",
        ])
        rep.write_text(report_md + refs, encoding="utf-8")
        out["report"] = rep
        log(f"生成 {rep}")

    return out


def _safe(name: str) -> str:
    """文件名安全化"""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("_") or "unnamed"
