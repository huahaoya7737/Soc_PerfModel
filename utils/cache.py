#!/usr/bin/env python3
"""utils/cache.py · 产物缓存与版本核对

需求（用户规格）：
  模型执行图 —— **不必每次跑 pipeline 都生成**，但要核对版本。
  roofline、报告 —— 每次都生成。

做法：
  每个"可缓存产物"由三要素决定：
    ① 源文件内容哈希（hardware.yaml / model.yaml）
    ② 生成器版本号（GENERATOR_VERSION，代码改动时手动递增）
    ③ 输出参数（如拓扑布局版本）
  三者合成一个指纹，存进 manifest.json。跑 pipeline 时先比对指纹：
    命中 → 跳过（复用已有文件）
    未命中或文件缺失 → 重新生成并更新 manifest

用法：
    cache = ArtifactCache("artifacts")
    path = cache.ensure(
        key="graph/DeepSeek-V4-Flash",
        fingerprint=cache.fingerprint([model_path], GENERATOR_VERSION, ops_digest),
        suffix=".png",
        build=lambda p: draw_dataflow(hw, spec, run, ops, p),
    )
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

# 生成器版本：图的画法/结构有变化时递增，强制所有缓存失效。
# 规则：改动了 utils/dataflow.py 的绘制逻辑，必须 +1，
#       否则旧图会被误判为"版本未变"而继续复用。
GENERATOR_VERSION = "101"    # no-tile roofline 口径（与 main v3 tiling 的 100 区分）

MANIFEST_NAME = "manifest.json"


def dir_digest(dir_path: str | Path, pattern: str = "*.py") -> str:
    """目录下所有匹配文件的聚合哈希（用于算子库版本）"""
    root = Path(dir_path)
    h = hashlib.sha256()
    for f in sorted(root.glob(pattern)):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def file_digest(path: str | Path) -> str:
    """源文件内容哈希（前 16 位，足够区分）"""
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()[:16]


class ArtifactCache:
    """产物缓存：按指纹决定是否重新生成"""

    def __init__(self, root: str | Path = "artifacts"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.root / MANIFEST_NAME
        self._manifest: dict = self._load()

    # --- manifest 读写 ---
    def _load(self) -> dict:
        if self._manifest_path.exists():
            try:
                return json.loads(self._manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        self._manifest_path.write_text(
            json.dumps(self._manifest, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )

    # --- 指纹 ---
    @staticmethod
    def fingerprint(sources: list[str | Path], *extra: str) -> str:
        """源文件内容 + 额外参数 → 指纹"""
        h = hashlib.sha256()
        for s in sources:
            p = Path(s)
            h.update(p.name.encode())
            h.update(p.read_bytes() if p.exists() else b"<missing>")
        for e in extra:
            h.update(str(e).encode())
        return h.hexdigest()[:16]

    # --- 核心：保证产物存在且版本正确 ---
    def ensure(self, key: str, fingerprint: str, suffix: str,
               build: Callable[[Path], None],
               log: Callable[[str], None] | None = None) -> tuple[Path, bool]:
        """返回 (产物路径, 是否重新生成)

        build(path) 负责把图写到指定路径。失败时不更新 manifest。
        """
        target = self.root / f"{key}{suffix}"
        entry = self._manifest.get(key) or {}
        up_to_date = (entry.get("fingerprint") == fingerprint) and target.exists()

        if up_to_date:
            if log:
                log(f"复用 {target.relative_to(self.root)}（版本未变）")
            return target, False

        target.parent.mkdir(parents=True, exist_ok=True)
        build(target)
        self._manifest[key] = {
            "fingerprint": fingerprint,
            "file": target.name,
            "generator_version": GENERATOR_VERSION,
        }
        self._save()
        if log:
            reason = "首次生成" if not entry else "版本或源文件变化"
            log(f"生成 {target.relative_to(self.root)}（{reason}）")
        return target, True

    # --- 强制重新生成 ---
    def invalidate(self, key: str | None = None) -> None:
        if key is None:
            self._manifest.clear()
        else:
            self._manifest.pop(key, None)
        self._save()

    def status(self) -> dict:
        return dict(self._manifest)
