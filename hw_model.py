#!/usr/bin/env python3
"""PerfModel · hardware model (hw_model.py)

支持新版硬件 schema（用户提供）：直接给峰值算力 + 效率因子 + L1/L2/L3 分级存储。

与旧 LLMCompass schema（chiplet/core/systolic_array，需推导）的差异：
  - 算力：直接读 peak（不再从阵列形状推导）
  - v2：无 eff 因子——效率从 tile 管线涌现
  - 存储：三级（L1/L2/L3），L3 可含多介质（HBF/LPDDR），各有带宽与容量

单向依赖：不 import 算子库（v2 DSE 可自由换硬件）。
并行布局（AllReduceEP）：通信只发生在层尾 allreduce（tp 组内 ring 归约）；
其余算子的数据路径全在本卡内（详见 sharding.py）。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
try:
    from yaml import CSafeLoader as _Loader
except ImportError:
    from yaml import SafeLoader as _Loader


# ---------------------------------------------------------------------------
# 阶段开关：本阶段（2026-11-26）屏蔽的硬件特性
#   ★ config 完整保留这些字段；屏蔽只发生在 hw_model 的链路计算里。
#   ★ 需要启用时改 False 即可，config 不动。
# ---------------------------------------------------------------------------
STAGE_TIMING_SERIAL = False   # False = roofline 口径：t_op = max(t_comp, t_mem)
                              # （计算与搬运流水重叠，分段取慢者）
                              # True = 串行口径：搬完再算（t_comp + t_mem）
STAGE_IGNORE_L2 = True        # 不考虑 L2（roofline 简化版：HBF/LPDDR 直达 L1）
# LPDDR cache 参数（用户规定）
LPDDR_CACHE_HIT_RATE = 0.8     # 80% 命中率
LPDDR_CACHE_HIT_LATENCY = 30e-9  # 命中延迟 30ns（on-die cache）


# ---------------------------------------------------------------------------
# 单位解析：支持 "1TB" / "500GB" / "32MB" / 纯数字
# ---------------------------------------------------------------------------
_UNIT = {
    "b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
    "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4,
    # 速率单位（按字节/秒 口径）
    "b/s": 1, "kb/s": 1e3, "mb/s": 1e6, "gb/s": 1e9, "tb/s": 1e12,
}


def parse_size(v: Any) -> float:
    """'1TB' → 1e12；'500GB' → 5e11；32MB → 3.2e7；数字原样返回。

    注意区分容量（TB）与速率（TB/s）——调用方决定语义，本函数只做数值换算。
    """
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    m = re.match(r"^([0-9.eE+-]+)\s*([a-zA-Z/]*)$", s)
    if not m:
        raise ValueError(f"无法解析容量/带宽: {v!r}")
    num, unit = float(m.group(1)), m.group(2).lower()
    if unit in _UNIT:
        return num * _UNIT[unit]
    # 无单位或未知单位：按原数返回
    return num


# ---------------------------------------------------------------------------
# 精度表：精度名 → (tensor peak 字段名, word_bytes)
# ---------------------------------------------------------------------------
PRECISION_TABLE: dict[str, dict[str, Any]] = {
    "fp16":     {"peak_key": "bf16",     "word_bytes": 2.0},
    "bf16":     {"peak_key": "bf16",     "word_bytes": 2.0},
    "fp8":      {"peak_key": "fp8_e4m3", "word_bytes": 1.0},
    "fp8_e4m3": {"peak_key": "fp8_e4m3", "word_bytes": 1.0},
    "int8":     {"peak_key": "int8",     "word_bytes": 1.0},
}


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class MemLevel:
    """一级存储"""
    name: str
    bandwidth: float          # 字节/秒
    capacity: float           # 字节
    with_cache: bool = False
    type: str = ""            # 介质类型（hbf/lpddr/...）
    role: str = ""            # 数据角色（weights / activations；设计原则规定的放置）
    per_core: bool = False    # 每核私有（L1）
    per_core_capacity: float = 0.0
    per_core_bandwidth: float = 0.0
    latency: float = 0.0      # 访问延迟（秒）：小流量达不到峰值的物理下限


@dataclass
class HwInfo:
    name: str
    device_count: int
    # 算力（峰值）
    tensor_peak: dict[str, float] = field(default_factory=dict)   # 精度 → flop/s
    tensor_eff: dict[str, float] = field(default_factory=dict)    # 算子类别 → 效率
    gemm_min_k: int = 512                    # 大 GEMM 的 K 下限
    gemm_min_waves: float = 3.0              # 大 GEMM 的 wave 下限
    vector_peak: dict[str, float] = field(default_factory=dict)
    vector_eff: dict[str, float] = field(default_factory=dict)
    # GEMM wave 量化参数
    units: int = 0                       # 计算单元数（= npu_core_count）

    # 每核参数（2026-11-26 schema：tensor/vector/L1 为每 NPU core）
    npu_core_count: int = 1
    tensor_peak_per_core: dict[str, float] = field(default_factory=dict)
    vector_peak_per_core: dict[str, float] = field(default_factory=dict)
    tensor_size: tuple[int, int, int] = (16, 16, 16)   # 每核阵列 M×N×K
    # 存储层级（有序：L1 → L2 → L3...，最后一级视为片外主存）
    levels: list[MemLevel] = field(default_factory=list)
    # 互联
    has_interconnect: bool = False
    link_data_path: str = "L3"           # 互联数据通路（L3 = 直达 L3 不过 L2）
    link_bw_per_dir: float = 0.0
    link_bw_both: float = 0.0
    link_latency: float = 0.0
    link_count: int = 0
    topology: str = "FC"
    src: dict[str, Any] = field(default_factory=dict)

    # --- 便捷属性 ---
    @property
    def l1(self) -> MemLevel | None:
        return next((m for m in self.levels if m.name == "L1"), None)

    @property
    def l2(self) -> MemLevel | None:
        return next((m for m in self.levels if m.name == "L2"), None)

    @property
    def l3_levels(self) -> list[MemLevel]:
        return [m for m in self.levels if m.name.startswith("L3")]

    @property
    def lpddr_effective_latency(self) -> float:
        """LPDDR 的有效延迟（考虑 on-die cache）

        80% 命中（30ns，on-die cache）+ 20% miss（LPDDR 本征延迟 400ns）
        有效延迟 = 0.8×30ns + 0.2×400ns = 104ns
        """
        lpddr = self.activations_level
        if lpddr is None:
            return 0.0
        miss_latency = lpddr.latency
        hit_latency = LPDDR_CACHE_HIT_LATENCY
        hit_rate = LPDDR_CACHE_HIT_RATE
        return hit_rate * hit_latency + (1 - hit_rate) * miss_latency

    @property
    def weights_level(self) -> MemLevel | None:
        """权重介质（role: weights）"""
        return next((m for m in self.l3_levels if m.role == "weights"), None)

    @property
    def activations_level(self) -> MemLevel | None:
        """激活/KV 介质（role: activations）"""
        return next((m for m in self.l3_levels if m.role == "activations"), None)

    @property
    def dram(self) -> MemLevel | None:
        """片外主存：最后一级（通常 LPDDR 或 HBF）"""
        return self.levels[-1] if self.levels else None

    @property
    def dram_bw(self) -> float:
        d = self.dram
        return d.bandwidth if d else 0.0

    @property
    def dram_bytes(self) -> float:
        d = self.dram
        return d.capacity if d else 0.0

    @property
    def total_capacity(self) -> float:
        return sum(m.capacity for m in self.levels)

    # 便捷属性（analyzer 使用）
    @property
    def matrix_flops(self) -> float:
        return self.tensor_peak.get("bf16", 0.0)

    @property
    def vector_flops(self) -> float:
        return self.vector_peak.get("bf16", 0.0)


def load_hardware(path: str | Path) -> HwInfo:
    """读硬件配置（.yaml/.yml/.json）→ HwInfo"""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        hw = yaml.load(text, Loader=_Loader)
    else:
        hw = json.loads(text)

    dev = hw["device"]
    tensor = dev.get("tensor") or {}
    vector = dev.get("vector") or {}
    mem = dev.get("memory") or {}

    # --- 每核 schema（2026-11-26）：tensor/vector/L1 为每 NPU core 参数 ---
    npu_cores = int(dev.get("npu_core_count", 1) or 1)
    tsz = tensor.get("size") or (16, 16, 16)
    if isinstance(tsz, str):                       # "16*16*16" 写法
        tsz = tuple(int(x) for x in tsz.split("*"))
    tensor_size = tuple(int(x) for x in tsz)
    # 峰值：每核 → 聚合（设备级）；同时保留每核原值
    tensor = dict(tensor)
    tensor_peak_pc = {k: float(v) for k, v in (tensor.get("peak") or {}).items()}
    tensor["peak"] = {k: v * npu_cores for k, v in tensor_peak_pc.items()}
    vector = dict(vector)
    vector_peak_pc = {k: float(v) for k, v in (vector.get("peak") or {}).items()}
    vector["peak"] = {k: v * npu_cores for k, v in vector_peak_pc.items()}

    # 存储层级：L1 → L2 → L3（L3 可能是列表，多介质）
    levels: list[MemLevel] = []
    for key in ("L1", "L2"):
        if key not in mem:
            continue
        node = mem[key]
        if isinstance(node, dict) and node.get("per_core"):
            # 每核私有：容量/带宽按核数聚合（数值上等价于均匀分布的私有缓存）
            cap = parse_size(node["capacity"]) * npu_cores
            bw = parse_size(node["bandwidth"]) * npu_cores
            levels.append(MemLevel(
                name=key, capacity=cap, bandwidth=bw,
                role="", type="",
                per_core=True,
                per_core_capacity=parse_size(node["capacity"]),
                per_core_bandwidth=parse_size(node["bandwidth"]),
                latency=float(node.get("latency", 0.0)),
            ))
            continue
        if not isinstance(node, dict) or "bandwidth" not in node:
            raise ValueError(
                f"存储层级 {key} 必须同时给出 capacity 与 bandwidth，"
                f"例如：\n  {key}:\n    capacity: 32MB\n    bandwidth: 1TB"
            )
        levels.append(MemLevel(
            name=key,
            capacity=parse_size(node["capacity"]),
            bandwidth=parse_size(node["bandwidth"]),
            latency=float(node.get("latency", 0.0)),
        ))
    l3 = mem.get("L3")
    if l3 is not None:
        items = l3 if isinstance(l3, list) else [l3]
        for i, it in enumerate(items):
            nm = "L3" if len(items) == 1 else f"L3:{it.get('type', i)}"
            levels.append(MemLevel(
                name=nm,
                bandwidth=parse_size(it["bandwidth"]),
                capacity=parse_size(it["capacity"]),
                with_cache=bool(it.get("with_cache", False)),
                type=it.get("type", ""),
                role=it.get("role", ""),
                latency=float(it.get("latency", 0.0)),
            ))

    ic = hw.get("interconnect") or {}
    link = ic.get("link") or {}
    return HwInfo(
        name=hw.get("name", "unnamed"),
        device_count=hw.get("device_count", 1),
        tensor_peak={k: float(v) for k, v in (tensor.get("peak") or {}).items()},
        tensor_eff=dict(tensor.get("eff") or {}),
        vector_peak={k: float(v) for k, v in (vector.get("peak") or {}).items()},
        vector_eff=dict(vector.get("eff") or {}),
        units=npu_cores,

        npu_core_count=npu_cores,
        tensor_peak_per_core=tensor_peak_pc,
        vector_peak_per_core=vector_peak_pc,
        tensor_size=tensor_size,
        levels=levels,
        has_interconnect=bool(ic),
        link_data_path=str(ic.get("data_path", "L3")),
        link_bw_per_dir=float(link.get("bandwidth_per_direction_byte", 0.0)),
        link_bw_both=float(link.get("bandwidth_both_directions_byte",
                                     link.get("bandwidth_per_direction_byte", 0.0)) * 2),
        link_latency=float(link.get("latency_second", 0.0)),
        link_count=int(ic.get("link_count_per_device", 0)),
        topology=ic.get("topology", "FC"),
        src=hw,
    )


# ---------------------------------------------------------------------------
# 精度与效率
# ---------------------------------------------------------------------------
def precision_scale(hw: HwInfo, precision: str) -> dict[str, float]:
    """按精度返回生效峰值 (matrix_flops, vector_flops, word_bytes)"""
    p = PRECISION_TABLE.get(precision)
    if p is None:
        raise ValueError(f"不支持的精度: {precision}（可选 {list(PRECISION_TABLE)}）")
    return {
        "matrix_flops": hw.tensor_peak.get(p["peak_key"], 0.0),
        "vector_flops": hw.vector_peak.get("bf16", 0.0),
        "word_bytes": p["word_bytes"],
    }


# ---------------------------------------------------------------------------
# VECTOR_OPS 统一定义在 ops/stages.py（唯一来源）
from ops.stages import VECTOR_OPS  # noqa: E402


# ---------------------------------------------------------------------------
def storage_breakdown(hw: HwInfo) -> list[tuple[str, float, float]]:
    """返回 [(级名, 带宽 B/s, 容量 B)]，供报告展示"""
    return [(m.name, m.bandwidth if m.bandwidth != float("inf") else 0.0, m.capacity)
            for m in hw.levels]


def check_fits(hw: HwInfo, weights_bytes: float, kv_bytes: float = 0.0,
               split: int = 1) -> bool:
    """容量判断（按设计原则分介质）：
    权重 → weights 介质（HBF）容量；激活+KV → activations 介质（LPDDR）容量
    """
    split = max(split, 1)
    w_lvl = hw.weights_level or hw.dram
    a_lvl = hw.activations_level or hw.dram
    ok_w = weights_bytes / split <= (w_lvl.capacity if w_lvl else 0)
    ok_a = kv_bytes / split <= (a_lvl.capacity if a_lvl else 0)
    return ok_w and ok_a


# ---------------------------------------------------------------------------
# AllReduce（沿用 LLMCompass 两阶段公式，参数来自新 schema）
# ---------------------------------------------------------------------------
def allreduce_latency(hw: HwInfo, data_bytes: float, n_devices: int) -> float:
    """AllReduce 总时间（兼容接口）：内部调 link_level。"""
    lv = link_level(hw, n_devices)
    if lv is None:
        return 0.0
    return lv.latency + data_bytes / lv.bandwidth


def link_level(hw: HwInfo, n_devices: int) -> MemLevel:
    """allreduce 等效搬运道：t = latency + data / bandwidth

    ring（数据沿环流动，reduce-scatter + all-gather 两阶段）：

        t = 2(N-1) × [link_latency + D / (N × link_bw × link_count)]

        推导：
          D 分成 N 块（每块 D/N），沿环流动
          阶段 1 reduce-scatter：N-1 步，每步每设备发 D/N 到下一跳
          阶段 2 all-gather：     N-1 步，每步每设备发 D/N 到下一跳
          每步带宽 = link_bw × link_count（全部链路专用到环邻居）
          总步数 = 2(N-1)
          每步时间 = link_latency + (D/N) / (link_bw × link_count)

        展开为 t = L + D/W：
          L = 2(N-1) × link_latency
          W = N × link_bw × link_count / (2(N-1))

    FC（递归折半/倍增，每对带宽 = 总带宽/(N-1)）：

        t = 2·log2(N) × link_latency + D × 2(N-1)² / (N × link_bw × link_count)

        展开为 t = L + D/W：
          L = 2·log2(N) × link_latency
          W = N × link_bw × link_count / (2(N-1)²)
    """
    N = max(n_devices, 2)
    bw_dev = hw.link_bw_per_dir * hw.link_count   # 每设备聚合发送带宽

    if hw.topology == "FC":
        log2n = max(1, int(math.ceil(math.log2(N))))
        lat = 2 * log2n * hw.link_latency
        bw = N * bw_dev / (2 * (N - 1) ** 2) if N > 1 else bw_dev
    else:  # ring（默认）
        lat = 2 * (N - 1) * hw.link_latency
        bw = N * bw_dev / (2 * (N - 1)) if N > 1 else bw_dev

    return MemLevel(name="LINK", bandwidth=bw, capacity=float("inf"),
                    latency=lat, type="link", role="comm")
