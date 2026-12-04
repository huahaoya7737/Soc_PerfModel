#!/usr/bin/env python3
"""PerfModel · hardware model (hw_model.py)

支持新版硬件 schema（用户提供）：直接给峰值算力 + 效率因子 + L1/L2/L3 分级存储。

与旧 LLMCompass schema（chiplet/core/systolic_array，需推导）的差异：
  - 算力：直接读 peak（不再从阵列形状推导）
  - 效率：按算子类型选 eff 因子（large_gemm/small_gemm/attention/default）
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
STAGE_IGNORE_L2 = False       # v2：L2 启用——tile 调度层（block 缓存 + 带宽分配）
STAGE_IGNORE_L3_CACHE = True  # 屏蔽 L3 的 with_cache 语义（不建模缓存命中）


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
    vector_peak: dict[str, float] = field(default_factory=dict)
    vector_eff: dict[str, float] = field(default_factory=dict)
    # GEMM wave 量化参数
    units: int = 0                       # 计算单元数（= npu_core_count）
    gemm_min_k: int = 512
    gemm_min_waves: float = 3.0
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
    def on_chip_bytes(self) -> float:
        """片上容量（L1 + L2，物理口径）——驻留判断用"""
        return sum(m.capacity for m in self.levels if m.name in ("L1", "L2"))

    @property
    def on_chip_bw(self) -> float:
        """片上带宽（L1 聚合）"""
        return self.l1.bandwidth if self.l1 else 0.0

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

    @property
    def l2_bytes(self) -> float:
        return self.on_chip_bytes

    @property
    def l2_bw(self) -> float:
        return self.on_chip_bw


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
        gemm_min_k=int((tensor.get("gemm_threshold") or {}).get("min_k", 512)),
        gemm_min_waves=float((tensor.get("gemm_threshold") or {}).get("min_waves", 3)),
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
# GEMM 尺寸相关：wave 量化与大/小 GEMM 判定
# ---------------------------------------------------------------------------
def gemm_waves(hw: HwInfo, gemm: tuple[int, int, int]) -> float:
    """波次 = 总阵列块数 ÷ 核数（用户定义）

    wave = ceil(M / 阵列M维) × ceil(N / 阵列N维) ÷ npu_core_count
    一个阵列块 = tensor core 一次 pass 的输出（16×16）；
    16 个核各领一块并行，wave = 轮数。
    """
    M, N, _K = gemm
    if hw.npu_core_count <= 0:
        return float("inf")
    am, an = hw.tensor_size[0], hw.tensor_size[1]
    blocks = math.ceil(M / am) * math.ceil(N / an)
    return float(math.ceil(blocks / hw.npu_core_count))


def gemm_efficiency(hw: HwInfo, gemm: tuple[int, int, int]) -> float:
    """大/小 GEMM 的效率因子（用户定义）

    界定：K ≥ min_k 且 wave ≥ min_waves → large_gemm
    - K ≥ 512：累加长度够长，数据复用充分
    - wave ≥ 3：阵列块够多，流水填得满（tensor core 保持忙碌 ≥3 轮）
    """
    M, N, K = gemm
    large = (K >= hw.gemm_min_k and gemm_waves(hw, gemm) >= hw.gemm_min_waves)
    key = "large_gemm" if large else "small_gemm"
    return hw.tensor_eff.get(key, hw.tensor_eff.get("default", 1.0))


# ---------------------------------------------------------------------------
# 计算通道：tensor core（矩阵） vs CUDA core（向量）
# ---------------------------------------------------------------------------
# 逐元素 / 归约类算子：物理上跑在 CUDA core（向量单元），不用 tensor core
VECTOR_OPS: frozenset[str] = frozenset({
    # 归一化（reduce + 逐元素缩放）
    "rmsnorm", "layernorm", "attn_norm", "ffn_norm", "final_norm", "kv_norm",
    # 注意力 softmax（逐元素 exp / 归一化）
    "attn_softmax", "sparse_attn_softmax", "dsa_sparse_softmax",
    # 激活函数
    "mlp_act",
    # HC post：post·x + Σ comb·residual，纯逐元素
    "hc_post_attn", "hc_post_ffn",
    # 残差
    "residual_add",
})

# 注：attn_qk / attn_v 等是矩阵乘（走 tensor core，用 attention 效率）；
#     hc_pre 含 F.linear，也走 tensor core；embedding 无 FLOPs（带宽主导）。


def compute_channel(hw: "HwInfo", op_name: str,
                    gemm: tuple[int, int, int] | None,
                    mat_peak: float, vec_peak: float) -> tuple[str, float, float]:
    """返回 (通道, 生效算力 FLOPs/s, 效率)

    - 向量算子 → 向量峰值 × 向量效率
    - GEMM 算子 → 矩阵峰值 × 按 K/wave 判定的大/小 GEMM 效率
    - 其他（注意力等）→ 矩阵峰值 × 类别效率
    """
    if op_name in VECTOR_OPS:
        eff = hw.vector_eff.get("default", 1.0)
        return "vector", vec_peak * eff, eff
    eff = op_efficiency(hw, op_name, gemm)
    return "tensor", mat_peak * eff, eff


# 算子名 → 效率因子类别（对应硬件 eff 表的键）
_OP_EFF_CLASS: dict[str, str] = {
    "q_lora_a": "small_gemm", "q_lora_b": "large_gemm",
    "wkv_proj": "small_gemm", "o_lora_a": "small_gemm", "o_lora_b": "large_gemm",
    "lm_head": "large_gemm", "embedding": "default",
    "expert_mlp": "large_gemm", "router": "small_gemm",
    "attn_qk": "attention", "attn_v": "attention",
    "sparse_attn_qk": "attention", "sparse_attn_v": "attention",
    "attn_softmax": "attention", "compressor": "small_gemm", "indexer": "small_gemm",
    "attn_norm": "default", "post_norm": "default", "ffn_norm": "default",
    "final_norm": "default", "kv_norm": "default", "mlp_act": "default",
    "hc_pre_attn": "default", "hc_post_attn": "default",
    "hc_pre_ffn": "default", "hc_post_ffn": "default",
}


def op_efficiency(hw: HwInfo, op_name: str,
                  gemm: tuple[int, int, int] | None = None) -> float:
    """该算子的达成效率

    - GEMM 算子（给了 gemm 形状）→ 按 K 与 wave 判定大/小 GEMM
    - 非 GEMM 算子 → 按类别查 eff 表（attention / default）
    """
    if gemm is not None:
        return gemm_efficiency(hw, gemm)
    cls = _OP_EFF_CLASS.get(op_name, "default")
    return hw.tensor_eff.get(cls, hw.tensor_eff.get("default", 1.0))


# ---------------------------------------------------------------------------
# 驻留与带宽（多级存储）
# ---------------------------------------------------------------------------
def effective_bw(hw: HwInfo, bytes_needed: float) -> tuple[float, str]:
    """驻留判断（逐级，不合并）：工作集能装进哪一级，就用那一级的带宽供数。

    判定顺序：L1（片上最近） → L2 → L3 各介质（按容量装得下、取带宽最高）

    返回 (生效带宽, 供数级名)，级名为 "L1" / "L2" / "L3:hbf" / "L3:lpddr" 等。
    """
    # ① L1 单独装得下 → 从 L1 供数
    l1 = hw.l1
    if l1 and l1.bandwidth > 0 and bytes_needed <= l1.capacity:
        return l1.bandwidth, "L1"

    # ② L1 装不下但 L1+L2 合计装得下 → 从 L2 供数
    l2 = hw.l2
    if l2 and l2.bandwidth > 0 and bytes_needed <= hw.on_chip_bytes:
        return l2.bandwidth, "L2"

    # ③ 片上装不下 → 逐级下探 L3，取装得下且带宽最高的介质
    cands = [m for m in hw.l3_levels if bytes_needed <= m.capacity]
    if cands:
        best = max(cands, key=lambda m: m.bandwidth)
        return best.bandwidth, best.name

    # ④ 所有层级都装不下 → 最后一级（容量最大）
    d = hw.dram
    return (d.bandwidth, d.name) if d else (0.0, "none")


def _role_or_fallback(hw: HwInfo, role: str, part: float) -> MemLevel | None:
    """按角色取介质；无角色标注或装不下时回退"""
    lvl = next((m for m in hw.l3_levels if m.role == role), None)
    if lvl is not None and part <= lvl.capacity and lvl.bandwidth > 0:
        return lvl
    if hw.l3_levels:
        return max(hw.l3_levels, key=lambda m: m.capacity)
    return None


def memory_path(hw: HwInfo, traffic: float, bytes_weights: float = 0.0,
                elementwise: bool = False) -> list[tuple[str, float, float, float]]:
    """数据通路，逐道返回 (级名, 带宽, 该道流量, 耗时)

    **口径（2026-11-30）——L1 不再是流经路径，只是【权重的暂存地】**：

    - 权重（静态、可预取）：放得下 L1 → L1 暂存道（预取，1×）；
      放不下 → HBF → 寄存器直达（不过 L1）
    - 数据本地算子（norm/hc/router——输入由本卡链条产出，无需其他 core 供数；
      AllReduceEP 布局下为全量 M，但数据在各卡同持，本地性质不变）：
      激活/写回 → L1 处理（收发都过 L1，流式）
    - GEMM/规约类（tensor 通道）激活/写回：LPDDR → 寄存器直达（不流经 L1）
    - （L2 未屏蔽时可作为权重的更大暂存级；本阶段屏蔽）

    **L3 放置的设计原则**（hardware.yaml 的 role 字段）：
        模型权重 → HBF（大容量冷存储，流式读）
        激活 + KV → LPDDR（带 cache 的热数据层）

    耗时口径（流水线）：t_mem = max(各道耗时)。

    旧口径（2026-11-26，已废弃）：L3 → L1 → 计算，L1 收+发 ×2 —— 见 git 历史。
    """
    l1, l2 = hw.l1, hw.l2
    use_l2 = (not STAGE_IGNORE_L2) and l2 is not None and l2.bandwidth > 0

    w_part = min(max(bytes_weights, 0.0), traffic)   # 权重部分（可预取）
    a_part = traffic - w_part                        # 激活读 + KV + 写回（上游产出）
    out: list[tuple[str, float, float, float]] = []

    # ---- 权重道：放得下 → 暂存；放不下 → HBF 直达寄存器 ----
    if w_part > 0:
        staged = None
        if l1 is not None and l1.bandwidth > 0 and w_part <= l1.capacity:
            staged = l1
        elif use_l2 and w_part <= l2.capacity:
            staged = l2
        if staged is not None:
            out.append((staged.name, staged.bandwidth, w_part,
                        staged.latency + w_part / staged.bandwidth))
        else:
            lvl = _role_or_fallback(hw, "weights", w_part)
            if lvl is not None and lvl.bandwidth > 0:
                out.append((lvl.name, lvl.bandwidth, w_part,
                            lvl.latency + w_part / lvl.bandwidth))

    # ---- 激活/写回道 ----
    if a_part > 0:
        if elementwise:
            # 数据本地算子（无需其他 core 供数）：在 L1 里处理
            # —— 收发都过 L1（流式，不作容量驻留判定）
            if l1 is not None and l1.bandwidth > 0:
                out.append(("L1", l1.bandwidth, a_part,
                            l1.latency + a_part / l1.bandwidth))
        else:
            # GEMM/规约类：上游产出，LPDDR 直达寄存器（不流经 L1）
            lvl = _role_or_fallback(hw, "activations", a_part)
            if lvl is not None and lvl.bandwidth > 0:
                out.append((lvl.name, lvl.bandwidth, a_part,
                            lvl.latency + a_part / lvl.bandwidth))
    return out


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
    """AllReduce ring 两阶段（reduce-scatter + all-gather）。

    保留旧接口（兼容）：内部调 link_level 统一公式。
    """
    lv = link_level(hw, n_devices)
    if lv is None:
        return 0.0
    return lv.latency + data_bytes / lv.bandwidth


def link_level(hw: HwInfo, n_devices: int, pattern: str = "ring") -> MemLevel:
    """链路作为一种「搬运道」（与 HBF/LPDDR/L1 同一范式的 MemLevel）

    ring 公式改写为统一形式：t = latency + bytes / bandwidth

    展开：
      t = (N-1)·(lat + data/N/bw_edge) + data/N/bw_bcast
        = (N-1)·lat + data · [(N-1)/(N·bw_edge) + 1/(N·bw_bcast)]
        = latency_link + data / bw_link

    其中：
      latency_link = (N-1) · link_latency
      bw_link = N / [(N-1)/bw_edge + 1/bw_bcast]    ← 常数（给定 N 和链路规格）

    归约的计算量（逐元素加法）由 eval_op 作为 flops 计入 vector 通道，
    不在此处——链路只管搬运。
    """
    N = max(n_devices, 2)
    if hw.topology == "FC":
        edge_both = hw.link_bw_both * hw.link_count / (N - 1)
        edge_one = hw.link_bw_per_dir * hw.link_count / (N - 1)
    else:
        edge_both = hw.link_bw_both * hw.link_count
        edge_one = hw.link_bw_per_dir * hw.link_count
    if edge_both <= 0 or edge_one <= 0:
        return None
    lat = (N - 1) * hw.link_latency
    bw = N / ((N - 1) / edge_both + 1 / edge_one)
    return MemLevel(name="LINK", bandwidth=bw, capacity=float("inf"),
                    latency=lat, type="link", role="comm")
