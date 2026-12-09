#!/usr/bin/env python3
"""tiling.py · v3 tile 调度层（循环顺序搜索 + 三级层次 + 逐层代价）

三层递进：
  ① K-inner 闭式口径（知乎文章的 Load/Store 表 → 流量乘数）
  ② 循环顺序（permutation）进搜索空间（5 种代表排列）
  ③ mapping.py 的 Timeloop 式 delta 引擎——闭式乘数的推导来源与验证器
     （mapping.cross_validate() 断言闭式 == 全模拟点集差，264 组全过）

存储层次与互联（用户规定的拓扑）：
  HBF(权重 B) → L2(double buffer) → L1(double buffer) → 阵列
  LPDDR(激活 A / 输出 C) → L1 直达（不过 L2；带 on-die cache 80%/30ns）
  spatial：L2 → 16 核（M_s×N_s 分 (M,N)），L1 → 阵列 1 对 1

切分层次（Timeloop 语义——temporal/spatial 是关于循环的两类分解，非维度属性）：
  temporal = 容量驱动的分批：tile ≤ buffer 是【约束】，实际大小是【权衡】
             （复用 / 流水线 fill vs 部分和往返 2·c·R）
  spatial  = 扇出驱动的分发：含复制/多播（下行）与归约（上行）语义
             ——切规约维 k 需 adder tree，本模型禁用
  同一维度可两者兼有（m/n：核间 spatial + 块/ tile temporal；
  k 纯 temporal 是禁用其 spatial 的结果，非天生）

  边界一览：HBF→L2（1对1，仅 temporal）；L2→16×L1（1对16，双轴）；
  LPDDR→16×L1（直达，双轴——spatial 继承同一 (M_s,N_s) 的投影）；
  L1→阵列（1对1，仅 temporal）
  l3 块级  ：m_B (M_pc/M_b), n_B (N_pc/N_b)——顺序固定 m 外 n 内
  l2 tile 级：按 order 排列的 (m_b, n_b, k)——搜索维度
  l1/MAC   ：(M_t, N_t, K_t)——一步 = 一个 tile GEMM
  K_b 钉死为 K（L2 级 K 分块对 HBF 流量无损，已证明抵消）

代价模型（逐级独立，稳态取 max——流水线模型）：
  Level 1  计算     ：t = 2·M_pc·N_pc·K / peak
  Level 2  L1 端口  ：t = (A×a_mult + B×b_mult + C_in + C_out) / l1_bw
  Level 3  L2→L1    ：t = 16·b_core×b_mult / l2_bw（无多播，保守）
  Level 4a HBF→L2   ：t = b_card × reads / hbf_bw
  Level 4b LPDDR    ：t = eff_lat + (A_dram + C_dram) / lpddr_bw
  t_total = t_fill + max(上面五项)
  LPDDR on-die cache：重读（a_mult−1 部分、C_in）按 80% 命中吸收（DRAM 侧）
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hw_model import HwInfo, MemLevel, LPDDR_CACHE_HIT_RATE
from mapping import ORDERS, ORDER_DESC, operand_plan

# 模型代数——进硬件指纹（代价公式变了缓存自动失效）
MODEL_VERSION = "3-looporder-delta"

# 搜索候选倍数（2 的幂——真实 kernel 的 tile 也都取 2 的幂）
_TILE_MN_MULTS = (1, 2, 4, 8, 16, 32)   # M/N 共用（输出 tile 两个边对称，2 的幂到 32×）
_TILE_K_MULTS = (1, 2, 4, 8, 16)          # K 专用（更小上界——k 跨度决定 A/B tile 字节与部分和粒度）
_BLK_MULTS = (1, 2, 4, 8, 16, 32, 64)     # L2 块（M_b/N_b 倍数，两维共用）


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class TileConfig:
    """三级切分 + 循环顺序的完整配置"""
    # L1 tile（最内层，MAC 粒度的粒度）
    M_t: int
    N_t: int
    K_t: int
    # L2 block（中间层，L2 条带的覆盖范围）
    M_b: int
    N_b: int
    K_b: int = 0     # 钉死 = K（L2 级 K 分块对流量无损）
    # L2 spatial（空间分配到 16 核）
    M_s: int = 1
    N_s: int = 1
    # 循环顺序（l2 层 tile 循环的排列——搜索维度）
    order: str = "mnk"
    # GEMV 标记（M < 阵列 M 维，走 vector）
    partition: str = ""
    # 代价
    total_time: float = 0.0
    t_fill: float = 0.0
    t_steady: float = 0.0
    # 分解（供报告）
    n_steps: int = 0
    dram_traffic: float = 0.0
    l2_hit_rate: float = 0.0
    bottleneck: str = ""
    t_compute_actual: float = 0.0
    t_memory_actual: float = 0.0
    # 逐级时间（报告/诊断）
    level_times: dict = field(default_factory=dict)


@dataclass
class TileSearchResult:
    gemm: tuple[int, int, int]
    best: TileConfig | None
    candidates: list[TileConfig] = field(default_factory=list)
    implied_eff: float = 1.0


# ---------------------------------------------------------------------------
# 辅助：L1 参数
# ---------------------------------------------------------------------------
def _l1_params(hw: HwInfo, n_cores: int) -> tuple[float, float]:
    """每核 L1 带宽和容量"""
    l1 = hw.l1
    bw = l1.per_core_bandwidth if l1 and l1.per_core_bandwidth > 0 else (
        l1.bandwidth / n_cores if l1 else 0)
    cap = l1.per_core_capacity if l1 and l1.per_core_capacity > 0 else (
        l1.capacity / n_cores if l1 else 0)
    return bw, cap


def _should_use_vector(M: int, N: int, K: int, arr_m: int) -> bool:
    """M < 阵列 M 维 → GEMV 路径（vector 单元）"""
    return M < arr_m


# ---------------------------------------------------------------------------
# L1 tile 生成（l1/MAC 级）
# ---------------------------------------------------------------------------
def _gen_l1_tiles(M: int, N: int, K: int,
                  arr_m: int, arr_n: int, arr_k: int,
                  l1_capacity: float, Wa: float, Wb: float) -> list[tuple[int, int, int]]:
    """生成合法的 L1 tile 候选

    约束：tile 维度是阵列维度的整数倍；操作数 a+b+c ≤ L1容量/2（double buffer）
    """
    tiles = []
    for m_mult in _TILE_MN_MULTS:
        M_t = min(arr_m * m_mult, M)
        for n_mult in _TILE_MN_MULTS:
            N_t = min(arr_n * n_mult, N)
            for k_mult in _TILE_K_MULTS:
                K_t = min(arr_k * k_mult, K)
                a = M_t * K_t * Wa
                b = K_t * N_t * Wb
                c = M_t * N_t * Wa
                if a + b + c > l1_capacity / 2:
                    continue
                tiles.append((M_t, N_t, K_t))
                if K_t >= K:
                    break
            if N_t >= N:
                break
        if M_t >= M:
            break
    return tiles or [(min(M, arr_m), min(N, arr_n), min(K, arr_k))]


# ---------------------------------------------------------------------------
# L2 block 生成（l2 tile 级——条带覆盖范围）
# ---------------------------------------------------------------------------
def _gen_l2_blocks(M_pc: int, N_pc: int, K: int,
                   M_t: int, N_t: int,
                   l2_capacity: float, Wb: float) -> list[tuple[int, int]]:
    """生成合法的 (M_b, N_b) 候选

    约束：block 是 L1 tile 的整数倍；B 条带 K×N_b×Wb ≤ L2容量/2（double buffer）
    （K_b 钉死 = K——L2 级 K 分块对 HBF 流量无损，见模块 docstring）
    """
    if l2_capacity <= 0:
        return [(M_pc, N_pc)]

    blocks = []
    for m_mult in _BLK_MULTS:
        M_b = min(M_t * m_mult, M_pc)
        for n_mult in _BLK_MULTS:
            N_b = min(N_t * n_mult, N_pc)
            if K * N_b * Wb > l2_capacity / 2:
                break
            blocks.append((M_b, N_b))
            if N_b >= N_pc:
                break
        if M_b >= M_pc:
            break
    return blocks or [(M_pc, min(N_t, N_pc))]


# ---------------------------------------------------------------------------
# 空间分配（l2 层 spatial——16 核）
# ---------------------------------------------------------------------------
def _gen_spatial(n_cores: int) -> list[tuple[int, int]]:
    """M_s × N_s = n_cores 的所有因子组合（参数化，不硬编码）"""
    options = []
    for m_s in range(1, n_cores + 1):
        if n_cores % m_s == 0:
            n_s = n_cores // m_s
            options.append((m_s, n_s))
    # 按空间均衡度排序（sqrt(n_cores) 附近最优先）
    ideal = math.isqrt(n_cores)
    options.sort(key=lambda x: abs(x[0] - ideal) + abs(x[1] - ideal))
    return options


# ---------------------------------------------------------------------------
# GEMV 快速路径（M < 阵列 M 维）
# ---------------------------------------------------------------------------
def _gemv_path(hw: HwInfo, M: int, N: int, K: int,
               Wa: float, Wb: float, n_cores: int,
               peak_per_core: float) -> TileConfig:
    """GEMV（M=1 等）：vector 单元直接算，不走 tile 管线"""
    lpddr = hw.activations_level
    hbf = hw.weights_level
    l2 = hw.l2
    arr_m, arr_n, arr_k = hw.tensor_size

    lpddr_bw = lpddr.bandwidth if lpddr else 0
    hbf_bw = hbf.bandwidth if hbf else 0
    l2_bw = l2.bandwidth if l2 else 0

    # vector 峰值
    vec_peak = hw.vector_peak_per_core.get("bf16", 0.0)
    if vec_peak <= 0:
        vec_peak = hw.vector_peak.get("bf16", 0.0) / n_cores
    vec_eff = hw.vector_eff.get("default", 1.0) if hw.vector_eff else 1.0
    vec_peak *= vec_eff

    # 互联：B(权重) HBF→L2→L1（流式过 L2），A(激活) LPDDR→L1 直达
    b_total = K * N * Wb
    a_total = M * K * Wa
    c_total = M * N * Wa

    # B 从 HBF（decode 权重冲刷，L2 不驻留——流式）
    lpddr_eff_lat = hw.lpddr_effective_latency if hasattr(hw, 'lpddr_effective_latency') else 0
    t_dram_b = b_total / hbf_bw if hbf_bw > 0 else 0
    t_dram_a = (lpddr_eff_lat + (a_total + c_total) / lpddr_bw
                if lpddr_bw > 0 else 0)          # A 读 + C 写都走 LPDDR
    t_transfer = max(t_dram_a, t_dram_b)

    # vector 计算
    n_per_core = max(1, N / n_cores)
    total_flops_per_core = 2.0 * M * n_per_core * K
    t_compute = total_flops_per_core / vec_peak if vec_peak > 0 else float("inf")

    t_total = max(t_compute, t_transfer)

    if t_compute >= t_transfer:
        bn = "compute"
    else:
        bn = "DRAM" if t_dram_b > t_dram_a else "LPDDR"

    return TileConfig(
        M_t=min(M, arr_m), N_t=min(N, arr_n), K_t=min(K, arr_k),
        M_b=M, N_b=N, K_b=K,
        M_s=1, N_s=1,
        order="gemv", partition="gemv",
        total_time=t_total, t_fill=0, t_steady=t_total,
        n_steps=1, dram_traffic=a_total + b_total + c_total,
        l2_hit_rate=0.0, bottleneck=bn,
        t_compute_actual=t_compute,
        t_memory_actual=max(0.0, t_total - t_compute),
    )


# ---------------------------------------------------------------------------
# 三级管线评估（核心代价模型——消费 mapping 的闭式乘数）
# ---------------------------------------------------------------------------
def _evaluate(hw: HwInfo, M: int, N: int, K: int,
              M_t: int, N_t: int, K_t: int,
              M_b: int, N_b: int,
              M_s: int, N_s: int, order: str,
              Wa: float, Wb: float,
              n_cores: int, peak_per_core: float) -> TileConfig | None:
    """三级切分 × 循环顺序的逐级代价评估

    流量乘数来自 mapping.operand_plan（闭式）——其正确性由
    mapping.cross_validate() 的全模拟点集差验证（264 组逐字节相等）。

    每级独立计算完成时间，稳态取 max（流水线模型）：
      Level 1  MAC 阵列（计算）
      Level 2  L1 端口（A+B+C 的进出）
      Level 3  L2 → L1（B 权重搬运，L2 聚合带宽 16 核分抢）
      Level 4a HBF → L2（B 权重条带填充）
      Level 4b LPDDR → L1（A 激活直达 + C 写回/往返）
    """
    l1 = hw.l1
    l2 = hw.l2
    hbf = hw.weights_level
    lpddr = hw.activations_level

    l1_bw, l1_cap = _l1_params(hw, n_cores)
    l2_bw = l2.bandwidth if l2 else 0
    l2_cap = l2.capacity if l2 else 0
    l2_lat = l2.latency if l2 else 0
    hbf_bw = hbf.bandwidth if hbf else 0
    hbf_lat = hbf.latency if hbf else 0
    lpddr_bw = lpddr.bandwidth if lpddr else 0
    lpddr_eff_lat = hw.lpddr_effective_latency if hasattr(hw, 'lpddr_effective_latency') else 0

    # ===== 空间分配 =====
    M_pc = math.ceil(M / M_s)   # per-core M
    N_pc = math.ceil(N / N_s)   # per-core N

    # ===== L1/L2 容量约束 =====
    a_tile = M_t * K_t * Wa
    b_tile = K_t * N_t * Wb
    c_tile = M_t * N_t * Wa
    plan = operand_plan(order, M_pc, N_pc, K, M_t, N_t, K_t, M_b, N_b,
                        a_tile_b=a_tile, c_tile_b=c_tile,
                        l1_budget_b=l1_cap / 2, Wb=Wb)
    if a_tile + plan.b_l1_ws + c_tile > l1_cap / 2:
        return None                       # L1 工作集（含条带）放不下
    if l2_cap > 0 and K * N_b * Wb > l2_cap / 2:
        return None                       # L2 B 条带放不下（生成时已滤，防御）

    # ===== 每核数据量 =====
    a_core = M_pc * K * Wa                # A 切片（LPDDR 直达）
    b_core = K * N_pc * Wb                # B 切片（L2→L1）
    c_core = M_pc * N_pc * Wa             # C 输出（L1→LPDDR）

    a_l1 = a_core * plan.a_mult           # A 跨 LPDDR→L1 的总量
    b_l1 = b_core * plan.b_mult           # B 跨 L2→L1 的总量
    c_in = c_core * plan.c_in_mult        # C 部分和读回（K-inner = 0）
    c_out = c_core * plan.c_out_mult      # C 写出（K-inner = 1）

    # ===== 卡级数据量 =====
    a_card = M * K * Wa
    b_card = K * N * Wb
    c_card = M * N * Wa
    # L2 读流量：无多播——每核各自的 L2→L1（N_s=1 时 16 核读同一份 → 16×）
    b_l2_card = n_cores * b_core * plan.b_mult
    # HBF 条带读取次数（mapping.b_l2_reads：n_B 单块或全 B 驻留 → 1）
    from mapping import b_l2_reads
    reads = 1 if b_card <= l2_cap / 2 else b_l2_reads(M_pc, N_pc, M_b, N_b)
    b_hbf_card = b_card * reads

    # LPDDR DRAM 侧：重读按 on-die cache 80% 命中吸收（链路侧假定 ≥ DRAM）
    hit = LPDDR_CACHE_HIT_RATE
    a_dram = a_card * (1 + (plan.a_mult - 1) * (1 - hit))
    c_dram = c_card * (plan.c_out_mult + (1 - hit) * plan.c_in_mult)

    # ===================================================================
    # 逐级代价（每级独立计算，互不依赖）
    # ===================================================================
    # ---- Level 1: MAC 阵列（计算）----
    t_compute = 2 * M_pc * N_pc * K / peak_per_core if peak_per_core > 0 else float("inf")

    # ---- Level 2: L1 端口（A 进 + B 进 + C 进出，共享端口保守计）----
    t_l1 = (a_l1 + b_l1 + c_in + c_out) / l1_bw if l1_bw > 0 else 0

    # ---- Level 3: L2 → L1（B 权重搬运到各核 L1）----
    t_l2 = b_l2_card / l2_bw if l2_bw > 0 else 0

    # ---- Level 4a: HBF → L2（B 权重条带填充）----
    t_hbf = b_hbf_card / hbf_bw if hbf_bw > 0 else 0

    # ---- Level 4b: LPDDR（A 激活 + C 写回/往返，DRAM 侧）----
    t_lpddr = lpddr_eff_lat + (a_dram + c_dram) / lpddr_bw if lpddr_bw > 0 else 0

    # ===================================================================
    # 首 fill（管线启动——A/B 两路并行取慢者）
    # ===================================================================
    t_fill_a = lpddr_eff_lat + a_tile / (lpddr_bw / n_cores) if lpddr_bw > 0 else 0
    t_fill_b = ((hbf_lat + K * N_b * Wb / hbf_bw if hbf_bw > 0 else 0)
                + (l2_lat + b_tile / (l2_bw / n_cores) if l2_bw > 0 else 0))
    t_fill = max(t_fill_a, t_fill_b)

    # ===================================================================
    # 稳态：max over 所有级（流水线模型——最慢的级是瓶颈）
    # ===================================================================
    level_times = {
        "compute": t_compute,
        "L1": t_l1,
        "L2": t_l2,
        "HBF": t_hbf,
        "LPDDR": t_lpddr,
    }
    t_steady = max(level_times.values())
    bottleneck = max(level_times, key=level_times.get)

    t_total = t_fill + t_steady

    # ===== 分解 =====
    t_compute_actual = t_compute
    t_memory_actual = max(0.0, t_total - t_compute_actual)

    # 步数（供报告分解用）
    mb = max(1, math.ceil(M_b / M_t))
    nb = max(1, math.ceil(N_b / N_t))
    kk = max(1, math.ceil(K / K_t))
    total_steps = mb * nb * kk * max(1, math.ceil(M_pc / M_b)) * max(1, math.ceil(N_pc / N_b))

    # B 的 L2 命中率（L2 读请求中被条带驻留吸收的比例）
    l2_hit = 1.0 - (b_hbf_card / b_l2_card) if b_l2_card > 0 else 0.0
    l2_hit = min(1.0, max(0.0, l2_hit))

    return TileConfig(
        M_t=M_t, N_t=N_t, K_t=K_t,
        M_b=M_b, N_b=N_b, K_b=K,
        M_s=M_s, N_s=N_s,
        order=order, partition="",
        total_time=t_total, t_fill=t_fill, t_steady=t_steady,
        n_steps=total_steps,
        dram_traffic=a_dram + b_hbf_card + c_dram,
        l2_hit_rate=l2_hit,
        bottleneck=bottleneck,
        t_compute_actual=t_compute_actual,
        t_memory_actual=t_memory_actual,
        level_times=level_times,
    )


def _ideal_result(M: int, N: int, K: int, hw: HwInfo,
                  Wb: float = 2.0) -> TileSearchResult:
    total_macs = 2.0 * M * N * K
    peak = hw.tensor_peak.get("bf16", 0.0) * hw.npu_core_count
    t = total_macs / peak if peak > 0 else 0
    arr_m, arr_n, arr_k = hw.tensor_size
    cfg = TileConfig(
        M_t=min(M, arr_m), N_t=min(N, arr_n), K_t=min(K, arr_k),
        M_b=M, N_b=N, K_b=K,
        M_s=1, N_s=1, order="ideal",
        total_time=t, t_fill=0, t_steady=t,
        n_steps=1, dram_traffic=0, l2_hit_rate=0,
        bottleneck="compute",
        t_compute_actual=t, t_memory_actual=0,
    )
    return TileSearchResult(gemm=(M, N, K), best=cfg, implied_eff=1.0)


# ---------------------------------------------------------------------------
# 搜索入口
# ---------------------------------------------------------------------------
def search_tiling(hw: HwInfo, M: int, N: int, K: int,
                  Wa: float = 2.0, Wb: float = 2.0) -> TileSearchResult:
    """三级切分 × 循环顺序搜索：L1 tile × L2 block × spatial × order"""
    l2 = hw.l2
    arr_m, arr_n, arr_k = hw.tensor_size
    n_cores = hw.npu_core_count

    # 峰值由计算精度决定（Wa = 激活精度）
    peak_key = "fp8_e4m3" if Wa <= 1.0 else "bf16"
    peak_per_core = hw.tensor_peak_per_core.get(peak_key, 0.0)
    if peak_per_core <= 0:
        peak_per_core = hw.tensor_peak.get(peak_key, 0.0) / n_cores

    _, l1_cap = _l1_params(hw, n_cores)
    l2_cap = (l2.capacity if l2 else 0)

    if l1_cap <= 0:
        return _ideal_result(M, N, K, hw, Wb)

    # ===== GEMV 路径（M < 阵列 M 维）=====
    if _should_use_vector(M, N, K, arr_m):
        cfg = _gemv_path(hw, M, N, K, Wa, Wb, n_cores, peak_per_core)
        return TileSearchResult(gemm=(M, N, K), best=cfg,
                                candidates=[cfg], implied_eff=1.0)

    # ===== 三级 × 循环顺序搜索 =====
    M_pc_max = math.ceil(M / 1)          # 空间切分后每核最大 M（用 M_s=1 上界）
    l1_tiles = _gen_l1_tiles(M, N, K, arr_m, arr_n, arr_k, l1_cap, Wa, Wb)
    spatial_opts = _gen_spatial(n_cores)
    results: list[TileConfig] = []

    for (M_t, N_t, K_t) in l1_tiles:
        for (M_s, N_s) in spatial_opts:
            if M_s > max(1, M) or N_s > max(1, N):
                continue
            M_pc = math.ceil(M / M_s)
            N_pc = math.ceil(N / N_s)
            blocks = _gen_l2_blocks(M_pc, N_pc, K, M_t, N_t, l2_cap, Wb)
            for (M_b, N_b) in blocks:
                for order in ORDERS:
                    cfg = _evaluate(hw, M, N, K, M_t, N_t, K_t,
                                    M_b, N_b, M_s, N_s, order,
                                    Wa, Wb, n_cores, peak_per_core)
                    if cfg is not None:
                        results.append(cfg)

    if not results:
        return _ideal_result(M, N, K, hw, Wb)

    # 选最优：总时间量化到 3 位有效数字（模型分辨率远粗于 fill 级差异），
    # 并列时选次瓶颈余量最大的（对模型误差最鲁棒，也贴合真实 kernel
    # 在 compute-bound 下选大 tile 的行为）
    def _sort_key(c: TileConfig):
        t = c.total_time
        q = round(t, -int(math.floor(math.log10(t))) + 2) if t > 0 else 0
        lv = sorted(c.level_times.values(), reverse=True)
        runner_up = lv[1] if len(lv) > 1 else (lv[0] if lv else 0.0)
        return (q, runner_up)

    best = min(results, key=_sort_key)
    total_macs = 2.0 * M * N * K
    peak_total = peak_per_core * n_cores
    t_ideal = total_macs / peak_total if peak_total > 0 else 0
    implied = t_ideal / best.total_time if best.total_time > 0 else 1.0

    return TileSearchResult(gemm=(M, N, K), best=best,
                            candidates=results, implied_eff=implied)


# ---------------------------------------------------------------------------
# 向量算子（非 GEMM：norm/softmax/act 等）
# ---------------------------------------------------------------------------
def vector_tile(hw: HwInfo, n_elements: int, flops_per_element: float,
                bytes_per_element: float, n_cores: int) -> dict:
    """向量算子：LPDDR → L1 → vector unit（不过 L2）

    LPDDR 带 on-die cache（80% 命中 30ns + 20% miss 400ns）
    """
    lpddr = hw.activations_level
    lpddr_bw = lpddr.bandwidth if lpddr else 0

    vec_peak = hw.vector_peak_per_core.get("bf16", 0.0)
    if vec_peak <= 0:
        vec_peak = hw.vector_peak.get("bf16", 0.0) / n_cores
    vec_eff = hw.vector_eff.get("default", 1.0) if hw.vector_eff else 1.0
    vec_peak *= vec_eff

    per_core_elements = n_elements / max(n_cores, 1)
    per_core_flops = per_core_elements * flops_per_element
    per_core_bytes = per_core_elements * bytes_per_element

    # LPDDR 有效延迟（cache 80%/30ns + 20%/400ns）
    lpddr_eff_lat = hw.lpddr_effective_latency if hasattr(hw, 'lpddr_effective_latency') else 0

    t_compute = per_core_flops / vec_peak if vec_peak > 0 else 0.0
    t_transfer = lpddr_eff_lat + per_core_bytes / (lpddr_bw / n_cores) if lpddr_bw > 0 else 0

    # double buffer：fill 只是首个 L1 缓冲块的串行填充（不是整个搬运），
    # 其余搬运与计算重叠（steady = max）。修复早期"fill=整个搬运"的双计。
    _, l1_cap = _l1_params(hw, n_cores)
    chunk = min(per_core_bytes, (l1_cap / 2) if l1_cap > 0 else per_core_bytes)
    t_fill = lpddr_eff_lat + chunk / (lpddr_bw / n_cores) if lpddr_bw > 0 else 0
    t_total = t_fill + max(t_compute, t_transfer)

    if t_compute >= t_transfer:
        bottleneck = "compute"
    else:
        bottleneck = "LPDDR"

    t_ideal = per_core_flops / vec_peak if vec_peak > 0 else 0
    implied = t_ideal / t_total if t_total > 0 else 1.0

    return {
        "total_time": t_total, "t_fill": t_fill,
        "t_steady": max(t_compute, t_transfer),
        "t_compute": t_compute, "t_transfer": t_transfer,
        "t_compute_actual": t_compute,
        "t_memory_actual": max(0.0, t_total - t_compute),
        "bottleneck": bottleneck, "implied_eff": implied,
        "l2_hit": 0.0,  # 激活不过 L2
    }


# ---------------------------------------------------------------------------
# Tile 缓存
# ---------------------------------------------------------------------------
class TileCache:
    """tile 搜索缓存（JSON 持久化——跨运行复用）"""

    def __init__(self, cache_dir: str | Path | None = None):
        self._mem: dict[tuple, TileSearchResult] = {}
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".cache/tile")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._hw_fingerprint = ""

    def _fingerprint(self, hw: HwInfo) -> str:
        """硬件指纹 + 模型代数——任一变了缓存自动失效"""
        import hashlib
        parts = [
            MODEL_VERSION,                      # 代价模型代数（公式变更 → 失效）
            str(hw.npu_core_count),
            str(hw.tensor_size),
            str(sorted(hw.tensor_peak_per_core.items())),
            str(hw.l1.per_core_capacity if hw.l1 else 0),
            str(hw.l1.per_core_bandwidth if hw.l1 else 0),
            str(hw.l2.capacity if hw.l2 else 0),
            str(hw.l2.bandwidth if hw.l2 else 0),
            str(hw.weights_level.bandwidth if hw.weights_level else 0),
            str(hw.activations_level.bandwidth if hw.activations_level else 0),
            str(hw.vector_peak_per_core.get("bf16", 0)),
            str(hw.vector_eff.get("default", 1.0)),
        ]
        return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]

    def get_or_search(self, hw: HwInfo, M: int, N: int, K: int,
                      word_bytes: float = 2.0,
                      weight_bytes: float | None = None) -> TileSearchResult:
        """搜索 tile 配置（缓存复用）

        Wa = word_bytes（激活 word size）
        Wb = weight_bytes（权重实际 word size）
        """
        Wb = weight_bytes if weight_bytes is not None else word_bytes
        key = (M, N, K, word_bytes, Wb)
        if key in self._mem:
            return self._mem[key]
        result = search_tiling(hw, M, N, K, Wa=word_bytes, Wb=Wb)
        self._mem[key] = result
        return result

    def save(self, path: str | Path | None = None):
        if path is None:
            path = self.cache_dir / "tile_search.json"
        data = {"_hw_fingerprint": self._hw_fingerprint, "_model": MODEL_VERSION}
        for key, r in self._mem.items():
            M, N, K, Wa, Wb = key
            if r.best:
                b = r.best
                data[f"{M}x{N}x{K}x{Wa}x{Wb}"] = {
                    "gemm": [M, N, K], "wa": Wa, "wb": Wb,
                    "l1_tile": [b.M_t, b.N_t, b.K_t],
                    "l2_block": [b.M_b, b.N_b],
                    "spatial": [b.M_s, b.N_s],
                    "order": b.order,
                    "partition": b.partition,
                    "total_time_s": b.total_time,
                    "t_fill_s": b.t_fill, "t_steady_s": b.t_steady,
                    "bottleneck": b.bottleneck,
                    "implied_eff": r.implied_eff,
                    "dram_traffic": b.dram_traffic,
                    "l2_hit_rate": b.l2_hit_rate,
                    "t_compute_actual": b.t_compute_actual,
                    "t_memory_actual": b.t_memory_actual,
                    "n_steps": b.n_steps,
                    "level_times": {k: v for k, v in b.level_times.items()},
                }
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, hw: HwInfo, path: str | Path | None = None):
        """加载缓存（硬件指纹/模型代数不匹配则跳过）"""
        if path is None:
            path = self.cache_dir / "tile_search.json"
        p = Path(path)
        if not p.exists():
            return 0
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, KeyError):
            return 0
        # 硬件指纹 + 模型代数校验
        stored_fp = data.get("_hw_fingerprint", "")
        stored_model = data.get("_model", "")
        current_fp = self._fingerprint(hw)
        if (stored_fp and stored_fp != current_fp) or \
                (stored_model and stored_model != MODEL_VERSION):
            return 0  # 硬件或模型变了 → 缓存失效
        self._hw_fingerprint = current_fp
        count = 0
        for key, d in data.items():
            if key.startswith("_"):
                continue
            try:
                M, N, K = d["gemm"]
                Wa, Wb = d.get("wa", 2.0), d.get("wb", 2.0)
                cfg = TileConfig(
                    M_t=d["l1_tile"][0], N_t=d["l1_tile"][1], K_t=d["l1_tile"][2],
                    M_b=d["l2_block"][0], N_b=d["l2_block"][1],
                    K_b=d["l2_block"][2] if len(d["l2_block"]) > 2 else 0,
                    M_s=d.get("spatial", [1, 1])[0],
                    N_s=d.get("spatial", [1, 1])[1],
                    order=d.get("order", "mnk"),
                    partition=d.get("partition", ""),
                    total_time=d["total_time_s"],
                    t_fill=d.get("t_fill_s", 0),
                    t_steady=d.get("t_steady_s", 0),
                    bottleneck=d.get("bottleneck", "compute"),
                    t_compute_actual=d.get("t_compute_actual", 0),
                    t_memory_actual=d.get("t_memory_actual", 0),
                    n_steps=d.get("n_steps", 0),
                    dram_traffic=d.get("dram_traffic", 0),
                    l2_hit_rate=d.get("l2_hit_rate", 0),
                    level_times=d.get("level_times", {}),
                )
                self._mem[(M, N, K, Wa, Wb)] = TileSearchResult(
                    gemm=(M, N, K), best=cfg,
                    implied_eff=d.get("implied_eff", 1.0))
                count += 1
            except (KeyError, IndexError):
                continue
        return count
