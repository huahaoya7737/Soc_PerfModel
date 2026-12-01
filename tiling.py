#!/usr/bin/env python3
"""tiling.py · v2 tile 调度层（三级层次切分 + 代价模型）

存储层次与互联（用户规定的拓扑）：
  HBF(权重) → L2(double buffer) → L1(double buffer) → 计算
  LPDDR(激活) → L1(double buffer) → 计算    ← 直达，不过 L2
  LPDDR 带 on-die cache（80% 命中，30ns）

切分层次（对应 Timeloop 的 temporal/spatial 分解）：

  ┌────────────────────────────────────────────────────────┐
  │ Level 3 (HBF)  — spatial（TP 切卡，sharding.py 已处理）│
  │   parallel_for M_card, N_card                          │
  ├────────────────────────────────────────────────────────┤
  │ Level 2 (L2)   — temporal + spatial（16 核分配）       │
  │   parallel_for M_s, N_s       ← 空间：M_s×N_s = 16    │
  │   for M_b, N_b, K_b          ← 时间：L2 block          │
  ├────────────────────────────────────────────────────────┤
  │ Level 1 (L1)   — 只 temporal（核内顺序执行）           │
  │   for M_t, N_t, K_t          ← L1 tile                 │
  └────────────────────────────────────────────────────────┘

  维度守恒：
    M = M_card × M_s × M_b × M_t
    N = N_card × N_s × N_b × N_t
    K = K_card × K_b × K_t      ← K 不做 spatial 切（需归约）

  LPDDR 路径（激活直达 L1）：
    M = M_card × M_s × M_b × M_t  （同样切分，但不经过 L2）

代价模型：
  t_total = t_fill + t_steady
  t_fill  = L1 首 tile 填充 + L2 首 block 填充（或 LPDDR 直达首次填充）
  t_steady = max(t_compute, t_transfer)  ← double buffer 重叠
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hw_model import HwInfo, MemLevel


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class TileConfig:
    """三级切分的完整配置"""
    # L1 tile（最内层，核内顺序执行的粒度）
    M_t: int
    N_t: int
    K_t: int
    # L2 block（中间层，L2 缓存的粒度）
    M_b: int
    N_b: int
    K_b: int = 0     # K 方向的 L2 分块（0 = 不分块，K 全量）
    # L2 spatial（空间分配到 16 核）
    M_s: int = 1     # M 方向空间因子
    N_s: int = 1     # N 方向空间因子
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
# L1 tile 生成（Level 1 temporal）
# ---------------------------------------------------------------------------
def _gen_l1_tiles(M: int, N: int, K: int,
                  arr_m: int, arr_n: int, arr_k: int,
                  l1_capacity: float, Wa: float) -> list[tuple[int, int, int]]:
    """生成合法的 L1 tile 候选

    约束：tile 维度是阵列维度的整数倍，操作数 ≤ L1 容量/2（double buffer）
    """
    tiles = []
    for m_mult in range(1, 17):  # 1-16 倍阵列维度
        M_t = arr_m * m_mult
        if M_t > M:
            M_t = M
        for n_mult in range(1, 17):
            N_t = arr_n * n_mult
            if N_t > N:
                N_t = N
            for k_mult in range(1, 17):
                K_t = arr_k * k_mult
                if K_t > K:
                    K_t = K
                # L1 double buffer：A + B + C ≤ L1容量/2
                a = M_t * K_t * Wa
                b = K_t * N_t * Wa  # 用 Wa 做 L1 容量检查（保守）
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
# L2 block 生成（Level 2 temporal）
# ---------------------------------------------------------------------------
def _gen_l2_blocks(M: int, N: int, K: int,
                   M_t: int, N_t: int, K_t: int,
                   l2_capacity: float, Wb: float) -> list[tuple[int, int, int]]:
    """生成合法的 L2 block 候选

    约束：block 是 L1 tile 的整数倍，B block ≤ L2 容量/2（double buffer）
    返回 (M_b, N_b, K_b)
    """
    if l2_capacity <= 0:
        return [(M, N, K)]

    blocks = []
    for m_mult in [1, 2, 4, 8, 16, 32, 64]:
        M_b = M_t * m_mult
        if M_b > M:
            M_b = M
        for n_mult in [1, 2, 4, 8, 16, 32, 64]:
            N_b = N_t * n_mult
            if N_b > N:
                N_b = N
            for k_mult in [1, 2, 4, 8, 16, 32, 64]:
                K_b = K_t * k_mult
                if K_b > K:
                    K_b = K
                # B block: K_b × N_b ≤ L2容量/2（double buffer）
                b_bytes = K_b * N_b * Wb
                if b_bytes <= l2_capacity / 2:
                    blocks.append((M_b, N_b, K_b))
                if K_b >= K:
                    break
            if N_b >= N:
                break
        if M_b >= M:
            break
    return blocks or [(M, N, K)]


# ---------------------------------------------------------------------------
# 空间分配（Level 2 spatial）
# ---------------------------------------------------------------------------
def _gen_spatial(n_cores: int) -> list[tuple[int, int]]:
    """M_s × N_s = n_cores 的所有因子组合（参数化，不硬编码）"""
    options = []
    for m_s in range(1, n_cores + 1):
        if n_cores % m_s == 0:
            n_s = n_cores // m_s
            options.append((m_s, n_s))
    # 按空间均衡度排序（sqrt(n_cores) 附近最优先）
    import math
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

    # 互联：B(权重) HBF→L2→L1，A(激活) LPDDR→L1 直达
    b_total = K * N * Wb
    a_total = M * K * Wa

    # B 从 HBF（不过 L2——decode 权重冲刷，全 miss）
    lpddr_eff_lat = hw.lpddr_effective_latency if hasattr(hw, 'lpddr_effective_latency') else 0
    t_dram_b = b_total / hbf_bw if hbf_bw > 0 else 0
    t_dram_a = lpddr_eff_lat + a_total / lpddr_bw if lpddr_bw > 0 else 0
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

    total_macs = 2.0 * M * N * K
    return TileConfig(
        M_t=min(M, arr_m), N_t=min(N, arr_n), K_t=min(K, arr_k),
        M_b=M, N_b=N, K_b=K,
        M_s=1, N_s=1,
        total_time=t_total, t_fill=0, t_steady=t_total,
        n_steps=1, dram_traffic=a_total + b_total,
        l2_hit_rate=0.0, bottleneck=bn,
        t_compute_actual=t_compute,
        t_memory_actual=max(0.0, t_total - t_compute),
    )


# ---------------------------------------------------------------------------
# 三级管线评估（核心代价模型）
# ---------------------------------------------------------------------------
def _evaluate(hw: HwInfo, M: int, N: int, K: int,
              M_t: int, N_t: int, K_t: int,
              M_b: int, N_b: int, K_b: int,
              M_s: int, N_s: int,
              Wa: float, Wb: float,
              n_cores: int, peak_per_core: float) -> TileConfig | None:
    """三级切分的逐级代价评估（Timeloop 风格）

    每级独立计算完成时间，稳态取 max（流水线模型）：
      Level 1: MAC 阵列（计算）
      Level 2: L2 → L1（B 权重搬运，L2 带宽分抢）
      Level 3a: HBF → L2（B 权重填充，HBF 带宽）
      Level 3b: LPDDR → L1（A 激活直达，LPDDR 带宽）

    t_total = t_fill + max(t_compute, t_l2, t_hbf, t_lpddr)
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

    # ===== L1 容量约束 =====
    a_tile = M_t * K_t * Wa
    b_tile = K_t * N_t * Wb
    c_tile = M_t * N_t * Wa
    if a_tile + b_tile + c_tile > l1_cap / 2:
        return None

    # ===== 数据量 =====
    a_per_core = M_pc * K * Wa           # 每核的 A（从 LPDDR 直达 L1）
    b_per_core = K * N_pc * Wb           # 每核的 B（从 L2 读）
    b_total = K * N * Wb                 # B 全矩阵（HBF 读）

    # B 的 HBF 读取次数（L2 double buffer 缓存）
    # B 放得下 L2/2（一个 buffer）→ 读一次，驻留 L2 被所有核复用
    # B 放不下 → 按 block 流式过；M 分块导致 B 被重新访问 → 重读
    #   重读次数 = M 方向的 block 数（每个 M block 需要同一份 B）
    if b_total <= l2_cap / 2:
        b_hbf_reads = 1.0
    else:
        # B 放不下：迭代 M block 时同一 B 列段被反复访问
        b_hbf_reads = max(1.0, math.ceil(M_pc / M_b)) if M_b > 0 else 1.0

    # ===================================================================
    # 逐级代价（每级独立计算，互不依赖）
    # ===================================================================

    # ---- Level 1: MAC 阵列（计算）----
    # 直接用给定算力：t = 总MACs / peak（无 wave 量化——tile 是阵列倍数）
    total_macs_per_core = 2 * M_pc * N_pc * K
    t_compute = total_macs_per_core / peak_per_core if peak_per_core > 0 else float("inf")

    # 步数（供报告分解用）
    total_k_steps = max(1, math.ceil(K / K_t))
    output_tiles = math.ceil(M_pc / M_t) * math.ceil(N_pc / N_t)
    total_steps = output_tiles * total_k_steps

    # ---- Level 2: L2 → L1（B 权重搬运到各核 L1）----
    # L2 聚合带宽 ÷ 16 核 = 每核分到的带宽
    # 流量与 spatial 的关系：
    #   N_s=16（列切）：每核读 B 的 1/16 列 → L2 总流量 = b_total（最小）
    #   N_s=1（行切）：每核读全量 B → L2 总流量 = 16×b_total（无多播，保守）
    #   N_s=8 等：介于两者之间
    # b_per_core = K × N_pc × Wb 已包含 spatial 信息（N_pc = N/N_s）
    l2_bw_per_core = min(l2_bw / max(1, n_cores), l1_bw)
    t_l2 = b_per_core / l2_bw_per_core if l2_bw_per_core > 0 else 0

    # ---- Level 3a: HBF → L2（B 权重填充）----
    # B 从 HBF 读 b_hbf_reads 次（L2 缓存 miss 时重读）
    b_hbf_traffic = b_total * b_hbf_reads
    t_hbf = b_hbf_traffic / hbf_bw if hbf_bw > 0 else 0

    # ---- Level 3b: LPDDR → L1（A 激活直达，不过 L2）----
    # A 的 temporal blocking：A[M, K] 按 M_b 分块（L1 容量约束驱动）
    #   每个 M block 内的 A[M_b, K] 流式经过 LPDDR→L1
    #   M block 迭代次数 = M_pc / M_b（每核）
    #
    # LPDDR 流量 = A 的去重量（与 spatial 无关）：
    #   M_s > 1（行切）：各核读不同行段 → 无重复 → 流量 = a_total
    #   M_s = 1（列切）：同列核读同一行段 → LPDDR cache（80%）兜底重复
    #   两种情况 LPDDR 物理流量相同
    #
    # temporal 影响：A 按 M_b 分块后，LPDDR→L1 的传输按块流式
    #   每块的 A 传输可以与上一块的计算重叠（L1 double buffer）
    #   → 稳态速率 = max(计算速率, LPDDR 传输速率) ← 已由 max() 捕获
    a_lpddr_traffic = M * K * Wa  # A 总量（去重后）
    # A 的 LPDDR 带宽分摊（n_cores 个核同时读，共享聚合带宽）
    t_lpddr = lpddr_eff_lat + a_lpddr_traffic / lpddr_bw if lpddr_bw > 0 else 0

    # ===================================================================
    # 首 fill（管线启动——每级的首次填充，串行）
    # ===================================================================
    # A 路径的首块填充（LPDDR → L1 直达）：
    #   A 的 M_b 行 × K 列从 LPDDR 流入 L1
    #   16 核同时拉，共享 LPDDR 聚合带宽
    a_block = M_b * K * Wa  # A 首 block 字节
    t_fill_a = lpddr_eff_lat + a_block / lpddr_bw if lpddr_bw > 0 else 0

    # B 路径的首块填充（HBF → L2 → L1）：
    #   B block 从 HBF 填充 L2，再从 L2 到 L1 首 tile
    b_block = K_b * N_b * Wb
    t_fill_b_l2 = hbf_lat + b_block / hbf_bw if hbf_bw > 0 else 0  # HBF→L2
    t_fill_b_l1 = l2_lat + b_tile / l2_bw_per_core if l2_bw_per_core > 0 else 0  # L2→L1

    # A 和 B 两条路径并行 → 取慢者
    t_fill = max(t_fill_a, t_fill_b_l2 + t_fill_b_l1)

    # ===================================================================
    # 稳态：max over 所有级（流水线模型——最慢的级是瓶颈）
    # ===================================================================
    t_steady = max(t_compute, t_l2, t_hbf, t_lpddr)

    # ===== 总时间 =====
    t_total = t_fill + t_steady

    # ===== 瓶颈归属 =====
    level_times = {
        "compute": t_compute,
        "L2": t_l2,
        "HBF": t_hbf,
        "LPDDR": t_lpddr,
    }
    bottleneck = max(level_times, key=level_times.get)

    # ===== 分解 =====
    t_compute_actual = t_compute
    t_memory_actual = max(0.0, t_total - t_compute_actual)

    # B 的 L2 命中率
    if b_total <= l2_cap / 2:
        b_hit = 1.0
    else:
        b_hit = (l2_cap / 2) / b_total

    return TileConfig(
        M_t=M_t, N_t=N_t, K_t=K_t,
        M_b=M_b, N_b=N_b, K_b=K_b,
        M_s=M_s, N_s=N_s,
        total_time=t_total, t_fill=t_fill, t_steady=t_steady,
        n_steps=total_steps,
        dram_traffic=a_lpddr_traffic + b_hbf_traffic,
        l2_hit_rate=b_hit,
        bottleneck=bottleneck,
        t_compute_actual=t_compute_actual,
        t_memory_actual=t_memory_actual,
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
        M_s=1, N_s=1,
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
    """三级切分搜索：L1 tile × L2 block × spatial 分配"""
    l1 = hw.l1
    l2 = hw.l2
    arr_m, arr_n, arr_k = hw.tensor_size
    n_cores = hw.npu_core_count

    # 峰值由计算精度决定（Wa = 激活精度）
    peak_key = "fp8_e4m3" if Wa <= 1.0 else "bf16"
    peak_per_core = hw.tensor_peak_per_core.get(peak_key, 0.0)
    if peak_per_core <= 0:
        peak_per_core = hw.tensor_peak.get(peak_key, 0.0) / n_cores

    _, l1_cap = _l1_params(hw, n_cores)
    l2_cap = (l2.capacity if l2 else 0) / 2  # L2 double buffer

    if l1_cap <= 0:
        return _ideal_result(M, N, K, hw, Wb)

    # ===== GEMV 路径（M < 阵列 M 维）=====
    if _should_use_vector(M, N, K, arr_m):
        cfg = _gemv_path(hw, M, N, K, Wa, Wb, n_cores, peak_per_core)
        return TileSearchResult(gemm=(M, N, K), best=cfg,
                                candidates=[cfg], implied_eff=1.0)

    # ===== 三级搜索 =====
    l1_tiles = _gen_l1_tiles(M, N, K, arr_m, arr_n, arr_k, l1_cap, Wa)
    spatial_opts = _gen_spatial(n_cores)
    results: list[TileConfig] = []

    for (M_t, N_t, K_t) in l1_tiles:
        l2_blocks = _gen_l2_blocks(M, N, K, M_t, N_t, K_t, l2_cap, Wb)
        for (M_b, N_b, K_b) in l2_blocks:
            for (M_s, N_s) in spatial_opts:
                # 约束：M_s 不能超过 M，N_s 不能超过 N
                if M_s > max(1, M) or N_s > max(1, N):
                    continue
                cfg = _evaluate(hw, M, N, K, M_t, N_t, K_t,
                                M_b, N_b, K_b, M_s, N_s,
                                Wa, Wb, n_cores, peak_per_core)
                if cfg is not None:
                    results.append(cfg)

    if not results:
        return _ideal_result(M, N, K, hw, Wb)

    best = min(results, key=lambda c: c.total_time)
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

    # double buffer
    t_fill = t_transfer  # 首次填充
    t_total = t_fill + max(t_compute, t_transfer)

    if t_compute >= t_transfer:
        bottleneck = "compute"
    else:
        bottleneck = "LPDDR"

    t_ideal = per_core_flops / vec_peak if vec_peak > 0 else 0
    implied = t_ideal / t_total if t_total > 0 else 1.0

    return {
        "total_time": t_total, "t_fill": t_transfer,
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
        """硬件指纹——参数变了缓存自动失效"""
        import hashlib
        parts = [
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
        data = {"_hw_fingerprint": self._hw_fingerprint}
        for key, r in self._mem.items():
            M, N, K, Wa, Wb = key
            if r.best:
                b = r.best
                data[f"{M}x{N}x{K}x{Wa}x{Wb}"] = {
                    "gemm": [M, N, K], "wa": Wa, "wb": Wb,
                    "l1_tile": [b.M_t, b.N_t, b.K_t],
                    "l2_block": [b.M_b, b.N_b, b.K_b],
                    "spatial": [b.M_s, b.N_s],
                    "total_time_s": b.total_time,
                    "t_fill_s": b.t_fill, "t_steady_s": b.t_steady,
                    "bottleneck": b.bottleneck,
                    "implied_eff": r.implied_eff,
                    "dram_traffic": b.dram_traffic,
                    "l2_hit_rate": b.l2_hit_rate,
                    "t_compute_actual": b.t_compute_actual,
                    "t_memory_actual": b.t_memory_actual,
                    "n_steps": b.n_steps,
                }
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, hw: HwInfo, path: str | Path | None = None):
        """加载缓存（硬件指纹不匹配则跳过）"""
        if path is None:
            path = self.cache_dir / "tile_search.json"
        p = Path(path)
        if not p.exists():
            return 0
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, KeyError):
            return 0
        # 硬件指纹校验
        stored_fp = data.get("_hw_fingerprint", "")
        current_fp = self._fingerprint(hw)
        if stored_fp and stored_fp != current_fp:
            return 0  # 硬件变了 → 缓存失效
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
                    total_time=d["total_time_s"],
                    t_fill=d.get("t_fill_s", 0),
                    t_steady=d.get("t_steady_s", 0),
                    bottleneck=d.get("bottleneck", "compute"),
                    t_compute_actual=d.get("t_compute_actual", 0),
                    t_memory_actual=d.get("t_memory_actual", 0),
                    n_steps=d.get("n_steps", 0),
                    dram_traffic=d.get("dram_traffic", 0),
                    l2_hit_rate=d.get("l2_hit_rate", 0),
                )
                self._mem[(M, N, K, Wa, Wb)] = TileSearchResult(
                    gemm=(M, N, K), best=cfg,
                    implied_eff=d.get("implied_eff", 1.0))
                count += 1
            except (KeyError, IndexError):
                continue
        return count
