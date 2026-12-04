#!/usr/bin/env python3
"""tiling.py · v2 统一 tile 调度层

按真实 NPU 多层 tile 机制建模（对齐 CANN/Ascend 架构）：

    GM(DRAM) ──→ L2 Cache（硬件管理，透明）──→ L1 Buffer（软件管理，double buffer）──→ L0A/L0B ──→ Cube

关键机制：
  ① L2 是硬件 cache：命中率由 tile 访问顺序决定，不是软件显式管理
     hit  → L2 带宽（1TB/s 共享）
     miss → DRAM 带宽（HBF 600GB/s 或 LPDDR 250GB/s）+ 顺便填充 L2
  ② tile→核分配是静态的（Tiling Function 编译时确定）
     row / col / 2d 三种分配策略 → 决定哪些 tile 共享数据
  ③ 共享 tile：多核需要同一份 A 或 B 时，L2 读一次（广播/错峰命中）
  ④ 同地址串行化：多核同时读同一 GM 地址 → 硬件串行化（~15% 惩罚）
     错峰访问可避免（由调度序控制）
  ⑤ double buffer 在 L1（软件声明，BUFFER_NUM=2）

搜索空间：L1 tile × L2 block × 分配策略（row/col/2d）
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hw_model import HwInfo, MemLevel


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class TileConfig:
    """一个 tile 配置（搜索空间中的一个点）"""
    # L1 tile（计算粒度）
    M_t: int; N_t: int; K_t: int
    # L2 block（调度粒度）
    M_b: int; N_b: int
    # 分配策略（tile→核的静态映射）
    partition: str = "row"    # "row" | "col" | "2d"
    # 评估结果
    total_time: float = 0.0
    t_fill: float = 0.0
    t_steady: float = 0.0
    n_steps: int = 0
    dram_traffic: float = 0.0
    l2_hit_rate: float = 0.0  # 综合 L2 命中率
    bottleneck: str = ""       # "compute" | "L1" | "L2" | "DRAM"


@dataclass
class TileSearchResult:
    gemm: tuple[int, int, int]
    best: TileConfig | None = None
    candidates: list[TileConfig] = field(default_factory=list)
    implied_eff: float = 0.0


# ---------------------------------------------------------------------------
# 流水线评估（核心）
# ---------------------------------------------------------------------------
def _pipeline(hw: HwInfo, M: int, N: int, K: int,
              M_t: int, N_t: int, K_t: int,
              M_b: int, N_b: int, partition: str,
              Wa: float, Wb: float,
              n_cores: int, peak_per_core: float) -> TileConfig:
    """真实多层 tile 流水线评估

    GM → (L2 hardware cache) → L1 (double buffer) → Cube

    L2 是硬件 cache（透明）——命中率由访问模式决定：
    - 行主序 + 行分配：A 高复用（同行连续 tile → L2 hit）
    - 列分配：B 跨核共享（错峰 → 先到的填 L2，后到的 hit）
    """

    l1 = hw.l1
    l2 = hw.l2

    # ---- 每核参数 ----
    l1_bw = l1.per_core_bandwidth if l1 and l1.per_core_bandwidth > 0 else (
        l1.bandwidth / n_cores if l1 else 0)
    l1_cap = l1.per_core_capacity if l1 and l1.per_core_capacity > 0 else (
        l1.capacity / n_cores if l1 else 0)

    # ---- L2 cache 参数（硬件管理，共享）----
    l2_bw = l2.bandwidth if l2 else 0
    l2_cap = l2.capacity if l2 else 0

    # ---- DRAM 参数 ----
    lpddr = hw.activations_level   # A（激活）→ LPDDR
    hbf = hw.weights_level         # B（权重）→ HBF
    lpddr_bw = lpddr.bandwidth if lpddr else 0
    hbf_bw = hbf.bandwidth if hbf else 0

    # ======== ① tile→核分配（静态）========
    n_tiles_m = max(1, (M + M_t - 1) // M_t)
    n_tiles_n = max(1, (N + N_t - 1) // N_t)
    n_out_tiles = n_tiles_m * n_tiles_n

    if partition == "row":
        # 核 i 处理行段 [i*r, (i+1)*r) 的所有列
        rows_per_core = max(1, n_tiles_m // n_cores)
        tiles_per_core = rows_per_core * n_tiles_n
        # A：核内同行复用（高命中率）
        # B：跨核可能共享（不同核处理不同行但相同列）
    elif partition == "col":
        # 核 i 处理列段 [i*c, (i+1)*c) 的所有行
        cols_per_core = max(1, n_tiles_n // n_cores)
        tiles_per_core = cols_per_core * n_tiles_m
        # A：跨核共享（不同核处理不同列但相同行）
        # B：核内同列复用（高命中率）
    else:  # "2d"
        # 2D 分块，核 i 处理子块
        side = max(1, int((n_cores) ** 0.5))
        rows_per_core = max(1, n_tiles_m // side)
        cols_per_core = max(1, n_tiles_n // max(1, n_cores // side))
        tiles_per_core = rows_per_core * cols_per_core

    # K 累加步数
    k_steps = max(1, (K + K_t - 1) // K_t)

    # ======== ② 计算：每 tile 的计算时间 ========
    tile_macs = 2.0 * M_t * N_t * K_t
    arr_m, arr_n, arr_k = hw.tensor_size
    arr_macs_per_cycle = 2.0 * arr_m * arr_n * arr_k
    freq = peak_per_core / arr_macs_per_cycle if arr_macs_per_cycle > 0 else 0
    cycles = tile_macs / arr_macs_per_cycle if arr_macs_per_cycle > 0 else 0
    t_compute_tile = cycles / freq if freq > 0 else float("inf")
    # wave 量化
    util_m = ((min(M_t, M) + arr_m - 1) // arr_m * arr_m) / max(min(M_t, M), 1)
    util_n = ((min(N_t, N) + arr_n - 1) // arr_n * arr_n) / max(min(N_t, N), 1)
    t_compute_tile /= max(util_m * util_n, 0.01)

    # ======== ③ L2 命中率（由调度序和容量决定）========
    a_tile = M_t * K_t * Wa    # A tile 字节数
    b_tile = K_t * N_t * Wb    # B tile 字节数
    tile_bytes_for_l1 = a_tile + b_tile  # L2→L1 每 K 步搬运量

    if partition == "row":
        # A：核内同行连续处理 → 第 2 个 tile 起 L2 hit
        # 命中率 ≈ 1 - 1/(同行 tile 数)
        tiles_per_row = min(n_tiles_n, max(1, N_b // N_t))
        a_hit = max(0.0, 1.0 - 1.0 / tiles_per_row) if tiles_per_row > 1 else 0.0
        # B：跨核同列 → 错峰访问（先到的填 L2，后到的 hit）
        # 但受 L2 容量约束：B 的多个列块要同时在 L2 里
        b_working_set = N_b * K_t * Wb  # 当前 block 的 B 数据量
        if b_working_set <= l2_cap * 0.8:  # 留 20% 余量
            # 核 0 先读 B[:, 0] → 填 L2；核 1 后读同列 → hit
            # 但不同核处理不同行，读 B 的时机不同 → 部分错峰
            b_hit = 0.5  # 保守估计：约一半跨核 B 访问命中
        else:
            b_hit = 0.1  # L2 容量不够 → 频繁淘汰 → 低命中
    elif partition == "col":
        # 对称：B 核内高命中，A 跨核部分命中
        tiles_per_col = min(n_tiles_m, max(1, M_b // M_t))
        b_hit = max(0.0, 1.0 - 1.0 / tiles_per_col) if tiles_per_col > 1 else 0.0
        a_working_set = M_b * K_t * Wa
        if a_working_set <= l2_cap * 0.8:
            a_hit = 0.5
        else:
            a_hit = 0.1
    else:  # "2d"
        a_hit = 0.3
        b_hit = 0.3

    # ======== ④ L2 流量（考虑广播/共享）========
    # 共享 tile：多核需要同一份 → L2 读一次（广播），不是 n_cores 次
    if partition == "row":
        # A tile：核内串行复用（不需要广播，错峰 L2 hit）
        a_l2_reads = n_cores * a_tile  # 每核各读一遍（错峰，hit 后快）
        # B tile：跨核共享（同列）→ L2 只从 DRAM 读一次
        b_l2_reads = b_tile  # 读一次，后续核 hit L2
    elif partition == "col":
        a_l2_reads = a_tile  # A 跨核共享 → 读一次
        b_l2_reads = n_cores * b_tile  # B 核内各读
    else:
        a_l2_reads = n_cores * a_tile * 0.5
        b_l2_reads = n_cores * b_tile * 0.5

    # ======== ⑤ 有效搬运时间（矩阵级别，不是 tile 级别）========
    # A：每核读一次自己分配到的行段（不是每个 tile 重读）
    if partition == "row":
        a_dram_per_core = (M / n_cores) * K * Wa       # A 行段，读一次
    elif partition == "col":
        a_dram_per_core = M * K * Wa                     # A 全矩阵（跨核共享）
    else:
        a_dram_per_core = (M / n_cores) * K * Wa

    # B：如果放得下 L2 → 全局只读一次（后续核 L2 hit）
    #     放不下 → 需要重读（每次 L2 淘汰后 miss）
    b_total = K * N * Wb
    if b_total <= l2_cap:
        b_dram_read_count = 1.0                           # B 全局读一次
        b_dram_per_core = b_total / n_cores               # 均摊到核
    else:
        # B 放不下 → 每个 L2 block 切换都要重读
        b_blocks = b_total / l2_cap
        b_dram_read_count = b_blocks
        b_dram_per_core = b_total * b_blocks / n_cores    # 均摊

    # A 从 LPDDR，B 从 HBF（并行读取不同介质）
    t_dram_a = a_dram_per_core / lpddr_bw if lpddr_bw > 0 else 0
    t_dram_b = b_dram_per_core / hbf_bw if hbf_bw > 0 else 0
    t_dram_total = max(t_dram_a, t_dram_b)  # 并行，取慢者

    # L2 → L1 搬运（每 tile，假设 L2 hit——矩阵级别的 miss 已在 DRAM 部分处理）
    # L2 带宽：约半数核同时在读（另一半在算）
    l2_bw_effective = min(l2_bw / max(1, n_cores // 2), l1_bw)
    t_l2_read_per_tile = tile_bytes_for_l1 / l2_bw_effective if l2_bw_effective > 0 else 0

    # 同地址串行化（保守 5% 惩罚）
    t_dram_total *= 1.05

    # 每 tile 的搬运 = L2 读（DRAM 部分在 block 级别处理）
    t_transfer = t_l2_read_per_tile

    # ======== ⑥ 每步时间（double buffer 重叠）========
    t_per_tile = max(t_compute_tile, t_l2_read_per_tile)

    # ======== ⑦ 总时间：max(计算管线, DRAM 流量) ========
    n_tiles_in_block = max(1, (M_b // M_t) * (N_b // N_t))
    n_blocks = max(1, n_out_tiles // n_tiles_in_block)
    total_tiles = n_out_tiles
    t_pipeline = (total_tiles / n_cores) * k_steps * t_per_tile

    # DRAM 总时间 = 矩阵级别的 A/B 读取
    t_dram_total = max(a_dram_per_core / lpddr_bw if lpddr_bw > 0 else 0,
                       b_dram_per_core / hbf_bw if hbf_bw > 0 else 0) * 1.05

    # 总时间 = 填充 + max(管线, DRAM)
    t_fill = t_l2_read_per_tile + max(a_dram_per_core / lpddr_bw if lpddr_bw > 0 else 0,
                                       b_dram_per_core / hbf_bw if hbf_bw > 0 else 0) / n_blocks
    t_total = t_fill + max(t_pipeline, t_dram_total)

    # ======== ⑨ 瓶颈 ========
    if t_pipeline >= t_dram_total:
        if t_compute_tile > t_l2_read_per_tile:
            bottleneck = "compute"
        elif l2_bw_effective < l1_bw:
            bottleneck = "L2"
        else:
            bottleneck = "L1"
    else:
        bottleneck = "DRAM"

    # 综合命中率（B 的命中率主要由 L2 容量决定）
    b_l2_hit = min(1.0, l2_cap / b_total) if b_total > 0 else 1.0
    total_hit = (a_hit * 0.5 + b_l2_hit * 0.5)  # 简化：A 和 B 各占一半

    return TileConfig(
        M_t=M_t, N_t=N_t, K_t=K_t, M_b=M_b, N_b=N_b,
        partition=partition,
        total_time=t_total, t_fill=t_fill, t_steady=t_per_tile,
        n_steps=int(total_tiles * k_steps),
        dram_traffic=a_dram_per_core * n_cores + b_total * b_dram_read_count,
        l2_hit_rate=total_hit,
        bottleneck=bottleneck,
    )


# ---------------------------------------------------------------------------
# 搜索
# ---------------------------------------------------------------------------
def search_tiling(hw: HwInfo, M: int, N: int, K: int,
                  Wa: float = 2.0, Wb: float = 2.0) -> TileSearchResult:
    """搜索最优 tile 配置（L1 tile × L2 block × 分配策略）"""
    l1 = hw.l1
    l2 = hw.l2
    arr_m, arr_n, arr_k = hw.tensor_size
    n_cores = hw.npu_core_count

    peak_key = "fp8_e4m3" if Wb <= 1.0 else "bf16"
    peak_per_core = hw.tensor_peak_per_core.get(peak_key, 0.0)
    if peak_per_core <= 0:
        peak_per_core = hw.tensor_peak.get(peak_key, 0.0) / n_cores

    l1_cap = l1.per_core_capacity if l1 and l1.per_core_capacity > 0 else (
        l1.capacity / n_cores if l1 else 0)

    if l1_cap <= 0:
        return _ideal_result(M, N, K, hw, Wb)

    l1_tiles = _gen_l1_tiles(M, N, K, arr_m, arr_n, arr_k, l1_cap, Wa)
    l2_cap = (l2.capacity if l2 else 0)  # L2 容量（硬件 cache，不用减半）

    results: list[TileConfig] = []
    for (M_t, N_t, K_t) in l1_tiles:
        l2_blocks = _gen_l2_blocks(M, N, K, M_t, N_t, l2_cap, Wa)
        for (M_b, N_b) in l2_blocks:
            for partition in ("row", "col"):
                cfg = _pipeline(hw, M, N, K, M_t, N_t, K_t, M_b, N_b,
                                partition, Wa, Wb, n_cores, peak_per_core)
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
# 向量算子的流水线（同一结构：GM → L2 cache → L1 → vector）
# ---------------------------------------------------------------------------
def vector_tile(hw: HwInfo, n_elements: int, flops_per_element: float,
                bytes_per_element: float, n_cores: int) -> dict:
    """向量算子的流水线：GM → (L2 cache) → L1 (double buffer) → vector unit"""
    l1 = hw.l1
    l2 = hw.l2
    lpddr = hw.activations_level

    l1_bw = l1.per_core_bandwidth if l1 and l1.per_core_bandwidth > 0 else (
        l1.bandwidth / n_cores if l1 else 0)
    l2_bw = l2.bandwidth if l2 else 0
    l2_cap = l2.capacity if l2 else 0
    lpddr_bw = lpddr.bandwidth if lpddr else 0

    vec_peak = hw.vector_peak_per_core.get("bf16", 0.0)
    if vec_peak <= 0:
        vec_peak = hw.vector_peak.get("bf16", 0.0) / n_cores

    per_core_elements = n_elements / max(n_cores, 1)
    per_core_flops = per_core_elements * flops_per_element
    per_core_bytes = per_core_elements * bytes_per_element

    # L2 命中率：向量数据通常一次性流过 → 低命中率
    # 但如果 working set 小（< L2 容量）→ 可能全命中
    working_set = per_core_bytes
    if working_set <= l2_cap * 0.8:
        l2_hit = 0.8  # 小数据集 → 高命中
    else:
        l2_hit = 0.1  # 流式大数据 → 低命中

    # 计算
    t_compute = per_core_flops / vec_peak if vec_peak > 0 else 0.0

    # 搬运：hit 部分 → L2 带宽；miss 部分 → LPDDR 带宽
    hit_bytes = per_core_bytes * l2_hit
    miss_bytes = per_core_bytes * (1 - l2_hit)
    t_l2 = hit_bytes / (l2_bw / n_cores) if l2_bw > 0 else 0
    t_dram = miss_bytes / lpddr_bw if lpddr_bw > 0 else 0
    t_transfer = max(t_l2, t_dram)  # hit 和 miss 并行服务

    # double buffer
    t_total = t_transfer + max(t_compute, t_transfer)

    # 瓶颈
    if t_compute > t_transfer:
        bottleneck = "compute"
    elif t_dram > t_l2:
        bottleneck = "DRAM"
    else:
        bottleneck = "L2"

    t_ideal = per_core_flops / vec_peak if vec_peak > 0 else 0.0
    implied = t_ideal / t_total if t_total > 0 else 1.0

    return {
        "total_time": t_total, "t_fill": t_transfer,
        "t_steady": max(t_compute, t_transfer),
        "t_compute": t_compute, "t_transfer": t_transfer,
        "l2_hit_rate": l2_hit,
        "bottleneck": bottleneck, "implied_eff": implied,
    }


# ---------------------------------------------------------------------------
# 候选生成
# ---------------------------------------------------------------------------
def _gen_l1_tiles(M: int, N: int, K: int,
                  arr_m: int, arr_n: int, arr_k: int,
                  l1_capacity: float, Wa: float) -> list[tuple[int, int, int]]:
    tiles = []
    for m_mult in range(1, 17):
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
                a_bytes = M_t * K_t * Wa
                b_bytes = K_t * N_t * Wa
                c_bytes = M_t * N_t * Wa
                if a_bytes + b_bytes + c_bytes > l1_capacity:
                    continue
                tiles.append((M_t, N_t, K_t))
                if K_t >= K:
                    break
            if N_t >= N:
                break
        if M_t >= M:
            break
    return list(dict.fromkeys(tiles))


def _gen_l2_blocks(M: int, N: int, K: int,
                   M_t: int, N_t: int,
                   l2_capacity: float, Wa: float) -> list[tuple[int, int]]:
    if l2_capacity <= 0:
        return [(M, N)]
    blocks = []
    for m_mult in [1, 2, 4, 8, 16, 32, 64]:
        M_b = M_t * m_mult
        if M_b > M:
            M_b = M
        for n_mult in [1, 2, 4, 8, 16, 32, 64]:
            N_b = N_t * n_mult
            if N_b > N:
                N_b = N
            # L2 是硬件 cache，不用减半（不是 double buffer 的 staging）
            a_bytes = M_b * K * Wa
            b_bytes = K * N_b * Wa
            if a_bytes + b_bytes <= l2_capacity:
                blocks.append((M_b, N_b))
            if N_b >= N:
                break
        if M_b >= M:
            break
    if not blocks:
        blocks = [(M_t, N_t)]
    return list(dict.fromkeys(blocks))


# ---------------------------------------------------------------------------
# 退化
# ---------------------------------------------------------------------------
def _ideal_result(M: int, N: int, K: int, hw: HwInfo,
                  Wb: float = 2.0) -> TileSearchResult:
    total_macs = 2.0 * M * N * K
    peak_key = "fp8_e4m3" if Wb <= 1.0 else "bf16"
    peak = hw.tensor_peak.get(peak_key, 0.0) * hw.npu_core_count
    t = total_macs / peak if peak > 0 else 0.0
    cfg = TileConfig(M_t=min(M, 16), N_t=min(N, 16), K_t=min(K, 8),
                     M_b=M, N_b=N, partition="row",
                     total_time=t, t_fill=0, t_steady=t,
                     n_steps=1, dram_traffic=0, l2_hit_rate=0,
                     bottleneck="compute")
    return TileSearchResult(gemm=(M, N, K), best=cfg,
                            candidates=[cfg], implied_eff=1.0)


# ---------------------------------------------------------------------------
# 缓存层
# ---------------------------------------------------------------------------
class TileCache:
    def __init__(self, cache_dir: str | Path = "artifacts/tile"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[tuple, TileSearchResult] = {}

    def get_or_search(self, hw: HwInfo, M: int, N: int, K: int,
                      word_bytes: float = 2.0) -> TileSearchResult:
        key = (M, N, K)
        if key in self._mem:
            return self._mem[key]
        result = search_tiling(hw, M, N, K, Wa=word_bytes, Wb=word_bytes)
        self._mem[key] = result
        return result

    def save(self, path: str | Path | None = None):
        if path is None:
            path = self.cache_dir / "tile_search.json"
        data = {}
        for (M, N, K), r in self._mem.items():
            if r.best:
                data[f"{M}x{N}x{K}"] = {
                    "gemm": [M, N, K],
                    "l1_tile": [r.best.M_t, r.best.N_t, r.best.K_t],
                    "l2_block": [r.best.M_b, r.best.N_b],
                    "partition": r.best.partition,
                    "total_time_s": r.best.total_time,
                    "l2_hit_rate": r.best.l2_hit_rate,
                    "bottleneck": r.best.bottleneck,
                    "implied_eff": r.implied_eff,
                }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def load(self, path: str | Path | None = None):
        if path is None:
            path = self.cache_dir / "tile_search.json"
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text())
        for key, d in data.items():
            M, N, K = d["gemm"]
            cfg = TileConfig(
                M_t=d["l1_tile"][0], N_t=d["l1_tile"][1], K_t=d["l1_tile"][2],
                M_b=d["l2_block"][0], N_b=d["l2_block"][1],
                partition=d.get("partition", "row"),
                total_time=d["total_time_s"],
                l2_hit_rate=d.get("l2_hit_rate", 0),
                bottleneck=d.get("bottleneck", "compute"),
            )
            self._mem[(M, N, K)] = TileSearchResult(
                gemm=(M, N, K), best=cfg,
                implied_eff=d.get("implied_eff", 1.0))
