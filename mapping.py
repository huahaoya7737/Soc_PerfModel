#!/usr/bin/env python3
"""mapping.py · Timeloop 式 mapping 表示与逐层 delta 分析（GEMM 特化）

三层递进的第 3 层：不靠手推每种循环顺序的流量公式，而是把调度表示成
loop nest，用点集差（delta）逐层推导每个数据空间的流量。

== 表示（对应 Timeloop 的 loop nest + storage tiling boundaries）==

每核 loop nest（外 → 内），层级 = 数据搬运的边界：

    l3 块级 : m_B (M_pc/M_b) , n_B (N_pc/N_b)   ← 顺序固定 m 外 n 内
    l2 tile 级 : 按 order 排列的 (m_b, n_b, k)   ← 搜索维度（permutation）
    l1/MAC 级 : (M_t, N_t, K_t)                  ← 一步 = 一个 tile GEMM

层级 tile（Timeloop 语义：level X 的 tile = X 自己的循环 + 更深循环的投影）：

    L1 tile : A=(M_t,K_t)  B=(K_t,N_t)  C=(M_t,N_t)
    L2 tile : A=(M_b,K)    B=(K,N_b)     C=(M_b,N_b)

数据空间与互联（bypass 掩码 = 用户规定的拓扑）：

    A (m,k) : LPDDR → L1 直达（bypass L2；LPDDR 带 on-die cache）
    B (k,n) : HBF → L2 → L1
    C (m,n) : L1 ↔ LPDDR（bypass L2）
    spatial : L2 层 16 核分 (M,N)（sharding 已做完 TP，这里单卡视角）

== delta 语义（Timeloop tile analysis 的核心）==

循环 ℓ 推进 → 其内侧循环全部重置 → 各数据空间在每层的点集（坐标块盒）跳变；
点集差（delta）= 必须从父级搬入的增量；点集不变 = 驻留（零流量）。

    · C 驻留 L1  ⟺ k 循环是 l2 层最内侧（K-inner，输出驻留 OS dataflow）
    · A 驻留 L1  ⟺ n 循环是 l2 层最内侧（A 跨 n 复用，k 复位不再发生）
    · B tile 驻留 ⟺ m 循环是 l2 层最内侧（B 跨 m 复用，盒不变零流量）
    · B 条带驻留 ⟺ m 在 k 内侧（kmn）且 K_t×N_b 条带放得下 L1（容量条件）
    · B 整块驻留 ⟺ 每核 B 切片放得下 L1（小矩阵，容量条件）

== 两条等价路径 ==

    1) operand_plan() : 闭式乘数表（快——搜索用），从 delta 语义手推
    2) simulate()     : 全模拟（慢——验证用），真实迭代 nest、逐点集做差
    cross_validate() 断言两者逐字节相等（GEMM 分离维度下精确成立）。

容量类驻留（条带/整块/L2 驻留）以旗标传入两边——容量判定只有一处
（operand_plan 内部），模拟器与闭式用同一组旗标，验证的是 delta 机制本身。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
# 数据空间 → 维度（GEMM: C[M,N] += A[M,K] · B[K,N]）
DATA_DIMS = {"A": "mk", "B": "kn", "C": "mn"}

# l2 层 tile 循环的排列（搜索维度）。六种全排列中 nmk 与 mnk 计数相同
# （A×Q / B×P / C 驻留完全一致），不重复搜索，保留 5 种代表：
#   mnk : K 最内   —— C 驻留 L1（输出驻留 OS，知乎文章的 K-inner）
#   mkn : K 居中   —— A 驻留（n 最内；文章的 K-middle/MKN）
#   nkm : K 居中   —— B tile 驻留（m 最内；文章的 NKM）
#   kmn : K 最外   —— A 驻留 + B 条带驻留（容量条件；文章的 KMN）
#   knm : K 最外   —— B tile 驻留（m 最内；文章的 KNM）
ORDERS = ("mnk", "mkn", "nkm", "kmn", "knm")

ORDER_DESC = {
    "mnk": "K-inner·C驻留",
    "mkn": "K-middle·A驻留",
    "nkm": "K-middle·B驻留",
    "kmn": "K-outer·A+B条带",
    "knm": "K-outer·B驻留",
}


# ---------------------------------------------------------------------------
# 闭式乘数（快路径——tiling.py 的搜索消费）
# ---------------------------------------------------------------------------
@dataclass
class OperandPlan:
    """一种循环顺序下三个数据空间的搬运乘数（每核）

    a_mult / b_mult : A / B 进入 L1 的读取倍数（1 = 每字节只过一次）
    c_in_mult       : C 部分和读回倍数（K-inner = 0，其余 = R-1）
    c_out_mult      : C 写出倍数（K-inner = 1，其余 = R）
    b_l1_ws         : B 的 L1 工作集（字节）—— tile / 条带 / 整块
    b_fits_l1 / strip_retention : 容量旗标（报告与模拟器共用）
    n_steps         : 每核 tile-GEMM 步数 = mb·nb·kk·mB·nB（报告用）
    """
    order: str
    a_mult: int
    b_mult: int
    c_in_mult: int
    c_out_mult: int
    b_l1_ws: int
    b_fits_l1: bool = False
    strip_retention: bool = False
    n_steps: int = 0


def operand_plan(order, M_pc, N_pc, K, M_t, N_t, K_t, M_b, N_b,
                 a_tile_b=0.0, c_tile_b=0.0, l1_budget_b=0.0, Wb=1,
                 force_b_fits=None, force_strip=None) -> OperandPlan:
    """按循环顺序返回每核的搬运乘数（闭式，从 delta 语义手推）

    两层级结构的约束：l3 块循环 (m_B, n_B) 永远在 l2 tile 循环外侧。
    核心判据是【元素使用的连续性】——点集盒驻留的 run 结构：

      A 的元素在单个 n_B 块内跨 n_b 扫使用：
        块内 run 数 = 1（使用相邻：n_b 最内 mkn/kmn；或插入循环退化）
                      否则 = nb（被 m_b 扫 / k 扫打断）
        跨 n_B 块界：n_B 复位 m_b/k——移动 ⟺ mb>1 或 kk>1
                      中断 → 总 run = 块内 run × nB；不中断 → 块内 run
        全退化（mb=kk=1）→ ×1；仅块界中断 → ×nB（N_b=N_pc → ×1，A 驻留）
        块内也打断 → ×Q = nb·nB
      B 的元素在单个 m_B 块内跨 m_b 扫使用，对称（m↔n、A↔B）：
        尾 'm'（nkm/knm）块内相邻；kmn 条带驻留（或 nb=1）块内相邻；
        mnk/mkn 块内 run = mb（kk=1 且 nb=1 时退化相邻）
        跨 m_B 块界：m_B 复位 n_b/k——中断 ⟺ nb>1 或 kk>1
      C 的部分和往返 ⟺ k 内侧存在迭代数>1 的 m/n 循环（C 盒被逐出）
      （所有顺序：每核 B 切片整体放得下 L1 → B×1）
    """
    mb = max(1, math.ceil(M_b / M_t))
    nb = max(1, math.ceil(N_b / N_t))
    mB = max(1, math.ceil(M_pc / M_b))
    nB = max(1, math.ceil(N_pc / N_b))
    kk = max(1, math.ceil(K / K_t))
    Q = nb * nB          # = ceil(N_pc/N_t)
    P = mb * mB          # = ceil(M_pc/M_t)
    R = kk

    # ---- A：块内 run 数 + 跨块界中断 ----
    if order.endswith("n"):                 # mkn / kmn：n_b 最内，使用相邻
        a_within = 1
    elif order == "mnk":                    # 使用间隔 = k 扫
        a_within = 1 if kk == 1 else nb
    elif order == "knm":                    # 使用间隔 = m_b 扫
        a_within = 1 if mb == 1 else nb
    else:                                   # nkm：间隔 = m_b 扫 + k 回卷
        a_within = 1 if (mb == 1 and kk == 1) else nb
    a_boundary = (mb > 1 or kk > 1)         # n_B 复位 m_b/k 是否移动
    a_mult = a_within * nB if a_boundary else a_within

    # ---- C：k 内侧存在迭代数>1 的 m/n 循环 → 部分和被逐出往返 ----
    inner = order[order.index("k") + 1:]
    c_round = ("m" in inner and mb > 1) or ("n" in inner and nb > 1)
    c_in_mult, c_out_mult = (R - 1, R) if c_round else (0, 1)

    b_tile_b = K_t * N_t * Wb
    b_core_b = K * N_pc * Wb

    # 容量旗标（可被 force 覆盖——交叉验证时两边传同一组）
    b_fits = (force_b_fits if force_b_fits is not None
              else b_core_b + a_tile_b + c_tile_b <= l1_budget_b)
    strip_ok = None
    if order == "kmn":
        strip_b = K_t * N_b * Wb
        strip_ok = (force_strip if force_strip is not None
                    else strip_b + a_tile_b + c_tile_b <= l1_budget_b)

    # ---- B：块内 run 数 + 跨块界中断 ----
    if order.endswith("m"):                 # nkm / knm：m_b 最内，使用相邻
        b_within = 1
    elif order == "kmn":                    # 条带驻留（或 nb=1）→ 块内相邻
        b_within = 1 if (strip_ok or nb == 1) else mb
    else:                                   # mnk / mkn：间隔 = k 扫 / n_b 扫
        b_within = 1 if (kk == 1 and nb == 1) else mb
    # m_B 回卷经过其他 n_B 块（B 盒含 n 坐标）或 n_b/k 复位移动 → 中断
    b_boundary = (nB > 1 or nb > 1 or kk > 1)
    b_mult = 1 if b_fits else (b_within * mB if b_boundary else b_within)

    # B 的 L1 工作集（容量报告用）
    if b_fits:
        b_l1_ws, strip = b_core_b, True
    elif order == "kmn" and strip_ok:
        b_l1_ws, strip = K_t * N_b * Wb, True
    else:
        b_l1_ws, strip = b_tile_b, False

    return OperandPlan(order, a_mult, b_mult, c_in_mult, c_out_mult,
                       int(b_l1_ws), b_fits, strip,
                       n_steps=mb * nb * kk * mB * nB)


def b_l2_reads(M_pc, N_pc, M_b, N_b, b_l2_retention=False) -> int:
    """B 的 HBF→L2 读取次数（每核条带需求口径）

    B 条带（K×N_b）驻留 L2（本拓扑下 L2 只存 B——A/C 直达，不逐出条带）：
      n_B 单块（N_b=N_pc）→ 条带永不变 → 1 次
      n_B 多块 → 每 m_B 块界的 n_B 回卷使条带被逐出重取 → ceil(M_pc/M_b) 次
      b_l2_retention（整卡 B ≤ L2/2，全程驻留）→ 1 次
    """
    nB = max(1, math.ceil(N_pc / N_b))
    if b_l2_retention or nB == 1:
        return 1
    return max(1, math.ceil(M_pc / M_b))


# ---------------------------------------------------------------------------
# 全模拟 delta（慢路径——交叉验证用，Timeloop tile analysis 的忠实实现）
# ---------------------------------------------------------------------------
def simulate(order, M_pc, N_pc, K, M_t, N_t, K_t, M_b, N_b,
             b_fits_l1=False, strip_retention=False, b_l2_retention=False):
    """逐 tile 迭代真实 loop nest，维护各数据空间的点集（坐标块盒）。

    每步转移（odometer 推进一个循环，内侧全部复位）→ 重算点集 →
    盒跳变 = 点集差非空 = 从父级搬入增量。返回每核元素数 dict：
      A_l1 / B_l1 : 跨过 LPDDR→L1 / L2→L1 边界
      B_l2         : 跨过 HBF→L2 边界（每核条带需求）
      C_in / C_out : L1↔LPDDR 部分和往返
    驻留（容量）以旗标实现，与 operand_plan 的判定一致：
      b_fits_l1      : 每核 B 切片整体驻留 L1 → 盒重访不重取
      strip_retention(kmn) : K_t×N_b 条带驻留 → k 窗口内盒重访不重取
      b_l2_retention : B 全程驻留 L2 → 条带不因 m_B 复位重取
    无旗标时 = Timeloop 保守语义：L1/L2 只持当前盒/当前条带。
    """
    mB = max(1, math.ceil(M_pc / M_b))
    nB = max(1, math.ceil(N_pc / N_b))
    mb = max(1, math.ceil(M_b / M_t))
    nb = max(1, math.ceil(N_b / N_t))
    kk = max(1, math.ceil(K / K_t))

    # nest（外 → 内）：l3 (m_B, n_B) 固定 m 外 n 内；l2 按 order 排列
    l2_map = {"m": ("m_b", mb), "n": ("n_b", nb), "k": ("k", kk)}
    nest = [("m_B", mB), ("n_B", nB)] + [l2_map[c] for c in order]

    a_tile = M_t * K_t            # A 点集盒体积（元素）
    b_tile = K_t * N_t
    c_tile = M_t * N_t
    strip = K * N_b               # B 的 L2 条带

    vol = {"A_l1": 0, "B_l1": 0, "B_l2": 0, "C_in": 0, "C_out": 0, "steps": 0}

    # 点集盒：各数据空间当前坐标块（按投影维度取块起点）
    def boxes(idx):
        m_lo = idx["m_B"] * M_b + idx["m_b"] * M_t
        n_lo = idx["n_B"] * N_b + idx["n_b"] * N_t
        k_lo = idx["k"] * K_t
        return {"A": (m_lo, k_lo), "B": (k_lo, n_lo), "C": (m_lo, n_lo)}

    def c_window(idx):
        return (idx["m_B"], idx["m_b"], idx["n_B"], idx["n_b"])

    loaded_b: set = set()         # L1 驻留的 B 盒 key 集合
    loaded_strip: set = set()     # L2 驻留的条带 key（n_B）
    visited: dict = {}            # C 窗口 → 访问次数
    state = {"prev": None, "prev_c": None, "prev_sk": None, "prev_sid": None}

    def do_step(idx):
        b = boxes(idx)
        cwin = c_window(idx)
        sk = idx["n_B"]
        sid = (idx["k"], idx["n_B"])   # B 条带驻留的作用域（k 窗口 × n_B 块）
        vol["steps"] += 1

        if state["prev"] is None:
            # 初始填充：首 tile + 首条带（compulsory）
            vol["A_l1"] += a_tile
            vol["B_l1"] += b_tile
            vol["B_l2"] += strip
            loaded_b.add(b["B"])
            loaded_strip.add(sk)
            visited[cwin] = 1
        else:
            pb = state["prev"]
            # A：盒跳变 → 从 LPDDR 搬入（A 条带放不下 L1，无驻留旗标）
            if b["A"] != pb["A"]:
                vol["A_l1"] += a_tile
            # B：盒跳变且未驻留 → 从 L2 搬入
            if b["B"] != pb["B"]:
                key = b["B"]
                # 条带驻留作用域切换（k 窗口或 n_B 块变化）→ 旧条带逐出
                if strip_retention and not b_fits_l1 and sid != state["prev_sid"]:
                    loaded_b.clear()
                if key not in loaded_b:
                    vol["B_l1"] += b_tile
                    loaded_b.add(key)
                if not b_fits_l1 and not strip_retention:
                    loaded_b.clear()      # 无驻留：只持当前盒
                    loaded_b.add(key)
            # C：窗口跳变 → 旧窗口写出 + 新窗口重访则读回
            if cwin != state["prev_c"]:
                vol["C_out"] += c_tile
                if visited.get(cwin, 0) > 0:
                    vol["C_in"] += c_tile
                visited[cwin] = visited.get(cwin, 0) + 1
            # B 的 L2 条带：n_B 跳变（含 m_B 复位）且未驻留 → 从 HBF 搬入
            if sk != state["prev_sk"]:
                if sk not in loaded_strip:
                    vol["B_l2"] += strip
                if b_l2_retention:
                    loaded_strip.add(sk)                   # 全程驻留
                else:
                    loaded_strip.clear()
                    loaded_strip.add(sk)                   # 只持当前条带

        state["prev"] = b
        state["prev_c"] = cwin
        state["prev_sk"] = sk
        state["prev_sid"] = sid

    # odometer：最内层 +1，溢出进位（进位层 = 真正推进者，内侧全复位）
    total = 1
    for _, n in nest:
        total *= n
    idx = {nm: 0 for nm, _ in nest}
    for _ in range(total):
        do_step(idx)
        i = len(nest) - 1
        while i >= 0:
            name, bound = nest[i]
            idx[name] += 1
            if idx[name] < bound:
                break
            idx[name] = 0
            i -= 1
        if i < 0:
            break  # 全部遍历完

    vol["C_out"] += c_tile  # 末窗口最终写出
    return vol


# ---------------------------------------------------------------------------
# 交叉验证：闭式 vs 全模拟（必须逐字节相等）
# ---------------------------------------------------------------------------
def cross_validate(shapes=None, verbose=True):
    """闭式乘数 vs 全模拟 delta —— 分离维度 GEMM 下两者精确一致。

    shapes: [(M_pc, N_pc, K, M_t, N_t, K_t, M_b, N_b), ...]
    返回失败列表（空 = 全部通过）。
    """
    shapes = shapes or [
        (64, 48, 32, 16, 16, 8, 32, 16),
        (96, 64, 64, 32, 16, 16, 32, 32),
        (48, 96, 128, 16, 32, 32, 48, 32),
        (128, 32, 96, 32, 16, 8, 64, 16),
        (64, 64, 64, 16, 16, 16, 64, 64),
        (256, 128, 512, 64, 32, 32, 128, 64),
        # 退化形状：mb=1（M_b=M_t）、nb=1（N_b=N_t）、kk=1（K_t=K）
        (96, 64, 64, 32, 16, 16, 32, 64),    # nb=1
        (96, 64, 64, 32, 16, 16, 96, 32),    # mb=1（mB 单块）
        (64, 48, 32, 16, 16, 32, 32, 16),    # kk=1
        (64, 48, 32, 16, 16, 32, 16, 16),    # kk=1 且 mb=nb=1
        (128, 96, 64, 32, 32, 16, 32, 96),   # mb=1 且 nb=1
    ]
    fails = []
    n_case = 0
    for (M, N, K, Mt, Nt, Kt, Mb, Nb) in shapes:
        a_core, b_core, c_core = M * K, K * N, M * N
        for order in ORDERS:
            for b_fits in (False, True):
                for strip_ret in ((False, True) if order == "kmn" else (False,)):
                    for b_l2_ret in (False, True):
                        n_case += 1
                        plan = operand_plan(order, M, N, K, Mt, Nt, Kt, Mb, Nb,
                                            force_b_fits=b_fits,
                                            force_strip=strip_ret)
                        sim = simulate(order, M, N, K, Mt, Nt, Kt, Mb, Nb,
                                       b_fits_l1=b_fits,
                                       strip_retention=strip_ret,
                                       b_l2_retention=b_l2_ret)
                        reads = b_l2_reads(M, N, Mb, Nb, b_l2_ret)
                        expect = {
                            "A_l1": a_core * plan.a_mult,
                            "B_l1": b_core * plan.b_mult,
                            "C_in": c_core * plan.c_in_mult,
                            "C_out": c_core * plan.c_out_mult,
                            "B_l2": b_core * reads,
                        }
                        for k_chk, v_exp in expect.items():
                            if v_exp != sim[k_chk]:
                                fails.append(
                                    f"{order} shape=({M},{N},{K},{Mt},{Nt},{Kt},{Mb},{Nb}) "
                                    f"flags=(fits={b_fits},strip={strip_ret},l2={b_l2_ret}) "
                                    f"{k_chk}: 闭式={v_exp} 模拟={sim[k_chk]}")
    if verbose:
        if fails:
            print(f"cross_validate: FAIL {len(fails)}/{n_case}")
            for f in fails[:20]:
                print("  " + f)
        else:
            print(f"cross_validate: {n_case} 组全部通过（闭式 == 全模拟 delta）")
    return fails


if __name__ == "__main__":
    raise SystemExit(1 if cross_validate() else 0)
