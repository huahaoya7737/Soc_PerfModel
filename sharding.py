#!/usr/bin/env python3
"""sharding.py · 并行切分策略层

**切分是部署策略，不是算子物理**——算子公式（ops/）产出全量形状，
本层按 runtime 的 (tp, dp, ep) 把每个算子实例切成**单卡视角**。
换并行策略只改这一层，不动算子公式。

并行布局（AllReduceEP，对齐 HuggingFace PR #51478 / vLLM glm4_moe）：
  - TP（注意力 + dense FFN）：
    · COL：输出维 ÷ tp（q/kv 投影、gate_up、词表投影）
    · ROW：输入维 ÷ tp（down 投影，输出全量=部分和）
    · HEADS：注意力头 ÷ tp；GQA/MQA 的 KV 头少于 tp 时复制（不切）
  - EP（MoE）：
    · 路由专家均分 E/ep 个/卡，每卡算全量 token 的对
    · 共享专家每卡整份复制（全量 M）
    · 输出为部分和 → 层尾 allreduce 归约
  - DP（副本）：批量 ÷ dp，权重不缩（副本各持各的）
  - 通信（AllReduceEP）：
    · ops 给全量数据体，本层推导每卡通信量
    · allreduce 每卡量 = 2·M·d·(tp-1)/tp ÷ dp（ring 语义）
  - 复制不切：norm / hc / router（全量 M，但数据本地 → 激活走 L1）

用法（analyzer）：
    ops   = compile_ops(spec, run, W)               # 全量
    ops   = [shard_op(o, run, spec.params) for o in ops]   # 单卡视角
"""
from __future__ import annotations

from dataclasses import replace

# ---------------------------------------------------------------------------
# 切分规则表（算子名 → 规则）
# ---------------------------------------------------------------------------

# 列并行：输出维 ÷ tp（flops/权重/写回 都 ÷ tp；输入激活每卡全量读）
COL = frozenset({
    # 标准注意力投影
    "q_proj", "qkv_proj", "o_proj",
    # MLA / 低秩
    "q_lora_a", "q_lora_b", "kv_lora_a", "kv_lora_b",
    "o_lora_a", "o_lora_b",
    # GLM DSA
    "dsa_q_a_proj", "dsa_q_b_proj", "dsa_kv_a_proj", "dsa_kv_b_proj",
    "dsa_indexer", "dsa_o_proj",
    # GLM KDA
    "kda_qkv_proj", "kda_conv1d", "kda_forget_gate", "kda_gate", "kda_o_proj",
    # FFN（dense）
    "mlp_up", "mlp_gate_up", "glm_mlp",
    # 稀疏索引（DeepSeek）
    "indexer",
    # 词表投影
    "lm_head",
})

# 行并行：输入维 ÷ tp（flops/权重 ÷ tp；输出全量）
ROW = frozenset({
    "mlp_down",
})

# 注意力头 ÷ tp：flops/写回 ÷ tp；KV 读**不切**（GQA/MQA 的 KV 复制到各卡）
HEADS = frozenset({
    "attn_qk", "attn_softmax", "attn_v", "rope",
    "sparse_attn_qk", "sparse_attn_softmax", "sparse_attn_v",
    "dsa_sparse_qk", "dsa_sparse_softmax", "dsa_sparse_v",
    "kda_core", "kda_o_norm",
})

# MoE 专家：路由专家均分 E/ep（AllReduceEP），共享专家每卡复制
EXPERTS = frozenset({
    "expert_mlp", "glm_expert_mlp",
})

# 通信原语：ops 给全量数据体，此处推导每卡通信量
_COMM = ("allreduce", "all2all", "all_gather", "reduce_scatter")

# 数据本地性判定（elementwise 通道走 L1 的条件）：
# 输入由本卡上一环节产出、无需其他 core 供数的算子。
# AllReduceEP 布局无 SP 分片 → norm/hc/router 回全量 M，
# 但输入仍是本卡 norm 链条产出的（上一层的 allreduce 结果，各卡同持），
# 保留 L1 通路（数据本地性质未变）。
_LOCAL = ("attn_norm", "ffn_norm", "hc_pre_attn", "hc_post_attn",
          "hc_pre_ffn", "hc_post_ffn", "router", "glm_router")


def is_shard_op(name: str) -> bool:
    """该算子数据是否本地（→ 激活走 L1）"""
    return name in _LOCAL


# 列分片中间量（COL 输出的后续逐元素环节）：全部流量都在被 tp 切的维度上
# —— fl/act/wr 一律 ÷ tp（如 mlp_act：gate_up 输出 [M, 2ffn/tp] 的激活）
_MID = ("mlp_act",)


def shard_op(op, run, params: dict):
    """把一个全量算子实例切成单卡视角

    三个维度按序应用（可任意组合）：
      dp：批量 ÷ dp —— 激活/KV/输出 ∝ token 数 → ÷dp；权重不缩（副本各持各的）
      tp：副本内算子切分（COL/ROW/HEADS/EXPERTS 规则）
      ep：见 EXPERTS 规则
    """
    tp = max(getattr(run, "tp", 1), 1)
    dp = max(getattr(run, "dp", 1), 1)
    name = op.name

    # ---- 通信原语：ops 给全量数据体，此处按并行模式推导每卡量 ----
    ep = max(getattr(run, "ep", 1), 1)
    mode = (params.get("parallel_mode") or "allreduce_ep")
    if name in _COMM:
        b = op.bytes_total
        tag = []
        if name == "allreduce":
            # ring allreduce：每卡收/发 2·(tp-1)/tp 份
            b *= (tp - 1) / tp if tp > 1 else 0.0
            tag.append(f"×{(tp - 1)}/{tp}")
        elif mode == "dispatch":
            if name in ("all_gather", "reduce_scatter"):
                b *= (tp - 1) / tp if tp > 1 else 0.0
                tag.append(f"×{(tp - 1)}/{tp}")
            elif name == "all2all":
                b /= tp
                b *= (ep - 1) / ep if ep > 1 else 0.0
                tag.append(f"÷{tp}×{(ep - 1)}/{ep}")
        if dp > 1:
            b /= dp
            tag.append(f"dp÷{dp}")
        return replace(op, bytes_total=b,
                       note=(op.note + "｜" + "｜".join(t for t in tag if t))
                       if tag else op.note)

    if dp <= 1 and tp <= 1:
        return op

    fl, w = op.flops, op.bytes_weights
    act = op.bytes_total - w           # 输入激活 + KV
    wr, gemm = op.bytes_write, op.gemm
    kvc = op.bytes_kv_cache
    tag = []
    if dp > 1:
        kvc = kvc / dp if kvc else kvc     # 每副本服务 B/dp 请求 → cache ÷dp

    if dp > 1:
        tag.append(f"dp÷{dp}")

    if name in EXPERTS:
        # 专家切分：按并行模式推导本卡计算量
        moe = params.get("moe") or {}
        k = moe.get("num_experts_per_tok", 2)
        sh = moe.get("n_shared_experts", 0) or 0
        E = moe.get("num_experts", 0)
        ep = max(getattr(run, "ep", 1), 1)
        m_full = gemm[0] if gemm else 1
        m_eff = m_full / dp                      # 每副本批量
        if mode == "dispatch":
            # dispatch 模式：SP 分片 [M/tp] 的 token 发给专家
            # 本卡算的对 = 本卡分片的 k 路 ÷ ep + 共享专家在本卡分片上跑
            m_shard = m_eff / tp
            pairs = m_shard * k / ep * ep + m_shard * sh / tp * tp  # 简化：全系统对均摊
            pairs = m_eff * k / ep + m_eff * sh / tp  # 精确：分发后每卡收 M·k/ep 对 + 共享 ÷tp
        else:
            # allreduce_ep 模式：每卡算全量 token 的对
            pairs = m_eff * k / ep + m_eff * sh
        n_full = min(E, max(m_full * k, k))      # 编译基准
        n_eff = min(E, max(m_eff * k, k))        # 本副本并集
        n_card = n_eff / ep + sh                 # 本卡持有
        # 缩放
        fl *= pairs / (m_full * (k + sh))
        w *= n_card / (n_full + sh)
        act *= pairs / m_full
        wr *= pairs / m_full
        if gemm:
            k_eff = (k / ep + sh) if mode != "dispatch" else (k / ep + sh / tp)
            gemm = (pairs, max(gemm[1] * k_eff / (k + sh), 1), gemm[2])
        tag.append(f"ep÷{ep}" if ep > 1 else "exp本地")

    elif name in COL:
        fl /= tp
        w /= tp
        wr /= tp
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
            if gemm:
                gemm = (gemm[0] / dp, gemm[1], gemm[2])
        if gemm:
            gemm = (gemm[0], max(gemm[1] / tp, 1), gemm[2])
        tag.append(f"tp÷{tp}" if tp > 1 else "")
    elif name in ROW:
        fl /= tp
        w /= tp
        act /= tp          # 行并行输入 [M, K/tp]：输入也被切（K = 被切维）
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
            if gemm:
                gemm = (gemm[0] / dp, gemm[1], gemm[2])
        if gemm:
            # 行并行：输入维（K）÷ tp；输出维 N 保持全量
            # （每卡算 [M, N] 的部分和，跨卡归约 —— N 不切）
            gemm = (gemm[0], gemm[1], max(gemm[2] / tp, 1))
        tag.append(f"tp÷{tp}" if tp > 1 else "")
    elif name in _MID:
        # 列分片中间量（mlp_act 等）：流量全在被切维度 → 全部 ÷ tp
        fl /= tp; act /= tp; wr /= tp
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
        tag.append(f"mid÷{tp}")
    elif name in HEADS:
        fl /= tp
        wr /= tp
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
        tag.append(f"tp÷{tp}" if tp > 1 else "")
    elif name in _LOCAL and mode == "dispatch":
        # dispatch 模式：SP 分片区（norm/hc/router 在 [M/tp] 分片上跑）
        fl /= tp; act /= tp; wr /= tp
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
            if gemm:
                gemm = (gemm[0] / (dp * tp), gemm[1], gemm[2])
        tag.append(f"SP÷{tp}")
    else:
        # 复制（全量区，如 wkv/compressor/kv_norm）：tp 不切；dp 只缩批量
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
            if gemm:
                gemm = (gemm[0] / dp, gemm[1], gemm[2])

    note = op.note + "｜" + "｜".join(t for t in tag if t) if tag else op.note
    return replace(op, flops=fl, bytes_weights=w, bytes_total=w + act,
                   bytes_write=wr, gemm=gemm, bytes_kv_cache=kvc, note=note)


def shard_all(ops, run, params: dict):
    """批量切分"""
    return [shard_op(o, run, params) for o in ops]
