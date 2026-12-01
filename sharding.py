#!/usr/bin/env python3
"""sharding.py · 并行切分策略层

**切分是部署策略，不是算子物理**——算子公式（ops/）产出全量形状，
本层按 runtime 的 (tp, dp, ep) 把每个算子实例切成**单卡视角**。
换并行策略只改这一层，不动算子公式。

规则依据（DeepSeek-V4 参考实现 inference/model.py）：
  - ColumnParallelLinear：输出维 ÷ tp（q/o 投影、FFN gate_up、词表投影）
  - RowParallel：输入维 ÷ tp（FFN down 投影）
  - 注意力头 ÷ tp：Q 头切到各卡；GQA/MQA 的 KV 头少于 tp 时**复制**（不切）
  - MoE（MoE 类的 assert）：路由专家**按数量均分**（每卡 E/tp 个），
    **共享专家每卡整份复制**（输出经 allreduce 求和）
  - 复制不切：router / wkv_proj / compressor / norm / hc / 通信原语
    （通信原语的字节公式自带 tp 语义，见 ops/common.py）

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

# MoE 专家：路由专家均分 E/tp，共享专家每卡复制
EXPERTS = frozenset({
    "expert_mlp", "glm_expert_mlp",
})

# 通信原语：公式自带 tp 语义，不在此切
_COMM = ("allreduce", "all2all", "all_gather", "reduce_scatter")

# 分片区（SP 序列并行）：reduce_scatter 之后、all_gather 之前的算子
# —— 在 [M/tp, d] 分片上跑（norm/hc/router），激活与计算 ÷ tp
# ★ 数据本地性：输入由本卡上一环节产出（不需要其他 core 供数）
#   → 访存走 L1（elementwise 通道，见 hw_model.memory_path）
_SHARD = ("attn_norm", "ffn_norm", "hc_pre_attn", "hc_post_attn",
          "hc_pre_ffn", "hc_post_ffn", "router", "glm_router")


def is_shard_op(name: str) -> bool:
    """该算子是否在 SP 分片区（数据本地 → 激活走 L1）"""
    return name in _SHARD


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

    # ---- 通信原语：ops 给全量数据体，此处推导每卡通信量 ----
    if name in _COMM:
        ep = max(getattr(run, "ep", 1), 1)
        b = op.bytes_total
        tag = []
        if name in ("all_gather", "reduce_scatter"):
            # 每卡收/发 (tp-1)/tp 份（自己那 1/tp 份不走网络）
            b *= (tp - 1) / tp if tp > 1 else 0.0
            tag.append(f"×{(tp - 1)}/{tp}")
        elif name == "all2all":
            # 本卡分片 M/dp/tp 的 k 个对 × 远端比例 (ep-1)/ep，两趟已含在全量里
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
        # 专家：ep 切分（注意力 tp 不管专家）
        moe = params.get("moe") or {}
        k = moe.get("num_experts_per_tok", 2)
        sh = moe.get("n_shared_experts", 0) or 0
        E = moe.get("num_experts", 0)
        ep = max(getattr(run, "ep", 1), 1)
        m_full = gemm[0] if gemm else 1
        m_eff = m_full / dp                      # 每副本批量
        m_shard = m_eff / tp                     # 本卡 token 分片
        # 收到的 token-expert 对：ep>1 走 dispatch（全系统 M·k 对均摊到 ep 卡）；
        # ep=1 专家全本地（只算自己分片的对）
        pairs = m_eff * k / ep if ep > 1 else m_shard * k
        m_pairs = pairs + m_shard * sh           # + 共享专家（本地分片上跑）
        n_full = min(E, max(m_full * k, k))      # 编译基准（全量批量并集）
        n_eff = min(E, max(m_eff * k, k))        # 本副本并集（dp 分批后实际服务的请求）
        n_card = n_eff / ep + sh                 # 本卡持有（ep=1 → 全部专家）
        # 缩放（编译公式的全量值 → 本卡值）
        fl *= m_pairs / (m_full * (k + sh))
        w *= n_card / (n_full + sh)
        act *= m_pairs / m_full                  # 激活按对（dispatch 携带 k 份副本）
        wr *= m_pairs / m_full
        if gemm:
            k_eff = (k / ep if ep > 1 else k / tp) + sh / tp
            gemm = (m_pairs, max(gemm[1] * k_eff / (k + sh), 1), gemm[2])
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
    elif name in _SHARD:
        # 分片区（SP）：在 [M/tp] 分片上跑 —— 激活/计算/写回 ÷ tp（再 ÷ dp）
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
