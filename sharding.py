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

    # ---- 通信原语：字节 ∝ 每副本激活（÷dp）；公式自带 tp 语义 ----
    if name.startswith(_COMM):
        if dp <= 1:
            return op
        return replace(op, bytes_total=op.bytes_total / dp,
                       note=(op.note + f"｜dp÷{dp}") if op.note else f"dp÷{dp}")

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
        # 专家：并集随批量变化 → dp 感知的专用比例（不重复除）
        moe = params.get("moe") or {}
        k = moe.get("num_experts_per_tok", 2)
        sh = moe.get("n_shared_experts", 0) or 0
        E = moe.get("num_experts", 0)
        m_full = gemm[0] if gemm else 1
        m_eff = m_full / dp
        n_full = min(E, max(m_full * k, k))          # 编译基准（全量批量）
        n_eff = min(E, max(m_eff * k, k))            # 每副本并集
        fl *= (k / tp + sh) / (k + sh) / dp          # 每副本 × 每卡专家数
        w *= (n_eff / tp + sh) / (n_full + sh)
        act /= dp
        wr /= dp
        if gemm:
            gemm = (m_eff, max(gemm[1] * (k / tp + sh) / (k + sh), 1), gemm[2])
        tag.append(f"tp÷{tp}" if tp > 1 else "")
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
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
            if gemm:
                gemm = (gemm[0] / dp, gemm[1], gemm[2])
        if gemm:
            gemm = (gemm[0], max(gemm[1] / tp, 1), max(gemm[2] / tp, 1))
        tag.append(f"tp÷{tp}" if tp > 1 else "")
    elif name in HEADS:
        fl /= tp
        wr /= tp
        if dp > 1:
            fl /= dp; act /= dp; wr /= dp
        tag.append(f"tp÷{tp}" if tp > 1 else "")
    else:
        # 复制：tp 不切；dp 只缩批量相关的量（保留！）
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
