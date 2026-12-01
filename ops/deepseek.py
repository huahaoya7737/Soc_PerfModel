#!/usr/bin/env python3
"""ops/deepseek.py · DeepSeek 族算子

覆盖 DeepSeek-V2/V3（MLA + MoE）与 V4（MLA + 压缩稀疏 + 逐层异构 + HC）。

依据官方推理实现：
  - V3: huggingface.co/deepseek-ai/DeepSeek-V3/inference/model.py
  - V4: huggingface.co/deepseek-ai/DeepSeek-V4-Flash/inference/model.py
"""
from __future__ import annotations

from .base import OpCtx, OpShape, op


# ===========================================================================
# MLA：Q/KV 低秩压缩（DeepSeek-V2/V3）
# ===========================================================================
@op("q_lora_a", family="deepseek", when=lambda c: bool(c.get("attention", "q_lora_rank")), needs=("attention.q_lora_rank",),
    doc="MLA Q 低秩第一段：d → q_lora_rank")
def _q_lora_a(ctx: OpCtx):
    d = ctx.get("hidden_size")
    ql = ctx.get("attention", "q_lora_rank")
    w = d * ql * ctx.W
    return OpShape("q_lora_a", ctx.phase, 2 * ctx.m * d * ql,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(ql, 1), d))


@op("q_lora_b", family="deepseek", when=lambda c: bool(c.get("attention", "q_lora_rank")), needs=("attention.q_lora_rank",),
    doc="MLA Q 低秩第二段：q_lora_rank → H·hd")
def _q_lora_b(ctx: OpCtx):
    ql = ctx.get("attention", "q_lora_rank")
    H, hd = ctx.get("num_attention_heads"), ctx.get("head_dim")
    w = ql * H * hd * ctx.W
    return OpShape("q_lora_b", ctx.phase, 2 * ctx.m * ql * H * hd,
                   w + ctx.m * ql * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(H * hd, 1), ql))


@op("kv_lora_a", family="deepseek", when=lambda c: bool(c.get("attention", "kv_lora_rank")), needs=("attention.kv_lora_rank",),
    doc="MLA KV 低秩压缩：d → kv_lora_rank（+ rope 分量）")
def _kv_lora_a(ctx: OpCtx):
    kl = ctx.get("attention", "kv_lora_rank")
    d = ctx.get("hidden_size")
    rd = ctx.get("rope_head_dim", default=64) or 0
    w = d * (kl + rd) * ctx.W
    return OpShape("kv_lora_a", ctx.phase, 2 * ctx.m * d * (kl + rd),
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max((kl + rd), 1), d))


@op("kv_lora_b", family="deepseek", when=lambda c: bool(c.get("attention", "kv_lora_rank")), needs=("attention.kv_lora_rank",),
    doc="MLA KV 上投影：kv_lora_rank → kvH·(nope+rope)·2（K 与 V 共享潜向量）")
def _kv_lora_b(ctx: OpCtx):
    kl = ctx.get("attention", "kv_lora_rank")
    kvH = ctx.get("num_key_value_heads")
    hd = ctx.get("head_dim")
    rd = ctx.get("rope_head_dim", default=64)
    out_dim = kvH * (hd * 2 - rd)          # K(nope+rope) + V(nope)
    w = kl * out_dim * ctx.W
    return OpShape("kv_lora_b", ctx.phase, 2 * ctx.m * kl * out_dim,
                   w + ctx.m * kl * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="K/V 共享潜向量",
                   gemm=(ctx.m, max(kvH * (hd * 2 - rd), 1), kl))


# ===========================================================================
# V4：单头 KV（MQA）+ 分组低秩输出
# ===========================================================================
@op("wkv_proj", family="deepseek", needs=("head_dim",), doc="V4 单头 KV 投影：d → hd（MQA）")
def _wkv_proj(ctx: OpCtx):
    d, hd = ctx.get("hidden_size"), ctx.get("head_dim")
    w = d * hd * ctx.W
    return OpShape("wkv_proj", ctx.phase, 2 * ctx.m * d * hd,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="MQA 单头",
                   gemm=(ctx.m, hd, d))


@op("kv_norm", family="deepseek", when=lambda c: bool(c.get("head_dim")), needs=("head_dim",), doc="KV 归一化（V4）")
def _kv_norm(ctx: OpCtx):
    hd = ctx.get("head_dim")
    return OpShape("kv_norm", ctx.phase, 7 * ctx.m * hd,
                   2 * ctx.m * hd * ctx.W, layer=ctx.layer)


@op("o_lora_a", family="deepseek", when=lambda c: bool(c.get("attention", "o_lora_rank")), needs=("attention.o_lora_rank", "attention.o_groups"),
    doc="V4 分组低秩输出 A：按 o_groups 分组降维")
def _o_lora_a(ctx: OpCtx):
    H, hd = ctx.get("num_attention_heads"), ctx.get("head_dim")
    g = ctx.get("attention", "o_groups")
    ol = ctx.get("attention", "o_lora_rank")
    in_dim = H * hd // g
    w = in_dim * (g * ol) * ctx.W
    return OpShape("o_lora_a", ctx.phase, 2 * ctx.m * in_dim * (g * ol),
                   w + ctx.m * H * hd * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note=f"{g} 组",
                   gemm=(ctx.m, max(g * ol, 1), in_dim))


@op("o_lora_b", family="deepseek", when=lambda c: bool(c.get("attention", "o_lora_rank")), needs=("attention.o_lora_rank", "attention.o_groups"),
    doc="V4 分组低秩输出 B：g·o_lora → d")
def _o_lora_b(ctx: OpCtx):
    d = ctx.get("hidden_size")
    g = ctx.get("attention", "o_groups")
    ol = ctx.get("attention", "o_lora_rank")
    w = g * ol * d * ctx.W
    return OpShape("o_lora_b", ctx.phase, 2 * ctx.m * g * ol * d,
                   w + ctx.m * g * ol * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(d, 1), g * ol))


# ===========================================================================
# V4：KV 压缩 + 稀疏索引 + 稀疏注意力
# ===========================================================================
def _ratio(ctx: OpCtx) -> int:
    """该层压缩比（逐个异构：从 compress_ratios 数组取）"""
    cr = ctx.get("compress_ratios") or []
    return cr[ctx.layer] if ctx.layer < len(cr) else 0


@op("compressor", family="deepseek", when=lambda c: _ratio(c) != 0, needs=("compress_ratios",),
    doc="KV 压缩：每 ratio 个 token 池化成一个潜向量（wkv+wgate）")
def _compressor(ctx: OpCtx):
    """KV 压缩（低秩投影 + 分块量化索引）"""
    r = _ratio(ctx)
    d, hd = ctx.get("hidden_size"), ctx.get("head_dim")
    coff = 2 if r == 4 else 1                # ratio==4 时 overlap 翻倍
    w = 2 * d * coff * hd * ctx.W
    n_comp = max(ctx.m // r, 1)
    fl = 2 * ctx.m * d * (2 * coff * hd) + 3 * n_comp * hd
    return OpShape("compressor", ctx.phase, fl,
                   w + ctx.m * d * ctx.W + n_comp * hd * ctx.W,
                   bytes_weights=w, layer=ctx.layer, note=f"ratio={r}",
                   gemm=(ctx.m, 2 * coff * hd, d),
                   bytes_write=max(ctx.m // max(r, 1), 1) * hd * ctx.W)


@op("indexer", family="deepseek", when=lambda c: _ratio(c) == 4, needs=("compress_ratios", "attention.index_topk"),
    doc="稀疏索引：学习式打分选 top-k 压缩位置（仅 ratio==4 层）")
def _indexer(ctx: OpCtx):
    """稀疏索引（对 KV 位置打分，选 top-K 进入注意力）"""
    r = _ratio(ctx)
    d = ctx.get("hidden_size")
    ql = ctx.get("attention", "q_lora_rank")
    ih = ctx.get("attention", "index_n_heads")
    ihd = ctx.get("attention", "index_head_dim")
    coff = 2
    w = (ql * ih * ihd + d * ih + 2 * d * coff * ihd) * ctx.W
    n_idx = max(ctx.m // r, 1)
    fl = (2 * ctx.m * ql * ih * ihd + 2 * ctx.m * d * ih
          + 2 * ctx.m * d * (2 * coff * ihd))
    return OpShape("indexer", ctx.phase, fl, w + ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer, note="top-k 选择",
                   gemm=(ctx.m, max(ih * ihd, 1), ql),
                   bytes_write=ctx.m * (ctx.get('attention', 'index_topk', default=512) or 512) * 4.0)


def _sparse_positions(ctx: OpCtx) -> int:
    """稀疏注意力的实际位置数（滑窗 + 压缩/索引选中）"""
    r = _ratio(ctx)
    win = ctx.get("attention", "window_size", default=0) or 0
    if ctx.phase == "decode":
        base = win + 1
        if r == 4:
            topk = ctx.get("attention", "index_topk", default=512)
            return base + min(topk, ctx.s_kv // r if r else 0)
        return base + (ctx.s_kv // r if r else 0)
    return win + (ctx.s_kv // r if r else 0)


@op("sparse_attn_qk", family="deepseek", when=lambda c: bool(c.get("attention", "window_size")), needs=("attention.window_size",),
    doc="稀疏注意力 QKᵀ（仅计算滑窗+选中的位置）")
def _sparse_qk(ctx: OpCtx):
    """稀疏注意力 QK^T（仅对滑窗 + 选中位置计算）"""
    B, H, hd = ctx.B, ctx.get("num_attention_heads"), ctx.get("head_dim")
    n = _sparse_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * hd
    kv = B * n * hd * ctx.W                   # 单头 KV（MQA）
    # KV cache 驻留（区别于读流量 n）：窗口 + 全部压缩条目（峰值 = S+So）
    r = _ratio(ctx)
    win = ctx.get("attention", "window_size", default=0) or 0
    n_cache = win + ((ctx.S + ctx.So) // r if r else 0)
    kv_cache = 2 * B * n_cache * hd * ctx.W   # K+V（MQA 单头）
    return OpShape("sparse_attn_qk", ctx.phase, fl, kv, bytes_kv=kv,
                   bytes_kv_cache=kv_cache,
                   layer=ctx.layer, note=f"读 {n} / 驻留 {n_cache} 位置",
                   gemm=(ctx.B * ctx.seq, n, hd))  # per head, flops 缩放覆盖 H


@op("sparse_attn_softmax", family="deepseek", when=lambda c: bool(c.get("attention", "window_size")), needs=("attention.window_size",),
    doc="稀疏注意力 softmax（仅对选中位置做，位置数同 sparse_attn）")
def _sparse_softmax(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    n = _sparse_positions(ctx)
    sc = B * H * ctx.seq * n
    # 融合内核：score 不落 HBM
    return OpShape("sparse_attn_softmax", ctx.phase, sc * 10, 0.0,
                   layer=ctx.layer, note=f"{n} 位置, fused")


@op("sparse_attn_v", family="deepseek", when=lambda c: bool(c.get("attention", "window_size")), needs=("attention.window_size",),
    doc="稀疏注意力 ·V")
def _sparse_v(ctx: OpCtx):
    B, H, hd = ctx.B, ctx.get("num_attention_heads"), ctx.get("head_dim")
    n = _sparse_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * hd
    # KV 只读一次（QK 阶段已计）
    return OpShape("sparse_attn_v", ctx.phase, fl, 0.0,
                   layer=ctx.layer, note=f"{n} 位置, KV 复用",
                   gemm=(ctx.B * ctx.seq, hd, n),  # per head, flops 缩放覆盖 H
                   bytes_write=ctx.B * ctx.seq * ctx.get('num_attention_heads') * hd * ctx.W)


# ===========================================================================
# MoE（DeepSeek 的多专家 + 共享专家 + hash 路由）
# ===========================================================================
@op("router", family="deepseek", when=lambda c: bool(c.get("moe")), needs=("moe.num_experts",),
    doc="MoE 路由 gate：d → n_experts（top-k 选择）")
def _router(ctx: OpCtx):
    d = ctx.get("hidden_size")
    E = ctx.get("moe", "num_experts")
    k = ctx.get("moe", "num_experts_per_tok", default=2)
    w = d * E * ctx.W
    return OpShape("router", ctx.phase, 2 * ctx.m * d * E, w + 2 * ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer,
                   note=f"top-{k}/{E}",
                   gemm=(ctx.m, E, d))


@op("expert_mlp", family="deepseek", when=lambda c: bool(c.get("moe")), needs=("moe.num_experts", "moe.moe_intermediate_size"),
    doc="专家 FFN（SwiGLU 三投影 × 激活专家数，含共享专家）")
def _expert_mlp(ctx: OpCtx):
    """MoE 专家层（全量视角——切分策略见 sharding.py）

    权重流量按阶段区分（路由均匀假设）：
      prefill（m·k ≥ E）→ 全部 E 个专家都被读到（每个被 ~m·k/E 个 token 复用）
      decode （m 小）   → 只读被选中的 k 个
    TP 切分（参考实现：路由专家均分 E/tp、共享专家每卡复制）由 sharding.py 应用。
    """
    d = ctx.get("hidden_size")
    fe = ctx.get("moe", "moe_intermediate_size")
    k = ctx.get("moe", "num_experts_per_tok", default=2)
    sh = ctx.get("moe", "n_shared_experts", default=0) or 0
    E = ctx.get("moe", "num_experts")
    n_act = k + sh                      # 平均落到本卡的激活专家（计算量）
    n_used = min(E, max(ctx.m * k, k)) + sh   # 本卡实际读到的专家数
    w = 3 * d * fe * n_used * ctx.W
    # 参考实现（分离 w1/w3 + F.silu(gate)*up + w2）——中间张量落 LPDDR：
    #   读：w1、w3 各读一次输入 2·M·d + act 读 2·M·fe + w2 读 M·fe
    #   写：gate/up 输出 2·M·fe + act 输出 M·fe + 最终 M·d
    m = ctx.m
    act_bytes = (2 * m * d + 3 * m * fe) * ctx.W
    return OpShape("expert_mlp", ctx.phase, 6 * ctx.m * d * fe * n_act,
                   w + act_bytes, bytes_weights=w, layer=ctx.layer,
                   note=f"{k} 路由 + {sh} 共享（全量视角，切分见 sharding.py）",
                   gemm=(ctx.m, 2 * fe * n_act, d),
                   bytes_write=(3 * m * fe + m * d) * ctx.W)


@op("shared_expert", family="deepseek", when=lambda c: False,   # 已并入 expert_mlp，不重复计
    needs=("moe.n_shared_experts",),
    doc="共享专家（每 token 必走；若已并入 expert_mlp 则不重复计）")
def _shared_expert(ctx: OpCtx):
    return None                                # 已并入 expert_mlp（when=False 不会启用）


@op("moe_permute", family="deepseek", when=lambda c: bool(c.get("moe")), needs=("moe.num_experts",),
    doc="MoE 专家分发（token → 专家桶）")
def _moe_permute(ctx: OpCtx):
    d = ctx.get("hidden_size")
    k = ctx.get("moe", "num_experts_per_tok", default=2)
    return OpShape("moe_permute", ctx.phase, 0.0, 2 * ctx.m * k * d * ctx.W,
                   layer=ctx.layer, note="分发/回收")


# ---------------------------------------------------------------------------
# 族清单：deepseek 族的层内算子序列
#   （未列出的 common 算子由 common.OPS 提供，compiler 合并）
# ---------------------------------------------------------------------------
OPS: tuple[str, ...] = (
    # 层前：HC pre（attn）→ 注意力前归一化
    "hc_pre_attn", "attn_norm",
    # MLA 低秩（V3 用；V4 无 kv_lora_rank 会自动跳过）
    "q_lora_a", "q_lora_b", "kv_lora_a", "kv_lora_b",
    # V4：单头 KV + 压缩 + 稀疏索引
    "wkv_proj", "kv_norm",
    "compressor", "indexer",
    "sparse_attn_qk", "sparse_attn_softmax", "sparse_attn_v",
    # 分组低秩输出 → HC post（attn，含残差）
    "o_lora_a", "o_lora_b", "hc_post_attn",
    # FFN 块：HC pre → 归一化 → MoE → HC post（含残差）
    "hc_pre_ffn", "ffn_norm",
    "router", "expert_mlp",
    "hc_post_ffn",
)

GLOBAL_OPS: tuple[str, ...] = (
    "embedding", "final_norm", "lm_head", "kv_write",
)


# ---------------------------------------------------------------------------
# 参数量估算（族专属结构）
# ---------------------------------------------------------------------------
def estimate_params(spec) -> dict[str, float]:
    """DeepSeek 系参数量：MLA/MQA 注意力 + 压缩索引 + MoE + Hyper-Connections"""
    p = spec.params
    d, L, V = p["hidden_size"], p["num_hidden_layers"], p["vocab_size"]
    H = p["num_attention_heads"]
    hd = p.get("head_dim", d // H)
    a = p.get("attention", {})
    ql, ol, g = a.get("q_lora_rank", 0), a.get("o_lora_rank", 0), a.get("o_groups", 1)
    # 单层注意力（MLA/MQA）
    if a.get("q_lora_rank"):
        attn = d * ql + ql * H * hd + d * hd + (H * hd // g) * (g * ol) + g * ol * d
    else:
        attn = d * (H + 2 * p.get("num_key_value_heads", H)) * hd + d * d
    # 压缩/索引附加（★ 已逐层累加，不能再乘 L）
    extra = 0.0
    cr = p.get("compress_ratios") or []
    for r in cr[:L]:
        if r:
            coff = 2 if r == 4 else 1
            extra += 2 * d * coff * hd
            if r == 4:
                extra += ql * a.get("index_n_heads", 0) * a.get("index_head_dim", 0) + d * a.get("index_n_heads", 0)
    # MoE
    moe = p.get("moe")
    if moe:
        all_e = 3 * d * moe["moe_intermediate_size"] * (moe["num_experts"] + moe.get("n_shared_experts", 0))
        act_e = 3 * d * moe["moe_intermediate_size"] * (moe["num_experts_per_tok"] + moe.get("n_shared_experts", 0))
        router = d * moe["num_experts"]
    else:
        all_e = act_e = 3 * d * p.get("intermediate_size", 0)
        router = 0.0
    # HC 精确结构（每层 attn/ffn 各一组）：
    #   fn = mix_hc × (hc_mult·d)  ← 主投影
    #   base = mix_hc              ← bias
    #   scale = 3
    hc_mult = p.get("hyper_connections", {}).get("hc_mult", 1)
    mix_hc = (2 + hc_mult) * hc_mult
    hc = 2 * (mix_hc * (hc_mult * d) + mix_hc + 3)
    # extra 已是"全 L 层之和"；attn/all_e/router/hc 是"单层值"，需 ×L
    per_layer = attn + all_e + router + hc
    per_layer_act = attn + act_e + router + hc
    total = per_layer * L + extra + d * V * 2
    active = per_layer_act * L + extra + d * V * 2
    # MTP 层（Multi-Token Prediction）：额外一整层（同主层结构）
    n_mtp = p.get("num_nextn_predict_layers", 0) or 0
    if n_mtp:
        total += per_layer * n_mtp
        active += per_layer_act * n_mtp


    return {"params_total": total, "params_active": active}
