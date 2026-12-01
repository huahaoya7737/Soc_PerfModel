#!/usr/bin/env python3
"""ops/glm.py · GLM 族算子（GLM-5.3-Flash / glm5_next）

依据官方实现（不再靠字段名推断）：
  huggingface/transformers · src/transformers/models/glm5_next/modeling_glm5_next.py

覆盖三类注意力形态：
  ① KDA 线性注意力（34 层）  Glm5NextTextLinearAttention
  ② DeepSeek-V3.2 DSA 稀疏注意力（11 层）  Glm5NextTextAttention
  ③ 视觉塔 ViT（可选）      Glm5NextVisionModel

关键结构（从代码读出）：
  KDA : q/k/v_proj(d→qkv_dim) → conv1d(深度可分离, kernel=4) → 遗忘门 f_a/f_b →
        beta=b_proj → Kimi Delta Attention(线性复杂度) → 门控 g_a/g_b → o_proj
  DSA : q_a_proj(d→q_lora)+norm → q_b_proj(→H·qk_head_dim)
        kv_a_proj_with_mqa(d→kv_lora+rope) + norm → kv_b_proj(→H·(nope+v))
        indexer: wq_b(q_lora→idxH·idxD) + wk(d→idxD) + weights_proj(d→idxH)
"""
from __future__ import annotations

from .base import OpCtx, OpShape, norm_bytes, norm_flops, op


# ===========================================================================
# ① KDA 线性注意力（linear_attention 层，34/45 层）
# ===========================================================================
def _lin_heads(ctx: OpCtx) -> int:
    return ctx.get("linear_attention", "num_heads") or ctx.get("num_attention_heads")


def _lin_hd(ctx: OpCtx) -> int:
    return ctx.get("linear_attention", "head_dim")


def _layer_type(ctx: OpCtx) -> str:
    """该层的注意力类型。

    layer_types 只覆盖主模型 L 层；MTP 层（layer >= L）越界，
    回退到 YAML 的 mtp_layer_type（GLM 的 MTP 层是稀疏注意力层，
    见 config 中 layers.45 含 self_attn.indexer.*）。
    """
    lt = ctx.get("layer_types") or []
    if ctx.layer < len(lt):
        return lt[ctx.layer]
    return ctx.get("mtp_layer_type") or "deepseek_sparse_attention"


def _is_linear_layer(ctx: OpCtx) -> bool:
    """该层是否走线性注意力（KDA）"""
    return _layer_type(ctx) == "linear_attention"


def _is_sparse_layer(ctx: OpCtx) -> bool:
    """该层是否走稀疏注意力（DSA）"""
    return _layer_type(ctx) == "deepseek_sparse_attention"


def _indexer_type(ctx: OpCtx) -> str:
    """该层的 indexer 形态：'full'（本层算 top-k）或 'shared'（复用 full 层结果）

    attention.indexer_types 接受标量（全层同值）或数组（逐层，GLM-5.3 主模型
    的模式：每 4 层一个 full，中间 3 层 shared 复用索引）。
    MTP 层（layer >= L）按 index_share_for_mtp_iteration 决定（默认 True → shared）。
    """
    it = ctx.get("attention", "indexer_types", default="full")
    if isinstance(it, (list, tuple)):
        if ctx.layer < len(it):
            v = it[ctx.layer]
        else:
            share = ctx.get("attention", "index_share_for_mtp_iteration", default=True)
            v = "shared" if share else "full"
    else:
        v = it
    return str(v or "full")


@op("kda_qkv_proj", family="glm", when=lambda c: _is_linear_layer(c), needs=("linear_attention.num_heads", "linear_attention.head_dim"),
    doc="KDA 的 Q/K/V 投影：d → 3·(heads·head_dim)")
def _kda_qkv(ctx: OpCtx):
    d = ctx.get("hidden_size")
    qkv = _lin_heads(ctx) * _lin_hd(ctx)          # 单份宽度
    w = 3 * d * qkv * ctx.W
    return OpShape("kda_qkv_proj", ctx.phase, 2 * ctx.m * d * qkv * 3,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="KDA Q/K/V",
                   gemm=(ctx.m, max(3 * qkv, 1), d))


@op("kda_conv1d", family="glm", when=lambda c: _is_linear_layer(c), needs=("linear_attention.head_dim",),
    doc="KDA 深度可分离短卷积（kernel=4，3 路合一）")
def _kda_conv(ctx: OpCtx):
    k = ctx.get("linear_attention", "short_conv_kernel_size", default=4) or 4
    conv_dim = 3 * _lin_heads(ctx) * _lin_hd(ctx)
    w = conv_dim * k * ctx.W                       # groups=conv_dim → 每通道 k 个权重
    return OpShape("kda_conv1d", ctx.phase, 2 * ctx.m * conv_dim * k,
                   w + ctx.m * conv_dim * ctx.W, bytes_weights=w,
                   layer=ctx.layer, note=f"depthwise k={k}")


@op("kda_forget_gate", family="glm", when=lambda c: _is_linear_layer(c), needs=("linear_attention.head_dim",),
    doc="KDA 遗忘门：f_a(d→head_dim) + f_b(head_dim→qkv_dim)，含 A_log/dt_bias 状态")
def _kda_forget(ctx: OpCtx):
    d = ctx.get("hidden_size")
    hd = _lin_hd(ctx)
    qkv = _lin_heads(ctx) * hd
    w = (d * hd + hd * qkv) * ctx.W
    return OpShape("kda_forget_gate", ctx.phase,
                   2 * ctx.m * (d * hd + hd * qkv),
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="f_a + f_b（门控）",
                   gemm=(ctx.m, qkv, hd))


@op("kda_beta_proj", family="glm", when=lambda c: _is_linear_layer(c), doc="KDA 的 beta 投影：d → num_heads")
def _kda_beta(ctx: OpCtx):
    d = ctx.get("hidden_size")
    H = _lin_heads(ctx)
    w = d * H * ctx.W
    return OpShape("kda_beta_proj", ctx.phase, 2 * ctx.m * d * H,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, H, d))


@op("kda_core", family="glm", when=lambda c: _is_linear_layer(c), doc="KDA 核心：Kimi Delta Attention（线性复杂度，O(S)）")
def _kda_core(ctx: OpCtx):
    """KDA 线性注意力核心（门控衰减 + 状态递推）"""
    B, H, hd = ctx.B, _lin_heads(ctx), _lin_hd(ctx)
    n = ctx.seq                                   # ★ 线性：随 seq 而非 seq²
    # delta rule：每 token 一次 H×hd 的状态更新（含 q·k 外积、delta 修正）
    fl = 4 * B * n * H * hd
    # 状态常驻片上（不随 seq 增长）——这是线性注意力省显存的关键
    state_bytes = B * H * hd * hd * ctx.W
    return OpShape("kda_core", ctx.phase, fl, state_bytes,
                   bytes_weights=0.0, bytes_kv=state_bytes,
                   bytes_kv_cache=state_bytes,   # 常驻状态即 cache（不随序列增长）
                   layer=ctx.layer,
                   note=f"线性 O(S)，状态 {H}×{hd}×{hd}",
                   bytes_write=ctx.m * _lin_heads(ctx) * _lin_hd(ctx) * ctx.W)


@op("kda_gate", family="glm", when=lambda c: _is_linear_layer(c), doc="KDA 输出门控：g_a(d→head_dim) + g_b(head_dim→qkv_dim)")
def _kda_gate(ctx: OpCtx):
    d = ctx.get("hidden_size")
    hd = _lin_hd(ctx)
    qkv = _lin_heads(ctx) * hd
    w = (d * hd + hd * qkv) * ctx.W
    return OpShape("kda_gate", ctx.phase, 2 * ctx.m * (d * hd + hd * qkv),
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="g_a + g_b",
                   gemm=(ctx.m, qkv, hd))


@op("kda_o_norm", family="glm", when=lambda c: _is_linear_layer(c), doc="KDA 门控归一化（RMSNormGated）")
def _kda_o_norm(ctx: OpCtx):
    hd = _lin_hd(ctx)
    H = _lin_heads(ctx)
    return OpShape("kda_o_norm", ctx.phase, 7 * ctx.m * H * hd,
                   3 * ctx.m * H * hd * ctx.W, layer=ctx.layer)


@op("kda_o_proj", family="glm", when=lambda c: _is_linear_layer(c), doc="KDA 输出投影：qkv_dim → d")
def _kda_o_proj(ctx: OpCtx):
    d = ctx.get("hidden_size")
    qkv = _lin_heads(ctx) * _lin_hd(ctx)
    w = qkv * d * ctx.W
    return OpShape("kda_o_proj", ctx.phase, 2 * ctx.m * qkv * d,
                   w + ctx.m * qkv * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(d, 1), qkv))


# ===========================================================================
# ② DSA 稀疏注意力（deepseek_sparse_attention 层，11/45 层）
# ===========================================================================
@op("dsa_q_a_proj", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.q_lora_rank",),
    doc="DSA Q 低秩第一段：d → q_lora_rank（DeepSeek MLA 同构）")
def _dsa_qa(ctx: OpCtx):
    d, ql = ctx.get("hidden_size"), ctx.get("attention", "q_lora_rank")
    w = d * ql * ctx.W
    return OpShape("dsa_q_a_proj", ctx.phase, 2 * ctx.m * d * ql,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(ql, 1), d))


@op("dsa_q_a_norm", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.q_lora_rank",),
    doc="DSA Q 压缩后归一化（q_a_layernorm）")
def _dsa_qa_norm(ctx: OpCtx):
    ql = ctx.get("attention", "q_lora_rank")
    return OpShape("dsa_q_a_norm", ctx.phase, norm_flops(ctx.m, ql),
                   norm_bytes(ctx.m, ql, ctx.W), layer=ctx.layer)


@op("dsa_q_b_proj", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.q_lora_rank",),
    doc="DSA Q 低秩第二段：q_lora_rank → H·qk_head_dim")
def _dsa_qb(ctx: OpCtx):
    ql = ctx.get("attention", "q_lora_rank")
    H = ctx.get("num_attention_heads")
    qkhd = ctx.get("qk_head_dim")
    w = ql * H * qkhd * ctx.W
    return OpShape("dsa_q_b_proj", ctx.phase, 2 * ctx.m * ql * H * qkhd,
                   w + ctx.m * ql * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(H * qkhd, 1), ql))


@op("dsa_kv_a_proj", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.kv_lora_rank",),
    doc="DSA KV 压缩：d → kv_lora_rank + qk_rope_head_dim")
def _dsa_kva(ctx: OpCtx):
    d = ctx.get("hidden_size")
    kl = ctx.get("attention", "kv_lora_rank")
    rd = ctx.get("qk_rope_head_dim", default=0) or 0
    w = d * (kl + rd) * ctx.W
    return OpShape("dsa_kv_a_proj", ctx.phase, 2 * ctx.m * d * (kl + rd),
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max((kl + rd), 1), d))


@op("dsa_kv_a_norm", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.kv_lora_rank",),
    doc="DSA KV 压缩后归一化（kv_a_layernorm）")
def _dsa_kva_norm(ctx: OpCtx):
    kl = ctx.get("attention", "kv_lora_rank")
    return OpShape("dsa_kv_a_norm", ctx.phase, norm_flops(ctx.m, kl),
                   norm_bytes(ctx.m, kl, ctx.W), layer=ctx.layer)


@op("dsa_kv_b_proj", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.kv_lora_rank",),
    doc="DSA KV 上投影：kv_lora_rank → H·(qk_nope + v_head_dim)")
def _dsa_kvb(ctx: OpCtx):
    kl = ctx.get("attention", "kv_lora_rank")
    H = ctx.get("num_attention_heads")
    qkn = ctx.get("qk_nope_head_dim", default=256)
    vd = ctx.get("v_head_dim", default=256)
    out_dim = H * (qkn + vd)
    w = kl * out_dim * ctx.W
    return OpShape("dsa_kv_b_proj", ctx.phase, 2 * ctx.m * kl * out_dim,
                   w + ctx.m * kl * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(out_dim, 1), kl))


@op("dsa_indexer", family="glm",
    when=lambda c: _is_sparse_layer(c) and _indexer_type(c) == "full",
    needs=("attention.index_topk",),
    doc="DSA 稀疏索引：wq_b + wk + weights_proj + K 池化，选 top-k（shared 层复用 full 层结果，不跑）")
def _dsa_indexer(ctx: OpCtx):
    """DSA 稀疏索引器（对全序列潜向量打分，选 top-K 位置）"""
    d = ctx.get("hidden_size")
    ql = ctx.get("attention", "q_lora_rank")
    ih = ctx.get("attention", "index_n_heads")
    ihd = ctx.get("attention", "index_head_dim")
    kpool = ctx.get("attention", "index_kpool", default=1) or 1
    w = (ql * ih * ihd + d * ihd + d * ih             # wq_b + wk + weights_proj
         + kpool * ihd + ihd * d) * ctx.W        # 池化参数
    fl = (2 * ctx.m * ql * ih * ihd + 2 * ctx.m * d * ihd
          + 2 * ctx.m * d * ih)
    return OpShape("dsa_indexer", ctx.phase, fl, w + ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer, note=f"top-{ctx.get('attention','index_topk')}",
                   gemm=(ctx.m, max(ih * ihd, 1), ql),
                   bytes_write=ctx.m * (ctx.get('attention', 'index_topk', default=2048) or 2048) * 4.0)


def _dsa_positions(ctx: OpCtx) -> int:
    """DSA 稀疏注意力实际位置数：top-k（跨层共享时同前一个 full 层）"""
    topk = ctx.get("attention", "index_topk", default=2048) or 2048
    return min(topk, ctx.s_kv)


@op("dsa_sparse_qk", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.index_topk",),
    doc="DSA 稀疏注意力 QKᵀ（仅 top-k 个位置）")
def _dsa_qk(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    qkhd = ctx.get("qk_head_dim")
    n = _dsa_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * qkhd
    kv = B * n * qkhd * ctx.W
    # KV cache 驻留：MLA 压缩潜向量（kv_lora + rope 分量），每位置一份
    kl = ctx.get("attention", "kv_lora_rank", default=512) or 512
    rd = ctx.get("qk_rope_head_dim", 0) or 0
    kv_cache = ctx.B * (ctx.S + ctx.So) * (kl + rd) * ctx.W
    return OpShape("dsa_sparse_qk", ctx.phase, fl, kv, bytes_kv=kv,
                   bytes_kv_cache=kv_cache,
                   layer=ctx.layer, note=f"读 top-{n} / 驻留全序列潜向量",
                   gemm=(ctx.B * ctx.seq, n, qkhd))  # per head，flops 缩放覆盖 H


@op("dsa_sparse_softmax", family="glm", when=lambda c: _is_sparse_layer(c),
    needs=("attention.index_topk",),
    doc="DSA 稀疏注意力 softmax（仅 top-k 位置，位置数同 dsa_sparse_qk）")
def _dsa_softmax(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    n = _dsa_positions(ctx)
    sc = B * H * ctx.seq * n
    # 融合内核：score 不落 HBM
    return OpShape("dsa_sparse_softmax", ctx.phase, sc * 10, 0.0,
                   layer=ctx.layer, note=f"top-{n}, fused")


@op("dsa_sparse_v", family="glm", when=lambda c: _is_sparse_layer(c), needs=("attention.index_topk",),
    doc="DSA 稀疏注意力 ·V")
def _dsa_v(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    vd = ctx.get("v_head_dim", default=256)
    n = _dsa_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * vd
    # KV 只读一次（QK 阶段已计）
    return OpShape("dsa_sparse_v", ctx.phase, fl, 0.0,
                   layer=ctx.layer, note=f"top-{n}, KV 复用",
                   gemm=(ctx.B * ctx.seq, vd, n),  # per head，flops 缩放覆盖 H
                   bytes_write=ctx.B * ctx.seq * ctx.get('num_attention_heads') * vd * ctx.W)


@op("dsa_o_proj", family="glm", when=lambda c: _is_sparse_layer(c), doc="DSA 输出投影：H·v_head_dim → d")
def _dsa_o(ctx: OpCtx):
    d = ctx.get("hidden_size")
    H = ctx.get("num_attention_heads")
    vd = ctx.get("v_head_dim", default=256)
    w = H * vd * d * ctx.W
    return OpShape("dsa_o_proj", ctx.phase, 2 * ctx.m * H * vd * d,
                   w + ctx.m * H * vd * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(d, 1), H * vd))


# ===========================================================================
# ③ MLP / MoE（GLM 三投影 + 前 K 层 dense）
# ===========================================================================
def _is_dense_mlp(ctx: OpCtx) -> bool:
    """该层是否为 dense FFN（非 MoE）。MTP 层越界时按 sparse（MoE）处理。"""
    mt = ctx.get("mlp_layer_types") or []
    if ctx.layer < len(mt):
        return mt[ctx.layer] == "dense"
    return (ctx.get("mtp_mlp_type") or "sparse") == "dense"


@op("glm_mlp", family="glm",
    doc="GLM dense MLP（SwiGLU 三投影，前 first_k_dense_replace 层用）",
    when=lambda c: _is_dense_mlp(c), needs=("intermediate_size",))
def _glm_mlp(ctx: OpCtx):
    d = ctx.get("hidden_size")
    ffn = ctx.get("intermediate_size")
    w = 3 * d * ffn * ctx.W
    return OpShape("glm_mlp", ctx.phase, 6 * ctx.m * d * ffn,
                   w + 3 * ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   note="SwiGLU dense",
                   gemm=(ctx.m, max(ffn, 1), d),
                   bytes_write=ctx.m * d * ctx.W)


@op("glm_router", family="glm",
    doc="GLM MoE 路由（scoring_func=sigmoid，noaux_tc）",
    when=lambda c: not _is_dense_mlp(c), needs=("moe.num_experts",))
def _glm_router(ctx: OpCtx):
    d = ctx.get("hidden_size")
    E = ctx.get("moe", "num_experts")
    k = ctx.get("moe", "num_experts_per_tok", default=8)
    w = d * E * ctx.W
    return OpShape("glm_router", ctx.phase, 2 * ctx.m * d * E,
                   w + 2 * ctx.m * d * ctx.W, bytes_weights=w,
                   layer=ctx.layer, note=f"sigmoid top-{k}/{E}",
                   gemm=(ctx.m, E, d))


@op("glm_expert_mlp", family="glm",
    doc="GLM 专家 FFN（gate_up 合并投影 + down，含共享专家）",
    when=lambda c: not _is_dense_mlp(c), needs=("moe.num_experts", "moe.moe_intermediate_size"))
def _glm_expert(ctx: OpCtx):
    """GLM MoE（全量视角——切分策略见 sharding.py）"""
    d = ctx.get("hidden_size")
    fe = ctx.get("moe", "moe_intermediate_size")
    k = ctx.get("moe", "num_experts_per_tok", default=8)
    sh = ctx.get("moe", "n_shared_experts", default=0) or 0
    E = ctx.get("moe", "num_experts")
    n_act = k + sh
    n_used = min(E, max(ctx.m * k, k)) + sh
    w = 3 * d * fe * n_used * ctx.W
    # 参考实现（fused gate_up_proj + 分离 _apply_gate + down）：
    #   读：输入 M·d（gate_up 一个 GEMM 读一次）+ act 读 2·M·fe + down 读 M·fe
    #   写：gate_up 输出 2·M·fe + act 输出 M·fe + 最终 M·d
    #   —— 中间张量 [M,2fe]/[M,fe] 落 LPDDR（分离算子）
    m = ctx.m
    act_bytes = (m * d + 3 * m * fe) * ctx.W
    return OpShape("glm_expert_mlp", ctx.phase, 6 * ctx.m * d * fe * n_act,
                   w + act_bytes, bytes_weights=w, layer=ctx.layer,
                   note=f"{k} 路由 + {sh} 共享",
                   gemm=(ctx.m, 2 * fe * n_act, d),
                   bytes_write=(3 * ctx.m * fe + ctx.m * d) * ctx.W)


# ===========================================================================
# ④ 视觉塔（多模态，可选）
# ===========================================================================
@op("vit_patch_embed", family="glm", when=lambda c: bool((c.get("vision") or {}).get("enabled")),
    doc="ViT patch 嵌入：Conv2d(patch×patch×C → hidden)")
def _vit_patch(ctx: OpCtx):
    v = ctx.get("vision")
    ps = v["patch_size"]
    h = v["image_size"] // ps
    n_patch = h * h
    hin, hout = v["in_channels"], v["hidden_size"]
    w = hout * hin * ps * ps * ctx.W
    return OpShape("vit_patch_embed", ctx.phase, 2 * n_patch * hout * hin * ps * ps,
                   w + n_patch * hin * ps * ps * ctx.W, bytes_weights=w,
                   layer=None, note=f"{n_patch} patches",
                   gemm=(n_patch, hout, hin * ps * ps))


@op("vit_attention", family="glm", when=lambda c: bool((c.get("vision") or {}).get("enabled")),
    doc="ViT 自注意力（含视觉 RoPE）")
def _vit_attn(ctx: OpCtx):
    v = ctx.get("vision")
    ps = v["patch_size"]
    n = (v["image_size"] // ps) ** 2 // (v.get("spatial_merge_size", 1) ** 2)
    d, H = v["hidden_size"], v["num_heads"]
    hd = d // H
    w = 4 * d * d * ctx.W                       # qkv + o
    return OpShape("vit_attention", ctx.phase,
                   4 * n * d * d + 4 * n * n * d // 2,
                   w + 4 * n * d * ctx.W, bytes_weights=w, layer=None,
                   note=f"{n} tokens, {H} heads",
                   gemm=(n, 3 * d, d))


@op("vit_mlp", family="glm", when=lambda c: bool((c.get("vision") or {}).get("enabled")),
    doc="ViT FFN（SwiGLU）")
def _vit_mlp(ctx: OpCtx):
    v = ctx.get("vision")
    ps = v["patch_size"]
    n = (v["image_size"] // ps) ** 2 // (v.get("spatial_merge_size", 1) ** 2)
    d, ffn = v["hidden_size"], v["intermediate_size"]
    w = 3 * d * ffn * ctx.W
    return OpShape("vit_mlp", ctx.phase, 6 * n * d * ffn,
                   w + 3 * n * d * ctx.W, bytes_weights=w, layer=None,
                   gemm=(n, ffn, d))


@op("vit_merger", family="glm", when=lambda c: bool((c.get("vision") or {}).get("enabled")),
    doc="视觉-文本投影（patch merger → 文本维度）")
def _vit_merger(ctx: OpCtx):
    v = ctx.get("vision")
    ps = v["patch_size"]
    sm = v.get("spatial_merge_size", 1)
    n = (v["image_size"] // ps) ** 2 // (sm * sm)
    d = v["hidden_size"] * sm * sm
    out = v["out_hidden_size"]
    pi = v.get("projection_intermediate_size", out)
    w = (d * pi + pi * out) * ctx.W
    return OpShape("vit_merger", ctx.phase, 2 * n * (d * pi + pi * out),
                   w + n * d * ctx.W, bytes_weights=w, layer=None,
                   gemm=(n, out, d))


# ---------------------------------------------------------------------------
# 族清单：glm 族的层内算子序列（含视觉塔）
# ---------------------------------------------------------------------------
OPS: tuple[str, ...] = (
    # 层前：HC pre（attn）→ 注意力前归一化
    "hc_pre_attn", "attn_norm",
    # KDA 线性注意力（34 层）
    "kda_qkv_proj", "kda_conv1d", "kda_forget_gate", "kda_beta_proj",
    "kda_core", "kda_gate", "kda_o_norm", "kda_o_proj",
    # DSA 稀疏注意力（11 层）
    "dsa_q_a_proj", "dsa_q_a_norm", "dsa_q_b_proj",
    "dsa_kv_a_proj", "dsa_kv_a_norm", "dsa_kv_b_proj",
    "dsa_indexer", "dsa_sparse_qk", "dsa_sparse_softmax", "dsa_sparse_v",
    "dsa_o_proj",
    "hc_post_attn",
    # FFN 块：HC pre → 归一化 →（dense 或 MoE）→ HC post（含残差）
    "hc_pre_ffn", "ffn_norm",
    # dense 层的 FFN 用 common 的 mlp_gate_up/mlp_act/mlp_down 三件套
    #（参考 Glm5NextTextMLP：分离 gate/up/act/down，中间张量落盘）
    "glm_router", "glm_expert_mlp",
    "hc_post_ffn",
)

GLOBAL_OPS: tuple[str, ...] = (
    "embedding", "final_norm", "lm_head", "kv_write",
    # 视觉塔（多模态，可选）
    "vit_patch_embed", "vit_attention", "vit_mlp", "vit_merger",
)


# ---------------------------------------------------------------------------
# 参数量估算（族专属结构）
# ---------------------------------------------------------------------------
def estimate_params(spec) -> dict[str, float]:
    """GLM 系参数量：KDA 线性注意力 + DSA 稀疏注意力 + MoE + 视觉塔"""
    p = spec.params
    d, L, V = p["hidden_size"], p["num_hidden_layers"], p["vocab_size"]
    H = p["num_attention_heads"]
    a = p.get("attention", {})
    la = p.get("linear_attention", {})
    ql, kl = a.get("q_lora_rank", 0), a.get("kv_lora_rank", 0)
    qkhd, vd = p.get("qk_head_dim", 0), p.get("v_head_dim", 0)
    lin_h = la.get("num_heads", H)
    lin_hd = la.get("head_dim", 128)
    qkv_dim = lin_h * lin_hd
    lt = spec.layer_types()
    sparse_layers = sum(1 for t in lt[:L] if t == "deepseek_sparse_attention")
    lin_layers = L - sparse_layers
    # 稀疏层参数
    dsa = (d * ql + ql * H * qkhd
           + d * (kl + p.get("qk_rope_head_dim", 0))
           + kl * H * (p.get("qk_nope_head_dim", 0) + vd)
           + H * vd * d)
    # KDA 层参数
    kda = (3 * d * qkv_dim                      # q/k/v_proj
           + 3 * qkv_dim * la.get("short_conv_kernel_size", 4)
           + (d * lin_hd + lin_hd * qkv_dim)    # forget gate
           + d * lin_h                # beta
           + (d * lin_hd + lin_hd * qkv_dim)    # gate
           + qkv_dim * d)                       # o_proj
    # 逐层 MLP
    moe = p.get("moe")
    mt = p.get("mlp_layer_types") or []
    dense_n = sum(1 for t in mt[:L] if t == "dense")
    perm = p.get("intermediate_size", 0)
    if moe:
        all_e = 3 * d * moe["moe_intermediate_size"] * (moe["num_experts"] + moe.get("n_shared_experts", 0)) + d * moe["num_experts"]
        act_e = 3 * d * moe["moe_intermediate_size"] * (moe["num_experts_per_tok"] + moe.get("n_shared_experts", 0)) + d * moe["num_experts"]
    else:
        all_e = act_e = 3 * d * perm
    ffn_all = dense_n * (3 * d * perm) + (L - dense_n) * all_e
    ffn_act = dense_n * (3 * d * perm) + (L - dense_n) * act_e
    # HC：无 hyper_connections 字段的模型（GLM-5.3 主模型）为 0
    if p.get("hyper_connections"):
        hc_mult = p["hyper_connections"].get("hc_mult", 1)
        # HC 精确结构（每层 attn/ffn 各一组，见 modeling_glm5_next.py）
        mix_hc = (2 + hc_mult) * hc_mult
        hc = 2 * (mix_hc * (hc_mult * d) + mix_hc + 3) * L
    else:
        hc = 0.0
    # indexer 权重：只有 full 层持有（shared 层复用 full 层的索引器权重）
    it = a.get("indexer_types", "full")
    if isinstance(it, (list, tuple)):
        n_full_idx = sum(1 for t in it[:L] if str(t) == "full")
    else:
        n_full_idx = sparse_layers        # 标量 = 所有稀疏层都算
    ih, ihd = a.get("index_n_heads", 0) or 0, a.get("index_head_dim", 0) or 0
    kpool = a.get("index_kpool", 1) or 1
    idx_w = n_full_idx * (ql * ih * ihd + d * ihd + d * ih
                          + kpool * ihd + ihd * d)
    vis = 0.0
    v = p.get("vision")
    if v and v.get("enabled"):
        vd_, vf, vdep = v["hidden_size"], v["intermediate_size"], v["depth"]
        vis = vdep * (4 * vd_ * vd_ + 3 * vd_ * vf) + vd_ * 3 * v["patch_size"] ** 2
    norms = 2 * d * L                     # 每层 attn_norm + ffn_norm
    total = (dsa * sparse_layers + kda * lin_layers + ffn_all + hc + norms
             + d * V * 2 + vis + idx_w)
    active = (dsa * sparse_layers + kda * lin_layers + ffn_act + hc + norms
              + d * V * 2 + vis + idx_w)
    # MTP 层（num_nextn_predict_layers）：一整层（DSA 注意力）+ 三个专属投影
    #   eh_proj: 2d → d（拼接后投影）| enorm / hnorm: 两个 RMSNorm（各 d）
    n_mtp = p.get("num_nextn_predict_layers", 0) or 0
    if n_mtp:
        mtp_layer = dsa + all_e + hc                      # 一层（稀疏注意力 + MoE + HC）
        mtp_extra = 2 * d * d + 2 * d                     # eh_proj + 两个 norm
        total += (mtp_layer + mtp_extra) * n_mtp
        active += (dsa + act_e + hc + mtp_extra) * n_mtp

    return {"params_total": total, "params_active": active}
