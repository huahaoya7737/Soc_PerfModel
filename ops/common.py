#!/usr/bin/env python3
"""ops/common.py · 通用算子（各模型族共用）

覆盖所有常见 LLM 的基础组件：归一化、FFN、嵌入、输出、残差、RoPE。
形状参数通过 ctx.get(...) 从 model YAML 读取。
"""
from __future__ import annotations

from .base import OpCtx, OpShape, norm_bytes, norm_flops, op


# ===========================================================================
# 归一化族
# ===========================================================================
@op("rmsnorm", family="common", doc="RMSNorm（Llama/Qwen/DeepSeek/GLM 通用）")
def _rmsnorm(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("rmsnorm", ctx.phase, norm_flops(ctx.m, d),
                   norm_bytes(ctx.m, d, ctx.W), layer=ctx.layer)


@op("final_norm", family="common", doc="末层归一化（LM head 之前一次）")
def _final_norm(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("final_norm", ctx.phase, norm_flops(ctx.m, d),
                   norm_bytes(ctx.m, d, ctx.W), layer=None)


@op("layernorm", family="common",
    when=lambda c: (c.get("norm_type") or "rms").lower() == "layer",
    doc="LayerNorm（GPT 系；含均值中心化，FLOPs 同 7MN 口径）")
def _layernorm(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("layernorm", ctx.phase, norm_flops(ctx.m, d),
                   norm_bytes(ctx.m, d, ctx.W), layer=ctx.layer)


def _dense_mlp_ok(ctx: OpCtx) -> bool:
    """dense MLP 仅在非 MoE 且配了 intermediate_size 时启用"""
    if ctx.get("moe"):
        return False
    return bool(ctx.get("intermediate_size"))


# ===========================================================================
# FFN 族（Dense）
# ===========================================================================
@op("mlp_up", family="common", doc="单投影升维 d→ffn",
    when=lambda c: not c.get("moe"), needs=("intermediate_size",))
def _mlp_up(ctx: OpCtx):
    d, ffn = ctx.get("hidden_size"), ctx.get("intermediate_size")
    w = d * ffn * ctx.W
    fl = 2 * ctx.m * d * ffn
    return OpShape("mlp_up", ctx.phase, fl, w + ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(ffn, 1), d))


@op("mlp_gate_up", family="common", doc="SwiGLU 双投影（gate + up），各 d→ffn",
    when=lambda c: _is_dense_mlp(c), needs=("intermediate_size",))
def _mlp_gate_up(ctx: OpCtx):
    d, ffn = ctx.get("hidden_size"), ctx.get("intermediate_size")
    w = 2 * d * ffn * ctx.W
    fl = 4 * ctx.m * d * ffn
    return OpShape("mlp_gate_up", ctx.phase, fl, w + ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer, note="SwiGLU gate+up",
                   gemm=(ctx.m, max(2 * ffn, 1), d),
                   bytes_write=2 * ctx.m * max(ffn, 1) * ctx.W)


@op("mlp_down", family="common", doc="降维投影 ffn→d",
    when=lambda c: _is_dense_mlp(c), needs=("intermediate_size",))
def _mlp_down(ctx: OpCtx):
    d, ffn = ctx.get("hidden_size"), ctx.get("intermediate_size")
    w = ffn * d * ctx.W
    fl = 2 * ctx.m * ffn * d
    return OpShape("mlp_down", ctx.phase, fl, w + ctx.m * ffn * ctx.W,
                   bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(d, 1), max(ffn, 1)))


@op("mlp_act", family="common", doc="FFN 激活（SiLU/GELU/SwiGLU 的乘）",
    when=lambda c: _is_dense_mlp(c), needs=("intermediate_size",))
def _mlp_act(ctx: OpCtx):
    ffn = ctx.get("intermediate_size")
    return OpShape("mlp_act", ctx.phase, 2 * ctx.m * ffn,
                   3 * ctx.m * ffn * ctx.W, layer=ctx.layer)


# ===========================================================================
# 注意力投影（通用形态：QKV 融合 / 分离）
# ===========================================================================
@op("qkv_proj", family="common", doc="融合 QKV 投影（MHA/GQA）：d → (H+2kvH)·hd")
def _qkv_proj(ctx: OpCtx):
    d = ctx.get("hidden_size")
    H = ctx.get("num_attention_heads")
    kvH = ctx.get("num_key_value_heads", default=H)
    hd = ctx.get("head_dim")
    w = (H + 2 * kvH) * hd * d * ctx.W
    fl = 2 * ctx.m * (H + 2 * kvH) * hd * d
    return OpShape("qkv_proj", ctx.phase, fl, w + ctx.m * d * ctx.W,
                   bytes_weights=w, layer=ctx.layer,
                   note=f"GQA {H}:{kvH}" if kvH != H else "MHA",
                   gemm=(ctx.m, max((H + 2 * kvH) * hd, 1), d))


@op("q_proj", family="common", doc="分离 Q 投影（MHA）")
def _q_proj(ctx: OpCtx):
    d, H, hd = ctx.get("hidden_size"), ctx.get("num_attention_heads"), ctx.get("head_dim")
    w = H * hd * d * ctx.W
    return OpShape("q_proj", ctx.phase, 2 * ctx.m * H * hd * d,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(H * hd, 1), d))


@op("k_proj", family="common", doc="分离 K 投影（MHA）")
def _k_proj(ctx: OpCtx):
    d, kvH, hd = ctx.get("hidden_size"), ctx.get("num_key_value_heads"), ctx.get("head_dim")
    w = kvH * hd * d * ctx.W
    return OpShape("k_proj", ctx.phase, 2 * ctx.m * kvH * hd * d,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, kvH * hd, d))


@op("v_proj", family="common", doc="分离 V 投影（MHA）")
def _v_proj(ctx: OpCtx):
    d, kvH, hd = ctx.get("hidden_size"), ctx.get("num_key_value_heads"), ctx.get("head_dim")
    w = kvH * hd * d * ctx.W
    return OpShape("v_proj", ctx.phase, 2 * ctx.m * kvH * hd * d,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, kvH * hd, d))


@op("o_proj", family="common", doc="输出投影 d→d")
def _o_proj(ctx: OpCtx):
    d = ctx.get("hidden_size")
    w = d * d * ctx.W
    return OpShape("o_proj", ctx.phase, 2 * ctx.m * d * d,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=ctx.layer,
                   gemm=(ctx.m, max(d, 1), d))


# ===========================================================================
# 注意力核心（QK / softmax / V）
# ===========================================================================
def _attn_positions(ctx: OpCtx) -> int:
    """注意力参与的位置数（子类可覆盖；默认全序列）"""
    return ctx.s_kv


@op("attn_qk", family="common", doc="QKᵀ 打分（稠密）")
def _attn_qk(ctx: OpCtx):
    B, H, hd = ctx.B, ctx.get("num_attention_heads"), ctx.get("head_dim")
    kvH = ctx.get("num_key_value_heads", default=H)
    n = _attn_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * hd
    kv = B * kvH * hd * n * ctx.W
    # KV cache 驻留：全部位置 × K+V（峰值 = S+So）
    kv_cache = 2 * B * (ctx.S + ctx.So) * kvH * hd * ctx.W
    return OpShape("attn_qk", ctx.phase, fl, kv, bytes_kv=kv,
                   bytes_kv_cache=kv_cache, layer=ctx.layer)


@op("attn_softmax", family="common", doc="注意力 softmax（融合内核：score 不落 HBM）")
def _attn_softmax(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    n = _attn_positions(ctx)
    sc = B * H * ctx.seq * n
    # FlashAttention 风格：score 矩阵在寄存器/共享内存中，不写回 HBM
    return OpShape("attn_softmax", ctx.phase, sc * 10, 0.0, layer=ctx.layer,
                   note="fused: score 不物化")


@op("attn_v", family="common", doc="注意力加权求和（融合内核：KV 与 QK 共用一次读）")
def _attn_v(ctx: OpCtx):
    B, H, hd = ctx.B, ctx.get("num_attention_heads"), ctx.get("head_dim")
    n = _attn_positions(ctx)
    fl = 2 * B * H * ctx.seq * n * hd
    # KV 在融合内核里只读一次（在 QK 阶段计入），此处不重复计；
    # 但注意力输出（m × H × hd）要写回 DRAM
    return OpShape("attn_v", ctx.phase, fl, 0.0,
                   bytes_write=ctx.m * H * hd * ctx.W,
                   layer=ctx.layer, note="fused: KV 复用，计入输出写回")


# ===========================================================================
# 位置编码 / 嵌入 / 输出
# ===========================================================================
@op("rope", family="common", doc="旋转位置编码（RoPE）")
def _rope(ctx: OpCtx):
    B, H = ctx.B, ctx.get("num_attention_heads")
    hd = ctx.get("head_dim")
    rd = ctx.get("rope_head_dim", default=hd)
    # Q 与 K 各应用一次；按元素数计（sin/cos/mul）
    n_qk = B * ctx.seq * H * rd + B * ctx.seq * ctx.get("num_key_value_heads", default=H) * rd
    return OpShape("rope", ctx.phase, 3 * n_qk, 2 * n_qk * ctx.W, layer=ctx.layer)


@op("embedding", family="common", doc="词嵌入查表")
def _embedding(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("embedding", ctx.phase, 0.0, ctx.m * d * ctx.W,
                   bytes_weights=ctx.m * d * ctx.W,    # 读的表行（权重→HBF）
                   bytes_write=ctx.m * d * ctx.W,      # 输出激活（→LPDDR）
                   layer=None, note="查表（带宽主导）")


@op("position_embedding", family="common",
    when=lambda c: (c.get("positional_encoding") or "rope").lower() in ("learned", "absolute"),
    doc="绝对位置嵌入（GPT 系）")
def _position_embedding(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("position_embedding", ctx.phase, 0.0, ctx.m * d * ctx.W, layer=None)


@op("lm_head", family="common", doc="词表投影 d→V")
def _lm_head(ctx: OpCtx):
    d, V = ctx.get("hidden_size"), ctx.get("vocab_size")
    w = d * V * ctx.W
    return OpShape("lm_head", ctx.phase, 2 * ctx.m * d * V,
                   w + ctx.m * d * ctx.W, bytes_weights=w, layer=None,
                   note="词表并行（切分见 sharding.py）",
                   gemm=(ctx.m, max(V, 1), d))


# ===========================================================================
# 残差与 KV
# ===========================================================================
@op("residual_add", family="common",
    when=lambda c: not c.get("hyper_connections"),
    doc="残差相加（无 HC 的模型用）")
def _residual_add(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("residual_add", ctx.phase, ctx.m * d, 3 * ctx.m * d * ctx.W,
                   layer=ctx.layer)


@op("kv_write", family="common", doc="KV cache 写入（decode 每步）",
    when=lambda c: bool(c.get("num_key_value_heads") or c.get("num_attention_heads")))
def _kv_write(ctx: OpCtx):
    kvH = ctx.get("num_key_value_heads") or ctx.get("num_attention_heads")
    # head_dim 可能为 0（GLM 用 qk_head_dim/v_head_dim），依次回退
    hd = ctx.get("head_dim") or ctx.get("qk_head_dim") or ctx.get("v_head_dim")
    if not kvH or not hd:
        return None
    return OpShape("kv_write", ctx.phase, 0.0, 2 * ctx.B * kvH * hd * ctx.W,
                   bytes_kv=2 * ctx.B * kvH * hd * ctx.W, layer=None,
                   note="K+V 写入")


@op("kv_read", family="common",
    when=lambda c: bool(c.get("emit_kv_read")),   # 默认关闭：注意力内已计 KV 读
    doc="KV cache 读取（可选独立统计；默认关闭避免重复）")
def _kv_read(ctx: OpCtx):
    kvH = ctx.get("num_key_value_heads") or ctx.get("num_attention_heads")
    hd = ctx.get("head_dim") or ctx.get("qk_head_dim") or ctx.get("v_head_dim")
    if not kvH or not hd:
        return None
    b = 2 * ctx.B * ctx.s_kv * kvH * hd * ctx.W
    return OpShape("kv_read", ctx.phase, 0.0, b, bytes_kv=b, layer=ctx.layer)


# ===========================================================================
# 归一化（位置特化：注意力前 / FFN 前）
# 依据：两个模型每层都有 input_layernorm + post_attention_layernorm
# ===========================================================================
@op("attn_norm", family="common", doc="注意力前归一化（input_layernorm）")
def _attn_norm(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("attn_norm", ctx.phase, norm_flops(ctx.m, d),
                   norm_bytes(ctx.m, d, ctx.W), layer=ctx.layer)


@op("ffn_norm", family="common", doc="FFN 前归一化（post_attention_layernorm）")
def _ffn_norm(ctx: OpCtx):
    d = ctx.get("hidden_size")
    return OpShape("ffn_norm", ctx.phase, norm_flops(ctx.m, d),
                   norm_bytes(ctx.m, d, ctx.W), layer=ctx.layer)


# ===========================================================================
# Hyper-Connections（HC）
# 依据：V4 的 Block.forward / GLM 的 DecoderLayer.forward —— 每层两处：
#   attn 块：hc_pre → attn_norm → attn → hc_post
#   ffn  块：hc_pre → ffn_norm  → ffn  → hc_post
# 因此每层共有 4 次 HC 运算、2 个 norm。
# ===========================================================================
def _hc_mult(ctx: OpCtx) -> int:
    return ctx.get("hyper_connections", "hc_mult", default=1) or 1


def _hc_mix(ctx: OpCtx) -> int:
    m = _hc_mult(ctx)
    return (2 + m) * m


def _hc_pre_shape(ctx: OpCtx, tag: str) -> OpShape:
    """hc_pre：hc 份隐藏态 → 1（学到的 mix 投影 + Sinkhorn 权重）"""
    d, mult, mh = ctx.get("hidden_size"), _hc_mult(ctx), _hc_mix(ctx)
    w = mh * mult * d * ctx.W
    return OpShape(f"hc_pre_{tag}", ctx.phase, 2 * ctx.m * mh * mult * d,
                   w + mult * ctx.m * d * ctx.W, bytes_weights=w,
                   bytes_write=ctx.m * d * ctx.W,
                   layer=ctx.layer, note=f"HC×{mult} 收拢为 1 份")


def _hc_post_shape(ctx: OpCtx, tag: str) -> OpShape:
    """hc_post：1 → hc 份（post 权重 + comb 组合矩阵 + 残差）"""
    d, mult = ctx.get("hidden_size"), _hc_mult(ctx)
    return OpShape(f"hc_post_{tag}", ctx.phase, 2 * ctx.m * mult * d * mult,
                   mult * ctx.m * d * ctx.W, bytes_write=mult * ctx.m * d * ctx.W,
                   layer=ctx.layer, note=f"HC×{mult} 展开")


@op("hc_pre_attn", family="common", when=lambda c: bool(c.get("hyper_connections")),
    needs=("hyper_connections.hc_mult",), doc="注意力块的 HC pre")
def _hc_pre_attn(ctx: OpCtx):
    return _hc_pre_shape(ctx, "attn")


@op("hc_post_attn", family="common", when=lambda c: bool(c.get("hyper_connections")),
    needs=("hyper_connections.hc_mult",), doc="注意力块的 HC post（含残差）")
def _hc_post_attn(ctx: OpCtx):
    return _hc_post_shape(ctx, "attn")


@op("hc_pre_ffn", family="common", when=lambda c: bool(c.get("hyper_connections")),
    needs=("hyper_connections.hc_mult",), doc="FFN 块的 HC pre")
def _hc_pre_ffn(ctx: OpCtx):
    return _hc_pre_shape(ctx, "ffn")


@op("hc_post_ffn", family="common", when=lambda c: bool(c.get("hyper_connections")),
    needs=("hyper_connections.hc_mult",), doc="FFN 块的 HC post（含残差）")
def _hc_post_ffn(ctx: OpCtx):
    return _hc_post_shape(ctx, "ffn")


# ===========================================================================
# 通信族（多卡）
# ===========================================================================
def _is_dense_mlp(ctx: OpCtx) -> bool:
    """该层的 FFN 是否 dense（决定 ag/rs 的次数：dense 块也要一对）"""
    mt = ctx.get("mlp_layer_types") or []
    if ctx.layer < len(mt):
        return str(mt[ctx.layer]) == "dense"
    return not bool(ctx.get("moe"))     # 无逐层数组：无 moe 段 = dense 模型


@op("allreduce", family="common",
    doc="层尾 allreduce（AllReduceEP 布局：块尾一次归约）",
    when=lambda c: c.tp > 1 and c.parallel_mode != "dispatch")
def _allreduce(ctx: OpCtx):
    """层尾 allreduce = 归约计算 + gather/scatter 搬运（复合操作）

    flops：分布式归约——每卡做 (N-1)·data/N 个元素加法（N = tp），
           在 vector core 上执行（逐元素加法）
    bytes：全量数据体 2·M·d（ring 语义：收+发各一份），每卡量由 sharding 推导
    path：LINK（ring 等效搬运道）+ LPDDR（读出/写回中转）
    """
    d = ctx.get("hidden_size")
    N = ctx.tp
    data = 2 * ctx.m * d * ctx.W
    # 归约计算：每卡 (N-1)/N 份数据 × 加 N-1 次 → (N-1)²·data/(N·W) 个元素加法
    # 每个 2 FLOPs，总计 2·(N-1)²·data/(N·W)
    reduce_flops = 2.0 * (N - 1) * data / N / ctx.W if N > 1 else 0.0
    return OpShape("allreduce", ctx.phase, reduce_flops, data,
                   layer=ctx.layer, note="层尾归约（AllReduceEP）")


@op("all2all", family="common",
    doc="EP 专家路由 all-to-all（dispatch + combine 两趟）",
    when=lambda c: (c.get("ep", default=1) or 1) > 1
                   and c.parallel_mode == "dispatch"
                   and not _is_dense_mlp(c),
    needs=("moe.num_experts_per_tok",))
def _all2all(ctx: OpCtx):
    """MoE 层的专家分发/汇合（全量视角的数据体）

    dispatch：M·k 个 token-expert 对各携带 d 发往专家所在卡
    combine：专家结果送回 token 所在卡 —— 两趟，总流量 2·M·k·d
    每卡通信量由 sharding._COMM 推导（dispatch 模式）
    """
    d = ctx.get("hidden_size")
    k = ctx.get("moe", "num_experts_per_tok")
    b = 2 * ctx.m * k * d * ctx.W
    return OpShape("all2all", ctx.phase, 0.0, b,
                   layer=ctx.layer, note="EP dispatch+combine")


@op("all_gather", family="common", doc="SP: 分片→全量（attention 前全拼回）",
    when=lambda c: c.tp > 1 and c.parallel_mode == "dispatch")
def _all_gather(ctx: OpCtx):
    """全量视角：被聚合的数据体 M·d。每卡接收 (tp-1)/tp 份。"""
    d = ctx.get("hidden_size")
    b = ctx.m * d * ctx.W
    rows = [OpShape("all_gather", ctx.phase, 0.0, b,
                    layer=ctx.layer, note="attention 前（QKV 列并行需全量）")]
    if _is_dense_mlp(ctx):
        rows.append(OpShape("all_gather", ctx.phase, 0.0, b,
                            layer=ctx.layer, note="dense FFN 前（列并行需全量）"))
    return rows


@op("reduce_scatter", family="common", doc="SP: 归约+分片（attention 后）",
    when=lambda c: c.tp > 1 and c.parallel_mode == "dispatch")
def _reduce_scatter(ctx: OpCtx):
    """全量视角：被归约散射的数据体 M·d。每卡发送 (tp-1)/tp 份。"""
    d = ctx.get("hidden_size")
    b = ctx.m * d * ctx.W
    rows = [OpShape("reduce_scatter", ctx.phase, 0.0, b,
                    layer=ctx.layer, note="attention 后（部分和归约+散射成分片）")]
    if _is_dense_mlp(ctx):
        rows.append(OpShape("reduce_scatter", ctx.phase, 0.0, b,
                            layer=ctx.layer, note="dense FFN 后"))
    return rows


# ---------------------------------------------------------------------------
# 族清单：该族提供的算子（供 compiler 组装）
# ---------------------------------------------------------------------------
# 「通用底座」：所有族都会用的基础算子
# （不含标准注意力投影——那是 standard 族的专属，DeepSeek/GLM 有各自的注意力实现）
OPS: tuple[str, ...] = (
    # 归一化
    "attn_norm", "ffn_norm", "final_norm",
    # FFN（Dense；MoE 模型下由 when 自动跳过）
    "mlp_up", "mlp_gate_up", "mlp_down", "mlp_act",
    # 嵌入 / 输出
    "embedding", "lm_head",
    # KV 写入
    "kv_write",
    # Hyper-Connections（每层 4 次：attn/ffn 各 pre+post）
    "hc_pre_attn", "hc_post_attn", "hc_pre_ffn", "hc_post_ffn",
    # 通信
    "allreduce", "all2all", "all_gather", "reduce_scatter",
)

# 「标准注意力族」：标准 MHA/GQA 模型的完整算子集（供 standard 族使用）
# 独立成组，避免并入其他族时与族特有的注意力算子重复
STANDARD_OPS: tuple[str, ...] = (
    "qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj",
    "attn_qk", "attn_softmax", "attn_v", "rope",
    "position_embedding", "residual_add", "kv_read",
    "rmsnorm", "layernorm",
)

GLOBAL_OPS: tuple[str, ...] = (
    "embedding", "position_embedding", "lm_head", "kv_read", "kv_write",
)
