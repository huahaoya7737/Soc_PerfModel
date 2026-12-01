#!/usr/bin/env python3
"""ops/comm.py · 通信算子（独立模块）

通信算子的选取依据（从推理框架查证，不是从 HF 参考实现）：

┌────────────────────────────────────────────────────────────────┐
│ 通信模式选取指南（加新模型时看这里）                              │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│ 问题 1：模型用 TP 做注意力吗？                                    │
│   → 是 → allreduce_attn（o_proj 后，归约 TP 部分和）             │
│          这是 RowParallelLinear 内置的 allreduce                 │
│          vLLM 的 o_proj 都有 reduce_results=True               │
│   → 否 → 无                                                     │
│                                                                │
│ 问题 2：模型的 MoE 部分用什么并行方式？                            │
│   → AllReduceEP（tp==ep，GLM-5.3 方式）                         │
│     → allreduce（层尾，合并路由+共享专家部分和）                   │
│       依据：HuggingFace PR #51478 / vLLM glm4_moe              │
│                                                                │
│   → dispatch/combine（a2a，DeepSeek 方式）                       │
│     → all2all（MoE 的 token 分发/汇合）                          │
│     → allreduce（仅共享专家的 TP 部分和）                         │
│       依据：vLLM deepseek_v2 / FusedMoE use_all2all_kernels    │
│                                                                │
│   → 无 MoE（dense 模型）                                        │
│     → allreduce（FFN down_proj 的 TP 部分和）                    │
│                                                                │
│ 问题 3：查证方式                                                │
│   HF 参考实现（modeling_*.py）→ 单机，不含通信                    │
│   真实通信 → vLLM 源码 / SGLang / 部署文档                      │
│   关键搜索：grep "all_reduce\|all_to_all\|dispatch\|combine"    │
│            vllm/model_executor/models/<arch>.py                │
│                                                                │
│ 每层通信事件数：                                                │
│   AllReduceEP：2 次（allreduce_attn + allreduce）               │
│   dispatch：  3 次（allreduce_attn + a2a + allreduce_shared）   │
│   dense：     2 次（allreduce_attn + allreduce）                │
│                                                                │
└────────────────────────────────────────────────────────────────┘

通信算子的 when 条件：
  allreduce_attn:  tp > 1（不管 parallel_mode——attention TP 总有部分和）
  allreduce:       tp > 1（不管 parallel_mode——共享专家/dense FFN 总有部分和）
                   含义随模式变：
                   · allreduce_ep → 合并路由+共享专家部分和
                   · dispatch     → 仅共享专家部分和
                   · dense        → FFN down_proj 部分和
  all2all:         ep > 1 AND parallel_mode == dispatch（MoE token 分发）
"""
from __future__ import annotations

from ops.base import OpCtx, OpShape, op
from ops.stages import VECTOR_OPS  # noqa: F401（确保 stages 已加载）


# ---------------------------------------------------------------------------
# allreduce_attn：attention 后的部分和归约（TP）
# ---------------------------------------------------------------------------
@op("allreduce_attn", family="common",
    doc="attention 后 allreduce（o_proj TP 部分和归约，在 ffn_norm 之前）",
    when=lambda c: c.tp > 1)
def _allreduce_attn(ctx: OpCtx):
    """attention 的 TP 部分和归约

    位置：o_proj 之后、ffn_norm 之前
    原因：RMSNorm 非线性——必须先归约得到完整 [M, d] 才能做 norm
    N：TP 组大小（每卡 H/tp 头的 o_proj partial）

    依据：vLLM 的 o_proj 是 RowParallelLinear(reduce_results=True)
          内部在 transform_output_post_forward 里调 dist.all_reduce
    """
    d = ctx.get("hidden_size")
    N = ctx.tp
    data = ctx.m * d * ctx.W
    reduce_flops = 2.0 * (N - 1) * data / N / ctx.W if N > 1 else 0.0
    return OpShape("allreduce_attn", ctx.phase, reduce_flops, data,
                   layer=ctx.layer, note="attention 后（o_proj 部分和）")


# ---------------------------------------------------------------------------
# allreduce：MoE/FFN 后的部分和归约
# ---------------------------------------------------------------------------
@op("allreduce", family="common",
    doc="MoE/FFN 后 allreduce（部分和归约——含义随并行模式变）",
    when=lambda c: c.tp > 1)
def _allreduce(ctx: OpCtx):
    """MoE 或 dense FFN 的部分和归约

    位置：MoE/FFN 块之后、下一层之前

    含义（随 parallel_mode 变）：
    · allreduce_ep（GLM-5.3）：
        合并归约——路由专家（EP 部分和）+ 共享专家（TP 部分和）
        先相加再归约一次（allreduce 线性）
        前提：tp == ep（同一组卡的部分和才能先加）
        依据：HuggingFace PR #51478
    · dispatch（DeepSeek）：
        仅共享专家的 TP 部分和（路由专家走 a2a，不走 allreduce）
        依据：vLLM shared_experts down_proj 是 RowParallelLinear
    · dense（无 MoE）：
        FFN down_proj 的 TP 部分和

    N：max(ep, tp)（两组部分和的并集卡数）
    """
    d = ctx.get("hidden_size")
    N = max(ctx.ep, ctx.tp)  # ep 组（从 runtime 传入 OpCtx）
    data = ctx.m * d * ctx.W
    reduce_flops = 2.0 * (N - 1) * data / N / ctx.W if N > 1 else 0.0
    return OpShape("allreduce", ctx.phase, reduce_flops, data,
                   layer=ctx.layer, note="MoE/FFN 后（部分和归约）")


# ---------------------------------------------------------------------------
# all2all：MoE 的 token 分发/汇合（仅 dispatch 模式）
# ---------------------------------------------------------------------------
@op("all2all", family="common",
    doc="EP 专家路由 all-to-all（dispatch + combine 两趟）",
    when=lambda c: (c.get("ep", default=1) or 1) > 1
                   and c.parallel_mode == "dispatch"
                   and not _is_dense_mlp(c),
    needs=("moe.num_experts_per_tok",))
def _all2all(ctx: OpCtx):
    """MoE 层的 token 分发/汇合（dispatch 模式）

    dispatch：M·k 个 token-expert 对各携带 d（激活）发往专家所在卡
    combine：专家结果（d）送回 token 所在卡 —— 两趟，总流量 2·M·k·d
    每卡通信量由 sharding._COMM 推导（dispatch 模式）

    依据：vLLM FusedMoE use_all2all_kernels / SGLang
          DeepSeek 部署模式（区别于 GLM 的 AllReduceEP）
    """
    d = ctx.get("hidden_size")
    k = ctx.get("moe", "num_experts_per_tok")
    b = 2 * ctx.m * k * d * ctx.W
    return OpShape("all2all", ctx.phase, 0.0, b,
                   layer=ctx.layer, note="EP dispatch+combine")


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def _is_dense_mlp(ctx: OpCtx) -> bool:
    """当前层是否 dense FFN（非 MoE）"""
    mlt = ctx.get("mlp_layer_types")
    if mlt is not None and isinstance(mlt, list):
        mt = mlt[ctx.layer] if ctx.layer < len(mlt) else "sparse"
        return str(mt) == "dense"
    return not bool(ctx.get("moe"))



# ---------------------------------------------------------------------------
# all_gather / reduce_scatter：SP（序列并行）模式的原语
# 当前不启用（when=False）——vLLM 的 use_sequence_parallel_moe 可选路径
# ---------------------------------------------------------------------------
@op("all_gather", family="common", doc="SP: 分片→全量",
    when=lambda c: False)
def _all_gather(ctx: OpCtx):
    """SP 模式：分片数据拼回全量（vLLM sequence_parallel_chunk 后的 all_gather）"""
    d = ctx.get("hidden_size")
    b = ctx.m * d * ctx.W
    return OpShape("all_gather", ctx.phase, 0.0, b,
                   layer=ctx.layer, note="SP 分片→全量")


@op("reduce_scatter", family="common", doc="SP: 归约+分片",
    when=lambda c: False)
def _reduce_scatter(ctx: OpCtx):
    """SP 模式：归约并散射成分片（vLLM use_sequence_parallel_moe 的入口）"""
    d = ctx.get("hidden_size")
    b = ctx.m * d * ctx.W
    return OpShape("reduce_scatter", ctx.phase, 0.0, b,
                   layer=ctx.layer, note="SP 归约→分片")


# 通信算子名单（供 sharding.py 等导入——唯一来源）
COMM_OPS: tuple[str, ...] = ("allreduce_attn", "allreduce", "all2all",
                             "all_gather", "reduce_scatter")
