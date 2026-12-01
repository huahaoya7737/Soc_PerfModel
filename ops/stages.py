#!/usr/bin/env python3
"""ops/stages.py · 算子数据流阶段划分

用途：为「模型执行图（dataflow）」提供算子间的先后关系。

设计：
  - 每个算子属于一个 stage（阶段），stage 之间按 STAGE_ORDER 顺序流动
  - 同一 stage 内的算子并行（如 KDA 的 q/k/v 三路投影）
  - 完整性校验：所有已注册算子都必须有 stage，否则导入即报错
    （避免新增算子后执行图漏画）

阶段语义（一个 Transformer 层的典型数据流）：

    in → pre → qproj ─┐
              kvproj ─┼→ attn → oproj → post → ffn_pre → router → ffn → out
              compress┘
"""
from __future__ import annotations

# 阶段顺序（数字越小越靠前；同号 = 并行）
STAGE_ORDER: tuple[str, ...] = (
    "in",        # 嵌入
    "pre",       # 层前归一化 / HC pre
    "qproj",     # Q 投影（含低秩两段）
    "kvproj",    # KV 投影（含低秩/GQA/MQA）
    "compress",  # KV 压缩与稀疏索引
    "attn",      # 注意力核心（QK / softmax / V）
    "oproj",     # 输出投影
    "post",      # 层后残差 / HC post
    "ffn_pre",   # FFN 前归一化
    "router",    # MoE 路由
    "ffn",       # FFN / 专家
    "ffn_post",  # FFN 后残差 / HC post
    "out",       # 末层归一化 + lm_head
    "comm",      # 通信（跨设备，与计算并行）
)

# ---------------------------------------------------------------------------
# 计算通道分类（唯一来源——hw_model 和 analyzer 都从这里取）
# ---------------------------------------------------------------------------
# vector 通道：纯逐元素/归约计算（norm、softmax、激活、残差加）
# tensor 通道：矩阵乘（GEMM）和含线性投影的混合操作
VECTOR_OPS: frozenset[str] = frozenset({
    # 归一化（reduce + 逐元素缩放）——纯逐元素
    "rmsnorm", "layernorm", "attn_norm", "ffn_norm", "final_norm", "kv_norm",
    "dsa_q_a_norm", "dsa_kv_a_norm", "kda_o_norm",
    # 注意力 softmax（逐元素 exp / 归一化）
    "attn_softmax", "sparse_attn_softmax", "dsa_sparse_softmax",
    # 激活函数
    "mlp_act",
    # 残差加
    "residual_add",
    # HC post：post·x + Σ comb·residual，纯逐元素
    "hc_post_attn", "hc_post_ffn",
    # 纯存储操作（无计算、带宽受限——时间由搬运主导）
    "embedding", "kv_write", "kv_read",
})
# 注：router / hc_pre 含 F.linear → tensor；attn_qk/v → tensor；embedding → 带宽主导

# 算子 → stage（必须覆盖全部已注册算子）
STAGE_OF: dict[str, str] = {
    # --- 嵌入 / 输出 ---
    "embedding": "in",
    "position_embedding": "in",
    "final_norm": "out",
    "lm_head": "out",

    # --- 层前 ---
    "rmsnorm": "pre",
    "layernorm": "pre",
    "attn_norm": "pre",
    "ffn_norm": "ffn_pre",
    "hc_pre_attn": "pre",
    "hc_post_attn": "post",
    "hc_pre_ffn": "post",
    "hc_post_ffn": "ffn_post",

    # --- Q 投影 ---
    "q_proj": "qproj",
    "qkv_proj": "qproj",          # 融合 QKV 视作 Q 阶段（KV 同时产出）
    "q_lora_a": "qproj",
    "q_lora_b": "qproj",
    "dsa_q_a_proj": "qproj",
    "dsa_q_a_norm": "qproj",
    "dsa_q_b_proj": "qproj",
    "kda_qkv_proj": "qproj",      # KDA 的 q/k/v 融合在三路投影里

    # --- KV 投影 ---
    "k_proj": "kvproj",
    "v_proj": "kvproj",
    "kv_lora_a": "kvproj",
    "kv_lora_b": "kvproj",
    "wkv_proj": "kvproj",
    "kv_norm": "kvproj",
    "dsa_kv_a_proj": "kvproj",
    "dsa_kv_a_norm": "kvproj",
    "dsa_kv_b_proj": "kvproj",

    # --- 压缩 / 索引 ---
    "compressor": "compress",
    "indexer": "compress",
    "dsa_indexer": "compress",
    "kda_conv1d": "compress",     # KDA 的短卷积（对 qkv 做局部混合）
    "kda_forget_gate": "compress",
    "kda_beta_proj": "compress",

    # --- 注意力核心 ---
    "attn_qk": "attn",
    "attn_softmax": "attn",
    "attn_v": "attn",
    "sparse_attn_qk": "attn",
    "sparse_attn_softmax": "attn",
    "sparse_attn_v": "attn",
    "dsa_sparse_qk": "attn",
    "dsa_sparse_softmax": "attn",
    "dsa_sparse_v": "attn",
    "kda_core": "attn",
    "rope": "attn",
    "kv_read": "attn",

    # --- 输出投影 ---
    "o_proj": "oproj",
    "o_lora_a": "oproj",
    "o_lora_b": "oproj",
    "dsa_o_proj": "oproj",
    "kda_o_norm": "oproj",
    "kda_gate": "oproj",
    "kda_o_proj": "oproj",

    # --- 层后 ---
    "residual_add": "post",
    "kv_write": "post",           # KV 写入（与残差同阶段）

    # --- FFN ---
    "router": "router",
    "glm_router": "router",
    "mlp_up": "ffn",
    "mlp_gate_up": "ffn",
    "mlp_down": "ffn",
    "mlp_act": "ffn",
    "expert_mlp": "ffn",
    "glm_mlp": "ffn",
    "glm_expert_mlp": "ffn",
    "shared_expert": "ffn",
    "moe_permute": "ffn",

    # --- 通信 ---
    "allreduce_attn": "post",   # attention 后（在 ffn_norm 之前）
    "allreduce": "comm",        # 层尾
    "all2all": "comm",
    "all_gather": "comm",
    "reduce_scatter": "comm",

    # --- 视觉塔（独立子图，放在 in 阶段）---
    "vit_patch_embed": "in",
    "vit_attention": "attn",
    "vit_mlp": "ffn",
    "vit_merger": "oproj",
}


def stage_index(stage: str) -> int:
    return STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER)


def stage_of(op_name: str) -> str:
    """取算子的 stage；未登记则报错（保证执行图不漏算子）"""
    if op_name not in STAGE_OF:
        raise KeyError(
            f"算子 {op_name} 未声明 stage —— 请在 ops/stages.py 的 STAGE_OF 里补充"
        )
    return STAGE_OF[op_name]


def validate(all_op_names: list[str]) -> None:
    """导入时校验：所有已注册算子都有 stage"""
    missing = [n for n in all_op_names if n not in STAGE_OF]
    extra = [n for n in STAGE_OF if n not in all_op_names]
    problems = []
    if missing:
        problems.append(f"缺少 stage 声明的算子: {missing}")
    if extra:
        problems.append(f"声明了但未注册的算子: {extra}")
    if problems:
        raise ValueError("ops/stages.py 与算子注册表不一致：\n  " + "\n  ".join(problems))
