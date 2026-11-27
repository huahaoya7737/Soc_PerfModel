#!/usr/bin/env python3
"""ops/deps.py · 算子间张量依赖

用途：构建真正的 DAG（op 为节点、张量依赖为边），对应 tt-polaris 的
`WorkloadGraph`（NetworkX MultiDiGraph + SimOp/SimTensor）。

约定：
  CONSUMES[op] = 该算子消费的上游算子（同一层内）
  - 空元组 = 该算子直接吃「层输入」（如 rmsnorm / hc_pre / embedding）
  - 上游算子若在该层未启用（如 ratio=0 层没有 compressor），自动忽略该边
    → 因此同一套声明能自动适配逐层异构

完整性校验：所有已注册算子必须在此声明，否则导入即报错。
"""
from __future__ import annotations

# 层输入 / 层输出的虚拟节点
DAG_IN = "@in"
DAG_OUT = "@out"

CONSUMES: dict[str, tuple[str, ...]] = {
    # ---------------- 通用：嵌入与输出 ----------------
    "embedding": (),
    "position_embedding": (),
    "final_norm": ("@last_layer",),      # 末层输出；层内不连
    "lm_head": ("final_norm",),

    # ---------------- 通用：归一化 / 残差 ----------------
    "rmsnorm": (),
    "layernorm": (),
    "attn_norm": ("hc_pre_attn",),
    "ffn_norm": ("hc_pre_ffn",),
    # HC：每层两处（attn 块 / ffn 块），各 pre + post
    "hc_pre_attn": (),
    # 只接注意力块的"输出投影"（o_proj / o_lora_b / kda_o_proj / dsa_o_proj）；
    # 若某族无输出投影，则退回注意力核心的输出
    "hc_post_attn": ("o_proj", "o_lora_b", "kda_o_proj", "dsa_o_proj",
                     "attn_v", "sparse_attn_v", "dsa_sparse_v"),
    "hc_pre_ffn": ("hc_post_attn",),
    "hc_post_ffn": ("glm_expert_mlp", "expert_mlp", "glm_mlp", "mlp_down"),
    "residual_add": ("mlp_down", "expert_mlp", "glm_expert_mlp", "glm_mlp"),

    # ---------------- 通用：标准注意力（MHA/GQA） ----------------
    "qkv_proj": ("attn_norm", "rmsnorm", "layernorm"),
    "q_proj": ("attn_norm", "rmsnorm", "layernorm"),
    "k_proj": ("attn_norm", "rmsnorm", "layernorm"),
    "v_proj": ("attn_norm", "rmsnorm", "layernorm"),
    "rope": ("q_proj", "k_proj", "qkv_proj",
             "dsa_q_b_proj", "dsa_kv_b_proj", "kda_qkv_proj"),
    "attn_qk": ("q_proj", "qkv_proj", "rope", "dsa_q_b_proj"),
    "attn_softmax": ("attn_qk", "sparse_attn_qk", "dsa_sparse_qk"),
    "attn_v": ("attn_softmax", "v_proj", "qkv_proj", "dsa_kv_b_proj"),
    "o_proj": ("attn_v", "sparse_attn_v", "dsa_sparse_v", "kda_core"),

    # ---------------- 通用：FFN（Dense） ----------------
    "mlp_up": ("attn_norm", "rmsnorm", "layernorm"),
    "mlp_gate_up": ("attn_norm", "rmsnorm", "layernorm"),
    "mlp_act": ("mlp_gate_up",),
    "mlp_down": ("mlp_act",),

    # ---------------- 通用：KV cache ----------------
    "kv_write": ("k_proj", "v_proj", "kv_lora_b", "wkv_proj",
                 "compressor", "dsa_kv_b_proj"),
    "kv_read": (),

    # ---------------- 通用：通信 ----------------
    "allreduce": ("attn_v", "sparse_attn_v", "dsa_sparse_v", "o_proj",
                  "o_lora_b", "kda_o_proj", "dsa_o_proj"),
    "all2all": ("glm_router", "router"),
    "all_gather": ("glm_router", "router"),
    "reduce_scatter": ("mlp_down", "expert_mlp", "glm_expert_mlp", "glm_mlp"),

    # ================= DeepSeek 族 =================
    # MLA Q 低秩
    "q_lora_a": ("attn_norm", "rmsnorm"),
    "q_lora_b": ("q_lora_a",),
    # MLA KV 低秩（V3）
    "kv_lora_a": ("attn_norm", "rmsnorm"),
    "kv_lora_b": ("kv_lora_a",),
    # V4 单头 KV + 归一化
    "wkv_proj": ("attn_norm", "rmsnorm"),
    "kv_norm": ("wkv_proj",),
    # 压缩 + 稀疏索引
    "compressor": ("kv_norm",),
    "indexer": ("kv_norm", "q_lora_b"),
    # 稀疏注意力核心
    "sparse_attn_qk": ("q_lora_b", "kv_norm", "compressor", "indexer", "rope"),
    "sparse_attn_softmax": ("sparse_attn_qk",),
    "sparse_attn_v": ("sparse_attn_softmax", "compressor", "kv_norm"),
    # 分组低秩输出
    "o_lora_a": ("sparse_attn_v", "attn_v"),
    "o_lora_b": ("o_lora_a",),
    # MoE
    "router": ("ffn_norm",),
    "expert_mlp": ("router",),
    "shared_expert": ("router",),
    "moe_permute": ("router",),

    # ================= GLM 族：KDA 线性注意力 =================
    "kda_qkv_proj": ("attn_norm", "rmsnorm"),
    "kda_conv1d": ("kda_qkv_proj",),
    "kda_forget_gate": ("kda_conv1d",),
    "kda_beta_proj": ("kda_conv1d",),
    "kda_core": ("kda_conv1d", "kda_forget_gate", "kda_beta_proj"),
    "kda_gate": ("kda_conv1d",),
    "kda_o_norm": ("kda_core", "kda_gate"),
    "kda_o_proj": ("kda_o_norm",),

    # ================= GLM 族：DSA 稀疏注意力 =================
    "dsa_q_a_proj": ("attn_norm", "rmsnorm"),
    "dsa_q_a_norm": ("dsa_q_a_proj",),
    "dsa_q_b_proj": ("dsa_q_a_norm",),
    "dsa_kv_a_proj": ("attn_norm", "rmsnorm"),
    "dsa_kv_a_norm": ("dsa_kv_a_proj",),
    "dsa_kv_b_proj": ("dsa_kv_a_norm",),
    "dsa_indexer": ("dsa_kv_a_norm", "dsa_q_b_proj"),
    "dsa_sparse_qk": ("dsa_q_b_proj", "dsa_kv_b_proj", "dsa_indexer"),
    "dsa_sparse_softmax": ("dsa_sparse_qk",),
    "dsa_sparse_v": ("dsa_sparse_softmax", "dsa_kv_b_proj"),
    "dsa_o_proj": ("dsa_sparse_v",),

    # ================= GLM 族：MLP / MoE =================
    "glm_mlp": ("ffn_norm",),
    "glm_router": ("ffn_norm",),
    "glm_expert_mlp": ("glm_router",),

    # ================= GLM 族：视觉塔 =================
    "vit_patch_embed": (),
    "vit_attention": ("vit_patch_embed",),
    "vit_mlp": ("vit_attention",),
    "vit_merger": ("vit_mlp",),
}


def consumes(op_name: str) -> tuple[str, ...]:
    """取上游算子；未登记则报错（保证 DAG 不缺边）"""
    if op_name not in CONSUMES:
        raise KeyError(
            f"算子 {op_name} 未声明依赖 —— 请在 ops/deps.py 的 CONSUMES 里补充"
        )
    return CONSUMES[op_name]


def validate(all_op_names: list[str]) -> None:
    """导入时校验：所有已注册算子都有依赖声明"""
    missing = [n for n in all_op_names if n not in CONSUMES]
    extra = [n for n in CONSUMES if n not in all_op_names]
    problems = []
    if missing:
        problems.append(f"缺少依赖声明的算子: {missing}")
    if extra:
        problems.append(f"声明了但未注册的算子: {extra}")
    if problems:
        raise ValueError("ops/deps.py 与算子注册表不一致：\n  " + "\n  ".join(problems))
