#!/usr/bin/env python3
"""ops/standard.py · 标准 Transformer 族

覆盖标准 MHA/GQA 架构（Llama / Qwen / Mistral / GPT 系）：
QKV 投影 → RoPE → 稠密注意力 → 输出投影，配 SwiGLU FFN 与 RMSNorm/LayerNorm。

算子实现全部复用 common（不新增重复定义）——本族只声明"用哪些算子"。
"""
from __future__ import annotations

from .common import OPS as _COMMON_OPS, STANDARD_OPS

# ---------------------------------------------------------------------------
# 族清单：标准 Transformer 的层内算子序列
#   common.OPS        提供通用底座（norm / FFN / 嵌入 / KV / 通信）
#   common.STANDARD_OPS 提供标准注意力（qkv_proj / attn_* / rope …）
# ---------------------------------------------------------------------------
OPS: tuple[str, ...] = _COMMON_OPS + STANDARD_OPS

GLOBAL_OPS: tuple[str, ...] = (
    "embedding", "final_norm", "lm_head", "kv_write",
)


# ---------------------------------------------------------------------------
# 模型规格适配：standard 族的参数量估算
# ---------------------------------------------------------------------------
def estimate_params(spec) -> dict[str, float]:
    """标准 Transformer 参数量（GQA + SwiGLU）

    单层 = 注意力 (H + 2·kvH)·hd·d + d² + FFN 3·d·ffn + 2 个 norm
    全局 = embedding + lm_head（tie_word_embeddings 决定是否共享）
    """
    p = spec.params
    d, L, V = p["hidden_size"], p["num_hidden_layers"], p["vocab_size"]
    H = p["num_attention_heads"]
    kvH = p.get("num_key_value_heads", H)
    hd = p.get("head_dim") or d // H
    ffn = p.get("intermediate_size", 0)

    attn = d * (H + 2 * kvH) * hd + d * d
    mlp = 3 * d * ffn
    norms = 2 * d
    per_layer = attn + mlp + norms

    tied = bool(p.get("tie_word_embeddings", False))
    emb = d * V * (1 if tied else 2)
    total = per_layer * L + emb
    return {"params_total": total, "params_active": total}
