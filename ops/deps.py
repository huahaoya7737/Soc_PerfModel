#!/usr/bin/env python3
"""ops/deps.py · 算子间张量依赖 —— 自动推导版

**不再手写 CONSUMES 字典**——依赖从 stages.py 的阶段排序 + 算子声明的
「多输入标记」自动推导，保证与实际执行结构永远一致。

推导规则：
  1. 阶段排序（stages.STAGE_ORDER）：算子属于某个阶段，阶段决定先后
  2. 阶段内子序（_SUB_ORDER）：同阶段内的链式关系（如 a→norm→b）
  3. 多输入标记（_MULTI_INPUT）：注意力核心需要 Q + KV + 索引等多路
  4. 通信算子：自动接到该层最后一个算子（层尾，与并行布局无关）
  5. 兜底：阶段内无子序的算子接上一个阶段的末端

用法（dataflow.py / 完备性校验）：
    edges = derive_edges(present_ops)    # → [(upstream, downstream), ...]
    ups   = upstream_of(op, present_ops) # → [str, ...]
"""
from __future__ import annotations

from ops.stages import STAGE_OF, STAGE_ORDER, stage_index

# 层输入 / 层输出的虚拟节点
DAG_IN = "@in"
DAG_OUT = "@out"

# ---------------------------------------------------------------------------
# 阶段内子序（同阶段内的链式关系；数字越小越靠前）
# ---------------------------------------------------------------------------
_SUB_ORDER: dict[str, int] = {
    # qproj：低秩链 a → norm → b
    "q_lora_a": 0, "q_lora_b": 1,
    "dsa_q_a_proj": 0, "dsa_q_a_norm": 1, "dsa_q_b_proj": 2,
    # kvproj：低秩链 a → norm → b
    "kv_lora_a": 0, "kv_lora_b": 1,
    "dsa_kv_a_proj": 0, "dsa_kv_a_norm": 1, "dsa_kv_b_proj": 2,
    "kv_norm": 1,
    # compress：先压缩后索引 / KDA 的 gate 链
    "compressor": 0, "indexer": 1, "dsa_indexer": 1,
    "kda_conv1d": 0, "kda_forget_gate": 1, "kda_beta_proj": 1,
    # attn：QK → softmax → V
    "attn_qk": 0, "attn_softmax": 1, "attn_v": 2,
    "sparse_attn_qk": 0, "sparse_attn_softmax": 1, "sparse_attn_v": 2,
    "dsa_sparse_qk": 0, "dsa_sparse_softmax": 1, "dsa_sparse_v": 2,
    # oproj：低秩两段
    "o_lora_a": 0, "o_lora_b": 1,
    "kda_o_norm": 0, "kda_gate": 0,
    # ffn：gate_up → act → down / router → expert
    "mlp_gate_up": 0, "mlp_act": 1, "mlp_down": 2,
    "mlp_up": 0, "glm_mlp": 0,
    "router": 0, "glm_router": 0, "expert_mlp": 1, "glm_expert_mlp": 1,
    "shared_expert": 1, "moe_permute": 1,
}

# ---------------------------------------------------------------------------
# 多输入标记（需要跨阶段接收多路数据的算子）
# 格式：op → 需要从哪些阶段各取末端（阶段名列表）
# ---------------------------------------------------------------------------
_MULTI_INPUT: dict[str, tuple[str, ...]] = {
    # 注意力 QK：Q 路末端 + KV 路末端 +（有索引时）索引末端
    "attn_qk":         ("qproj", "kvproj"),
    "sparse_attn_qk":  ("qproj", "compress"),
    "dsa_sparse_qk":   ("qproj", "kvproj", "compress"),
    # 注意力 V：KV 路末端（softmax 由同阶段子序处理）
    "attn_v":          ("kvproj",),
    "sparse_attn_v":   ("compress", "kvproj"),
    "dsa_sparse_v":    ("kvproj",),
    # KDA 核心
    "kda_core":        ("compress",),
    "kda_o_norm":      ("compress",),
    # 索引器
    "dsa_indexer":     ("qproj", "kvproj"),
    "indexer":         ("qproj",),
    "rope":            ("qproj", "kvproj"),
    # KV 写入
    "kv_write":        ("kvproj", "compress"),
    # KV / QKV 投影起点：与 Q 投影【并行】（同吃 pre 阶段末端，非 qproj 末端）
    "dsa_kv_a_proj":   ("pre",),
    "kv_lora_a":       ("pre",),
    "wkv_proj":        ("pre",),
    "kda_qkv_proj":    ("pre",),
    "k_proj":          ("pre",),
    "v_proj":          ("pre",),
}

# 通信算子（依赖自动推导——接层尾）
_COMM_OPS = {"allreduce", "all2all", "all_gather", "reduce_scatter"}


# ---------------------------------------------------------------------------
# 核心推导
# ---------------------------------------------------------------------------
def _sort_key(op: str) -> tuple[int, int]:
    """算子的总排序键：(阶段索引, 阶段内子序)"""
    si = stage_index(STAGE_OF.get(op, "comm"))
    sub = _SUB_ORDER.get(op, 0)
    return (si, sub)


def _stage_tail(ops: list[str], stage: str) -> list[str]:
    """取某阶段在本层中排在最后的算子"""
    in_stage = [o for o in ops if STAGE_OF.get(o) == stage]
    if not in_stage:
        return []
    max_sub = max(_SUB_ORDER.get(o, 0) for o in in_stage)
    return [o for o in in_stage if _SUB_ORDER.get(o, 0) == max_sub]


def upstream_of(op: str, present: set[str]) -> list[str]:
    """推导某算子在给定算子集合中的上游

    规则（按优先级）：
    1. 多输入标记 → 从指定阶段各取末端
    2. 同阶段有更小的子序 → 直接前驱
    3. 上一个活跃阶段的末端
    4. 都没有 → []（层输入 @in）
    """
    if op in _COMM_OPS:
        return _comm_upstream(present)

    # 1. 多输入标记
    multi = _MULTI_INPUT.get(op)
    if multi:
        ups = []
        for st in multi:
            ups.extend(_stage_tail(list(present), st))
        # 同阶段的直接前驱也算
        my_key = _sort_key(op)
        same_stage = [o for o in present
                      if STAGE_OF.get(o) == STAGE_OF.get(op)
                      and _sort_key(o) < my_key]
        if same_stage:
            max_sub = max(_SUB_ORDER.get(o, 0) for o in same_stage)
            direct = [o for o in same_stage if _SUB_ORDER.get(o, 0) == max_sub]
            ups.extend(direct)
        return list(dict.fromkeys(u for u in ups if u != op))

    # 2. 同阶段直接前驱
    my_key = _sort_key(op)
    same_stage_lower = [o for o in present
                        if STAGE_OF.get(o) == STAGE_OF.get(op)
                        and _sort_key(o) < my_key]
    if same_stage_lower:
        max_sub = max(_SUB_ORDER.get(o, 0) for o in same_stage_lower)
        return [o for o in same_stage_lower if _SUB_ORDER.get(o, 0) == max_sub]

    # 3. 上一个活跃阶段的末端
    my_stage = STAGE_OF.get(op, "comm")
    my_si = stage_index(my_stage)
    for st in reversed(STAGE_ORDER[:my_si]):
        tail = _stage_tail(list(present), st)
        if tail:
            return tail

    # 4. 无上游 → 层输入
    return []


def _comm_upstream(present: set[str]) -> list[str]:
    """通信算子的上游 = 该层最后一个非通信算子（层尾）"""
    non_comm = [o for o in present if o not in _COMM_OPS]
    if not non_comm:
        return []
    # 排序后取最后一个
    sorted_ops = sorted(non_comm, key=_sort_key)
    last = sorted_ops[-1]
    # 可能有同阶段同子序的并列
    last_key = _sort_key(last)
    return [o for o in sorted_ops if _sort_key(o) == last_key]


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------
def derive_edges(present_ops: list[str]) -> list[tuple[str, str]]:
    """给定一层的算子集合，推导全部 (upstream, downstream) 边"""
    present = set(present_ops)
    edges = []
    for op in present_ops:
        for u in upstream_of(op, present):
            if u != op:
                edges.append((u, op))
    return edges


# 兼容旧接口（导入校验用）
def consumes(op_name: str) -> tuple[str, ...]:
    """兼容旧接口：返回该算子的静态上游声明（用于完备性校验）"""
    return ()


def validate(all_op_names: list[str]) -> None:
    """导入时校验：所有已注册算子都有 stage（依赖自动推导无需逐个声明）"""
    from ops.stages import validate as validate_stages
    validate_stages(all_op_names)
