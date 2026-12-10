#!/usr/bin/env python3
"""ops/compiler.py · 架构编译器

把「模型 YAML（架构图纸）」+「算子库（第二层算子种类）」
组装成逐层逐阶段的算子列表（第一层规模 + 第三层逐层异构在此生效）。

流程：
    load_model_spec(yaml) → ModelSpec
    compile_ops(spec, run, word_bytes) → list[OpShape]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# 导入算子族（触发注册）
from . import common as _common      # noqa: F401
from . import deepseek as _deepseek  # noqa: F401
from . import glm as _glm            # noqa: F401
from .base import OpCtx, OpShape, all_names, get_op, missing_needs


# ---------------------------------------------------------------------------
# 模型规格
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """模型 YAML 的解析结果（三层结构）"""
    name: str
    impl: str                        # 算子族：deepseek | glm
    params: dict[str, Any]           # 全量参数（算子按需 ctx.get 取）
    L: int                           # 层数（① 结构规模）

    @property
    def is_moe(self) -> bool:
        return "moe" in self.params

    def layer_types(self) -> list[str]:
        """③ 逐层异构：每层的注意力类型"""
        return self.params.get("layer_types") or ["default"] * self.L


def load_model_spec(path: str | Path) -> ModelSpec:
    m = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["model"]
    return ModelSpec(
        name=m.get("name", "unnamed"),
        impl=m.get("impl", "common"),
        params=m,
        L=m["num_hidden_layers"],
    )


# 兼容旧接口
def load_model(path):
    return load_model_spec(path)


# ---------------------------------------------------------------------------
# 运行配置（保留原结构）
# ---------------------------------------------------------------------------
@dataclass
class RunCfg:
    precision: str
    B: int
    S: int
    So: int = 512
    tp: int = 1
    dp: int = 1
    ep: int = 1

    @property
    def n_parallel(self) -> int:
        """占用的设备数：dp 副本独占卡组（乘法）× 副本内 tp/ep 共卡（取大）"""
        return self.dp * max(self.tp, self.ep)

    @property
    def s_avg(self) -> int:
        return self.S + self.So // 2 + 1


def load_run(path: str | Path) -> RunCfg:
    r = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["run"]
    return RunCfg(
        precision=r["precision"], B=r["batch_size"], S=r["input_seq_len"],
        So=r.get("output_seq_len", 512),
        tp=r.get("tp", 1), dp=r.get("dp", 1), ep=r.get("ep", 1),
    )


def validate_splittability(spec: ModelSpec, run: RunCfg) -> None:
    """模型可切性校验（架构决定的硬约束，来自参考实现的 assert）

    依据 DeepSeek-V4-Flash inference/model.py：
      - ParallelEmbedding:  vocab_size % world_size == 0
      - ColumnParallelLinear: out_features % world_size == 0（→ d、H·hd 均需整除）
      - GQA/MQA 的 kvH < tp 时按复制处理（合法，不报错）
      - MoE 专家数须能被 ep 均分
    """
    p = spec.params
    tp, ep = run.tp, run.ep
    errs: list[str] = []

    if tp > 1:
        H = p.get("num_attention_heads")
        d = p.get("hidden_size")
        V = p.get("vocab_size")
        if H and H % tp:
            errs.append(f"tp={tp} 切不开注意力头：H={H}，需 H % tp == 0")
        if d and d % tp:
            errs.append(f"tp={tp} 切不开 hidden_size：d={d}，需 d % tp == 0")
        if V and V % tp:
            errs.append(f"tp={tp} 切不开词表：V={V}，"
                        f"ParallelEmbedding 要求 V % tp == 0")
        moe = p.get("moe")
        # 专家按 ep 切（不按 tp）——E%tp 不再要求；E%ep 在下方 ep 段校验
        kvH = p.get("num_key_value_heads")
        if kvH and kvH < tp:
            # GQA/MQA：KV 头数少于 tp 时按复制，不报错（与参考实现一致）
            pass

    if ep > 1:
        moe = p.get("moe")
        if not moe:
            pass    # dense 模型无专家维，ep 自动无效（all2all/EXPERTS 规则都不会触发）
        else:
            E = moe.get("num_experts", 0)
            if E and E % ep:
                errs.append(f"ep={ep} 均分不了专家：E={E}，需 E % ep == 0")
            k = moe.get("num_experts_per_tok", 0)
            if k and E // ep < 1:
                errs.append(f"ep={ep} 每卡分不到 1 个专家")

    if errs:
        raise ValueError(
            f"并行切分与模型 {spec.name} 架构冲突：\n  "
            + "\n  ".join(errs)
            + "\n→ 调整 runtime.yaml 的 tp/ep，或确认模型字段")


def validate_parallel(run: RunCfg, device_count: int) -> None:
    """并行校验（意义约束；资源超额是性能退化不是错误）

    - dp / tp / ep 任意组合（dp 切请求、tp 切算子、ep 切专家）
    - tp/ep 超过卡数无意义（分片排队 = 等效于卡数）→ 报错提示
    - dp 超额（dp × max(tp,ep) > 卡数）**合法**——副本共卡时间复用，
      由 resource_slowdown 按比例减速（放得下就用得起，只是慢）
    """
    if run.tp > device_count:
        raise ValueError(f"tp={run.tp} > 设备数 {device_count}：超过卡数的并行度"
                         f"等效于卡数（分片在卡上排队），请直接用 tp={device_count}")
    if run.ep > device_count:
        raise ValueError(f"ep={run.ep} > 设备数 {device_count}：同上，无意义")

    # AllReduceEP 布局约束：tp == ep（合并归约的前提）
    # 原因：路由专家（EP）和共享专家（TP）的部分和要在同一组卡上相加，
    #       然后一次 allreduce 归约。如果 tp ≠ ep，部分和在不同组的卡上，
    #       无法先加再归约 → AllReduceEP 优化不成立。
    # 如果需要 tp ≠ ep，改 parallel_mode: dispatch（走 a2a 分发模式）。
    parallel_mode = None
    if hasattr(run, "parallel_mode"):
        parallel_mode = run.parallel_mode
    if parallel_mode == "allreduce_ep" and run.tp != run.ep:
        raise ValueError(
            f"AllReduceEP 要求 tp == ep（当前 tp={run.tp}, ep={run.ep}）。\n"
            f"  原因：路由专家（EP，ep 张卡）和共享专家（TP，tp 张卡）的部分和\n"
            f"  需要在同一组卡上相加后一次归约。tp ≠ ep 时两组卡不同，\n"
            f"  无法合并归约。\n"
            f"  解决：设 ep = tp = {run.tp}，或改 parallel_mode: dispatch")


def resource_slowdown(run: RunCfg, device_count: int) -> float:
    """卡时间复用减速因子

    需求 = dp × max(tp, ep)（每个副本要占 max(tp,ep) 张卡的完整时间）
    超过卡数 → 副本共卡分抢卡时间，所有时间 × demand/N。
    等价于带宽/算力守恒：共卡不产生资源，只分抢资源。
    """
    demand = run.dp * max(run.tp, run.ep)
    return max(1.0, demand / max(device_count, 1))


# ---------------------------------------------------------------------------
# 编译
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 族清单：由各族模块自己声明（OPS + GLOBAL_OPS），compiler 只负责解析与校验
# ---------------------------------------------------------------------------
# 族名 → (模块名, 是否复用 common 的通用算子)
_FAMILY_MODULES = {
    "standard": "ops.standard",    # 标准 MHA/GQA（Llama / Qwen / Mistral / GPT）
    "deepseek": "ops.deepseek",
    "glm": "ops.glm",
}

# 是否把 common.OPS 一并纳入（模型族的"通用底座"）
_INCLUDE_COMMON: dict[str, bool] = {
    "standard": True,      # standard.OPS 已含 common.OPS，去重后无影响
    "deepseek": True,
    "glm": True,
}


def family_ops(impl: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """返回 (层内算子清单, 全局算子清单)。

    合并规则：族模块的 OPS + （可选）common 的通用算子；自动去重、保序。
    """
    import importlib
    mod_name = _FAMILY_MODULES.get(impl)
    if mod_name is None:
        raise ValueError(f"未知算子族: {impl}（已注册 {list(_FAMILY_MODULES)}）")
    mod = importlib.import_module(mod_name)

    ops: list[str] = list(mod.OPS)
    globals_: list[str] = list(mod.GLOBAL_OPS)
    if _INCLUDE_COMMON.get(impl):
        common = importlib.import_module("ops.common")
        ops = list(common.OPS) + ops           # common 在前（norm 先于注意力）
        globals_ += list(common.GLOBAL_OPS)
    # 去重保序
    def _dedup(seq):
        seen, out = set(), []
        for x in seq:
            if x not in seen:
                seen.add(x); out.append(x)
        return tuple(out)
    g = _dedup(globals_)
    per_layer = tuple(x for x in _dedup(ops) if x not in g)
    return per_layer, g


def compile_ops(spec: ModelSpec, run: RunCfg, word_bytes: float) -> list[OpShape]:
    """组装逐层逐阶段的完整算子列表"""
    per_layer, globals_ = family_ops(spec.impl)
    names = list(per_layer) + list(globals_)

    # 校验算子已注册（族清单写错名字时立刻报错）
    missing = [n for n in names if n not in all_names()]
    if missing:
        raise KeyError(
            f"算子族 {spec.impl} 引用了未注册算子: {missing}\n"
            f"→ 检查 ops/{spec.impl}.py 的 OPS / GLOBAL_OPS"
        )

    params = dict(spec.params)
    params["ep"] = run.ep                      # 供 all2all 判断

    # ★ 启动校验：所有候选算子的必需字段是否齐备（层 0 作代表）
    probe = OpCtx(B=run.B, S=run.S, So=run.So, W=word_bytes,
                  tp=run.tp, ep=max(run.ep, 1), layer=0, phase="prefill", p=params)
    _validate_needs(spec, names, params, probe)

    out: list[OpShape] = []
    skipped: set[str] = set()
    # MTP 层：作为额外的一层参与性能计算（层号 = L，供逐层数组越界回退）
    n_mtp = spec.params.get("num_nextn_predict_layers", 0) or 0
    total_layers = spec.L + n_mtp
    for phase in ("prefill", "decode"):
        for layer in range(total_layers):
            for opname in per_layer:
                spec_op = get_op(opname)
                ctx = OpCtx(B=run.B, S=run.S, So=run.So, W=word_bytes,
                            tp=run.tp, ep=max(run.ep, 1), layer=layer, phase=phase, p=params)
                if not spec_op.is_applicable(ctx):    # ★ when 谓词决定启用
                    skipped.add(opname)
                    continue
                for shape in _as_list(spec_op.compute(ctx)):
                    out.append(shape)
                    _fill_write_bytes([shape], word_bytes)
        for opname in globals_:
            spec_op = get_op(opname)
            ctx = OpCtx(B=run.B, S=run.S, So=run.So, W=word_bytes,
                        tp=run.tp, ep=max(run.ep, 1), layer=0, phase=phase, p=params)
            if not spec_op.is_applicable(ctx):
                skipped.add(opname)
                continue
            for shape in _as_list(spec_op.compute(ctx)):
                out.append(shape)
                _fill_write_bytes([shape], word_bytes)
    return out


def _validate_needs(spec: ModelSpec, names, params: dict, probe: OpCtx) -> None:
    """启动校验：启用中的算子，其 needs 字段必须齐备

    这里只校验 when 通过（会真正启用）的算子——不启用的缺字段不算错。
    """
    problems: list[str] = []
    for n in names:
        so = get_op(n)
        if not so.is_applicable(probe):
            continue
        miss = missing_needs(so, params)
        if miss:
            problems.append(f"  {n:24s} 缺字段: {', '.join(miss)}")
    if problems:
        raise ValueError(
            f"模型 {spec.name}（族 {spec.impl}）字段不足，以下算子无法计算：\n"
            + "\n".join(problems)
            + "\n→ 请检查 config/model/*.yaml"
        )


# ---------------------------------------------------------------------------
# 权重精度：把算子归到组件（experts / attention / other），按该组件的存储精度
# 换算权重字节（ops 公式默认按 runtime 的 W 算，此处按组件精度缩放）
# ---------------------------------------------------------------------------
# 精度名 → 每参数字节数（兼容 HF safetensors 命名 F8_E4M3 / I8 / BF16 等）
_PREC_BYTES = {"fp4": 0.5, "i4": 0.5, "int4": 0.5, "f4": 0.5,
               "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
               "f8_e4m3": 1.0, "f8_e5m2": 1.0, "f8": 1.0,
               "i8": 1.0, "int8": 1.0, "u8": 1.0,
               "fp16": 2.0, "bf16": 2.0, "f16": 2.0, "bfloat16": 2.0,
               "f32": 4.0, "float32": 4.0, "i32": 4.0,
               "f64": 8.0, "i64": 8.0}

# 组件分类（对应 modules_to_not_convert 的精度例外）
# FP8 组件（不在清单）：大 GEMM 权重——存储 1B/参数
_FP8_OPS = {
    # 注意力投影（GLM DSA）
    "dsa_q_a_proj", "dsa_q_b_proj", "dsa_kv_a_proj", "dsa_kv_b_proj",
    "dsa_o_proj",
    # MoE / FFN
    "glm_expert_mlp", "glm_mlp", "expert_mlp", "mlp_up", "mlp_gate_up",
    "mlp_down", "shared_expert", "moe_permute",
    # 标准注意力投影（其他模型）
    "q_proj", "k_proj", "v_proj", "qkv_proj", "o_proj",
    "q_lora_a", "q_lora_b", "kv_lora_a", "kv_lora_b",
    "wkv_proj", "o_lora_a", "o_lora_b", "compressor",
}
# BF16 组件（在 modules_to_not_convert 清单）——存储 2B/参数
_BF16_OPS = {
    # norms（所有层的 RMSNorm）
    "attn_norm", "ffn_norm", "final_norm", "kv_norm",
    "rmsnorm", "layernorm",
    "dsa_q_a_norm", "dsa_kv_a_norm", "kda_o_norm",
    # router（MoE 门控——路由精度敏感）
    "glm_router", "router",
    # indexer（DSA 稀疏索引——选位置精度敏感，仅 full 层有）
    "dsa_indexer", "indexer",
    # embedding / lm_head
    "embedding", "lm_head",
}


def _component_of(op_name: str) -> str:
    if op_name in _BF16_OPS:
        return "bf16_modules"
    return "fp8_modules"


def apply_weight_storage(ops: list[OpShape], spec: ModelSpec,
                         runtime_w: float) -> None:
    """按 model YAML 的 weight_storage 组件精度缩放各算子的权重字节

    仅当模型声明了 weight_storage 时生效（否则保持 runtime 精度的原值）。
    权重读流量、写回不受影响（激活仍按 runtime 精度）。
    """
    ws = spec.params.get("weight_storage")
    if not ws:
        return
    comp = ws.get("components") or {}
    for o in ops:
        # 组件分类 → 存储精度 → weight_w_bytes
        category = _component_of(o.name)
        if category == "bf16_modules":
            # modules_to_not_convert → BF16
            key = comp.get("norms") or comp.get("router") or comp.get("indexer") \
                  or comp.get("embedding_lm_head") or "BF16"
        else:
            # FP8 组件
            key = comp.get("attention_proj") or comp.get("expert_mlp") or "F8_E4M3"
        o.weight_w_bytes = _PREC_BYTES.get(str(key).lower(), runtime_w)
        if not o.bytes_weights or o.weight_w_bytes == runtime_w:
            continue
        # 重算权重字节（参数量不变，存储字节变）
        k = o.weight_w_bytes / runtime_w if runtime_w else 1.0
        act = o.bytes_total - o.bytes_weights
        o.bytes_weights = o.bytes_weights * k
        o.bytes_total = o.bytes_weights + act


def model_weight_bytes(spec: ModelSpec, runtime_w: float) -> float:
    """权重驻留总量（HBF）：优先用 config 的 weight_storage.total_bytes，否则推导"""
    ws = spec.params.get("weight_storage")
    if ws and ws.get("total_bytes"):
        return float(ws["total_bytes"])
    return estimate_params(spec)["params_total"] * runtime_w


def _as_list(r) -> list[OpShape]:
    if r is None:
        return []
    if isinstance(r, OpShape):
        return [r]
    return [x for x in r if x is not None]


def _fill_write_bytes(shapes: list[OpShape], word_bytes: float) -> None:
    """补齐写回流量

    GEMM 算子的 bytes_total 只含「权重 + 输入激活」，输出张量写回 DRAM 的字节
    需按 (M, N, K) 的 N 单独计。非 GEMM 算子（norm / mlp_act / residual_add /
    embedding）的公式里已含写回，不重复补。
    """
    for sh in shapes:
        if sh.bytes_write or sh.gemm is None:
            continue
        M, N, _K = sh.gemm
        sh.bytes_write = float(M) * float(N) * word_bytes


# ---------------------------------------------------------------------------
# 参数量与容量（从算子列表聚合，避免重复实现一套公式）
# ---------------------------------------------------------------------------
def summarize(spec: ModelSpec, ops: list[OpShape]) -> dict[str, float]:
    """从编译结果聚合：权重、KV、激活参数估算

    注意：权重按"每层权重 × 层数 + 全局"计；同层内重复算子的权重直接相加
    （算子库里权重不重叠，故求和即为总权重）。
    """
    weights = 0.0
    # KV cache 峰值 = 逐层驻留之和（LPDDR 持久存储，区别于单算子读流量）
    layer_cache: dict[int, float] = {}
    for o in ops:
        if o.bytes_kv_cache and o.layer is not None:
            layer_cache[o.layer] = max(layer_cache.get(o.layer, 0.0),
                                       o.bytes_kv_cache)
    # 权重只统计 prefill 一遍（decode 读数相同，避免翻倍）
    return {
        "weights_bytes": sum(o.bytes_weights for o in ops if o.phase == "prefill"),
        "kv_peak_bytes": sum(layer_cache.values()),
    }


def estimate_params(spec: ModelSpec) -> dict[str, float]:
    """参数总量估算。

    优先调用族模块自己的 estimate_params（各族结构不同）；
    若族未实现，则返回 0（不猜）。
    """
    import importlib
    mod_name = _FAMILY_MODULES.get(spec.impl)
    if mod_name:
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, "estimate_params", None)
        if callable(fn):
            return fn(spec)




# ---------------------------------------------------------------------------
# 启用算子报告（供人工核对"这个模型实际算了哪些算子"）
# ---------------------------------------------------------------------------
def op_report(spec: ModelSpec, run: RunCfg, word_bytes: float) -> dict:
    """返回编译统计：各族算子清单、实际启用/跳过情况

    用途：新增模型后核对"该启用的都启用了、该跳过的都跳过了"。
    """
    per_layer, globals_ = family_ops(spec.impl)
    params = dict(spec.params)
    params["ep"] = run.ep
    # 与 compile_ops 同口径：含 MTP 层（num_nextn_predict_layers）
    n_mtp = spec.params.get("num_nextn_predict_layers", 0) or 0
    report_layers = spec.L + n_mtp

    enabled_pc: dict[str, int] = {}      # 层内算子 → 启用层数
    skipped: set[str] = set()
    probe0 = OpCtx(B=run.B, S=run.S, So=run.So, W=word_bytes,
                   tp=run.tp, ep=max(run.ep, 1), layer=0, phase="prefill", p=params)
    for name in per_layer:
        so = get_op(name)
        count = 0
        for layer in range(report_layers):
            ctx = OpCtx(B=run.B, S=run.S, So=run.So, W=word_bytes,
                        tp=run.tp, ep=max(run.ep, 1), layer=layer, phase="prefill", p=params)
            if so.is_applicable(ctx):
                count += 1
        if count:
            enabled_pc[name] = count
        else:
            skipped.add(name)
    enabled_glob = []
    for name in globals_:
        so = get_op(name)
        if so.is_applicable(probe0):
            enabled_glob.append(name)
        else:
            skipped.add(name)
    return {
        "family": spec.impl,
        "layers": spec.L,
        "per_layer_enabled": enabled_pc,
        "global_enabled": enabled_glob,
        "skipped": sorted(skipped),
    }
