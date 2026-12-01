#!/usr/bin/env python3
"""ops/base.py · 算子库基础设施

设计（用户方案）：
  - 第二层（算子种类）→ 打包进 ops/ 目录，每个算子是一个声明式 OpSpec
  - 第一层（结构规模）+ 第三层（逐层异构）→ 由 model YAML 声明，编译器动态组装

每个算子只需声明：名字、族、依赖哪些模型参数、以及一个 compute 函数
（给定上下文 → 返回 OpShape）。算子之间不互相调用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 算子产出（模型侧，与硬件无关）
# ---------------------------------------------------------------------------
@dataclass
class OpShape:
    """一个算子实例的算量与访存量"""
    name: str
    phase: str                 # "prefill" | "decode"
    flops: float
    bytes_total: float
    bytes_weights: float = 0.0   # 权重部分（驻留判断用）
    bytes_kv: float = 0.0        # KV cache 部分
    layer: int | None = None
    note: str = ""
    # GEMM 形状 (M, N, K)：M=token 行数, N=输出宽度, K=累加长度
    # 非 GEMM 算子（norm / softmax / 通信）为 None
    gemm: tuple[int, int, int] | None = None
    # 权重实际存储字节/参数（FP8=1.0, BF16=2.0）——由 weight_storage 赋值
    weight_w_bytes: float = 2.0
    # 写回字节（输出张量写回 DRAM）——未包含在 bytes_total 里，需另加
    bytes_write: float = 0.0
    # 该层 KV cache 的【驻留大小】（LPDDR 持久存储，区别于 bytes_kv 的本次读流量）
    bytes_kv_cache: float = 0.0


# ---------------------------------------------------------------------------
# 计算上下文：编译器按 (层, 阶段) 构造，传给每个算子
# ---------------------------------------------------------------------------
@dataclass
class OpCtx:
    """算子计算上下文（一次调用 = 一层 × 一个阶段）"""
    # 运行配置
    B: int
    S: int
    So: int
    W: float                   # word bytes
    tp: int
    layer: int
    phase: str                 # "prefill" | "decode"
    ep: int = 1                # expert parallel size（从 runtime 传入）
    # 模型参数快照（全量，算子按需取）
    p: dict[str, Any] = field(default_factory=dict)

    # --- 派生量（算子常用） ---
    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def parallel_mode(self) -> str:
        """并行通信模式（来自模型 YAML）：
        - allreduce_ep：层尾 allreduce 归约（GLM-5.3 的方式）
        - dispatch：a2a 分发/汇合 + SP 分片（DeepSeek 的方式）
        - 默认 allreduce_ep（未声明时）
        """
        return self.p.get("parallel_mode") or "allreduce_ep"

    @property
    def seq(self) -> int:
        """本阶段的 Q 序列长度（decode = 1）"""
        return self.S if self.is_prefill else 1

    @property
    def m(self) -> int:
        """token 行数 = B × seq"""
        return self.B * self.seq

    @property
    def s_kv(self) -> int:
        """KV 侧位置数：prefill = S；decode = 平均位置（D7 口径）"""
        return self.S if self.is_prefill else (self.S + self.So // 2 + 1)

    def get(self, *keys: str, default: Any = None) -> Any:
        """按路径取模型参数：ctx.get('attention', 'q_lora_rank')

        注意：键存在但值为 None 时也返回 default——
        YAML 里常写 `head_dim: null` 之类占位，算子不应因此崩溃。
        """
        cur: Any = self.p
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
            if cur is None:
                return default
        return cur


# ---------------------------------------------------------------------------
# 算子规格（声明式）
# ---------------------------------------------------------------------------
@dataclass
class OpSpec:
    """算子规格：名字 + 族 + 适用条件 + 必需字段 + 计算函数

    compute(ctx) -> OpShape | list[OpShape] | None
      - 返回 None 表示该层不适用（如 ratio=0 的层没有 compressor）
      - 返回 list 表示一个算子产出多条（如 qkv_proj 拆成 3 条统计）

    适用性声明的两处（2026-11-24 加入，用于替代散落的静默 return None）：
      when(ctx) -> bool   True 才在编译时启用该算子；默认恒真
      needs              必需的模型字段路径；编译时校验，缺失即报错
    """
    name: str
    family: str                                    # common | deepseek | glm
    requires: tuple[str, ...] = ()                 # 已废弃（保留兼容）
    compute: Callable[[OpCtx], Any] = None         # type: ignore[assignment]
    doc: str = ""
    when: Callable[[Any], bool] | None = None      # 适用性谓词
    needs: tuple[str, ...] = ()                    # 必需字段（点分路径）

    def __call__(self, ctx: OpCtx):
        return self.compute(ctx)

    def is_applicable(self, ctx: OpCtx) -> bool:
        """该算子在此上下文是否应启用"""
        if self.when is None:
            return True
        return bool(self.when(ctx))


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, OpSpec] = {}


def register(spec: OpSpec) -> OpSpec:
    if spec.name in _REGISTRY:
        raise ValueError(f"算子重名: {spec.name}（已有 {_REGISTRY[spec.name].family}）")
    _REGISTRY[spec.name] = spec
    return spec


def op(name: str, family: str = "common", requires: tuple[str, ...] = (),
       doc: str = "", when=None, needs: tuple[str, ...] = ()):
    """装饰器：把一个 compute 函数注册为算子

    when: 适用性谓词 lambda ctx: bool —— 编译时决定是否启用
    needs: 必需字段路径（如 ("attention.q_lora_rank",)）—— 编译时校验
    """
    def deco(fn):
        register(OpSpec(name=name, family=family, requires=requires,
                        compute=fn, doc=doc or (fn.__doc__ or "").strip(),
                        when=when, needs=needs))
        return fn
    return deco


def get_op(name: str) -> OpSpec:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的算子: {name}（已注册 {len(_REGISTRY)} 个）")
    return _REGISTRY[name]


def list_ops(family: str | None = None) -> list[OpSpec]:
    items = list(_REGISTRY.values())
    if family:
        items = [s for s in items if s.family == family]
    return sorted(items, key=lambda s: (s.family, s.name))


def all_names() -> list[str]:
    return sorted(_REGISTRY)


# ---------------------------------------------------------------------------
# 常用小工具（算子共用）
# ---------------------------------------------------------------------------
def norm_flops(m: int, d: int) -> float:
    """LayerNorm/RMSNorm：7MN（LLMCompass 校准口径）"""
    return 7 * m * d


def norm_bytes(m: int, d: int, W: float, reads: int = 1) -> float:
    """归一化访存：(reads+1) × M×N×W"""
    return (reads + 1) * m * d * W


# ---------------------------------------------------------------------------
# 字段校验（编译前调用）
# ---------------------------------------------------------------------------
def has_path(params: dict, dotted: str) -> bool:
    """检查点分路径存在且非 None：has_path(p, 'attention.q_lora_rank')"""
    cur: Any = params
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return False
        cur = cur[k]
    return True


def missing_needs(spec: OpSpec, params: dict) -> list[str]:
    """返回该算子缺失的必需字段列表"""
    return [n for n in spec.needs if not has_path(params, n)]
