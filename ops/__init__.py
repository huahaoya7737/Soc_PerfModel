#!/usr/bin/env python3
"""ops · 算子库（第二层：算子种类）

模块划分：
  base.py       基础设施（OpSpec / 注册表 / OpCtx）
  common.py     通用算子（各模型族共用）
  deepseek.py   DeepSeek 族（MLA / 压缩稀疏 / HC / MoE）
  glm.py        GLM 族（KDA 线性注意力 / DSA 稀疏注意力 / 视觉塔）
  compiler.py   架构编译器（组装逐层算子列表）

用法：
    from ops.compiler import load_model_spec, load_run, compile_ops, estimate_params
    spec = load_model_spec("config/model/xxx.yaml")
    ops  = compile_ops(spec, run, word_bytes)
"""
from .base import OpCtx, OpShape, all_names, get_op, list_ops, register
from . import common  # 通用算子（先加载，注册基础算子）
from . import comm  # 通信算子（独立模块）
from .stages import STAGE_ORDER, stage_index, stage_of
from .deps import DAG_IN, DAG_OUT, consumes
from .compiler import (ModelSpec, RunCfg, compile_ops, estimate_params,
                       load_model_spec, load_run, summarize, validate_parallel)

# 导入时校验：所有已注册算子都必须声明 stage（执行图依赖）
from . import stages as _stages_module
from . import deps as _deps_module
_stages_module.validate(all_names())
_deps_module.validate(all_names())

__all__ = [
    "OpCtx", "OpShape", "all_names", "get_op", "list_ops", "register",
    "STAGE_ORDER", "stage_of", "stage_index", "consumes", "DAG_IN", "DAG_OUT",
    "ModelSpec", "RunCfg", "compile_ops", "estimate_params",
    "load_model_spec", "load_run", "summarize", "validate_parallel",
]
