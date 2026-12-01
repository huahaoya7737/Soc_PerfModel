# ops · 算子库设计说明

> 回答一个问题：**模型配置（YAML）是怎么变成逐算子算量的？**
> 本文覆盖设计结构、三层职责、算子契约、编译流程、扩展方式。

---

## 1. 设计结构

把「算子种类」抽成**声明式算子库**，与「模型规格」解耦：

```
模型 YAML（规格 + 逐层异构）  +  算子库（算子种类）  →  编译器  →  逐层算子列表
```

对应三层职责：

| 层 | 内容 | 载体 | 变化频率 |
|----|------|------|---------|
| ① **结构规模** | 层数 / 维度 / 头数 / 词表 | `config/model/*.yaml` 顶部 | 每个模型都不同 |
| ② **结构变体** | 用哪些算子（MLA / MoE / KDA …） | `ops/` 算子库 | 新架构才变 |
| ③ **逐层异构** | 每层走哪种注意力 | `config/model/*.yaml` 的逐层数组 | 同族内不同 |

**加新模型 = 写一个 YAML；加新架构 = 往算子库加算子。** 两者互不干扰。

---

## 2. 目录与文件职责

```
ops/
├── base.py       基础设施：OpSpec（算子契约）/ 注册表 / OpCtx（计算上下文）
├── common.py     通用算子（通用底座 + 标准 Transformer 注意力，两组分开）
├── standard.py   标准 Transformer 族（MHA/GQA：Llama / Qwen / Mistral / GPT）
├── deepseek.py   DeepSeek 族（MLA / 压缩稀疏 / MoE）
├── glm.py        GLM 族（KDA 线性注意力 / DSA 稀疏注意力 / 视觉塔）
├── stages.py     算子数据流阶段划分（配色/归类，含完整性校验）
├── deps.py       算子间张量依赖（自动推导版：stages + 子序 + 多输入标记）
├── compiler.py   架构编译器（组装逐层算子列表 + 启动校验 + 启用报告）
└── __init__.py   对外接口
```

### 2.1 common.py 的两组算子

`common.py` 内部把算子分成两组，**用途不同**：

| 组 | 内容 | 谁用 |
|----|------|------|
| `OPS` | **通用底座**：norm / FFN / 嵌入 / KV / 残差 / Hyper-Connections / 通信 | 所有族 |
| `STANDARD_OPS` | **标准 Transformer 注意力**：`qkv_proj` / `q/k/v_proj` / `o_proj` / `attn_qk` / `attn_softmax` / `attn_v` / `rope` / `layernorm` / `position_embedding` / `residual_add` / `kv_read` | 标准 MHA/GQA 族 |

**分开的原因**：`attn_softmax` 这类算子是"全序列"语义，
而 DeepSeek 的稀疏注意力、GLM 的 DSA 各有自己的位置数计算方式
（`sparse_attn_softmax` / `dsa_sparse_softmax`）。
两组隔离可避免把 common 的全序列算子误并入稀疏模型。

### 2.2 三个模型族

| 族（`impl:`） | 覆盖架构 | 特有算子 |
|--------------|---------|---------|
| `standard` | 标准 MHA/GQA（Llama / Qwen / Mistral / GPT 系） | 直接复用 `common.STANDARD_OPS`，无新增 |
| `deepseek` | DeepSeek-V3 / V4 系 | MLA 低秩 / 压缩稀疏 / 单头 MQA / 分组低秩输出 |
| `glm` | GLM-5.3 系 | KDA 线性注意力 / DSA 稀疏注意力 / 视觉塔 |

`standard.py` 本身**不定义算子**——它只声明用哪些 common 算子，并实现自己族的
参数量估算。这验证了算子库的分层：**新标准架构只需写 YAML，不必碰算子代码**。

### 2.3 分工原则

- **`common.OPS`**：所有模型都会用的基础组件
- **`common.STANDARD_OPS`**：标准 Transformer 专用，其他族不并入
- **族文件**：该架构**特有**的算子。判断标准是"另一个族会不会用"——
  HC（Hyper-Connections）被 DeepSeek 和 GLM 共用，因此放在 `common.py`

---

## 3. 算子契约

### 3.1 OpSpec —— 一个算子要声明什么

```python
OpSpec(
    name   = "mlp_gate_up",                    # 唯一名（全局注册表）
    family = "common",                         # 归哪个族
    compute= _mlp_gate_up,                     # 计算函数
    when   = lambda c: not c.get("moe"),       # 适用性谓词
    needs  = ("intermediate_size",),           # 必需字段（点分路径）
    doc    = "SwiGLU 双投影（gate + up）",
)
```

装饰器写法（推荐）：

```python
@op("mlp_gate_up", family="common",
    when=lambda c: not c.get("moe"),
    needs=("intermediate_size",),
    doc="SwiGLU 双投影（gate + up），各 d→ffn")
def _mlp_gate_up(ctx: OpCtx):
    d, ffn = ctx.get("hidden_size"), ctx.get("intermediate_size")
    tp = max(ctx.tp, 1)
    w = 2 * d * ffn * ctx.W / tp
    return OpShape("mlp_gate_up", ctx.phase, 4*ctx.m*d*ffn/tp,
                   w + ctx.m*d*ctx.W, bytes_weights=w, layer=ctx.layer)
```

### 3.2 `when` —— 适用性声明

声明"这个算子在什么情况下启用"，由编译器在**编译期**求值：

```python
when=lambda c: not c.get("moe")                    # MoE 模型下不启用 dense MLP
when=lambda c: _is_linear_layer(c)                 # 仅线性注意力层启用（KDA）
when=lambda c: _is_sparse_layer(c)                 # 仅稀疏注意力层启用（DSA）
when=lambda c: _ratio(c) == 4                      # 仅压缩比 == 4 的层启用（Indexer）
when=lambda c: c.tp > 1                            # 仅多卡时启用（AllReduce）
```

编译器据此得知"这个模型实际会启用哪些算子"，进而：
- 只对**会启用**的算子做字段校验
- 产出「启用算子报告」供核对

### 3.3 `needs` —— 必需字段声明

编译前校验：**会启用的算子**，其 `needs` 列出的字段必须齐备。缺字段时报错：

```
ValueError: 模型 GLM-5.3-Flash（族 glm）字段不足，以下算子无法计算：
  glm_mlp                  缺字段: intermediate_size
→ 请检查 config/model/*.yaml
```

### 3.4 OpCtx —— 计算上下文

每次 `compute(ctx)` 调用 = **一层 × 一个阶段**（prefill 或 decode）。

| 字段 | 含义 |
|------|------|
| `B` / `S` / `So` | batch / 输入长度 / 生成长度 |
| `W` | 当前精度的字节数（bf16=2, fp8=1） |
| `tp` | 张量并行度 |
| `layer` | 层号（**逐层异构靠它查表**） |
| `phase` | `"prefill"` / `"decode"` |
| `p` | 模型参数全量字典（算子按需取） |

派生的常用量：

| 属性 | 含义 | prefill | decode |
|------|------|---------|--------|
| `ctx.m` | token 行数 = `B × seq` | `B×S` | `B×1` |
| `ctx.seq` | Q 序列长度 | `S` | `1` |
| `ctx.s_kv` | KV 侧位置数 | `S` | `S + So/2 + 1`（平均位置） |

取值 API：

```python
ctx.get("hidden_size")                        # 顶层字段
ctx.get("attention", "q_lora_rank")           # 嵌套字段（路径）
ctx.get("attention", "window_size", default=0)# 带默认值
```

> ⚠️ **API 注意**：`get(*keys, default=)` 的位置参数是**路径**而非默认值。
> `ctx.get("a", H)` 会去找 `params["a"][H]`，**不是**取 `a` 失败时返回 `H`。
> 要默认值必须写 `default=`。键存在但值为 `None` 时也返回 `default`。

### 3.5 OpShape —— 算子产出

```python
OpShape(
    name,            # 算子名
    phase,           # "prefill" | "decode"
    flops,           # 浮点运算量
    bytes_total,     # 总访存量（权重 + 激活 + KV）
    bytes_weights,   # 权重部分（驻留判断用）
    bytes_kv,        # KV cache 部分
    layer,           # 层号（None = 全局算子）
    note,            # 备注（出现在报告里）
)
```

**职责边界**：算子**只产出全量算量与访存量**——不含硬件信息、不含并行切分
（切分由 `sharding.py` 策略层在 analyzer 侧应用）——
`bytes/s` 的换算、驻留判断、效率因子全部由 `hw_model.py` 在 roofline 阶段处理。
这是为 v2（架构反向设计 / DSE）留的接口：换硬件不用改算子。

---

## 4. 编译流程

```
config/model/*.yaml
        │
        ├─ load_model_spec()  →  ModelSpec(name, impl, params, L)
        │
config/runtime.yaml
        │
        ├─ load_run()         →  RunCfg(precision, B, S, So, tp, dp, ep)
        │
        ▼
compile_ops(spec, run, word_bytes)
        │
        ├─ ① 合并族清单     family_ops(impl) = common.OPS + <族>.OPS
        │                   （全局算子单独成组，去重保序）
        ├─ ② 校验注册       清单里的名字都必须在注册表里，否则 KeyError
        ├─ ③ 校验字段       _validate_needs()：会启用的算子 needs 必须齐备
        └─ ④ 双重循环       for phase in (prefill, decode):
                              for layer in range(L):
                                  for op in 层内清单:
                                      if op.is_applicable(ctx):     # when 过滤
                                          out += op.compute(ctx)
                              for op in 全局清单: ...
        ▼
list[OpShape]   （长度 ≈ (层内算子数 × L + 全局数) × 2 阶段）
        ▼
analyzer.eval_op()  ← 逐个做 roofline（hw_model 提供带宽/算力/效率）
```

### 4.1 族清单机制

各族模块在文件末尾声明自己的算子：

```python
# ops/deepseek.py
OPS = ("hc_pre", "rmsnorm", "q_lora_a", "q_lora_b", "wkv_proj", ...)
GLOBAL_OPS = ("embedding", "final_norm", "lm_head", "kv_write")
```

编译器合并规则：

```
最终清单 = common.OPS（通用底座）
         + <族>.OPS（族特有：MLA / KDA / 压缩稀疏 …）
全局算子 = common.GLOBAL_OPS + <族>.GLOBAL_OPS（去重）
```

### 4.2 逐层异构如何生效

算子内部通过 `ctx.layer` 查逐层数组（`layer_types` / `compress_ratios` / `mlp_layer_types`）：

```python
def _is_linear_layer(ctx) -> bool:
    lt = ctx.get("layer_types") or []
    return ctx.layer < len(lt) and lt[ctx.layer] == "linear_attention"

def _ratio(ctx) -> int:
    cr = ctx.get("compress_ratios") or []
    return cr[ctx.layer] if ctx.layer < len(cr) else 0
```

### 4.3 数据流阶段（执行图依据）

每个算子必须声明所属阶段（`ops/stages.py` 的 `STAGE_OF`），阶段间按 `STAGE_ORDER` 流动：

```
in → pre → qproj ─┐
          kvproj ─┼→ attn → oproj → post → ffn_pre → router → ffn → out
          compress┘
```

同一阶段内的算子**并行**（如 Q 投影 / KV 投影 / 压缩三条支路），
相邻阶段之间连边——模型执行图（`utils/dataflow.py`）即按此绘制。

**完整性校验**：`ops/__init__.py` 在导入时调用 `stages.validate(all_names())`，
新增算子若忘记声明 stage 会立即报错，执行图不会漏画。

### 4.4 算子依赖（执行图 DAG 的边）

`ops/stages.py` 给出算子的**阶段**（用于归类与配色），
`ops/deps.py` 给出算子的**真实张量依赖**（用于画 DAG 的边）：

```python
CONSUMES = {
    "attn_norm":     ("hc_pre_attn",),
    "q_lora_a":      ("attn_norm",),
    "q_lora_b":      ("q_lora_a",),
    "wkv_proj":      ("attn_norm",),
    "kv_norm":       ("wkv_proj",),
    "compressor":    ("kv_norm",),
    "indexer":       ("kv_norm", "q_lora_b"),
    "sparse_attn_qk":("q_lora_b", "kv_norm", "compressor", "indexer"),
    ...
}
```

规则：
- 空元组 = 该算子直接吃「层输入」
- 上游算子若在该层**未启用**（如 ratio=0 层没有 `compressor`），该边自动忽略
  → 同一套声明自动适配逐层异构
- 无下游的算子接到层输出

**完整性校验**：导入时 `deps.validate(all_names())`，漏声明即报错。

### 4.5 启用算子报告

编译后产出核对清单，回答"这个模型实际算了哪些算子"：

```
## 启用算子报告（核对用）

- 层内算子 16 种（×43 层，标注为启用层数）
    - compressor  ×41          ← 只在 ratio≠0 的 41 层启用
    - indexer  ×21             ← 只在 ratio==4 的 21 层启用
    - expert_mlp  全部 43 层
    - hc_pre  全部 43 层
    ...
- 全局算子 4 种: embedding, final_norm, lm_head, kv_write
```

**用法**：新增模型 YAML 后先看这份报告，确认"该启用的都启用、该跳过都跳过"。

---

## 4.4 参数量估算

参数估算由**各族自己实现** `estimate_params(spec)`，编译器分派调用：

```
compiler.estimate_params(spec)
    → importlib.import_module(f"ops.{spec.impl}")
    → 调用该族的 estimate_params(spec)
```

各族按自己的结构精确计算。以 Hyper-Connections 与 MTP 层为例（两者都容易被漏算）：

| 组件 | 结构（依据官方实现） |
|------|-------------------|
| HC（每层 attn/ffn 各一组） | `fn = mix_hc × (hc_mult·d)` + `base = mix_hc` + `scale = 3`，`mix_hc = (2+hc_mult)·hc_mult` |
| MTP 层 | 完整一层（注意力 + MoE + HC），GLM 另有 `eh_proj = 2d×d` 与两个 RMSNorm |

**精度验证**（与 HuggingFace 仓库标注的真实权重总数对比）：

| 模型 | HF 标注 | 本模型估算 | 误差 |
|------|---------|-----------|------|
| DeepSeek-V4-Flash | 290.94 B | 290.86 B | **-0.03%** |
| GLM-5.3-Flash | 321.32 B | 321.11 B | **-0.07%** |
| Qwen3-8B（standard） | 8.2 B | 8.191 B | -0.1% |

误差在舍入级别，可作为模型侧建模正确性的端到端校验手段。

## 5. 两类模型的实例

### 5.1 DeepSeek-V4-Flash（`deepseek` 族，43 层）

逐层异构靠 `compress_ratios` 数组（0 = 纯滑窗 / 4 = 压缩+索引 / 128 = 仅压缩）：

| 层 | ratio | 启用算子 | KV 长度 |
|----|-------|---------|---------|
| 0–1 | 0 | `sparse_attn_*`（仅滑窗 128） | 128 |
| 2 | 4 | `compressor` + `indexer` + `sparse_attn_*` | 1152 |
| 3 | 128 | `compressor` + `sparse_attn_*`（无 indexer） | 160 |

编译结果：层内 16 种算子（×43 层）+ 全局 4 种。
其中 `compressor` 启用 41 层、`indexer` 启用 21 层。

### 5.2 GLM-5.3-Flash（`glm` 族，45 层）

45 层里混着两种注意力：

| 层类型 | 层数 | 特征 |
|--------|------|------|
| `linear_attention`（KDA） | 34 | 线性复杂度 O(S)，状态常驻不随 seq 增长 |
| `deepseek_sparse_attention`（DSA） | 11 | MLA + 稀疏索引 top-2048 |

KDA 算子链（依据官方实现 `modeling_glm5_next.py`）：

```
kda_qkv_proj → kda_conv1d(depthwise k=4) → kda_forget_gate(f_a/f_b + A_log/dt_bias)
→ kda_beta_proj → kda_core(Kimi Delta Attention) → kda_gate(g_a/g_b)
→ kda_o_norm → kda_o_proj
```

MLP 也逐层不同：前 3 层 `glm_mlp`（dense），其余 42 层 `glm_router` + `glm_expert_mlp`（MoE 288+1）。

---

## 6. 如何扩展

### 6.1 加一个新模型（同族）

只需写 `config/model/<新模型>.yaml`：

```yaml
model:
  name: <模型名>
  impl: deepseek              # ← 选算子族（deepseek | glm）
  num_hidden_layers: ...
  # ① 结构规模 … ② 结构变体（attention / moe / ...）…
  compress_ratios: [...]      # ③ 逐层异构数组
```

跑一次看「启用算子报告」核对即可。

### 6.2 加一个新算子族

1. 新建 `ops/<族名>.py`，`from .base import op, OpCtx, OpShape`
2. 逐个算子用 `@op(...)` 注册（**必须**写 `when` / `needs`）
3. 文件末尾声明 `OPS` 与 `GLOBAL_OPS`
4. 在 `compiler.py` 的 `_FAMILY_MODULES` 注册族名 → 模块路径
   （`_INCLUDE_COMMON` 决定是否并入 `common.OPS` 通用底座）
5. 实现该族的 `estimate_params(spec)`（参数量估算）
5. （可选）在 `hw_model.py` 的 `_OP_EFF_CLASS` 加算子→效率类别映射

### 6.3 加一个新算子（已有族）

在对应族文件里加一个 `@op(...)` 函数，然后把它加进该族的 `OPS`。

**必须遵守**：

| 规则 | 原因 |
|------|------|
| 写 `when` | 让编译器知道何时启用；避免静默 `return None` |
| 写 `needs` | 字段缺失时启动报错，而不是运行时崩溃 |
| 不 import 硬件 | 保持算子纯模型侧（v2 换硬件不用改算子） |
| 名字全局唯一 | 注册表按名索引，重名会直接 `ValueError` |
| 只产出 OpShape | 换硬件不用改算子 |
