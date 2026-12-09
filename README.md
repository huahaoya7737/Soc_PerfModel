# PerfModel

SoC 级 LLM 推理性能分析模型：输入「模型规格 + 硬件规格 + 运行配置」，
用 op 级 roofline 解析式推算（无调度、无 mapping 搜索、无真实 cycle），
输出 **TTFT / TPOT** 与逐算子瓶颈分解。

**本仓库含代码和配置**。产物（`artifacts/`）与内部测算文档不入库。
克隆后可直接用 `config/` 下的三件套运行。

---

## 用法

```bash
# 只打报告
python analyzer.py -m config/model/<模型>.yaml -a config/hardware.yaml -c config/runtime.yaml
# （tp/ep/dp 在 runtime.yaml；跑前校验可切性）

# 生成全部产物（硬件图 / 执行图 / roofline / 报告）
python analyzer.py -m config/model/<模型>.yaml -a config/hardware.yaml \
                   -c config/runtime.yaml --out artifacts
```

三个参数对应 `config/` 下的三类输入：

| 参数 | 位置 | 内容 |
|------|------|------|
| `-m` | `config/model/*.yaml` | 模型规格与架构 |
| `-a` | `config/hardware.yaml` | 硬件规格（峰值算力 + 分级存储 + 互联） |
| `-c` | `config/runtime.yaml` | 运行配置（precision / bs / seqlen / tp dp ep） |

---

## 目录结构

```
perfmodel/                     （仓库内容 = 纯代码 + 溯源存档）
├── analyzer.py       主入口（三件套 → TTFT/TPOT + 逐算子分解）
├── hw_model.py       硬件派生（峰值/分级存储/延迟/AllReduce/link_level）
├── mapping.py        ★ v3 Timeloop 式 delta 层（loop nest + 点集差 + 交叉验证）
├── tiling.py         ★ v3 tile 调度层（循环顺序搜索 + 三级层次 + 逐级代价）
├── sharding.py       并行切分策略层（tp/dp/ep → 单卡视角；独立于算子公式）
│
├── config/           三件套配置（模型/硬件/运行时）
│   ├── model/        模型规格（每个模型一个 YAML + weight_storage 混精度）
│   ├── hardware.yaml 硬件规格（每核峰值 + L1/L2/L3 + 互联）
│   └── runtime.yaml  运行配置（precision / bs / seqlen / tp dp ep）
├── ops/              算子库（声明式注册）
│   ├── README.md     算子库设计说明（模型 → 算子的完整流程）
│   ├── base.py       基础设施：OpSpec / 注册表 / OpCtx / norm 公式
│   ├── common.py     通用算子（norm / FFN / 嵌入 / KV / HC）
│   ├── comm.py       通信算子（allreduce / a2a——独立模块 + 选取指南）
│   ├── standard.py   标准 Transformer 族（MHA/GQA：Llama / Qwen / Mistral）
│   ├── deepseek.py   DeepSeek 族（MLA / 压缩 / 稀疏索引 / MoE）
│   ├── glm.py        GLM 族（KDA 线性 / DSA 稀疏 / 视觉塔）
│   ├── compiler.py   架构编译器（组装逐层算子 + 校验 + estimate_params
│   │                 + apply_weight_storage 混精度换算）
│   ├── stages.py     算子 → 数据阶段映射（导入时完备性校验）
│   └── deps.py       算子间数据依赖（DAG 边；导入时完备性校验）
│
├── utils/            产物生成（全部可缓存，指纹在 cache.py）
│   ├── cache.py      缓存与版本核对（GENERATOR_VERSION + manifest）
│   ├── hw_diagram.py 硬件架构图（4 NPU 互联视图）
│   ├── dataflow.py   模型执行图（DAG，边来自 deps.py）
│   ├── hw_flow.py    硬件通路图（op → 存储层级 → 计算单元 → 瓶颈）
│   ├── roofline.py   多介质 Roofline 图（x=AI，点按绑定介质分色）
│   └── style.py      绘图统一配置（中文字体 / Agg 后端）
│
└── raw/              上游原始 config.json（溯源存档，不参与运行）
```

**不入库**：

```
artifacts/            产物（--out 生成，缓存指纹管理）
TTFT_TPOT.md          方法文档（shape 级 roofline，内部）
DEEPSEEK.md           算例文档（逐算子实算数值，内部）
```

## 拓展指南：改哪里、找什么

### 想加一个新模型（新架构家族）

| 步骤 | 去哪 | 做什么 |
|------|------|--------|
| ① 写算子族 | `ops/<family>.py` 新文件 | `@op(name, family, when, needs)` 注册每个算子；声明 `OPS` 元组（层内 + 全局）；写 `estimate_params()` |
| ② 挂到编译器 | `ops/compiler.py · _FAMILY_OPS` | 家族名 → 你的 OPS（按 model YAML 的 `impl` 字段分发）|
| ③ 写模型 YAML | `config/model/<name>.yaml` | 架构原语（层数/维度/专家）+ `weight_storage`（HF 混精度）+ `impl: <family>` |
| ④ 溯源存档 | `raw/<name>.json` | 上游 HF `config.json` 原样存档（不参与运行）|

**数据从哪来**（详见后文"模型侧信息怎么获取"）：
- 架构原语 ← HF 仓库的 `config.json`（`raw/` 已存档两份）
- 参数量/精度构成 ← HF API `/api/models/<id>` 的 `safetensors` 标注
- 公式依据 ← 参考实现的 modeling 源码（DeepSeek: `inference/model.py`；GLM: `modeling_glm5_next.py`）

**校验会自动拦你**：导入时 `stages.py`/`deps.py` 检查算子完备性；
跑前 `validate_needs` 检查字段齐备、`validate_splittability` 检查可切性。

### 想加/改一个算子

- 公式 → `ops/<family>.py` 对应函数：返回 `OpShape(flops, bytes_total,
  bytes_weights, bytes_write, gemm, bytes_kv_cache, note)`
- 新算子名必须同时登记：`stages.py · STAGE_OF`（数据阶段）+
  `deps.py · CONSUMES`（DAG 边，执行图和通路图用）——漏了导入即报错
- GEMM 走 tile 搜索（给 `gemm=(M,N,K)` → tiling.py 搜索最优配置——
  含循环顺序与三级切分；效率从逐级代价涌现）

### 想改硬件（新介质/新层级/新拓扑）

- 配置 → `config/hardware.yaml`：L3 加 `role`（weights/activations）、
  各级加 `latency`、互联加 `data_path`
- 解析 → `hw_model.py · load_hardware`（`MemLevel` 字段）；互联拓扑
  （HBF→L2→L1 / LPDDR→L1 直达）在 `tiling.py` 的代价模型里体现
- 阶段开关 → `hw_model.py` 顶部 `STAGE_*`（L2/L3-cache 屏蔽、串行/重叠口径）

### 想改并行策略

- 切分规则 → `sharding.py`（COL/ROW/HEADS/EXPERTS + 复制）；dp=批量分配
- 约束 → `ops/compiler.py · validate_parallel`（dp×max(tp,ep) 超卡 =
  共卡减速，`resource_slowdown`）
- 通信 → `hw_model.py · allreduce_latency`（ring 公式；组 = tp）

### 想改精度记账

- 运行精度（激活）→ `config/runtime.yaml · precision`（→ `PRECISION_TABLE`）
- 权重存储精度 → model YAML `weight_storage.components`（→
  `ops/compiler.py · apply_weight_storage`，键名兼容 HF 命名 `F8_E4M3`/`I8`）

### 想加产物/图

- `utils/` 新增绘制模块 + 在 `utils/__init__.py · build_all` 挂上
- 缓存自动生效（指纹 = 源文件内容 + GENERATOR_VERSION，改任何输入自动重画）

## 产物

`--out <目录>` 产出 3 个交付物：

| # | 产物 | 路径 | 生成时机 |
|---|------|------|---------|
| ⓪ | **硬件架构图** | `hw/<硬件名>.png` | **可缓存** · 核对版本 |
| ① | **模型执行图**（DAG） | `graph/<模型名>.png` | **可缓存** · 核对版本 |
| ② | **硬件通路图**（op → 硬件） | `hwflow/<模型名>_<阶段>.png` | **可缓存** · 核对版本 |
| ③ | **Roofline 图** | `roofline/<模型名>_<阶段>.png` | 每次生成 |
| ④ | **最终报告** | `report/<模型名>.md` | 每次生成 |

②③ 各出 prefill / decode 两张（`--phase` 可选 `both`（默认）/ `prefill` / `decode`）。

### ⓪ 硬件架构图

一眼看清硬件 spec：计算单元（峰值）、**阵列维度**（核数 / 阵列 M×N×K /
K 与 wave 阈值）、存储层级（L1 与 L3 各介质）、设备互联。
源是 `config/hardware.yaml`，改硬件只重绘这一张。

### ① 模型执行图（DAG）

形态对应 tt-polaris 的 `WorkloadGraph`：**op 为节点、张量依赖为边**的有向无环图。

节点显示算子名 + 该算子的耗时与占比；边的方向即数据流向。

**图从真实编译结果生成**，不是手画——因此能如实反映逐层异构。
以 DeepSeek-V4 为例（3 种层形态）：

```
形态1  层 0/1 + MTP 层   17 算子 / 20 依赖   纯滑窗，无 compressor
形态2  ratio=4（21 层）  19 算子 / 26 依赖   含 indexer + compressor
形态3  ratio=128（20 层） 18 算子 / 23 依赖   仅 compressor
```

单层内的数据流（与官方 `Block.forward` 一致）：

```
in → hc_pre_attn → attn_norm ─┬→ q_lora_a → q_lora_b ─┐
                              ├→ wkv_proj → kv_norm ──┼→ sparse_attn_qk
                              └→ compressor / indexer ┘      ↓
                                                        sparse_attn_softmax
                                                               ↓
   out ← hc_post_ffn ← expert_mlp ← router ← ffn_norm ← hc_pre_ffn ← hc_post_attn ← sparse_attn_v
                                                                              ↑
                                                                        o_lora_a → o_lora_b
```

GLM-5.3 则为 3 种形态（KDA 线性注意力层 / DSA 稀疏注意力层，以及 dense FFN 与 MoE FFN 的差异）。

### ② 硬件通路图

画出 **op 的完整数据流转**：数据逐级穿过存储层次，算完再写回。

```
DRAM ─→ L2 SRAM ─→ L1/SMEM ─→ 计算单元 ─→ 结果写回 DRAM
```

**链路（v2）**：`GM(DRAM) → L2(硬件cache) → L1(double buffer) → 计算单元`。

每行 = 一个算子的完整数据通路：
  数据源（HBF/LPDDR/L1/其他卡）→（管线）→ 计算单元（tensor/vector/归约）
箭头颜色 = 源介质色，右列 = 通路说明。

decode 只有 **2 条路径**：`LPDDR → L1 → 计算`（~97%，访存受限）与 `L1 → 计算`（~3%）。

**算子之间的中间激活也在搬**：上一个算子的写回就是下一个算子的读入——每个中间张量
完整走一遍「写入（沿链向下）→ 读出（沿链向上）」。本模型按算子独立计算（不建模
生产者-消费者驻留复用），与"不含算子融合收益"的已知边界一致。

**所有数据来自实际计算**（`eval_op` / `vector_tile` / tile 搜索的 resident /
channel / bound / bytes_read / bytes_write），换硬件、换模型、换 batch 都会自动重排。

### ③ 多介质 Roofline 图

每个存储介质都有自己的约束（hierarchical roofline）：

```
性能 = min( 计算峰值,  AI_介质 × 该介质带宽 )     ← 每介质一条斜线
```

- **x 轴 = FLOPs ÷ 绑定介质自己的流量**（绑定介质 = 该算子耗时最长的那级；
  GEMM 的 L2/L1 流量含分块重排，与 DRAM 流量差一个重排因子）
- y 轴 = 实际达成算力（FLOPs / 实际耗时）
- **分色 = 绑定介质**：红=计算屋顶（算力受限）、琥珀=HBF、青=LPDDR、
  橙=L2（重排）、绿=L1；左上图例即"谁卡住了谁"
- 斜线 = 各介质带宽（同速合并标注）；横线 = 计算峰值
- **点精确落在自己的约束线上（实测误差 ±0%）——脱线即 bug**

### ④ 最终报告

Markdown 报告：硬件派生信息、参数量与显存需求、TTFT/TPOT、逐算子分解、
启用算子报告（核对用），末尾附产物路径。

### ⑤ tile 搜索缓存

`.cache/tile/tile_search.json`——每个唯一 GEMM 形状的最优配置
（跨运行复用；硬件指纹 + 模型代数任一变化自动失效重搜）：

```json
{
  "gemm": [M, N, K],
  "l1_tile": [M_t, N_t, K_t],
  "l2_block": [M_b, N_b],
  "spatial": [M_s, N_s],
  "order": "mnk",
  "total_time_s": 0.077,
  "bottleneck": "compute",
  "level_times": {"compute": 0.077, "L1": 0.02, "L2": 0.01, ...},
  "implied_eff": 1.0
}
```

离线预计算——配置不变不重搜，配置变了自动重搜（缓存指纹管理）。

### 缓存与版本核对

① ② 不必每次重跑，但会**核对版本**：

```
指纹 = 模型文件内容哈希 + 生成器版本(GENERATOR_VERSION) + 算子库指纹
指纹一致 且 文件存在 → 复用（提示"版本未变"）
否则                  → 重新生成（提示"首次生成" / "版本或源文件变化"）
```

实测行为：

| 场景 | 硬件架构图 | 执行图 | 硬件通路图 |
|------|-----------|--------|-----------|
| 首次运行 | 生成 | 生成 | 生成 |
| 配置未变，再跑 | **复用** | **复用** | **复用** |
| 改了 `model.yaml` | 复用 | **重绘** | **重绘** |
| 改了 `hardware.yaml` | **重绘** | 复用 | **重绘** |
| 改了 `ops/` 算子 | 复用 | **重绘** | **重绘** |

`artifacts/manifest.json` 记录产物的指纹，可核查。

> ⚠️ 改动了 `utils/dataflow.py` 或 `utils/hw_flow.py` 的绘制逻辑，
> **必须**把 `utils/cache.py` 的 `GENERATOR_VERSION` 加一，
> 否则旧图会被误判为"版本未变"而继续复用。

## 计时口径

**roofline 口径**（`STAGE_TIMING_SERIAL = False`）：逐算子取慢者，再求和：

```
① 算子流量 = 读入（权重 + 激活） + 写回

② 数据分两类、各自直达寄存器（L1 只是权重暂存地，不流经）：
     权重（静态可预取）：放得下 L1 → 暂存（lat_l1 + w/bw_l1）
                        放不下 → HBF 直达（lat_hbf + w/bw_hbf）
     元素级算子（norm/softmax/激活，vector 通道）→ 激活走 L1（收发都过）
     GEMM/规约类（tensor 通道）激活/写回 → LPDDR 直达寄存器

③ t_op = max(t_comp, t_w, t_a)   # roofline 分段选择
     = 性能域的 min(峰值, 带宽×AI)——同一式两种写法（v2：无 eff，效率从 tile 涌现）

TTFT = Σ t_op (prefill)      TPOT = Σ t_op (decode, KV 位置取 S + So/2 + 1)
```

- **每条道 = 延迟 + 传输**：小流量达不到峰值带宽（latency 兜底）
- **L1 不流经**：旧口径（L3→L1→计算、收+发 ×2）已废弃——权重直达 HBF，无过路费
- `max` = roofline 上界（计算与搬运完美重叠）；切 `STAGE_TIMING_SERIAL = True`
  则为串行下界（t_comp + t_mem）——真值在两者之间
- 脊点（L1 口径）≈ 算力/带宽：AI 过脊点算力受限，低于则带宽受限
  （decode 的 AI 整体左移 seq_len 倍 → 全线带宽墙）

**报告中的三部分开销**（每阶段独立汇总）：

| 部分 | 含义 | 判定 |
|------|------|------|
| **计算** | NPU core 上的纯计算时间 | tile 管线的 t_compute_actual |
| **访存** | 数据搬运等待时间（HBF/LPDDR/L1）| t_total − t_compute |
| **通信** | 跨卡集合原语（allreduce/a2a）| bound=comm 的行 |

恒等式：计算 + 访存 + 通信 = Σ t_op（逐行严格分解，不是估算）。

**v3 tile 搜索（三层递进：闭式 → 循环顺序 → delta）**：`tiling.py` + `mapping.py`

```
搜索空间：L1 tile [M_t,N_t,K_t] × L2 block [M_b,N_b] × 空间分配 [M_s,N_s]
          × 循环顺序 order ∈ {mnk, mkn, nkm, kmn, knm}
评估：    t_total = t_fill + max(t_compute, t_L1, t_L2, t_HBF, t_LPDDR)
输出：    最优配置 + 涌现效率 + 瓶颈（compute/L1/L2/HBF/LPDDR）

流量乘数（A×a_mult / B×b_mult / C 往返）来自 mapping.operand_plan 闭式，
其正确性由 mapping.cross_validate() 的全模拟点集差（delta）验证——
264 组（5 种顺序 × 11 形状 × 容量旗标组合）逐字节相等，analyzer
每次运行自检，不一致直接报错。
```

循环顺序（permutation——Timeloop mapspace 的核心自由度，l2 层 tile 循环的排列）：

```
mnk（K-inner）  C 驻留 L1——A×Q 重读、B×P 重读、C 只写一次（OS dataflow）
mkn（K-middle） A 驻留——n 最内，A 只按 n_B 块界重读；C 部分和按 k 往返
nkm/knm（B 驻留）m_b 最内，B tile 跨 m_b 驻留、按 m_B 块界重取
kmn（K-outer）  A 驻留 + B 条带（K_t×N_b）驻留（容量条件）

当前所有 prefill 大 GEMM 收敛到 mnk + 大 tile（与真实 kernel 的
输出驻留选择一致）；小 N 算子 LPDDR 受限（A 重读经 on-die cache 80% 吸收）
```

GEMM 算子的所有可能路径：
  M ≥ 阵列 M 维（16）→ tile 搜索（含循环顺序）
  M < 阵列 M 维      → GEMV 快速路径（走 vector 单元，不走脉动阵列）

旧口径（大/小 GEMM 判定 + eff 表；v2 的 row/col 二分空间）已废弃。

**已知边界（本阶段屏蔽——config 完整保留，屏蔽在 `hw_model` 的阶段开关）**：
- `STAGE_IGNORE_L2 = False`：v2 启用 L2——tile 调度层（block 缓存 + 带宽分配）
- `STAGE_IGNORE_L3_CACHE`：L3 的 `with_cache` 语义不建模（缓存命中）
- L2 无多播：N_s=1（行切）时 16 核读同一份 B 按 16× 计 L2 流量（保守）
- LPDDR on-die cache 按 config 的 80% 命中吸收重读（DRAM 侧）；链路侧假定 ≥ DRAM
- 不建模算子融合、核间动态负载均衡
- 各级访问延迟按固定值（latency 字段，估计值待确认）
- 通信走 ring 公式（allreduce 链路与 L3 中转取 max）

### 权重存储（混精度）

**权重字节 ≠ 参数量 × bf16**——checkpoint 是混精度发布。model YAML 里显式记录
HF 标注的真实存储（`weight_storage`）：

```yaml
weight_storage:
  source: hf-safetensors              # 来源：HF API /api/models/<id> 的 safetensors 标注
  total_params: <HF 标注总参数>      #（与 estimate_params 推导值误差应 <0.1%）
  total_bytes: <各精度参数 × 字节之和>
  by_precision: { I8: <..>, F8_E4M3: <..>, BF16: <..>, ... }
  components:                         # 组件 → 存储精度
    experts: I8                       # 专家（fp4/int8 量化）
    attention: F8_E4M3                # 注意力
    other: BF16                       # 嵌入 / norm
```

两个用途：
1. **HBF 驻留量** = `weight_storage.total_bytes`（不是 总参数 × W）
2. **逐算子权重流量**按 `components` 的精度缩放（专家 int8 → 字节减半）

精度名兼容 HF 命名（`F8_E4M3` / `I8` / `BF16`）。

### 已知边界

- 算子串行执行、不重叠（与"v1 不做图执行模拟"的范围界定一致；LLMCompass / tt-polaris 同此口径）
- 不含 kernel 启动开销、显存带宽竞争、算子融合收益
- 不含调度、batching、队列等待时间

## 并行策略（tp=attention、ep=MoE、dp=请求）

**⚠ 通信模式与模型架构相关——以下为 GLM-5.3 的参考实现口径**：

| 模型 | EP 实现方式 | 通信原语 | 参考来源 |
|------|-----------|---------|---------|
| **GLM-5.3** | AllReduceEP（专家算全量对，部分和层尾归约）| **allreduce** | HuggingFace PR #51478 / vLLM glm4_moe |
| DeepSeek-V4 | dispatch/combine（专家只收分发的对）| all2all + ag/rs | vLLM FusedMoE use_all2all_kernels |
| Qwen（dense）| 无 MoE | allreduce（tp 部分和归约）| 标准 RowParallel |

> 当前代码实现的是 **AllReduceEP 口径**（GLM-5.3 的方式）。
> DeepSeek 的 dispatch 模式（a2a）已定义但 `when=False` 未启用——
> 如需按模型切换通信模式，改 `ops/comm.py` 的 when 条件即可
> （算子公式不依赖具体通信布局）。

**GLM-5.3 的层内数据流（AllReduceEP）**：

```
完整激活 [M, d]（各卡同持——上一层 allreduce 的结果）
  → attention（tp 列并行：QKV/o 权重 ÷tp，每卡算全部 token 的 H/tp 头）
      输出 = 部分和（不通信，攒到层尾归约）
  → norm / hc / router（全量 M，数据本地 → 激活走 L1）
  → MoE（AllReduceEP）：
      每卡 E/ep 个路由专家，直接算全量 token 的对（M·k/ep 对）
      + 共享专家全量 M（每卡复制）
      输出 = 部分和
  → allreduce_attn ①（o_proj 部分和归约——RMSNorm 非线性，必须先归约）
  → ffn_norm → router → expert → allreduce ②（MoE 部分和归约）
  → 下一层

dense FFN 层：同结构（tp 列/行切分 → 部分和 → 层尾 allreduce）
```

**GLM-5.3 从 dataflow 角度：只有 allreduce 跨卡**——其余算子的数据路径全在本卡内
（LPDDR/HBF/L1 → 寄存器 → LPDDR），并行体现在"本卡算多少份"。
（DeepSeek 的 dispatch 模式则 a2all 也跨卡——分发/汇合本身就是数据搬运。）

| 维度 | 切什么 | 效果 |
|------|--------|------|
| **tp** | attention/稠密投影（列并行 N÷tp）| 每卡 H/tp 头；输出部分和 |
| **ep** | MoE 专家（E/ep 每卡）| 每卡算全量 M·k/ep 对 + 共享专家全量 |
| **dp** | 请求（批量 ÷dp）| 副本独占卡组 |

**通信算子选取指南**（加新模型时必看——从推理框架查证，不是从 HF 参考实现）

```
HF 参考实现（modeling_*.py）是单机版——不含任何通信原语。
真实的通信模式要从推理框架（vLLM / SGLang）的部署代码里找：

  grep "all_reduce\|all_to_all\|dispatch\|combine" \
       vllm/model_executor/models/<arch>.py
```

选取决策树：

```
模型用 TP 做注意力吗？
  → 是 → allreduce_attn（o_proj 后，RowParallelLinear 内置 allreduce）
         ── 不管 parallel_mode 是什么，只要 tp > 1 就有

MoE 部分用什么方式？
  ├─ AllReduceEP（tp==ep，GLM-5.3 方式）
  │    → allreduce（层尾，合并路由+共享专家部分和）
  │    依据：HuggingFace PR #51478 / vLLM glm4_moe
  │
  ├─ dispatch/combine（a2a，DeepSeek 方式）
  │    → all2all（MoE token 分发/汇合）
  │    → allreduce（仅共享专家的 TP 部分和）
  │    依据：vLLM deepseek_v2 / FusedMoE use_all2all_kernels
  │
  └─ 无 MoE（dense 模型）
       → allreduce（FFN down_proj 的 TP 部分和）

每层通信事件数：
  AllReduceEP：2 次（allreduce_attn + allreduce）
  dispatch：  3 次（allreduce_attn + a2a + allreduce_shared）
  dense：     2 次（allreduce_attn + allreduce）
```

通信算子统一在 `ops/comm.py`（独立模块，不在 common.py 里）。

**AllReduceEP 约束：tp == ep**（合并归约的前提）

```
为什么要求 tp == ep：

  路由专家（EP）的部分和来自 ep 张卡
  共享专家（TP）的部分和来自 tp 张卡

  tp == ep → 同一组卡 → 部分和可以先相加 → 一次 allreduce ✓
  tp ≠ ep  → 不同组的卡 → 无法先相加 → 需要两次独立 allreduce ✗
            （AllReduceEP 优化不成立，应改用 dispatch 模式）

每层 2 次 allreduce（不可再少——RMSNorm 挡在中间）：
  ① allreduce_attn：o_proj 后（attention TP 部分和，N=tp 组）
  ② allreduce：层尾（路由 EP + 共享 TP 部分和合并，N=max(ep,tp) 组）
```

**通信（唯一原语）**：

| 原语 | 位置 | 字节/卡 | 组 |
|------|------|--------:|---|
| allreduce_attn | o_proj 后（attention 部分和）| 2·M·d·W·(tp−1)/tp ÷dp | tp |
| allreduce | 层尾（MoE/FFN 部分和）| 2·M·d·W·(tp−1)/tp ÷dp | tp |

归约本身是分布式 ring：各卡沿环互传、边流边加、每卡归约 1/N 块。

**资源语义**：`dp × max(tp, ep) ≤ 卡数`——超额合法（共卡时间复用减速，
带宽/算力守恒）；硬约束只剩容量、整除性、tp/ep ≤ 卡数。
**dp 等价性已验证**：dp2×tp1 ≡ tp1×bs4（无减速配置下逐位一致）。



## 模型侧信息怎么获取

**核心原则：规格数字来自 config.json，算子机制来自官方代码实现——两者缺一不可。**

`config.json` 只给数字（`q_lora_rank: 1536`），它**不告诉你**"这会产生两个算子、中间夹一个归一化"。
算子的形状、启用条件、逐层差异，只有代码里有。

### 三个信息源（按优先级）

| 优先级 | 来源 | 能拿到什么 | 适用 |
|--------|------|-----------|------|
| ① | **模型 HF 仓库内的官方实现** | 作者自己的参考实现（最贴合发布状态） | 仓库含 `inference/*.py` 时（如 DeepSeek-V4） |
| ② | **HuggingFace transformers 主库** | `models/<arch>/modeling_*.py` 官方集成实现 | 几乎所有新架构都会被集成（glm5_next / deepseek_v4 都在） |
| ③ | **模型 HF 仓库的 config.json** | 仅规格数字与逐层类型数组 | 必用，但**不足以确定算子形状** |

### 具体抓取方式

> 网络前提：本机/服务器 **HF 直连不通**，统一走镜像 `hf-mirror.com`；
> GitHub raw 较慢，用一次调用抓整个文件（避免分段超时）。

```bash
# ① 模型仓库的文件清单（判断有无官方实现）
curl -sSL "https://hf-mirror.com/api/models/<org>/<model>" | python3 -c "
import json,sys
for f in json.load(sys.stdin)['siblings']: print(f['rfilename'])"

# ② 抓 config.json
curl -sSL "https://hf-mirror.com/<org>/<model>/resolve/main/config.json" -o raw/<model>-config.json

# ③ 抓仓库内官方实现（若存在）
curl -sSL "https://hf-mirror.com/<org>/<model>/resolve/main/inference/model.py" -o /tmp/impl.py

# ④ transformers 的官方集成实现
curl -sSL "https://api.github.com/repos/huggingface/transformers/contents/src/transformers/models/<arch>" \
  | python3 -c "import json,sys; [print(x['name'], x.get('size')) for x in json.load(sys.stdin)]"
curl -sSL "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/<arch>/modeling_<arch>.py" -o /tmp/modeling.py
```

### 已确认的信息源（本仓两个模型）

| 模型 | ① 仓库官方实现 | ② transformers 集成 | ③ config.json |
|------|--------------|-------------------|--------------|
| **DeepSeek-V4-Flash** | ✅ `inference/model.py`（Attention / Compressor / Indexer / MoE / Block） | ✅ `deepseek_v4/modeling_deepseek_v4.py`（82 KB） | ✅ `raw/deepseek-v4-flash-config.json` |
| **GLM-5.3-Flash** | ❌ 仓库只有 62 个 safetensors，**无代码** | ✅ `glm5_next/modeling_glm5_next.py`（104 KB）※**唯一权威来源** | ✅ `raw/glm-5.3-flash-config.json` |

### 核对方式（写 YAML 后必须做）

新增/修改 `config/model/*.yaml` 后，用脚本逐字段对照 `raw/*.json`：

```python
# 校验 YAML 值是否真的等于原始 config（防止转录错误）
import json, yaml
y = yaml.safe_load(open("config/model/<model>.yaml"))["model"]
r = json.load(open("raw/<model>-config.json"))
# GLM 的数字在 r["text_config"] 下，DeepSeek 在顶层
assert y["num_hidden_layers"] == (r.get("text_config") or r)["num_hidden_layers"]
```

**当前状态**：两个模型共 23 项关键字段已逐一核对，全部一致。

### 数据可信度分级

| 数据 | 来源 | 可信度 |
|------|------|--------|
| 结构规模（L/d/H/V/head_dim） | config.json | ✅ 高（已存档 + 逐字段核对） |
| 逐层异构（compress_ratios / layer_types） | config.json 数组 | ✅ 高（直接照抄） |
| 算子形状与机制 | **官方代码实现** | ✅ 高（有代码依据） |
| 算子形状（仅从 config 字段名推测） | config.json | ⚠️ **推断级**——标注在 YAML 注释里 |

> DeepSeek-V4 的算子机制已由官方 `inference/model.py` 确认；
> GLM-5.3 的 KDA 线性注意力**尚待从 `modeling_glm5_next.py` 读取**（当前为推断级）。

---

## 硬件侧

`config/hardware.yaml` 采用峰值 + 效率因子 schema：

```yaml
device:
  npu_core_count: <核数>                # 每 NPU 核数（聚合倍数 / wave 分母）
  tensor:
    size: [<m>, <n>, <k>]               # 每核脉动阵列 M×N×K（wave 判定用）
    peak: { bf16: <每核峰值> }           # 每核峰值（聚合 = ×npu_core_count）
    # eff 表已废弃（v2 由 tile 搜索涌现效率）
  vector:
    peak: { bf16: <每核峰值> }           # 每核（聚合 ×npu_core_count）
  memory:
    L1: { per_core: true, capacity: <..>, bandwidth: <..>, latency: <..> }  # 每核私有
    L2: { capacity: <..>, bandwidth: <..>, latency: <..> }   # config 保留（阶段开关屏蔽）
    L3:
      - { type: hbf,   role: weights,     bandwidth: <..>, capacity: <..>, latency: <..> }
      - { type: lpddr, role: activations, bandwidth: <..>, capacity: <..>, latency: <..> }
```

**每核 → 聚合**：tensor/vector 峰值与 L1 容量/带宽按 `npu_core_count` 聚合。
`units`（wave 判定的核数）= `npu_core_count`。**本版无 tile 概念**——
wave 直接用阵列维度。

要点：
- **L3 放置的设计原则**（`role` 字段规定）：
  **模型权重 → HBF**（大容量冷存储，流式读）；**激活 + KV cache → LPDDR**（带 cache 的热数据层）。
  需要下探 L3 时按数据构成分流到两个介质（并行、互不抢占带宽）：

  **KV cache 是 LPDDR 的持久驻留**（区别于读流量）：`bytes_kv_cache` 记录每层
  cache 大小（峰值 = S+So 全部位置），`kv_peak = 逐层之和`。
  无 `role` 标注时回退为"装得下且最快"。
- **存储层级必须同时给 `capacity` 与 `bandwidth`**——只给容量会直接报错
  （`hw_model.py` 不再接受"容量-only"写法）
- **v2 无效率因子**——GEMM 效率由 tiling.py 的 tile 流水线涌现；
  vector 算子直接用向量峰值
- **单位支持字符串**（`1TB` / `500GB` / `32MB`），由 `parse_size()` 解析
- ⚠️ YAML 科学计数法**须带符号**：`25e9` 会被当字符串，须写 `25.0e+9`
- **驻留判断**：工作集 ≤ L1+L2 容量 → 用 L2 带宽；否则按容量选 L3 中带宽最高的介质
