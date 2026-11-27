# PerfModel 分析报告
- 模型: DeepSeek-V4-Flash（MoE） · deepseek 算子族 × 硬件: h100_sxm（4 设备，用 4 = dp1×max(tp4,ep1)）
- 配置: precision=bf16 bs=8 S=4096 So=512 tp=4 dp=1 ep=1

### 硬件
- Tensor 峰值: bf16 989 TFLOPS / fp8_e4m3 1,979 TFLOPS / int8 1,979 TFLOPS
- 效率因子: large_gemm 0.75 / small_gemm 0.25 / attention 0.55 / default 0.60
- 存储层级（每卡私有，非共享池——跨 NPU 只能走互联）:
    - L1: 1,000 GB/s, 32 MB
    - L2: 1,000 GB/s, 32 MB
    - L3:hbf: 1,000 GB/s, 512.0 GB
    - L3:lpddr: 500 GB/s, 64.0 GB
- 互联: FC × 4 设备，25 GB/s/向 × 12 链路
- 本阶段屏蔽（hw_model 开关，config 完整保留）: L2, L3 cache (with_cache)

- 参数: 总 290.9B / 激活 14.04B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 292.5 GB÷4 = 每卡 73.11 GB/512 GB + KV 总 0.5004 GB（整份复制（MQA/GQA 头少于 tp）） → 每卡 0.5004 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **1,686 ms** |
| **TPOT** | **32.53 ms/token** |
| E2E（首 token+后续） | 1.831e+04 ms |

### 计时口径

两个指标均按 **op 级串行求和** 计算（算子内部口径：重叠（max，双缓冲））：

```
t_op    = max( FLOPs / (峰值算力 × 该算子类别效率),  访存字节 / 驻留层带宽 )
TTFT    = Σ t_op   (prefill 阶段全部算子)
TPOT    = Σ t_op   (decode 阶段全部算子, KV 位置取 S + So/2 + 1)
```

**定义**：
- `TTFT` = 首个 token 的预填充耗时；按 SGLang 报告的 TTFT 含义对齐
  （本模型不模拟调度、batching 与队列，故不含排队时间）
- `TPOT` = 解码阶段**单 token** 耗时；KV 位置取序列中位（D7 口径），
  而非逐步积分，故为平均意义下的单步成本

**假设（已知边界）**：
- 算子**串行执行**、不重叠——贴合 GPU 单 stream 上 kernel 逐个执行的真实行为；
  这也与"v1 不做图执行模拟"的范围界定一致（LLMCompass / tt-polaris 同此口径）
- 若存在多 stream 并行调度，实际可达耗时可低于本值（本值为物理贴合的中性估计）
- 不含 kernel 启动开销、显存带宽竞争、以及算子融合带来的收益

## GEMM 判定（K ≥ 512 且 wave ≥ 3 → 大 GEMM）

- wave = ceil(M/16) × ceil(N/16) ÷ 16 核（阵列块 = tensor core 一次 pass 的输出）
- K ≥ 512 = 数据复用下限；wave ≥ 3 = 流水填满（用户定义）

| op | (M, N, K) | wave | K≥512 | 效率 | 判定 |
|----|-----------|-----:|:----:|-----:|------|
| `lm_head` | 32,768 × 32,320.0 × 4,096 | 258,560 | ✓ | 0.75 | **大** |
| `expert_mlp` | 32,768.0 × 10,240.0 × 4,096 | 81,920 | ✓ | 0.75 | **大** |
| `o_lora_a` | 32,768 × 2,048.0 × 4,096 | 16,384 | ✓ | 0.75 | **大** |
| `q_lora_b` | 32,768 × 8,192.0 × 1,024 | 65,536 | ✓ | 0.75 | **大** |
| `o_lora_b` | 32,768 × 1,024.0 × 8,192 | 8,192 | ✓ | 0.75 | **大** |
| `router` | 32,768 × 256 × 4,096 | 2,048 | ✓ | 0.75 | **大** |
| `compressor` | 32,768 × 2,048 × 4,096 | 16,384 | ✓ | 0.75 | **大** |
| `wkv_proj` | 32,768 × 512 × 4,096 | 4,096 | ✓ | 0.75 | **大** |
| `indexer` | 32,768 × 2,048.0 × 1,024 | 16,384 | ✓ | 0.75 | **大** |
| `q_lora_a` | 32,768 × 256.0 × 4,096 | 2,048 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×43 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| expert_mlp | 244.583 | 14.5% | tensor | HBF+LPDDR | 1.07e+11 | 1.18e+10 | compute |
| o_lora_a | 201.528 | 12.0% | tensor | HBF+LPDDR | 9.49e+10 | 5.91e+09 | memory |
| hc_post_attn | 188.979 | 11.2% | **vector** | LPDDR | 4.72e+10 | 4.72e+10 | memory |
| hc_post_ffn | 188.979 | 11.2% | **vector** | LPDDR | 4.72e+10 | 4.72e+10 | memory |
| allreduce | 148.817 | 8.8% | — | LPDDR↔链路 | 2.36e+10 | 0 | comm |
| hc_pre_attn | 118.181 | 7.0% | tensor | HBF+LPDDR | 4.73e+10 | 1.18e+10 | memory |
| hc_pre_ffn | 118.181 | 7.0% | tensor | HBF+LPDDR | 4.73e+10 | 1.18e+10 | memory |
| q_lora_b | 53.888 | 3.2% | tensor | HBF+LPDDR | 3.32e+09 | 2.36e+10 | memory |
| o_lora_b | 53.888 | 3.2% | tensor | HBF+LPDDR | 2.4e+10 | 2.95e+09 | memory |
| router | 48.813 | 2.9% | tensor | HBF+LPDDR | 2.37e+10 | 7.38e+08 | memory |
| sparse_attn_v | 48.573 | 2.9% | tensor | LPDDR | 0 | 2.36e+10 | memory |
| attn_norm | 47.245 | 2.8% | **vector** | LPDDR | 2.36e+10 | 0 | memory |
| ffn_norm | 47.245 | 2.8% | **vector** | LPDDR | 2.36e+10 | 0 | memory |
| sparse_attn_qk | 27.415 | 1.6% | tensor | L1 | 2.28e+08 | 0 | compute |
| wkv_proj | 26.760 | 1.6% | tensor | HBF+LPDDR | 1.19e+10 | 1.48e+09 | memory |
| compressor | 26.491 | 1.6% | tensor | HBF+LPDDR | 1.14e+10 | 1.81e+08 | compute |
| q_lora_a | 25.191 | 1.5% | tensor | HBF+LPDDR | 1.19e+10 | 7.38e+08 | memory |
| all_gather | 17.717 | 1.1% | tensor | LPDDR | 8.86e+09 | 0 | memory |
| reduce_scatter | 17.717 | 1.1% | tensor | LPDDR | 8.86e+09 | 0 | memory |
| indexer | 12.092 | 0.7% | tensor | HBF+LPDDR | 5.69e+09 | 3.52e+08 | memory |
| lm_head | 11.696 | 0.7% | tensor | HBF+LPDDR | 5.33e+08 | 2.12e+09 | compute |
| kv_norm | 5.906 | 0.4% | **vector** | LPDDR | 2.95e+09 | 0 | memory |
| sparse_attn_softmax | 4.347 | 0.3% | **vector** | L1 | 0 | 0 | compute |
| embedding | 1.074 | 0.1% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| final_norm | 1.074 | 0.1% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| kv_write | 0.000 | 0.0% | tensor | L1 | 1.64e+04 | 0 | memory |

瓶颈分布: compute 主导 4 类 / memory 主导 22 类算子


## 逐算子分解（decode，按算子聚合 ×43 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| expert_mlp | 28.813 | 88.6% | tensor | HBF+LPDDR | 1.44e+10 | 2.88e+06 | memory |
| allreduce | 1.213 | 3.7% | — | LPDDR↔链路 | 5.77e+06 | 0 | comm |
| lm_head | 0.531 | 1.6% | tensor | HBF+LPDDR | 2.65e+08 | 5.17e+05 | memory |
| o_lora_a | 0.394 | 1.2% | tensor | L1 | 3.92e+08 | 1.44e+06 | memory |
| q_lora_b | 0.376 | 1.2% | tensor | L1 | 3.7e+08 | 5.77e+06 | memory |
| o_lora_b | 0.376 | 1.2% | tensor | L1 | 3.75e+08 | 7.21e+05 | memory |
| compressor | 0.263 | 0.8% | tensor | L1 | 2.63e+08 | 6.35e+04 | memory |
| sparse_attn_qk | 0.140 | 0.4% | tensor | L1 | 1.4e+08 | 0 | memory |
| wkv_proj | 0.096 | 0.3% | tensor | L1 | 9.52e+07 | 3.6e+05 | memory |
| indexer | 0.058 | 0.2% | tensor | L1 | 5.78e+07 | 8.6e+04 | memory |
| router | 0.052 | 0.2% | tensor | L1 | 5.19e+07 | 1.8e+05 | memory |
| q_lora_a | 0.049 | 0.2% | tensor | L1 | 4.9e+07 | 1.8e+05 | memory |
| hc_pre_attn | 0.049 | 0.2% | tensor | L1 | 4.61e+07 | 2.88e+06 | memory |
| hc_pre_ffn | 0.049 | 0.2% | tensor | L1 | 4.61e+07 | 2.88e+06 | memory |
| hc_post_attn | 0.023 | 0.1% | **vector** | L1 | 1.15e+07 | 1.15e+07 | memory |
| hc_post_ffn | 0.023 | 0.1% | **vector** | L1 | 1.15e+07 | 1.15e+07 | memory |
| sparse_attn_v | 0.006 | 0.0% | tensor | L1 | 0 | 5.77e+06 | memory |
| attn_norm | 0.006 | 0.0% | **vector** | L1 | 5.77e+06 | 0 | memory |
| ffn_norm | 0.006 | 0.0% | **vector** | L1 | 5.77e+06 | 0 | memory |
| all_gather | 0.002 | 0.0% | tensor | L1 | 2.16e+06 | 0 | memory |
| reduce_scatter | 0.002 | 0.0% | tensor | L1 | 2.16e+06 | 0 | memory |
| kv_norm | 0.001 | 0.0% | **vector** | L1 | 7.21e+05 | 0 | memory |
| sparse_attn_softmax | 0.001 | 0.0% | **vector** | L1 | 0 | 0 | compute |
| embedding | 0.000 | 0.0% | tensor | L1 | 6.55e+04 | 6.55e+04 | memory |
| final_norm | 0.000 | 0.0% | **vector** | L1 | 1.31e+05 | 0 | memory |
| kv_write | 0.000 | 0.0% | tensor | L1 | 1.64e+04 | 0 | memory |

瓶颈分布: compute 主导 1 类 / memory 主导 25 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → L1 → 计算 | tensor | 60.9% | 访存受限 71% / 算力受限 29% | 4.07e+11 | 9.74e+10 | all_gather, compressor, embedding, expert_mlp, hc_pre_attn 等 16 个 |
| DRAM → L1 → 计算 | vector | 28.4% | 访存受限 100% | 1.45e+11 | 9.45e+10 | attn_norm, ffn_norm, final_norm, hc_post_attn, hc_post_ffn 等 6 个 |
| L1 → 计算 | tensor | 1.6% | 算力受限 100% | 2.28e+08 | 0 | kv_write, sparse_attn_qk |
| L1 → 计算 | vector | 0.3% | 算力受限 100% | 0 | 0 | sparse_attn_softmax |

## 启用算子报告（核对用）

- 层内算子 22 种（×43 层，标注为启用层数）
    - all_gather  全部 43 层
    - allreduce  全部 43 层
    - attn_norm  全部 43 层
    - compressor  ×41
    - expert_mlp  全部 43 层
    - ffn_norm  全部 43 层
    - hc_post_attn  全部 43 层
    - hc_post_ffn  全部 43 层
    - hc_pre_attn  全部 43 层
    - hc_pre_ffn  全部 43 层
    - indexer  ×21
    - kv_norm  全部 43 层
    - o_lora_a  全部 43 层
    - o_lora_b  全部 43 层
    - q_lora_a  全部 43 层
    - q_lora_b  全部 43 层
    - reduce_scatter  全部 43 层
    - router  全部 43 层
    - sparse_attn_qk  全部 43 层
    - sparse_attn_softmax  全部 43 层
    - sparse_attn_v  全部 43 层
    - wkv_proj  全部 43 层
- 全局算子 4 种: embedding, final_norm, lm_head, kv_write
- 跳过（本模型不适用）: all2all, kv_lora_a, kv_lora_b, kv_read, mlp_act, mlp_down, mlp_gate_up, mlp_up, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/h100_sxm.png`
- 模型执行图：`artifacts/graph/DeepSeek-V4-Flash.png`
- 硬件通路图（prefill）：`artifacts/hwflow/DeepSeek-V4-Flash_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/DeepSeek-V4-Flash_decode.png`
- Roofline（prefill）：`artifacts/roofline/DeepSeek-V4-Flash_prefill.png`
- Roofline（decode）：`artifacts/roofline/DeepSeek-V4-Flash_decode.png`
