# PerfModel 分析报告
- 模型: GLM-5.3-Flash（MoE） · glm 算子族 × 硬件: h100_sxm（4 设备，用 4 = dp1×max(tp4,ep1)）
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

- 参数: 总 321.2B / 激活 18.19B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 328.3 GB÷4 = 每卡 82.06 GB/512 GB + KV 总 1.023 GB（按头 ÷4） → 每卡 0.2559 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **1,817 ms** |
| **TPOT** | **23.63 ms/token** |
| E2E（首 token+后续） | 1.389e+04 ms |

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
| `lm_head` | 32,768 × 38,720.0 × 4,096 | 309,760 | ✓ | 0.75 | **大** |
| `glm_expert_mlp` | 32,768.0 × 12,288.0 × 4,096 | 98,304 | ✓ | 0.75 | **大** |
| `glm_mlp` | 32,768 × 3,072.0 × 4,096 | 24,576 | ✓ | 0.75 | **大** |
| `dsa_o_proj` | 32,768 × 1,024.0 × 16,384 | 8,192 | ✓ | 0.75 | **大** |
| `kda_qkv_proj` | 32,768 × 6,144.0 × 4,096 | 49,152 | ✓ | 0.75 | **大** |
| `kda_o_proj` | 32,768 × 1,024.0 × 8,192 | 8,192 | ✓ | 0.75 | **大** |
| `dsa_kv_b_proj` | 32,768 × 8,192.0 × 512 | 65,536 | ✓ | 0.75 | **大** |
| `glm_router` | 32,768 × 288 × 4,096 | 2,304 | ✓ | 0.75 | **大** |
| `kda_forget_gate` | 32,768 × 2,048.0 × 128 | 16,384 | — | 0.25 | 小 |
| `kda_gate` | 32,768 × 2,048.0 × 128 | 16,384 | — | 0.25 | 小 |
| `dsa_q_b_proj` | 32,768 × 4,096.0 × 1,536 | 32,768 | ✓ | 0.75 | **大** |
| `dsa_indexer` | 32,768 × 1,024.0 × 1,536 | 8,192 | ✓ | 0.75 | **大** |
| `dsa_q_a_proj` | 32,768 × 384.0 × 4,096 | 3,072 | ✓ | 0.75 | **大** |
| `dsa_kv_a_proj` | 32,768 × 128.0 × 4,096 | 1,024 | ✓ | 0.75 | **大** |
| `kda_beta_proj` | 32,768 × 64 × 4,096 | 512 | ✓ | 0.75 | **大** |
| `vit_merger` | 256 × 4,096 × 4,096 | 256 | ✓ | 0.75 | **大** |
| `vit_mlp` | 256 × 4,096 × 1,024 | 256 | ✓ | 0.75 | **大** |
| `vit_attention` | 256 × 3,072 × 1,024 | 192 | ✓ | 0.75 | **大** |
| `vit_patch_embed` | 1,024 × 1,024 × 588 | 256 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×45 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 286.829 | 15.8% | tensor | HBF+LPDDR | 1.14e+11 | 1.15e+10 | compute |
| hc_post_attn | 197.568 | 10.9% | **vector** | LPDDR | 4.94e+10 | 4.94e+10 | memory |
| hc_post_ffn | 197.568 | 10.9% | **vector** | LPDDR | 4.94e+10 | 4.94e+10 | memory |
| allreduce | 155.581 | 8.6% | — | LPDDR↔链路 | 2.47e+10 | 0 | comm |
| hc_pre_attn | 123.480 | 6.8% | tensor | LPDDR | 4.94e+10 | 1.23e+10 | memory |
| hc_pre_ffn | 123.480 | 6.8% | tensor | LPDDR | 4.94e+10 | 1.23e+10 | memory |
| kda_conv1d | 109.522 | 6.0% | tensor | LPDDR | 5.48e+10 | 0 | memory |
| kda_o_norm | 109.522 | 6.0% | tensor | LPDDR | 5.48e+10 | 0 | memory |
| kda_qkv_proj | 75.598 | 4.2% | tensor | LPDDR | 9.98e+09 | 1.37e+10 | compute |
| attn_norm | 49.392 | 2.7% | **vector** | LPDDR | 2.47e+10 | 0 | memory |
| ffn_norm | 49.392 | 2.7% | **vector** | LPDDR | 2.47e+10 | 0 | memory |
| glm_router | 47.794 | 2.6% | tensor | LPDDR | 2.31e+10 | 8.12e+08 | memory |
| kda_o_proj | 41.071 | 2.3% | tensor | LPDDR | 1.85e+10 | 2.28e+09 | memory |
| kda_forget_gate | 27.380 | 1.5% | tensor | LPDDR | 9.14e+09 | 4.56e+09 | memory |
| kda_gate | 27.380 | 1.5% | tensor | LPDDR | 9.14e+09 | 4.56e+09 | memory |
| dsa_o_proj | 27.380 | 1.5% | tensor | LPDDR | 1.31e+10 | 8.05e+08 | memory |
| kda_beta_proj | 18.539 | 1.0% | tensor | LPDDR | 9.14e+09 | 1.43e+08 | memory |
| all_gather | 18.522 | 1.0% | tensor | LPDDR | 9.26e+09 | 0 | memory |
| reduce_scatter | 18.522 | 1.0% | tensor | LPDDR | 9.26e+09 | 0 | memory |
| lm_head | 14.013 | 0.8% | tensor | HBF+LPDDR | 5.86e+08 | 2.54e+09 | compute |
| dsa_kv_b_proj | 13.690 | 0.8% | tensor | LPDDR | 4.53e+08 | 6.44e+09 | memory |
| dsa_sparse_qk | 11.117 | 0.6% | tensor | LPDDR | 1.01e+08 | 0 | compute |
| dsa_sparse_v | 11.117 | 0.6% | tensor | LPDDR | 0 | 3.22e+09 | compute |
| kda_core | 10.268 | 0.6% | tensor | LPDDR | 5.7e+08 | 4.56e+09 | memory |
| glm_mlp | 10.006 | 0.6% | tensor | HBF+LPDDR | 2.64e+09 | 2.01e+08 | compute |
| dsa_q_b_proj | 8.858 | 0.5% | tensor | LPDDR | 1.28e+09 | 3.22e+09 | memory |
| dsa_indexer | 8.053 | 0.4% | tensor | LPDDR | 3.24e+09 | 8.05e+08 | memory |
| dsa_q_a_proj | 7.046 | 0.4% | tensor | LPDDR | 3.24e+09 | 3.02e+08 | memory |
| dsa_kv_a_proj | 6.644 | 0.4% | tensor | LPDDR | 3.23e+09 | 1.01e+08 | memory |
| dsa_q_a_norm | 4.832 | 0.3% | tensor | LPDDR | 2.42e+09 | 0 | memory |
| dsa_sparse_softmax | 3.846 | 0.2% | **vector** | — | 0 | 0 | compute |
| dsa_kv_a_norm | 1.611 | 0.1% | tensor | LPDDR | 8.05e+08 | 0 | memory |
| final_norm | 1.074 | 0.1% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| embedding | 0.537 | 0.0% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| vit_merger | 0.168 | 0.0% | tensor | HBF+LPDDR | 1.7e+08 | 2.1e+06 | memory |
| vit_mlp | 0.025 | 0.0% | tensor | LPDDR | 2.67e+07 | 2.1e+06 | memory |
| vit_attention | 0.008 | 0.0% | tensor | LPDDR | 1.05e+07 | 1.57e+06 | memory |
| vit_patch_embed | 0.007 | 0.0% | tensor | LPDDR | 2.41e+06 | 2.1e+06 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 5.24e+05 | 0 | memory |

瓶颈分布: compute 主导 7 类 / memory 主导 32 类算子


## 逐算子分解（decode，按算子聚合 ×45 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 18.396 | 77.8% | tensor | HBF+LPDDR | 1.84e+10 | 2.82e+06 | memory |
| allreduce | 1.269 | 5.4% | — | LPDDR↔链路 | 6.03e+06 | 0 | comm |
| kda_core | 1.143 | 4.8% | tensor | LPDDR | 5.7e+08 | 1.11e+06 | memory |
| kda_qkv_proj | 0.856 | 3.6% | tensor | LPDDR | 8.58e+08 | 3.34e+06 | memory |
| lm_head | 0.317 | 1.3% | tensor | HBF+LPDDR | 3.17e+08 | 6.2e+05 | memory |
| kda_o_proj | 0.285 | 1.2% | tensor | LPDDR | 2.9e+08 | 5.57e+05 | memory |
| glm_mlp | 0.226 | 1.0% | tensor | HBF+LPDDR | 2.27e+08 | 4.92e+04 | memory |
| dsa_sparse_qk | 0.201 | 0.9% | tensor | LPDDR | 1.01e+08 | 0 | memory |
| dsa_o_proj | 0.201 | 0.9% | tensor | LPDDR | 2.04e+08 | 1.97e+05 | memory |
| vit_merger | 0.168 | 0.7% | tensor | HBF+LPDDR | 1.7e+08 | 2.1e+06 | memory |
| dsa_q_b_proj | 0.075 | 0.3% | tensor | LPDDR | 7.58e+07 | 7.86e+05 | memory |
| glm_router | 0.051 | 0.2% | tensor | LPDDR | 5.64e+07 | 1.98e+05 | memory |
| dsa_kv_b_proj | 0.050 | 0.2% | tensor | LPDDR | 5.04e+07 | 1.57e+06 | memory |
| hc_post_attn | 0.048 | 0.2% | **vector** | LPDDR | 1.21e+07 | 1.21e+07 | memory |
| hc_post_ffn | 0.048 | 0.2% | **vector** | LPDDR | 1.21e+07 | 1.21e+07 | memory |
| hc_pre_attn | 0.036 | 0.2% | tensor | LPDDR | 4.82e+07 | 3.01e+06 | memory |
| hc_pre_ffn | 0.036 | 0.2% | tensor | LPDDR | 4.82e+07 | 3.01e+06 | memory |
| kda_conv1d | 0.027 | 0.1% | tensor | LPDDR | 1.42e+07 | 0 | memory |
| kda_o_norm | 0.027 | 0.1% | tensor | LPDDR | 1.34e+07 | 0 | memory |
| vit_mlp | 0.025 | 0.1% | tensor | LPDDR | 2.67e+07 | 2.1e+06 | memory |
| dsa_indexer | 0.022 | 0.1% | tensor | LPDDR | 2.32e+07 | 1.97e+05 | memory |
| dsa_q_a_proj | 0.019 | 0.1% | tensor | LPDDR | 1.97e+07 | 7.37e+04 | memory |
| kda_beta_proj | 0.018 | 0.1% | tensor | LPDDR | 2.01e+07 | 3.48e+04 | memory |
| kda_forget_gate | 0.013 | 0.1% | tensor | LPDDR | 1.56e+07 | 1.11e+06 | memory |
| kda_gate | 0.013 | 0.1% | tensor | LPDDR | 1.56e+07 | 1.11e+06 | memory |
| attn_norm | 0.012 | 0.1% | **vector** | LPDDR | 6.03e+06 | 0 | memory |
| ffn_norm | 0.012 | 0.1% | **vector** | LPDDR | 6.03e+06 | 0 | memory |
| vit_attention | 0.008 | 0.0% | tensor | LPDDR | 1.05e+07 | 1.57e+06 | memory |
| vit_patch_embed | 0.007 | 0.0% | tensor | LPDDR | 2.41e+06 | 2.1e+06 | memory |
| dsa_kv_a_proj | 0.006 | 0.0% | tensor | LPDDR | 7.08e+06 | 2.46e+04 | memory |
| all_gather | 0.005 | 0.0% | tensor | LPDDR | 2.26e+06 | 0 | memory |
| reduce_scatter | 0.005 | 0.0% | tensor | LPDDR | 2.26e+06 | 0 | memory |
| dsa_sparse_v | 0.003 | 0.0% | tensor | LPDDR | 0 | 7.86e+05 | compute |
| dsa_q_a_norm | 0.001 | 0.0% | tensor | LPDDR | 5.9e+05 | 0 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 5.24e+05 | 0 | memory |
| dsa_sparse_softmax | 0.001 | 0.0% | **vector** | — | 0 | 0 | compute |
| dsa_kv_a_norm | 0.000 | 0.0% | tensor | LPDDR | 1.97e+05 | 0 | memory |
| final_norm | 0.000 | 0.0% | **vector** | LPDDR | 1.31e+05 | 0 | memory |
| embedding | 0.000 | 0.0% | tensor | LPDDR | 6.55e+04 | 6.55e+04 | memory |

瓶颈分布: compute 主导 2 类 / memory 主导 37 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| L1 → DRAM → 计算 | tensor | 36.6% | 访存受限 89% / 算力受限 11% | 2.57e+11 | 6.24e+10 | dsa_indexer, dsa_kv_a_proj, dsa_kv_b_proj, dsa_o_proj, dsa_q_a_proj 等 18 个 |
| DRAM → 计算 | tensor | 27.3% | 算力受限 67% / 访存受限 33% | 1.94e+11 | 2.23e+10 | all_gather, dsa_kv_a_norm, dsa_q_a_norm, dsa_sparse_qk, dsa_sparse_v 等 14 个 |
| DRAM → 计算 | vector | 27.2% | 访存受限 100% | 1.49e+11 | 9.88e+10 | attn_norm, ffn_norm, final_norm, hc_post_attn, hc_post_ffn |
| L1 → 计算 | vector | 0.2% | 算力受限 100% | 0 | 0 | dsa_sparse_softmax |

## 启用算子报告（核对用）

- 层内算子 31 种（×45 层，标注为启用层数）
    - all_gather  全部 45 层
    - allreduce  全部 45 层
    - attn_norm  全部 45 层
    - dsa_indexer  ×11
    - dsa_kv_a_norm  ×11
    - dsa_kv_a_proj  ×11
    - dsa_kv_b_proj  ×11
    - dsa_o_proj  ×11
    - dsa_q_a_norm  ×11
    - dsa_q_a_proj  ×11
    - dsa_q_b_proj  ×11
    - dsa_sparse_qk  ×11
    - dsa_sparse_softmax  ×11
    - dsa_sparse_v  ×11
    - ffn_norm  全部 45 层
    - glm_expert_mlp  ×42
    - glm_mlp  ×3
    - glm_router  ×42
    - hc_post_attn  全部 45 层
    - hc_post_ffn  全部 45 层
    - hc_pre_attn  全部 45 层
    - hc_pre_ffn  全部 45 层
    - kda_beta_proj  ×34
    - kda_conv1d  ×34
    - kda_core  ×34
    - kda_forget_gate  ×34
    - kda_gate  ×34
    - kda_o_norm  ×34
    - kda_o_proj  ×34
    - kda_qkv_proj  ×34
    - reduce_scatter  全部 45 层
- 全局算子 8 种: embedding, final_norm, lm_head, kv_write, vit_patch_embed, vit_attention, vit_mlp, vit_merger
- 跳过（本模型不适用）: all2all, kv_read, mlp_act, mlp_down, mlp_gate_up, mlp_up, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/h100_sxm.png`
- 模型执行图：`artifacts/graph/GLM-5.3-Flash.png`
- 硬件通路图（prefill）：`artifacts/hwflow/GLM-5.3-Flash_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/GLM-5.3-Flash_decode.png`
- Roofline（prefill）：`artifacts/roofline/GLM-5.3-Flash_prefill.png`
- Roofline（decode）：`artifacts/roofline/GLM-5.3-Flash_decode.png`
