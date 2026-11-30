# PerfModel 分析报告
- 模型: GLM-5.3（MoE） · glm 算子族 × 硬件: h100_sxm（4 设备，用 4 = dp1×max(tp4,ep4)）
- 配置: precision=bf16 bs=8 S=4096 So=512 tp=4 dp=1 ep=4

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

- 参数: 总 753.3B / 激活 41.85B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 755.4 GB÷16 = 每卡 47.21 GB/512 GB + KV 总 2.982 GB（按头 ÷4） → 每卡 0.7455 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **2,086 ms** |
| **TPOT** | **56.6 ms/token** |
| E2E（首 token+后续） | 3.101e+04 ms |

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
| `lm_head` | 32,768 × 38,720.0 × 6,144 | 309,760 | ✓ | 0.75 | **大** |
| `glm_expert_mlp` | 73,728.0 × 9,216.0 × 6,144 | 165,888 | ✓ | 0.75 | **大** |
| `glm_mlp` | 32,768 × 3,072.0 × 6,144 | 24,576 | ✓ | 0.75 | **大** |
| `dsa_o_proj` | 32,768 × 1,536.0 × 16,384 | 12,288 | ✓ | 0.75 | **大** |
| `dsa_kv_b_proj` | 32,768 × 7,168.0 × 512 | 57,344 | ✓ | 0.75 | **大** |
| `dsa_indexer` | 32,768 × 1,024.0 × 2,048 | 8,192 | ✓ | 0.75 | **大** |
| `dsa_q_a_proj` | 32,768 × 512.0 × 6,144 | 4,096 | ✓ | 0.75 | **大** |
| `dsa_kv_a_proj` | 32,768 × 144.0 × 6,144 | 1,152 | ✓ | 0.75 | **大** |
| `dsa_q_b_proj` | 32,768 × 4,096.0 × 2,048 | 32,768 | ✓ | 0.75 | **大** |
| `glm_router` | 32,768 × 256 × 6,144 | 2,048 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×78 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| all2all | 575.815 | 27.6% | — | LPDDR↔链路 | 9.18e+10 | 0 | comm |
| glm_expert_mlp | 570.323 | 27.3% | tensor | HBF+LPDDR | 3.93e+11 | 6.89e+10 | compute |
| dsa_o_proj | 185.556 | 8.9% | tensor | LPDDR | 8.68e+10 | 7.95e+09 | memory |
| dsa_kv_b_proj | 79.524 | 3.8% | tensor | LPDDR | 2.94e+09 | 3.71e+10 | memory |
| dsa_sparse_qk | 73.190 | 3.5% | tensor | LPDDR | 6.63e+08 | 0 | compute |
| dsa_sparse_v | 73.190 | 3.5% | tensor | LPDDR | 0 | 2.12e+10 | compute |
| dsa_q_a_proj | 68.921 | 3.3% | tensor | LPDDR | 3.21e+10 | 2.65e+09 | memory |
| dsa_kv_a_proj | 65.110 | 3.1% | tensor | LPDDR | 3.19e+10 | 7.46e+08 | memory |
| dsa_q_b_proj | 63.619 | 3.1% | tensor | LPDDR | 1.13e+10 | 2.12e+10 | memory |
| all_gather | 49.526 | 2.4% | tensor | LPDDR | 2.48e+10 | 0 | memory |
| reduce_scatter | 49.526 | 2.4% | tensor | LPDDR | 2.48e+10 | 0 | memory |
| dsa_q_a_norm | 42.413 | 2.0% | tensor | LPDDR | 2.12e+10 | 0 | memory |
| attn_norm | 31.810 | 1.5% | **vector** | LPDDR | 1.59e+10 | 0 | memory |
| ffn_norm | 31.810 | 1.5% | **vector** | LPDDR | 1.59e+10 | 0 | memory |
| glm_router | 31.239 | 1.5% | tensor | LPDDR | 1.54e+10 | 3.19e+08 | memory |
| dsa_sparse_softmax | 25.321 | 1.2% | **vector** | — | 0 | 0 | compute |
| lm_head | 21.019 | 1.0% | tensor | HBF+LPDDR | 8.78e+08 | 2.54e+09 | compute |
| dsa_indexer | 19.730 | 0.9% | tensor | LPDDR | 8.51e+09 | 1.41e+09 | memory |
| glm_mlp | 15.009 | 0.7% | tensor | HBF+LPDDR | 3.96e+09 | 3.02e+08 | compute |
| dsa_kv_a_norm | 10.603 | 0.5% | tensor | LPDDR | 5.3e+09 | 0 | memory |
| final_norm | 1.611 | 0.1% | **vector** | LPDDR | 8.05e+08 | 0 | memory |
| embedding | 0.805 | 0.0% | tensor | HBF+LPDDR | 4.03e+08 | 4.03e+08 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 3.93e+05 | 0 | memory |

瓶颈分布: compute 主导 6 类 / memory 主导 17 类算子


## 逐算子分解（decode，按算子聚合 ×78 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 48.771 | 86.2% | tensor | HBF+LPDDR | 4.88e+10 | 1.68e+07 | memory |
| all2all | 2.174 | 3.8% | — | LPDDR↔链路 | 2.24e+07 | 0 | comm |
| dsa_o_proj | 1.988 | 3.5% | tensor | LPDDR | 2.01e+09 | 1.94e+06 | memory |
| dsa_sparse_qk | 1.325 | 2.3% | tensor | LPDDR | 6.63e+08 | 0 | memory |
| dsa_q_b_proj | 0.663 | 1.2% | tensor | LPDDR | 6.65e+08 | 5.18e+06 | memory |
| lm_head | 0.476 | 0.8% | tensor | HBF+LPDDR | 4.76e+08 | 6.2e+05 | memory |
| glm_mlp | 0.340 | 0.6% | tensor | HBF+LPDDR | 3.41e+08 | 7.37e+04 | memory |
| dsa_kv_b_proj | 0.290 | 0.5% | tensor | LPDDR | 2.91e+08 | 9.06e+06 | memory |
| dsa_q_a_proj | 0.249 | 0.4% | tensor | LPDDR | 2.56e+08 | 6.47e+05 | memory |
| glm_router | 0.120 | 0.2% | tensor | LPDDR | 1.23e+08 | 7.78e+04 | memory |
| dsa_kv_a_proj | 0.070 | 0.1% | tensor | LPDDR | 7.77e+07 | 1.82e+05 | memory |
| dsa_indexer | 0.053 | 0.1% | tensor | LPDDR | 5.54e+07 | 3.44e+05 | memory |
| dsa_sparse_v | 0.018 | 0.0% | tensor | LPDDR | 0 | 5.18e+06 | compute |
| all_gather | 0.012 | 0.0% | tensor | LPDDR | 6.05e+06 | 0 | memory |
| reduce_scatter | 0.012 | 0.0% | tensor | LPDDR | 6.05e+06 | 0 | memory |
| dsa_q_a_norm | 0.010 | 0.0% | tensor | LPDDR | 5.18e+06 | 0 | memory |
| attn_norm | 0.008 | 0.0% | **vector** | LPDDR | 3.88e+06 | 0 | memory |
| ffn_norm | 0.008 | 0.0% | **vector** | LPDDR | 3.88e+06 | 0 | memory |
| dsa_sparse_softmax | 0.006 | 0.0% | **vector** | — | 0 | 0 | compute |
| dsa_kv_a_norm | 0.003 | 0.0% | tensor | LPDDR | 1.29e+06 | 0 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 3.93e+05 | 0 | memory |
| final_norm | 0.000 | 0.0% | **vector** | LPDDR | 1.97e+05 | 0 | memory |
| embedding | 0.000 | 0.0% | tensor | LPDDR | 9.83e+04 | 9.83e+04 | memory |

瓶颈分布: compute 主导 2 类 / memory 主导 21 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | tensor | 43.4% | 算力受限 83% / 访存受限 17% | 4.75e+11 | 9.33e+10 | all_gather, dsa_kv_a_norm, dsa_q_a_norm, dsa_sparse_qk, dsa_sparse_v 等 11 个 |
| L1 → DRAM → 计算 | tensor | 24.6% | 访存受限 100% | 1.89e+11 | 7.14e+10 | dsa_indexer, dsa_kv_a_proj, dsa_kv_b_proj, dsa_o_proj, dsa_q_a_proj 等 7 个 |
| DRAM → 计算 | vector | 3.1% | 访存受限 100% | 3.26e+10 | 0 | attn_norm, ffn_norm, final_norm |
| L1 → 计算 | vector | 1.2% | 算力受限 100% | 0 | 0 | dsa_sparse_softmax |

## 启用算子报告（核对用）

- 层内算子 19 种（×78 层，标注为启用层数）
    - all2all  ×75
    - all_gather  全部 78 层
    - attn_norm  全部 78 层
    - dsa_indexer  ×21
    - dsa_kv_a_norm  全部 78 层
    - dsa_kv_a_proj  全部 78 层
    - dsa_kv_b_proj  全部 78 层
    - dsa_o_proj  全部 78 层
    - dsa_q_a_norm  全部 78 层
    - dsa_q_a_proj  全部 78 层
    - dsa_q_b_proj  全部 78 层
    - dsa_sparse_qk  全部 78 层
    - dsa_sparse_softmax  全部 78 层
    - dsa_sparse_v  全部 78 层
    - ffn_norm  全部 78 层
    - glm_expert_mlp  ×75
    - glm_mlp  ×3
    - glm_router  ×75
    - reduce_scatter  全部 78 层
- 全局算子 4 种: embedding, final_norm, lm_head, kv_write
- 跳过（本模型不适用）: allreduce, hc_post_attn, hc_post_ffn, hc_pre_attn, hc_pre_ffn, kda_beta_proj, kda_conv1d, kda_core, kda_forget_gate, kda_gate, kda_o_norm, kda_o_proj, kda_qkv_proj, kv_read, mlp_act, mlp_down, mlp_gate_up, mlp_up, position_embedding, vit_attention, vit_merger, vit_mlp, vit_patch_embed

---

## 产物

- 硬件架构图：`artifacts/hw/h100_sxm.png`
- 模型执行图：`artifacts/graph/GLM-5.3.png`
- 硬件通路图（prefill）：`artifacts/hwflow/GLM-5.3_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/GLM-5.3_decode.png`
- Roofline（prefill）：`artifacts/roofline/GLM-5.3_prefill.png`
- Roofline（decode）：`artifacts/roofline/GLM-5.3_decode.png`
