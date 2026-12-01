# PerfModel 分析报告
- 模型: GLM-5.3-Flash（MoE） · glm 算子族 × 硬件: genvixion_npu（2 设备，用 2 = dp1×max(tp2,ep2)）
- 配置: precision=bf16 bs=8 S=4096 So=512 tp=2 dp=1 ep=2

### 硬件
- Tensor 峰值: bf16 32 TFLOPS / fp8_e4m3 128 TFLOPS / int8 128 TFLOPS
- 效率因子: large_gemm 0.75 / small_gemm 0.25 / attention 0.55 / default 0.60
- 存储层级（每卡私有，非共享池——跨 NPU 只能走互联）:
    - L1: 2,048 GB/s, 32 MB
    - L2: 1,000 GB/s, 32 MB
    - L3:hbf: 600 GB/s, 512.0 GB
    - L3:lpddr: 250 GB/s, 64.0 GB
- 互联: FC × 2 设备，4 GB/s/向 × 16 链路
- 本阶段屏蔽（hw_model 开关，config 完整保留）: L2, L3 cache (with_cache)

- 参数: 总 321.2B / 激活 18.19B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 328.3 GB = 非专家 15.51 GB÷2 + 专家 312.7 GB÷2 = 每卡 164.1 GB/512 GB + KV 总 1.023 GB（按头 ÷2） → 每卡 0.5117 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **2.652e+04 ms** |
| **TPOT** | **71.46 ms/token** |
| E2E（首 token+后续） | 6.303e+04 ms |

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
| `lm_head` | 32,768 × 77,440.0 × 4,096 | 619,520 | ✓ | 0.75 | **大** |
| `glm_expert_mlp` | 147,456.0 × 18,432.0 × 4,096 | 663,552 | ✓ | 0.75 | **大** |
| `mlp_gate_up` | 32,768 × 12,288.0 × 4,096 | 98,304 | ✓ | 0.75 | **大** |
| `kda_qkv_proj` | 32,768 × 12,288.0 × 4,096 | 98,304 | ✓ | 0.75 | **大** |
| `dsa_o_proj` | 32,768 × 2,048.0 × 16,384 | 16,384 | ✓ | 0.75 | **大** |
| `mlp_down` | 32,768 × 4,096 × 6,144.0 | 32,768 | ✓ | 0.75 | **大** |
| `kda_o_proj` | 32,768 × 2,048.0 × 8,192 | 16,384 | ✓ | 0.75 | **大** |
| `dsa_q_b_proj` | 32,768 × 8,192.0 × 1,536 | 65,536 | ✓ | 0.75 | **大** |
| `dsa_kv_b_proj` | 32,768 × 16,384.0 × 512 | 131,072 | ✓ | 0.75 | **大** |
| `dsa_indexer` | 32,768 × 2,048.0 × 1,536 | 16,384 | ✓ | 0.75 | **大** |
| `dsa_q_a_proj` | 32,768 × 768.0 × 4,096 | 6,144 | ✓ | 0.75 | **大** |
| `kda_forget_gate` | 32,768 × 4,096.0 × 128 | 32,768 | — | 0.25 | 小 |
| `kda_gate` | 32,768 × 4,096.0 × 128 | 32,768 | — | 0.25 | 小 |
| `dsa_kv_a_proj` | 32,768 × 256.0 × 4,096 | 2,048 | ✓ | 0.75 | **大** |
| `vit_merger` | 256 × 4,096 × 4,096 | 256 | ✓ | 0.75 | **大** |
| `glm_router` | 32,768 × 288 × 4,096 | 2,304 | ✓ | 0.75 | **大** |
| `kda_beta_proj` | 32,768 × 64 × 4,096 | 512 | ✓ | 0.75 | **大** |
| `vit_mlp` | 256 × 4,096 × 1,024 | 256 | ✓ | 0.75 | **大** |
| `vit_patch_embed` | 1,024 × 1,024 × 588 | 256 | ✓ | 0.75 | **大** |
| `vit_attention` | 256 × 3,072 × 1,024 | 192 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×45 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 13,297.219 | 50.1% | tensor | HBF+LPDDR | 2.87e+11 | 1.3e+11 | compute |
| kda_qkv_proj | 4,672.924 | 17.6% | tensor | HBF+LPDDR | 1.08e+10 | 2.74e+10 | compute |
| kda_o_proj | 1,557.641 | 5.9% | tensor | LPDDR | 1.88e+10 | 4.56e+09 | compute |
| dsa_o_proj | 1,099.512 | 4.1% | tensor | HBF+LPDDR | 1.33e+10 | 1.61e+09 | compute |
| lm_head | 866.152 | 3.3% | tensor | HBF+LPDDR | 9.03e+08 | 5.08e+09 | compute |
| dsa_sparse_qk | 687.195 | 2.6% | tensor | LPDDR | 1.01e+08 | 0 | compute |
| dsa_sparse_v | 687.195 | 2.6% | tensor | LPDDR | 0 | 6.44e+09 | compute |
| all2all | 569.555 | 2.1% | — | LPDDR↔链路 | 4.62e+10 | 0 | comm |
| mlp_gate_up | 412.317 | 1.6% | tensor | HBF+LPDDR | 1.11e+09 | 2.42e+09 | compute |
| dsa_q_b_proj | 412.317 | 1.6% | tensor | LPDDR | 1.36e+09 | 6.44e+09 | compute |
| dsa_kv_b_proj | 274.878 | 1.0% | tensor | LPDDR | 5.03e+08 | 1.29e+10 | compute |
| kda_conv1d | 219.057 | 0.8% | tensor | LPDDR | 5.48e+10 | 0 | memory |
| kda_o_norm | 219.057 | 0.8% | tensor | LPDDR | 5.48e+10 | 0 | memory |
| kda_forget_gate | 219.043 | 0.8% | tensor | LPDDR | 9.15e+09 | 9.13e+09 | compute |
| kda_gate | 219.043 | 0.8% | tensor | LPDDR | 9.15e+09 | 9.13e+09 | compute |
| mlp_down | 206.158 | 0.8% | tensor | HBF+LPDDR | 1.36e+09 | 8.05e+08 | compute |
| dsa_sparse_softmax | 125.829 | 0.5% | **vector** | — | 0 | 0 | compute |
| dsa_indexer | 113.817 | 0.4% | tensor | LPDDR | 3.27e+09 | 1.61e+09 | compute |
| dsa_q_a_proj | 103.079 | 0.4% | tensor | LPDDR | 3.26e+09 | 6.04e+08 | compute |
| all_gather | 81.141 | 0.3% | — | LPDDR↔链路 | 6.58e+09 | 0 | comm |
| reduce_scatter | 81.141 | 0.3% | — | LPDDR↔链路 | 6.58e+09 | 0 | comm |
| glm_router | 69.256 | 0.3% | tensor | L1 | 1.16e+10 | 4.06e+08 | compute |
| hc_post_attn | 48.234 | 0.2% | **vector** | L1 | 2.47e+10 | 2.47e+10 | compute |
| hc_post_ffn | 48.234 | 0.2% | **vector** | L1 | 2.47e+10 | 2.47e+10 | compute |
| kda_core | 38.803 | 0.1% | tensor | LPDDR | 5.7e+08 | 9.13e+09 | memory |
| kda_beta_proj | 37.091 | 0.1% | tensor | LPDDR | 9.14e+09 | 1.43e+08 | memory |
| dsa_kv_a_proj | 34.360 | 0.1% | tensor | LPDDR | 3.23e+09 | 2.01e+08 | compute |
| hc_pre_attn | 30.870 | 0.1% | tensor | L1 | 2.47e+10 | 6.17e+09 | compute |
| hc_pre_ffn | 30.870 | 0.1% | tensor | L1 | 2.47e+10 | 6.17e+09 | compute |
| mlp_act | 14.497 | 0.1% | **vector** | LPDDR | 3.62e+09 | 0 | memory |
| attn_norm | 10.551 | 0.0% | **vector** | L1 | 1.23e+10 | 0 | compute |
| ffn_norm | 10.551 | 0.0% | **vector** | L1 | 1.23e+10 | 0 | compute |
| dsa_q_a_norm | 9.668 | 0.0% | tensor | LPDDR | 2.42e+09 | 0 | memory |
| dsa_kv_a_norm | 3.226 | 0.0% | tensor | LPDDR | 8.05e+08 | 0 | memory |
| final_norm | 2.148 | 0.0% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| vit_merger | 1.790 | 0.0% | tensor | HBF+LPDDR | 1.7e+08 | 2.1e+06 | compute |
| embedding | 1.074 | 0.0% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| vit_mlp | 0.268 | 0.0% | tensor | LPDDR | 2.67e+07 | 2.1e+06 | compute |
| vit_patch_embed | 0.051 | 0.0% | tensor | LPDDR | 2.41e+06 | 2.1e+06 | compute |
| vit_attention | 0.050 | 0.0% | tensor | LPDDR | 1.05e+07 | 1.57e+06 | compute |
| kv_write | 0.002 | 0.0% | tensor | LPDDR | 5.24e+05 | 0 | memory |

瓶颈分布: compute 主导 28 类 / memory 主导 13 类算子


## 逐算子分解（decode，按算子聚合 ×45 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 59.646 | 83.5% | tensor | HBF+LPDDR | 3.57e+10 | 3.17e+07 | memory |
| kda_qkv_proj | 2.954 | 4.1% | tensor | HBF+LPDDR | 1.71e+09 | 6.68e+06 | memory |
| kda_core | 2.304 | 3.2% | tensor | LPDDR | 5.7e+08 | 2.23e+06 | memory |
| vit_merger | 1.790 | 2.5% | tensor | HBF+LPDDR | 1.7e+08 | 2.1e+06 | compute |
| lm_head | 1.060 | 1.5% | tensor | HBF+LPDDR | 6.34e+08 | 1.24e+06 | memory |
| dsa_o_proj | 0.707 | 1.0% | tensor | HBF+LPDDR | 4.06e+08 | 3.93e+05 | memory |
| mlp_gate_up | 0.512 | 0.7% | tensor | HBF+LPDDR | 3.02e+08 | 5.9e+05 | memory |
| dsa_sparse_qk | 0.407 | 0.6% | tensor | LPDDR | 1.01e+08 | 0 | memory |
| kda_o_proj | 0.380 | 0.5% | tensor | LPDDR | 5.75e+08 | 1.11e+06 | compute |
| vit_mlp | 0.268 | 0.4% | tensor | LPDDR | 2.67e+07 | 2.1e+06 | compute |
| mlp_down | 0.261 | 0.4% | tensor | HBF+LPDDR | 1.51e+08 | 1.97e+05 | memory |
| dsa_sparse_v | 0.168 | 0.2% | tensor | LPDDR | 0 | 1.57e+06 | compute |
| all2all | 0.152 | 0.2% | — | LPDDR↔链路 | 1.13e+07 | 0 | comm |
| dsa_q_b_proj | 0.101 | 0.1% | tensor | LPDDR | 1.51e+08 | 1.57e+06 | compute |
| dsa_kv_b_proj | 0.067 | 0.1% | tensor | LPDDR | 1.01e+08 | 3.15e+06 | compute |
| kda_conv1d | 0.067 | 0.1% | tensor | LPDDR | 1.5e+07 | 0 | memory |
| kda_o_norm | 0.067 | 0.1% | tensor | LPDDR | 1.34e+07 | 0 | memory |
| kda_forget_gate | 0.053 | 0.1% | tensor | LPDDR | 2.9e+07 | 2.23e+06 | compute |
| kda_gate | 0.053 | 0.1% | tensor | LPDDR | 2.9e+07 | 2.23e+06 | compute |
| vit_patch_embed | 0.051 | 0.1% | tensor | LPDDR | 2.41e+06 | 2.1e+06 | compute |
| glm_router | 0.051 | 0.1% | tensor | L1 | 5.35e+07 | 9.91e+04 | compute |
| vit_attention | 0.050 | 0.1% | tensor | LPDDR | 1.05e+07 | 1.57e+06 | compute |
| all_gather | 0.035 | 0.0% | — | LPDDR↔链路 | 1.61e+06 | 0 | comm |
| reduce_scatter | 0.035 | 0.0% | — | LPDDR↔链路 | 1.61e+06 | 0 | comm |
| dsa_sparse_softmax | 0.031 | 0.0% | **vector** | — | 0 | 0 | compute |
| dsa_indexer | 0.028 | 0.0% | tensor | LPDDR | 4.56e+07 | 3.93e+05 | compute |
| dsa_q_a_proj | 0.025 | 0.0% | tensor | LPDDR | 3.85e+07 | 1.47e+05 | compute |
| dsa_kv_a_proj | 0.025 | 0.0% | tensor | LPDDR | 1.34e+07 | 4.92e+04 | compute |
| kda_beta_proj | 0.023 | 0.0% | tensor | LPDDR | 2.01e+07 | 3.48e+04 | memory |
| hc_pre_attn | 0.018 | 0.0% | tensor | L1 | 4.22e+07 | 1.51e+06 | memory |
| hc_pre_ffn | 0.018 | 0.0% | tensor | L1 | 4.22e+07 | 1.51e+06 | memory |
| hc_post_attn | 0.012 | 0.0% | **vector** | L1 | 6.03e+06 | 6.03e+06 | compute |
| hc_post_ffn | 0.012 | 0.0% | **vector** | L1 | 6.03e+06 | 6.03e+06 | compute |
| dsa_q_a_norm | 0.007 | 0.0% | tensor | LPDDR | 5.9e+05 | 0 | memory |
| dsa_kv_a_norm | 0.006 | 0.0% | tensor | LPDDR | 1.97e+05 | 0 | memory |
| mlp_act | 0.005 | 0.0% | **vector** | LPDDR | 8.85e+05 | 0 | memory |
| attn_norm | 0.003 | 0.0% | **vector** | L1 | 3.01e+06 | 0 | compute |
| ffn_norm | 0.003 | 0.0% | **vector** | L1 | 3.01e+06 | 0 | compute |
| kv_write | 0.002 | 0.0% | tensor | LPDDR | 5.24e+05 | 0 | memory |
| final_norm | 0.001 | 0.0% | **vector** | LPDDR | 1.31e+05 | 0 | memory |
| embedding | 0.001 | 0.0% | tensor | LPDDR | 6.55e+04 | 6.55e+04 | memory |

瓶颈分布: compute 主导 19 类 / memory 主导 22 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | tensor | 83.7% | 算力受限 99% / 访存受限 1% | 3.73e+11 | 1.83e+11 | dsa_kv_a_norm, dsa_o_proj, dsa_q_a_norm, dsa_sparse_qk, dsa_sparse_v 等 15 个 |
| L1 → DRAM → 计算 | tensor | 12.0% | 算力受限 92% / 访存受限 8% | 1.13e+11 | 4.47e+10 | dsa_indexer, dsa_kv_a_proj, dsa_kv_b_proj, dsa_q_a_proj, dsa_q_b_proj 等 13 个 |
| L1 → 计算 | vector | 0.9% | 算力受限 100% | 7.41e+10 | 4.94e+10 | attn_norm, dsa_sparse_softmax, ffn_norm, hc_post_attn, hc_post_ffn |
| L1 → 计算 | tensor | 0.5% | 算力受限 100% | 6.11e+10 | 1.28e+10 | glm_router, hc_pre_attn, hc_pre_ffn |
| DRAM → 计算 | vector | 0.1% | 访存受限 100% | 4.16e+09 | 0 | final_norm, mlp_act |

## 启用算子报告（核对用）

- 层内算子 33 种（×45 层，标注为启用层数）
    - all2all  ×42
    - all_gather  全部 45 层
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
    - mlp_act  ×3
    - mlp_down  ×3
    - mlp_gate_up  ×3
    - reduce_scatter  全部 45 层
- 全局算子 8 种: embedding, final_norm, lm_head, kv_write, vit_patch_embed, vit_attention, vit_mlp, vit_merger
- 跳过（本模型不适用）: allreduce, kv_read, mlp_up, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/genvixion_npu.png`
- 模型执行图：`artifacts/graph/GLM-5.3-Flash.png`
- 硬件通路图（prefill）：`artifacts/hwflow/GLM-5.3-Flash_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/GLM-5.3-Flash_decode.png`
- Roofline（prefill）：`artifacts/roofline/GLM-5.3-Flash_prefill.png`
- Roofline（decode）：`artifacts/roofline/GLM-5.3-Flash_decode.png`
