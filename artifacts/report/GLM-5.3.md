# PerfModel 分析报告
- 模型: GLM-5.3（MoE） · glm 算子族 × 硬件: genvixion_npu（2 设备，用 2 = dp1×max(tp2,ep2)）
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

- 参数: 总 753.3B / 激活 41.85B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 755.4 GB = 非专家 18.13 GB÷2 + 专家 737.3 GB÷2 = 每卡 377.7 GB/512 GB + KV 总 2.982 GB（按头 ÷2） → 每卡 1.491 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **6.768e+04 ms** |
| **TPOT** | **174.3 ms/token** |
| E2E（首 token+后续） | 1.568e+05 ms |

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
| `lm_head` | 32,768 × 77,440.0 × 6,144 | 619,520 | ✓ | 0.75 | **大** |
| `glm_expert_mlp` | 147,456.0 × 18,432.0 × 6,144 | 663,552 | ✓ | 0.75 | **大** |
| `mlp_gate_up` | 32,768 × 12,288.0 × 6,144 | 98,304 | ✓ | 0.75 | **大** |
| `dsa_o_proj` | 32,768 × 3,072.0 × 16,384 | 24,576 | ✓ | 0.75 | **大** |
| `mlp_down` | 32,768 × 6,144 × 6,144.0 | 49,152 | ✓ | 0.75 | **大** |
| `dsa_q_b_proj` | 32,768 × 8,192.0 × 2,048 | 65,536 | ✓ | 0.75 | **大** |
| `dsa_kv_b_proj` | 32,768 × 14,336.0 × 512 | 114,688 | ✓ | 0.75 | **大** |
| `dsa_q_a_proj` | 32,768 × 1,024.0 × 6,144 | 8,192 | ✓ | 0.75 | **大** |
| `dsa_indexer` | 32,768 × 2,048.0 × 2,048 | 16,384 | ✓ | 0.75 | **大** |
| `dsa_kv_a_proj` | 32,768 × 288.0 × 6,144 | 2,304 | ✓ | 0.75 | **大** |
| `glm_router` | 32,768 × 256 × 6,144 | 2,048 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×78 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 35,253.092 | 52.1% | tensor | HBF+LPDDR | 6.46e+11 | 2.75e+11 | compute |
| dsa_o_proj | 10,857.677 | 16.0% | tensor | HBF+LPDDR | 8.88e+10 | 1.59e+10 | compute |
| dsa_sparse_qk | 4,524.032 | 6.7% | tensor | LPDDR | 6.63e+08 | 0 | compute |
| dsa_sparse_v | 4,524.032 | 6.7% | tensor | LPDDR | 0 | 4.24e+10 | compute |
| dsa_q_b_proj | 3,619.226 | 5.3% | tensor | LPDDR | 1.19e+10 | 4.24e+10 | compute |
| dsa_kv_b_proj | 1,583.411 | 2.3% | tensor | LPDDR | 3.23e+09 | 7.42e+10 | compute |
| all2all | 1,509.972 | 2.2% | — | LPDDR↔链路 | 1.22e+11 | 0 | comm |
| dsa_q_a_proj | 1,357.210 | 2.0% | tensor | LPDDR | 3.23e+10 | 5.3e+09 | compute |
| lm_head | 1,299.228 | 1.9% | tensor | HBF+LPDDR | 1.35e+09 | 5.08e+09 | compute |
| dsa_sparse_softmax | 828.375 | 1.2% | **vector** | — | 0 | 0 | compute |
| mlp_gate_up | 618.475 | 0.9% | tensor | HBF+LPDDR | 1.66e+09 | 2.42e+09 | compute |
| dsa_kv_a_proj | 381.715 | 0.6% | tensor | LPDDR | 3.19e+10 | 1.49e+09 | compute |
| mlp_down | 309.238 | 0.5% | tensor | HBF+LPDDR | 1.43e+09 | 1.21e+09 | compute |
| dsa_indexer | 268.704 | 0.4% | tensor | LPDDR | 8.56e+09 | 2.82e+09 | compute |
| all_gather | 203.669 | 0.3% | — | LPDDR↔链路 | 1.65e+10 | 0 | comm |
| reduce_scatter | 203.669 | 0.3% | — | LPDDR↔链路 | 1.65e+10 | 0 | comm |
| glm_router | 163.209 | 0.2% | tensor | L1 | 3.07e+10 | 6.38e+08 | compute |
| dsa_q_a_norm | 84.857 | 0.1% | tensor | LPDDR | 2.12e+10 | 0 | memory |
| attn_norm | 27.181 | 0.0% | **vector** | L1 | 3.18e+10 | 0 | compute |
| ffn_norm | 27.181 | 0.0% | **vector** | L1 | 3.18e+10 | 0 | compute |
| dsa_kv_a_norm | 21.238 | 0.0% | tensor | LPDDR | 5.3e+09 | 0 | memory |
| mlp_act | 14.497 | 0.0% | **vector** | LPDDR | 3.62e+09 | 0 | memory |
| final_norm | 3.222 | 0.0% | **vector** | LPDDR | 8.05e+08 | 0 | memory |
| embedding | 1.611 | 0.0% | tensor | HBF+LPDDR | 4.03e+08 | 4.03e+08 | memory |
| kv_write | 0.002 | 0.0% | tensor | LPDDR | 3.93e+05 | 0 | memory |

瓶颈分布: compute 主导 16 类 / memory 主导 9 类算子


## 逐算子分解（decode，按算子聚合 ×78 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| glm_expert_mlp | 158.018 | 90.6% | tensor | HBF+LPDDR | 9.47e+10 | 6.72e+07 | memory |
| dsa_o_proj | 6.864 | 3.9% | tensor | HBF+LPDDR | 4e+09 | 3.88e+06 | memory |
| dsa_sparse_qk | 2.682 | 1.5% | tensor | LPDDR | 6.63e+08 | 0 | memory |
| lm_head | 1.589 | 0.9% | tensor | HBF+LPDDR | 9.52e+08 | 1.24e+06 | memory |
| dsa_sparse_v | 1.105 | 0.6% | tensor | LPDDR | 0 | 1.04e+07 | compute |
| dsa_q_b_proj | 0.884 | 0.5% | tensor | LPDDR | 1.33e+09 | 1.04e+07 | compute |
| mlp_gate_up | 0.764 | 0.4% | tensor | HBF+LPDDR | 4.53e+08 | 5.9e+05 | memory |
| all2all | 0.391 | 0.2% | — | LPDDR↔链路 | 2.99e+07 | 0 | comm |
| dsa_kv_b_proj | 0.387 | 0.2% | tensor | LPDDR | 5.81e+08 | 1.81e+07 | compute |
| mlp_down | 0.386 | 0.2% | tensor | HBF+LPDDR | 2.27e+08 | 2.95e+05 | memory |
| dsa_q_a_proj | 0.331 | 0.2% | tensor | LPDDR | 5.05e+08 | 1.29e+06 | compute |
| dsa_kv_a_proj | 0.280 | 0.2% | tensor | LPDDR | 1.48e+08 | 3.64e+05 | compute |
| dsa_sparse_softmax | 0.202 | 0.1% | **vector** | — | 0 | 0 | compute |
| glm_router | 0.120 | 0.1% | tensor | L1 | 1.27e+08 | 1.56e+05 | compute |
| all_gather | 0.074 | 0.0% | — | LPDDR↔链路 | 4.03e+06 | 0 | comm |
| reduce_scatter | 0.074 | 0.0% | — | LPDDR↔链路 | 4.03e+06 | 0 | comm |
| dsa_indexer | 0.066 | 0.0% | tensor | LPDDR | 1.09e+08 | 6.88e+05 | compute |
| dsa_q_a_norm | 0.052 | 0.0% | tensor | LPDDR | 5.18e+06 | 0 | memory |
| dsa_kv_a_norm | 0.037 | 0.0% | tensor | LPDDR | 1.29e+06 | 0 | memory |
| attn_norm | 0.007 | 0.0% | **vector** | L1 | 7.77e+06 | 0 | compute |
| ffn_norm | 0.007 | 0.0% | **vector** | L1 | 7.77e+06 | 0 | compute |
| mlp_act | 0.005 | 0.0% | **vector** | LPDDR | 8.85e+05 | 0 | memory |
| kv_write | 0.002 | 0.0% | tensor | LPDDR | 3.93e+05 | 0 | memory |
| final_norm | 0.001 | 0.0% | **vector** | LPDDR | 1.97e+05 | 0 | memory |
| embedding | 0.001 | 0.0% | tensor | LPDDR | 9.83e+04 | 9.83e+04 | memory |

瓶颈分布: compute 主导 10 类 / memory 主导 15 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | tensor | 84.9% | 算力受限 100% | 7.66e+11 | 3.43e+11 | dsa_kv_a_norm, dsa_o_proj, dsa_q_a_norm, dsa_sparse_qk, dsa_sparse_v 等 11 个 |
| L1 → DRAM → 计算 | tensor | 10.7% | 算力受限 100% | 8.8e+10 | 1.26e+11 | dsa_indexer, dsa_kv_a_proj, dsa_kv_b_proj, dsa_q_a_proj, dsa_q_b_proj |
| L1 → 计算 | vector | 1.3% | 算力受限 100% | 6.36e+10 | 0 | attn_norm, dsa_sparse_softmax, ffn_norm |
| L1 → 计算 | tensor | 0.2% | 算力受限 100% | 3.07e+10 | 6.38e+08 | glm_router |
| DRAM → 计算 | vector | 0.0% | 访存受限 100% | 4.43e+09 | 0 | final_norm, mlp_act |

## 启用算子报告（核对用）

- 层内算子 21 种（×78 层，标注为启用层数）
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
    - glm_router  ×75
    - mlp_act  ×3
    - mlp_down  ×3
    - mlp_gate_up  ×3
    - reduce_scatter  全部 78 层
- 全局算子 4 种: embedding, final_norm, lm_head, kv_write
- 跳过（本模型不适用）: allreduce, hc_post_attn, hc_post_ffn, hc_pre_attn, hc_pre_ffn, kda_beta_proj, kda_conv1d, kda_core, kda_forget_gate, kda_gate, kda_o_norm, kda_o_proj, kda_qkv_proj, kv_read, mlp_up, position_embedding, vit_attention, vit_merger, vit_mlp, vit_patch_embed

---

## 产物

- 硬件架构图：`artifacts/hw/genvixion_npu.png`
- 模型执行图：`artifacts/graph/GLM-5.3.png`
- 硬件通路图（prefill）：`artifacts/hwflow/GLM-5.3_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/GLM-5.3_decode.png`
- Roofline（prefill）：`artifacts/roofline/GLM-5.3_prefill.png`
- Roofline（decode）：`artifacts/roofline/GLM-5.3_decode.png`
