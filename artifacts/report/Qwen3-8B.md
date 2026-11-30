# PerfModel 分析报告
- 模型: Qwen3-8B（Dense） · standard 算子族 × 硬件: h100_sxm（4 设备，用 4 = dp1×max(tp4,ep1)）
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

- 参数: 总 8.191B / 激活 8.191B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 16.38 GB÷4 = 每卡 4.095 GB/512 GB + KV 总 5.436 GB（按头 ÷4） → 每卡 1.359 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **930.8 ms** |
| **TPOT** | **11.84 ms/token** |
| E2E（首 token+后续） | 6,979 ms |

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
| `lm_head` | 32,768 × 37,984.0 × 4,096 | 303,872 | ✓ | 0.75 | **大** |
| `mlp_gate_up` | 32,768 × 6,144.0 × 4,096 | 49,152 | ✓ | 0.75 | **大** |
| `mlp_down` | 32,768 × 1,024.0 × 3,072.0 | 8,192 | ✓ | 0.75 | **大** |
| `mlp_up` | 32,768 × 3,072.0 × 4,096 | 24,576 | ✓ | 0.75 | **大** |
| `qkv_proj` | 32,768 × 1,536.0 × 4,096 | 12,288 | ✓ | 0.75 | **大** |
| `q_proj` | 32,768 × 1,024.0 × 4,096 | 8,192 | ✓ | 0.75 | **大** |
| `k_proj` | 32,768 × 1,024 × 4,096 | 8,192 | ✓ | 0.75 | **大** |
| `v_proj` | 32,768 × 1,024 × 4,096 | 8,192 | ✓ | 0.75 | **大** |
| `o_proj` | 32,768 × 1,024.0 × 4,096 | 8,192 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×36 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| mlp_act | 173.946 | 18.7% | **vector** | LPDDR | 8.7e+10 | 0 | memory |
| allreduce | 121.759 | 13.1% | — | LPDDR↔链路 | 1.93e+10 | 0 | comm |
| mlp_gate_up | 80.045 | 8.6% | tensor | HBF+LPDDR | 1.15e+10 | 7.25e+09 | compute |
| mlp_down | 77.309 | 8.3% | tensor | LPDDR | 2.99e+10 | 9.66e+09 | memory |
| residual_add | 57.982 | 6.2% | **vector** | LPDDR | 2.9e+10 | 0 | memory |
| rope | 48.318 | 5.2% | tensor | LPDDR | 2.42e+10 | 0 | memory |
| mlp_up | 40.023 | 4.3% | tensor | LPDDR | 1.06e+10 | 7.25e+09 | compute |
| attn_norm | 38.655 | 4.2% | **vector** | LPDDR | 1.93e+10 | 0 | memory |
| ffn_norm | 38.655 | 4.2% | **vector** | LPDDR | 1.93e+10 | 0 | memory |
| rmsnorm | 38.655 | 4.2% | **vector** | LPDDR | 1.93e+10 | 0 | memory |
| qkv_proj | 26.575 | 2.9% | tensor | LPDDR | 1.01e+10 | 3.62e+09 | memory |
| q_proj | 24.159 | 2.6% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | memory |
| k_proj | 24.159 | 2.6% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | memory |
| v_proj | 24.159 | 2.6% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | memory |
| o_proj | 24.159 | 2.6% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | memory |
| attn_qk | 18.192 | 2.0% | tensor | LPDDR | 2.42e+09 | 0 | compute |
| attn_v | 18.192 | 2.0% | tensor | LPDDR | 0 | 2.42e+09 | compute |
| all_gather | 14.496 | 1.6% | tensor | LPDDR | 7.25e+09 | 0 | memory |
| reduce_scatter | 14.496 | 1.6% | tensor | LPDDR | 7.25e+09 | 0 | memory |
| lm_head | 13.746 | 1.5% | tensor | HBF+LPDDR | 5.8e+08 | 2.49e+09 | compute |
| attn_softmax | 11.539 | 1.2% | **vector** | — | 0 | 0 | compute |
| final_norm | 1.074 | 0.1% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| embedding | 0.537 | 0.1% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| kv_write | 0.000 | 0.0% | tensor | LPDDR | 3.28e+04 | 0 | memory |

瓶颈分布: compute 主导 6 类 / memory 主导 18 类算子


## 逐算子分解（decode，按算子聚合 ×36 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| attn_qk | 5.135 | 43.4% | tensor | LPDDR | 2.57e+09 | 0 | memory |
| mlp_gate_up | 1.812 | 15.3% | tensor | HBF+LPDDR | 1.81e+09 | 1.77e+06 | memory |
| allreduce | 0.993 | 8.4% | — | LPDDR↔链路 | 4.72e+06 | 0 | comm |
| mlp_up | 0.906 | 7.7% | tensor | LPDDR | 9.08e+08 | 1.77e+06 | memory |
| mlp_down | 0.906 | 7.7% | tensor | LPDDR | 9.13e+08 | 2.36e+06 | memory |
| qkv_proj | 0.453 | 3.8% | tensor | LPDDR | 4.55e+08 | 8.85e+05 | memory |
| lm_head | 0.311 | 2.6% | tensor | HBF+LPDDR | 3.11e+08 | 6.08e+05 | memory |
| q_proj | 0.302 | 2.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| k_proj | 0.302 | 2.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| v_proj | 0.302 | 2.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| o_proj | 0.302 | 2.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| mlp_act | 0.042 | 0.4% | **vector** | LPDDR | 2.12e+07 | 0 | memory |
| residual_add | 0.014 | 0.1% | **vector** | LPDDR | 7.08e+06 | 0 | memory |
| rope | 0.012 | 0.1% | tensor | LPDDR | 5.9e+06 | 0 | memory |
| attn_norm | 0.009 | 0.1% | **vector** | LPDDR | 4.72e+06 | 0 | memory |
| ffn_norm | 0.009 | 0.1% | **vector** | LPDDR | 4.72e+06 | 0 | memory |
| rmsnorm | 0.009 | 0.1% | **vector** | LPDDR | 4.72e+06 | 0 | memory |
| attn_v | 0.005 | 0.0% | tensor | LPDDR | 0 | 5.9e+05 | compute |
| all_gather | 0.004 | 0.0% | tensor | LPDDR | 1.77e+06 | 0 | memory |
| reduce_scatter | 0.004 | 0.0% | tensor | LPDDR | 1.77e+06 | 0 | memory |
| attn_softmax | 0.003 | 0.0% | **vector** | — | 0 | 0 | compute |
| final_norm | 0.000 | 0.0% | **vector** | LPDDR | 1.31e+05 | 0 | memory |
| embedding | 0.000 | 0.0% | tensor | LPDDR | 6.55e+04 | 6.55e+04 | memory |
| kv_write | 0.000 | 0.0% | tensor | LPDDR | 3.28e+04 | 0 | memory |

瓶颈分布: compute 主导 2 类 / memory 主导 22 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | vector | 37.5% | 访存受限 100% | 1.74e+11 | 0 | attn_norm, ffn_norm, final_norm, mlp_act, residual_add 等 6 个 |
| L1 → DRAM → 计算 | tensor | 25.8% | 访存受限 83% / 算力受限 17% | 9.04e+10 | 3.02e+10 | k_proj, mlp_down, mlp_up, o_proj, q_proj 等 7 个 |
| DRAM → 计算 | tensor | 22.3% | 算力受限 63% / 访存受限 37% | 5.34e+10 | 1.24e+10 | all_gather, attn_qk, attn_v, embedding, kv_write 等 9 个 |
| L1 → 计算 | vector | 1.2% | 算力受限 100% | 0 | 0 | attn_softmax |

## 启用算子报告（核对用）

- 层内算子 20 种（×36 层，标注为启用层数）
    - all_gather  全部 36 层
    - allreduce  全部 36 层
    - attn_norm  全部 36 层
    - attn_qk  全部 36 层
    - attn_softmax  全部 36 层
    - attn_v  全部 36 层
    - ffn_norm  全部 36 层
    - k_proj  全部 36 层
    - mlp_act  全部 36 层
    - mlp_down  全部 36 层
    - mlp_gate_up  全部 36 层
    - mlp_up  全部 36 层
    - o_proj  全部 36 层
    - q_proj  全部 36 层
    - qkv_proj  全部 36 层
    - reduce_scatter  全部 36 层
    - residual_add  全部 36 层
    - rmsnorm  全部 36 层
    - rope  全部 36 层
    - v_proj  全部 36 层
- 全局算子 4 种: embedding, final_norm, lm_head, kv_write
- 跳过（本模型不适用）: all2all, hc_post_attn, hc_post_ffn, hc_pre_attn, hc_pre_ffn, kv_read, layernorm, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/h100_sxm.png`
- 模型执行图：`artifacts/graph/Qwen3-8B.png`
- 硬件通路图（prefill）：`artifacts/hwflow/Qwen3-8B_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/Qwen3-8B_decode.png`
- Roofline（prefill）：`artifacts/roofline/Qwen3-8B_prefill.png`
- Roofline（decode）：`artifacts/roofline/Qwen3-8B_decode.png`
