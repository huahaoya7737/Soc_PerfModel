# PerfModel 分析报告
- 模型: Qwen3-8B（Dense） · standard 算子族 × 硬件: genvixion_npu（2 设备，用 2 = dp1×max(tp2,ep2)）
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

- 参数: 总 8.191B / 激活 8.191B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 16.38 GB÷2 = 每卡 8.191 GB/512 GB + KV 总 5.436 GB（按头 ÷2） → 每卡 2.718 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **1.788e+04 ms** |
| **TPOT** | **25.79 ms/token** |
| E2E（首 token+后续） | 3.106e+04 ms |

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
| `lm_head` | 32,768 × 75,968.0 × 4,096 | 607,744 | ✓ | 0.75 | **大** |
| `mlp_gate_up` | 32,768 × 12,288.0 × 4,096 | 98,304 | ✓ | 0.75 | **大** |
| `mlp_up` | 32,768 × 6,144.0 × 4,096 | 49,152 | ✓ | 0.75 | **大** |
| `mlp_down` | 32,768 × 2,048.0 × 6,144.0 | 16,384 | ✓ | 0.75 | **大** |
| `qkv_proj` | 32,768 × 3,072.0 × 4,096 | 24,576 | ✓ | 0.75 | **大** |
| `q_proj` | 32,768 × 2,048.0 × 4,096 | 16,384 | ✓ | 0.75 | **大** |
| `o_proj` | 32,768 × 2,048.0 × 4,096 | 16,384 | ✓ | 0.75 | **大** |
| `k_proj` | 32,768 × 1,024 × 4,096 | 8,192 | ✓ | 0.75 | **大** |
| `v_proj` | 32,768 × 1,024 × 4,096 | 8,192 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×36 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| mlp_gate_up | 4,947.802 | 27.7% | tensor | HBF+LPDDR | 1.33e+10 | 1.45e+10 | compute |
| mlp_up | 2,473.901 | 13.8% | tensor | HBF+LPDDR | 1.15e+10 | 1.45e+10 | compute |
| mlp_down | 2,473.901 | 13.8% | tensor | HBF+LPDDR | 3.08e+10 | 9.66e+09 | compute |
| qkv_proj | 1,236.951 | 6.9% | tensor | LPDDR | 1.06e+10 | 7.25e+09 | compute |
| attn_qk | 1,124.501 | 6.3% | tensor | LPDDR | 2.42e+09 | 0 | compute |
| attn_v | 1,124.501 | 6.3% | tensor | LPDDR | 0 | 4.83e+09 | compute |
| lm_head | 849.688 | 4.8% | tensor | HBF+LPDDR | 8.91e+08 | 4.98e+09 | compute |
| q_proj | 824.634 | 4.6% | tensor | LPDDR | 1.03e+10 | 4.83e+09 | compute |
| o_proj | 824.634 | 4.6% | tensor | LPDDR | 1.03e+10 | 4.83e+09 | compute |
| k_proj | 412.317 | 2.3% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | compute |
| v_proj | 412.317 | 2.3% | tensor | LPDDR | 9.97e+09 | 2.42e+09 | compute |
| attn_softmax | 377.487 | 2.1% | **vector** | — | 0 | 0 | compute |
| mlp_act | 347.907 | 1.9% | **vector** | LPDDR | 8.7e+10 | 0 | memory |
| residual_add | 115.979 | 0.6% | **vector** | LPDDR | 2.9e+10 | 0 | memory |
| rope | 96.651 | 0.5% | tensor | LPDDR | 2.42e+10 | 0 | memory |
| rmsnorm | 77.324 | 0.4% | **vector** | LPDDR | 1.93e+10 | 0 | memory |
| all_gather | 38.684 | 0.2% | tensor | LPDDR | 9.66e+09 | 0 | memory |
| reduce_scatter | 38.684 | 0.2% | tensor | LPDDR | 9.66e+09 | 0 | memory |
| attn_norm | 38.669 | 0.2% | **vector** | LPDDR | 9.66e+09 | 0 | memory |
| ffn_norm | 38.669 | 0.2% | **vector** | LPDDR | 9.66e+09 | 0 | memory |
| final_norm | 2.148 | 0.0% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| embedding | 1.074 | 0.0% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 3.28e+04 | 0 | memory |

瓶颈分布: compute 主导 12 类 / memory 主导 11 类算子


## 逐算子分解（decode，按算子聚合 ×36 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| attn_qk | 10.284 | 39.9% | tensor | LPDDR | 2.57e+09 | 0 | memory |
| mlp_gate_up | 6.148 | 23.8% | tensor | HBF+LPDDR | 3.63e+09 | 3.54e+06 | memory |
| mlp_up | 3.128 | 12.1% | tensor | HBF+LPDDR | 1.81e+09 | 3.54e+06 | memory |
| mlp_down | 3.128 | 12.1% | tensor | HBF+LPDDR | 1.82e+09 | 2.36e+06 | memory |
| lm_head | 1.040 | 4.0% | tensor | HBF+LPDDR | 6.22e+08 | 1.22e+06 | memory |
| qkv_proj | 0.443 | 1.7% | tensor | LPDDR | 9.08e+08 | 1.77e+06 | memory |
| q_proj | 0.295 | 1.1% | tensor | LPDDR | 6.06e+08 | 1.18e+06 | memory |
| o_proj | 0.295 | 1.1% | tensor | LPDDR | 6.06e+08 | 1.18e+06 | memory |
| attn_v | 0.292 | 1.1% | tensor | LPDDR | 0 | 1.18e+06 | compute |
| k_proj | 0.148 | 0.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| v_proj | 0.148 | 0.6% | tensor | LPDDR | 3.04e+08 | 5.9e+05 | memory |
| mlp_act | 0.099 | 0.4% | **vector** | LPDDR | 2.12e+07 | 0 | memory |
| attn_softmax | 0.098 | 0.4% | **vector** | — | 0 | 0 | compute |
| residual_add | 0.043 | 0.2% | **vector** | LPDDR | 7.08e+06 | 0 | memory |
| all_gather | 0.038 | 0.1% | tensor | LPDDR | 2.36e+06 | 0 | memory |
| reduce_scatter | 0.038 | 0.1% | tensor | LPDDR | 2.36e+06 | 0 | memory |
| rope | 0.038 | 0.1% | tensor | LPDDR | 5.9e+06 | 0 | memory |
| rmsnorm | 0.033 | 0.1% | **vector** | LPDDR | 4.72e+06 | 0 | memory |
| attn_norm | 0.024 | 0.1% | **vector** | LPDDR | 2.36e+06 | 0 | memory |
| ffn_norm | 0.024 | 0.1% | **vector** | LPDDR | 2.36e+06 | 0 | memory |
| final_norm | 0.001 | 0.0% | **vector** | LPDDR | 1.31e+05 | 0 | memory |
| embedding | 0.001 | 0.0% | tensor | LPDDR | 6.55e+04 | 6.55e+04 | memory |
| kv_write | 0.001 | 0.0% | tensor | LPDDR | 3.28e+04 | 0 | memory |

瓶颈分布: compute 主导 2 类 / memory 主导 21 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | tensor | 73.7% | 算力受限 99% / 访存受限 1% | 1.03e+11 | 4.87e+10 | all_gather, attn_qk, attn_v, embedding, kv_write 等 11 个 |
| L1 → DRAM → 计算 | tensor | 20.8% | 算力受限 100% | 5.1e+10 | 2.17e+10 | k_proj, o_proj, q_proj, qkv_proj, v_proj |
| DRAM → 计算 | vector | 3.5% | 访存受限 100% | 1.55e+11 | 0 | attn_norm, ffn_norm, final_norm, mlp_act, residual_add 等 6 个 |
| L1 → 计算 | vector | 2.1% | 算力受限 100% | 0 | 0 | attn_softmax |

## 启用算子报告（核对用）

- 层内算子 19 种（×36 层，标注为启用层数）
    - all_gather  全部 36 层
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
- 跳过（本模型不适用）: all2all, allreduce, hc_post_attn, hc_post_ffn, hc_pre_attn, hc_pre_ffn, kv_read, layernorm, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/genvixion_npu.png`
- 模型执行图：`artifacts/graph/Qwen3-8B.png`
- 硬件通路图（prefill）：`artifacts/hwflow/Qwen3-8B_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/Qwen3-8B_decode.png`
- Roofline（prefill）：`artifacts/roofline/Qwen3-8B_prefill.png`
- Roofline（decode）：`artifacts/roofline/Qwen3-8B_decode.png`
