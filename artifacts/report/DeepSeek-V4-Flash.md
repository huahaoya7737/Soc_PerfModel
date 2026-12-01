# PerfModel 分析报告
- 模型: DeepSeek-V4-Flash（MoE） · deepseek 算子族 × 硬件: genvixion_npu（2 设备，用 2 = dp1×max(tp2,ep2)）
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

- 参数: 总 290.9B / 激活 14.04B
- 显存需求（每卡私有 L3；权重→HBF，激活/KV→LPDDR）: 权重 292.5 GB = 非专家 7.882 GB÷2 + 专家 284.6 GB÷2 = 每卡 146.2 GB/512 GB + KV 总 0.5004 GB（整份复制（MQA/GQA 头少于 tp）） → 每卡 0.5004 GB/64 GB → ✅ 装得下

## 指标

| 指标 | 值 |
|------|-----|
| **TTFT** | **2.324e+04 ms** |
| **TPOT** | **50.42 ms/token** |
| E2E（首 token+后续） | 4.9e+04 ms |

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
| `lm_head` | 32,768 × 64,640.0 × 4,096 | 517,120 | ✓ | 0.75 | **大** |
| `expert_mlp` | 114,688.0 × 14,336.0 × 4,096 | 401,408 | ✓ | 0.75 | **大** |
| `q_lora_b` | 32,768 × 16,384.0 × 1,024 | 131,072 | ✓ | 0.75 | **大** |
| `o_lora_a` | 32,768 × 4,096.0 × 4,096 | 32,768 | ✓ | 0.75 | **大** |
| `o_lora_b` | 32,768 × 2,048.0 × 8,192 | 16,384 | ✓ | 0.75 | **大** |
| `compressor` | 32,768 × 2,048 × 4,096 | 16,384 | ✓ | 0.75 | **大** |
| `indexer` | 32,768 × 4,096.0 × 1,024 | 32,768 | ✓ | 0.75 | **大** |
| `q_lora_a` | 32,768 × 512.0 × 4,096 | 4,096 | ✓ | 0.75 | **大** |
| `wkv_proj` | 32,768 × 512 × 4,096 | 4,096 | ✓ | 0.75 | **大** |
| `router` | 32,768 × 256 × 4,096 | 2,048 | ✓ | 0.75 | **大** |


## 逐算子分解（prefill，按算子聚合 ×43 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| expert_mlp | 10,582.799 | 45.5% | tensor | HBF+LPDDR | 2.67e+11 | 4.13e+10 | compute |
| q_lora_b | 2,015.771 | 8.7% | tensor | LPDDR | 3.69e+09 | 4.72e+10 | compute |
| o_lora_a | 2,015.771 | 8.7% | tensor | LPDDR | 9.52e+10 | 1.18e+10 | compute |
| o_lora_b | 2,015.771 | 8.7% | tensor | LPDDR | 2.44e+10 | 5.91e+09 | compute |
| sparse_attn_qk | 1,694.560 | 7.3% | tensor | LPDDR | 2.28e+08 | 0 | compute |
| sparse_attn_v | 1,694.560 | 7.3% | tensor | LPDDR | 0 | 4.72e+10 | compute |
| lm_head | 722.986 | 3.1% | tensor | HBF+LPDDR | 7.98e+08 | 4.24e+09 | compute |
| compressor | 710.113 | 3.1% | tensor | LPDDR | 1.14e+10 | 1.81e+08 | compute |
| all2all | 437.104 | 1.9% | — | LPDDR↔链路 | 3.54e+10 | 0 | comm |
| indexer | 308.164 | 1.3% | tensor | LPDDR | 5.75e+09 | 7.05e+08 | compute |
| q_lora_a | 251.971 | 1.1% | tensor | LPDDR | 1.19e+10 | 1.48e+09 | compute |
| wkv_proj | 251.971 | 1.1% | tensor | LPDDR | 1.19e+10 | 1.48e+09 | compute |
| sparse_attn_softmax | 142.213 | 0.6% | **vector** | — | 0 | 0 | compute |
| all_gather | 72.862 | 0.3% | — | LPDDR↔链路 | 5.91e+09 | 0 | comm |
| reduce_scatter | 72.862 | 0.3% | — | LPDDR↔链路 | 5.91e+09 | 0 | comm |
| router | 62.993 | 0.3% | tensor | L1 | 1.19e+10 | 3.69e+08 | compute |
| hc_post_attn | 46.137 | 0.2% | **vector** | L1 | 2.36e+10 | 2.36e+10 | compute |
| hc_post_ffn | 46.137 | 0.2% | **vector** | L1 | 2.36e+10 | 2.36e+10 | compute |
| hc_pre_attn | 29.528 | 0.1% | tensor | L1 | 2.37e+10 | 5.91e+09 | compute |
| hc_pre_ffn | 29.528 | 0.1% | tensor | L1 | 2.37e+10 | 5.91e+09 | compute |
| kv_norm | 11.829 | 0.1% | **vector** | LPDDR | 2.95e+09 | 0 | memory |
| attn_norm | 10.093 | 0.0% | **vector** | L1 | 1.18e+10 | 0 | compute |
| ffn_norm | 10.093 | 0.0% | **vector** | L1 | 1.18e+10 | 0 | compute |
| final_norm | 2.148 | 0.0% | **vector** | LPDDR | 5.37e+08 | 0 | memory |
| embedding | 1.074 | 0.0% | tensor | HBF+LPDDR | 2.68e+08 | 2.68e+08 | memory |
| kv_write | 0.000 | 0.0% | tensor | LPDDR | 1.64e+04 | 0 | memory |

瓶颈分布: compute 主导 19 类 / memory 主导 7 类算子


## 逐算子分解（decode，按算子聚合 ×43 层）

| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |
|----|---------:|-----:|------|--------|----:|----:|-------|
| expert_mlp | 46.269 | 91.8% | tensor | HBF+LPDDR | 2.77e+10 | 1.01e+07 | memory |
| lm_head | 0.886 | 1.8% | tensor | HBF+LPDDR | 5.3e+08 | 1.03e+06 | memory |
| sparse_attn_qk | 0.578 | 1.1% | tensor | LPDDR | 1.4e+08 | 0 | memory |
| q_lora_b | 0.492 | 1.0% | tensor | LPDDR | 7.39e+08 | 1.15e+07 | compute |
| o_lora_a | 0.492 | 1.0% | tensor | LPDDR | 7.61e+08 | 2.88e+06 | compute |
| o_lora_b | 0.492 | 1.0% | tensor | LPDDR | 7.44e+08 | 1.44e+06 | compute |
| sparse_attn_v | 0.255 | 0.5% | tensor | LPDDR | 0 | 1.15e+07 | compute |
| q_lora_a | 0.185 | 0.4% | tensor | LPDDR | 9.52e+07 | 3.6e+05 | compute |
| wkv_proj | 0.185 | 0.4% | tensor | LPDDR | 9.52e+07 | 3.6e+05 | compute |
| compressor | 0.173 | 0.3% | tensor | LPDDR | 2.63e+08 | 6.35e+04 | compute |
| all2all | 0.120 | 0.2% | — | LPDDR↔链路 | 8.65e+06 | 0 | comm |
| indexer | 0.075 | 0.1% | tensor | LPDDR | 1.14e+08 | 1.72e+05 | compute |
| router | 0.046 | 0.1% | tensor | L1 | 4.9e+07 | 9.01e+04 | compute |
| all_gather | 0.031 | 0.1% | — | LPDDR↔链路 | 1.44e+06 | 0 | comm |
| reduce_scatter | 0.031 | 0.1% | — | LPDDR↔链路 | 1.44e+06 | 0 | comm |
| sparse_attn_softmax | 0.021 | 0.0% | **vector** | — | 0 | 0 | compute |
| kv_norm | 0.020 | 0.0% | **vector** | LPDDR | 7.21e+05 | 0 | memory |
| hc_pre_attn | 0.017 | 0.0% | tensor | L1 | 4.04e+07 | 1.44e+06 | memory |
| hc_pre_ffn | 0.017 | 0.0% | tensor | L1 | 4.04e+07 | 1.44e+06 | memory |
| hc_post_attn | 0.011 | 0.0% | **vector** | L1 | 5.77e+06 | 5.77e+06 | compute |
| hc_post_ffn | 0.011 | 0.0% | **vector** | L1 | 5.77e+06 | 5.77e+06 | compute |
| attn_norm | 0.002 | 0.0% | **vector** | L1 | 2.88e+06 | 0 | compute |
| ffn_norm | 0.002 | 0.0% | **vector** | L1 | 2.88e+06 | 0 | compute |
| final_norm | 0.001 | 0.0% | **vector** | LPDDR | 1.31e+05 | 0 | memory |
| embedding | 0.001 | 0.0% | tensor | LPDDR | 6.55e+04 | 6.55e+04 | memory |
| kv_write | 0.000 | 0.0% | tensor | LPDDR | 1.64e+04 | 0 | memory |

瓶颈分布: compute 主导 14 类 / memory 主导 12 类算子

## 数据通路（prefill，按路径去重）

数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。

| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |
|------|---------|-----:|---------|----:|----:|------|
| DRAM → 计算 | tensor | 63.2% | 算力受限 100% | 2.68e+11 | 9.31e+10 | embedding, expert_mlp, kv_write, lm_head, sparse_attn_qk 等 6 个 |
| L1 → DRAM → 计算 | tensor | 32.6% | 算力受限 100% | 1.64e+11 | 6.88e+10 | compressor, indexer, o_lora_a, o_lora_b, q_lora_a 等 7 个 |
| L1 → 计算 | vector | 1.1% | 算力受限 100% | 7.09e+10 | 4.72e+10 | attn_norm, ffn_norm, hc_post_attn, hc_post_ffn, sparse_attn_softmax |
| L1 → 计算 | tensor | 0.5% | 算力受限 100% | 5.92e+10 | 1.22e+10 | hc_pre_attn, hc_pre_ffn, router |
| DRAM → 计算 | vector | 0.1% | 访存受限 100% | 3.49e+09 | 0 | final_norm, kv_norm |

## 启用算子报告（核对用）

- 层内算子 22 种（×43 层，标注为启用层数）
    - all2all  全部 43 层
    - all_gather  全部 43 层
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
- 跳过（本模型不适用）: allreduce, kv_lora_a, kv_lora_b, kv_read, mlp_act, mlp_down, mlp_gate_up, mlp_up, position_embedding

---

## 产物

- 硬件架构图：`artifacts/hw/genvixion_npu.png`
- 模型执行图：`artifacts/graph/DeepSeek-V4-Flash.png`
- 硬件通路图（prefill）：`artifacts/hwflow/DeepSeek-V4-Flash_prefill.png`
- 硬件通路图（decode）：`artifacts/hwflow/DeepSeek-V4-Flash_decode.png`
- Roofline（prefill）：`artifacts/roofline/DeepSeek-V4-Flash_prefill.png`
- Roofline（decode）：`artifacts/roofline/DeepSeek-V4-Flash_decode.png`
