# TTFT / TPOT 计算方法（shape 级 roofline）

## 0. 全文口径

- **耗时 = 算与存取慢者**（roofline 口径：`t_op = max(t_compute, t_memory)`，
  计算与搬运流水重叠——算子在 roofline 上落在哪段就由哪段决定）。
  带宽侧含**访问延迟**：小流量达不到峰值带宽。
- **屏蔽算子差异**：不展开具体算子。每个算子实例都是一块 `[M, N, K]` 的张量运算，
  区别只在 shape。
- **prefill / decode 的唯一区别**：token 行数 `M` 决定的 shape 不同。
- **全文只写 shape，不写数值**。代入具体模型/硬件后才有数。

---

## 1. 符号表

### 1.1 运行侧（来自 runtime）

| 符号 | 含义 |
|------|------|
| `B` | 并发请求数 |
| `S` | 每请求输入序列长度 |
| `So` | 每请求输出序列长度 |
| `tp` | 张量并行度（attention 列并行）|
| `ep` | 专家并行度（MoE 专家分布；与 tp 共卡）|
| `word_bytes` | 每参数字节数（由精度决定：bf16→2，fp8→1）|

### 1.2 模型侧（来自 model config）

| 符号 | 含义 |
|------|------|
| `L` | 层数 |
| `n_ops` | 每层算子数（先不区分层内异构，取统一值）|
| `N` | GEMM 输出维（切分前的全量值，由权重形状决定）|
| `K` | GEMM 输入维（同上）|

### 1.3 硬件侧（来自 hardware config）

| 符号 | 含义 |
|------|------|
| `n_cores` | 每卡核数 |
| `a_m, a_n` | tensor.size 的阵列两维（一个阵列块的大小）|
| `peak_tc` | tensor 通道峰值算力（已按核数聚合）|
| `k_min, wave_min` | 大 GEMM 判定阈值 |
| `bw_hbf` | HBF 带宽（权重介质）|
| `bw_lpddr` | LPDDR 带宽（激活介质）|
| `l1_capacity` / `bw_l1` | L1 聚合容量 / 带宽（**权重暂存地**，非流经路径）|
| `lat_hbf` / `lat_lpddr` / `lat_l1` | 各级访问延迟（小流量的物理下限）|

### 1.4 推导出的 shape

| 符号 | prefill | decode |
|------|---------|--------|
| `M` | `B · S` | `B` |
| 每卡 `N` | `N / tp`（列并行切分）| 同左 |
| `K` | 不变 | 不变 |

> 分析一律在**单卡视角**做：`N` 已除以 `tp`；`M` 不切（batch 各卡同算）。

---

## 2. 一次前向的规模

```
算子实例数 = L × n_ops          （两阶段结构相同，只是 M 不同）

prefill: 每个实例的 shape = [B·S, N/tp, K]
decode:  每个实例的 shape = [B,   N/tp, K]
```

**层内并行分区**（tp=attention、ep=MoE）：

```
attention（tp，全量 M）→ reduce_scatter → [M/tp 分片区] norm/hc/router
→ MoE（ep：all2all dispatch → E/ep 专家 → all2all combine）
→ all_gather（拼回全量 M）→ 下一层
```

| 区 | M 口径 | 算子 |
|----|--------|------|
| 全量区 | M | QKV/注意力/输出投影、dense FFN |
| SP 分片区 | **M/tp** | norm、hc、router |
| ep 区 | **M·k/ep 对** | expert_mlp（N = 2·fe·(k/ep+sh/tp)）|

---

## 3. 算：`t_compute`

一块 `[M, N, K]` 的矩阵乘：

```python
flops = 2 * M * N * K          # M·N·K 次 MAC，每次 乘+加 = 2 FLOPs

# 效率判定（阵列块要跑几轮）
wave = ceil(M / a_m) * ceil(N / a_n) / n_cores
eff  = eff_large if (K >= k_min and wave >= wave_min) else eff_small

t_compute = flops / (peak_tc * eff)
```

---

## 4. 存：`t_memory`

一块 `[M, N, K]` 涉及三块张量：

```python
weight_bytes = K * N * word_bytes      # 权重矩阵 [K, N]
act_in_bytes = M * K * word_bytes      # 输入激活 [M, K]
act_out_bytes = M * N * word_bytes     # 输出激活 [M, N]
traffic = weight_bytes + act_in_bytes + act_out_bytes
```

**L1 不是流经路径，只是权重的暂存地**。数据分两类、各自直达寄存器：

```python
# 权重道（静态、可预取）：
if weight_bytes <= l1_capacity:                # 放得下 L1 → 暂存（预取）
    t_w = lat_l1   + weight_bytes / bw_l1
else:                                          # 放不下 → HBF 直达寄存器
    t_w = lat_hbf  + weight_bytes / bw_hbf

# 激活道（按算子类型分路）：
#   元素级（norm/softmax/激活，vector 通道）→ L1 处理（收发都过 L1）
#   GEMM/规约类（tensor 通道）→ LPDDR 直达寄存器（不流经 L1）
t_a = lat_l1 + (act_in + act_out) / bw_l1                # elementwise
   或 lat_lpddr + (act_in + act_out) / bw_lpddr          # GEMM 类

t_memory = max(t_w, t_a)                # 两道并行，取慢者
```

> **每条道 = 延迟 + 传输**（小流量时传输趋近 0，只剩延迟——
> "小搬运达不到峰值"的物理）。延迟是每算子一次的固定开销。

---

## 5. 单算子实例耗时

```python
t_op = max(t_compute, t_memory)        # roofline：算与存取慢者
```

分段展开：

```python
t_op = max(t_compute,                  # 算力段（NPU core 上算）
           t_w,                        # 权重段（L1 暂存 或 HBF 直达）
           t_a)                        # 激活段（LPDDR 直达）
```

哪段最慢，算子就落在 roofline 的哪一段（`bound` 列记录命中段）。

---

## 6. TTFT / TPOT

把所有实例的 `t_op` 加起来——两个指标是**同一套公式、不同的 M**：

```python
TTFT = Σ t_op(M = B·S)     # prefill 全部 L × n_ops 个实例
TPOT = Σ t_op(M = B)       # decode  全部 L × n_ops 个实例
```

---

## 7. 当前屏蔽项（后续逐个打开）

| 屏蔽项 | 现状 | 打开后要做的 |
|--------|------|-------------|
| **算子差异** | 所有算子按统一 `[M,N,K]` 处理 | 每个 `N/K` 不同、多投影结构（如 3·K·N）、非 GEMM 算子单独计 |
| **层内异构** | 每层算子数取统一 `n_ops` | 按 `when` 谓词逐层增减 |
| **MoE 路由** | 权重按持有量读 | 并集随 `M` 变化；专家切分份额 |
| **KV cache** | 未计 | decode 读历史 KV（字节数 ∝ 位置数）|
| **精度混合** | 权重按 `word_bytes` 统一计 | 权重按 checkpoint 实际精度分组件计 |
| **通信** | 已计（ag/rs + all2all ring 公式）| 拓扑细节（ring vs 树）|
| **权重驻留校验** | 未计 | 每卡 `Σ K·N·word_bytes / tp` vs 卡容量 |

---

## 附：公式速查

```python
# shape
M = B * S        # prefill
M = B            # decode
N_card = N / tp

# 算
flops    = 2 * M * N_card * K
wave     = ceil(M / a_m) * ceil(N_card / a_n) / n_cores
t_compute = flops / (peak_tc * eff)

# 存（L1 = 权重暂存地；激活直达）
w_bytes  = K * N_card * word_bytes
a_bytes  = (M * K + M * N_card) * word_bytes
t_w = lat_l1  + w_bytes / bw_l1    if w_bytes <= l1_capacity else \
     lat_hbf + w_bytes / bw_hbf    # 权重：暂存 或 HBF 直达
t_a = lat_lpddr + a_bytes / bw_lpddr   # 激活+KV+写回：LPDDR 直达
t_memory = max(t_w, t_a)

# 合（roofline：四段取最慢）
t_op = max(t_compute, t_hbf, t_lpddr, t_l1)

# 指标
TTFT = Σ_{L × n_ops} t_op(M = B·S)
TPOT = Σ_{L × n_ops} t_op(M = B)
```
