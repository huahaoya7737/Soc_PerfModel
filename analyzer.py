#!/usr/bin/env python3
"""PerfModel v1 · analyzer.py 主入口

用法：
  python analyzer.py -m config/model/deepseek-v4-flash.yaml -a config/hardware.yaml -c config/runtime.yaml

输出：TTFT / TPOT + 逐算子瓶颈分解表（stdout + result.md）。
流程：load 三件套 → 算子库编译（ops）→ 每算子 roofline（hw_model）→ 汇总。
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

# 让任意 cwd 都能跑：把本文件目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hw_model import (STAGE_TIMING_SERIAL, HwInfo, allreduce_latency,
                      check_fits, load_hardware,
                      precision_scale, storage_breakdown,
                      LPDDR_CACHE_HIT_RATE, LPDDR_CACHE_HIT_LATENCY)
from ops.compiler import (apply_weight_storage, compile_ops, estimate_params,
                          load_model_spec, load_run, model_weight_bytes,
                          op_report, resource_slowdown, summarize,
                          validate_parallel, validate_splittability)
from sharding import is_shard_op, shard_all


def _ensure_tile_cache(hw=None):
    """创建 tile 搜索缓存（加载持久化 JSON——跨运行复用）"""
    from tiling import TileCache
    tc = TileCache()
    if hw is not None:
        loaded = tc.load(hw)  # 硬件指纹匹配才加载
        if loaded > 0:
            print(f"  tile cache: 加载 {loaded} 条（硬件指纹匹配）")
    return tc



# vector 通道算子（统一来源：ops/stages.py）
from ops.stages import VECTOR_OPS as _VECTOR_OPS


# ---------------------------------------------------------------------------
# 每算子 roofline
# ---------------------------------------------------------------------------
def eval_op(op, hw: HwInfo, mat_flops: float, vec_flops: float,
            word_bytes: float = 2.0, comm_group: int | None = None,
            comm_group_ep: int | None = None,
            tile_cache=None) -> dict:
    """单个算子的 roofline。返回完整行（含 channel / bound / resident / time）。

    - v2 计算通道：GEMM 走 tile 搜索（效率从流水线涌现）；norm/softmax 走
      vector 峰值（无 eff 因子）；其他走 tensor 峰值（无 eff）
    - 驻留：按通路判定——权重放得下 L1 则暂存 L1；否则 HBF/LPDDR 直达
    - 通信行（allreduce）：bytes 不计带宽，走链路 ring 公式 + L3 中转取 max
      （AllReduceEP 布局——all2all / ag / rs 已弃用，when=False 不会启用）
    """
    # 通信算子：allreduce 层尾归约（AllReduceEP 布局，B 口径）
    # —— 链路 ring 公式 + L3 中转（LPDDR 读出/写回）取 max
    # ---- 通信算子：LINK 作为搬运道 + 归约计算走 vector（统一 roofline）----
    is_comm = op.name in ("allreduce", "allreduce_attn", "all2all", "all_gather", "reduce_scatter")
    if is_comm:
        from hw_model import link_level
        if op.name == "allreduce_attn":
            N = comm_group if comm_group else hw.device_count      # tp 组
        elif op.name in ("allreduce", "all2all"):
            N = comm_group_ep if comm_group_ep else comm_group or hw.device_count  # ep 组
        else:
            N = comm_group if comm_group else hw.device_count

        # ---- allreduce：两阶段分开（reduce-scatter 含归约 / all-gather 不含）----
        # 单卡串行流程：LPDDR 读出 → link → L1 读入 → [归约] → LPDDR 写回
        if op.name in ("allreduce", "allreduce_attn"):
            D = op.bytes_total                    # 单卡待归约张量字节数 = M·d·W
            b = D / N                             # 每步块字节数（ring 分 N 块）
            lpddr = hw.activations_level
            l1 = hw.l1
            lat_lpddr = lpddr.latency if lpddr else 0.0
            bw_lpddr = lpddr.bandwidth if lpddr else 0.0
            lat_l1 = l1.latency if l1 else 0.0
            bw_l1 = l1.bandwidth if l1 else 0.0
            vec_eff = hw.vector_eff.get("default", 1.0) if hw.vector_eff else 1.0

            t_lpddr_step = lat_lpddr + b / bw_lpddr if bw_lpddr > 0 else 0.0
            # rs：ring 逐跳——链路带宽全部可用（朝环邻居）
            t_link_rs = hw.link_latency + b / (hw.link_bw_per_dir * hw.link_count) \
                if hw.link_bw_per_dir * hw.link_count > 0 else 0.0
            # ag：广播到 N−1 张卡——链路带宽 ÷(N−1)（每卡一份，摊薄）——roofline_model.md
            t_link_ag = hw.link_latency + b / (hw.link_bw_per_dir * hw.link_count / max(N - 1, 1)) \
                if hw.link_bw_per_dir * hw.link_count > 0 else 0.0
            t_l1_step = lat_l1 + b / bw_l1 if bw_l1 > 0 else 0.0
            t_reduce_step = (b / word_bytes) / (vec_flops * vec_eff) \
                if vec_flops * vec_eff > 0 else 0.0

            t_rs = 2 * t_lpddr_step + t_link_rs + t_l1_step + t_reduce_step
            t_ag = 2 * t_lpddr_step + t_link_ag + t_l1_step
            # rs 走 ring（N−1 步），ag 走 fc（1 步，但带宽 ÷(N−1)）——roofline_model.md
            t = (N - 1) * t_rs + t_ag

            t_reduce_total = t_reduce_step * (N - 1)
            t_mem = t - t_reduce_total
            return _row(op, t_compute=t_reduce_total, t_memory=t_mem, bound="comm",
                        resident="LPDDR↔链路", time_s=t, bw=0.0, eff=1.0,
                        channel="vector", path=[("LINK", 0, D, t)])

        # ---- 其他通信算子（all2all/all_gather/reduce_scatter）----
        link = link_level(hw, N)
        path = []
        if link and link.bandwidth > 0:
            path.append(("LINK", link.bandwidth, op.bytes_total,
                         link.latency + op.bytes_total / link.bandwidth))
        l3 = hw.activations_level or hw.dram
        if l3 and l3.bandwidth > 0:
            path.append((l3.name, l3.bandwidth, op.bytes_total * 2,
                         l3.latency + op.bytes_total * 2 / l3.bandwidth))
        t_compute = 0.0
        if op.flops > 0:
            vec_peak = vec_flops * hw.vector_eff.get("default", 1.0) if hw.vector_eff else vec_flops
            t_compute = op.flops / vec_peak if vec_peak > 0 else 0.0
        t_mem = max((t for _, _, _, t in path), default=0.0)
        t = (t_compute + t_mem) if STAGE_TIMING_SERIAL else max(t_compute, t_mem)
        if t_compute > t_mem:
            bound = "compute"
        elif path and t_mem > 0:
            bound = "comm" if path[0][0] == "LINK" else "memory"
        else:
            bound = "comm"
        return _row(op, t_compute=t_compute, t_memory=t_mem, bound=bound,
                    resident="LPDDR↔链路",
                    time_s=t, bw=0.0, eff=1.0,
                    channel="vector" if op.flops > 0 else "—",
                    path=path)

    # ---- 不含 tile 的 roofline 口径（roofline_model.md）----
    # GEMM：不拆 tile，按 gemm 大小查 eff 表；GEMV（M<阵列M维）走 vector
    # 不考虑 L2：B 从 HBF 直达 L1，A/C 从 LPDDR 直达 L1
    if op.gemm and op.flops > 0:
        M_g, N_g, K_g = (int(x) for x in op.gemm)
        arr_m, arr_n, arr_k = hw.tensor_size
        n_cores = hw.npu_core_count
        actual_wb = getattr(op, 'weight_w_bytes', word_bytes) or word_bytes

        # ---- 计算时间 ----
        if M_g < arr_m:
            # GEMV（decode M=1）：走 vector 单元
            vec_peak = hw.vector_peak_per_core.get("bf16", 0.0) * n_cores
            vec_eff = hw.vector_eff.get("default", 1.0) if hw.vector_eff else 1.0
            t_compute = op.flops / (vec_peak * vec_eff) if vec_peak > 0 else 0.0
            eff = vec_eff
            channel = "vector"
        else:
            # 大/小 GEMM 判定：waves = ceil(M/arr_m)·ceil(N/arr_n)/n_cores
            import math as _m
            waves = _m.ceil(M_g / arr_m) * _m.ceil(N_g / arr_n) / n_cores
            is_large = (waves >= hw.gemm_min_waves) or (K_g >= hw.gemm_min_k)
            eff = hw.tensor_eff.get("large_gemm" if is_large else "small_gemm", 0.6)
            peak = hw.tensor_peak.get("bf16", 0.0)   # 聚合（每核×核数）
            t_compute = op.flops / (peak * eff) if peak > 0 else 0.0
            channel = "tensor"

        # ---- 访存时间（B 从 HBF 直达 L1；A/C 从 LPDDR 直达 L1）----
        hbf = hw.weights_level
        lpddr = hw.activations_level
        B_read = K_g * N_g * actual_wb           # 权重
        A_read = M_g * K_g * word_bytes          # 激活
        C_write = M_g * N_g * word_bytes         # 输出写回
        t_hbf = (hbf.latency + B_read / hbf.bandwidth) if hbf and hbf.bandwidth > 0 else 0.0
        t_lpddr = (lpddr.latency + (A_read + C_write) / lpddr.bandwidth) if lpddr and lpddr.bandwidth > 0 else 0.0
        t_memory = max(t_hbf, t_lpddr)

        t = max(t_compute, t_memory)             # roofline
        bound = "compute" if t_compute >= t_memory else "memory"
        tc = min(t, t_compute)
        tm = min(t, t_memory)                      # 真实访存时间（非残差）
        dram_tr = B_read + A_read + C_write
        return _row(op, t_compute=tc, t_memory=tm, bound=bound,
                    resident=f"eff={eff:.2f} {'大GEMM' if channel=='tensor' and eff==hw.tensor_eff.get('large_gemm') else ''}",
                    time_s=t, bw=0.0, eff=eff, channel=channel,
                    data_path="HBF→L1 + LPDDR→L1（不过L2）", dram_traffic=dram_tr)
    else:
        channel = "vector" if op.name in _VECTOR_OPS else "tensor"
        if channel == "vector":
            from tiling import vector_tile
            n_elements = max(1, int(op.bytes_total / word_bytes)) if word_bytes > 0 else 1
            flops_per_elem = op.flops / n_elements if n_elements > 0 else 1.0
            vt = vector_tile(hw, n_elements, flops_per_elem, word_bytes,
                             hw.npu_core_count)
            t_pipeline = vt["total_time"]
            eff = vt["implied_eff"]
            bn = vt["bottleneck"]
            tc = vt.get("t_compute_actual", vt["t_compute"])
            tm = vt.get("t_memory_actual", 0.0)
            bound = "compute" if bn == "compute" else "memory"
            l2_h = vt.get("l2_hit", 0.0)
            dp = f"LPDDR→L1(直达)→vector"
            return _row(op, t_compute=tc, t_memory=tm, bound=bound,
                        resident=f"vector_pipeline {bn}",
                        time_s=t_pipeline, bw=0.0, eff=eff, channel=channel,
                        data_path=dp)
        else:
            flops_capacity = mat_flops
            eff = 1.0
            t_compute = op.flops / flops_capacity if op.flops and flops_capacity else 0.0

    # fallback（无 gemm、非 vector、非 comm 的算子——当前 GLM-5.3 无此类）
    # 直接用峰值计算时间（搬运由 tile 管线覆盖，此处不重复建模）
    return _row(op, t_compute=t_compute, t_memory=0.0,
                bound="compute", resident="fallback",
                time_s=t_compute, bw=0.0, eff=eff, channel=channel)


def _derive_data_path(op, best) -> str:
    """从 tile/GEMV 的实际计算结果推导数据路径（非硬编码）

    读取 tile 搜索的瓶颈、循环顺序、L2 命中率——这些是
    实际计算的输出，后续管线改了这里自动跟着变。
    """
    bn = getattr(best, 'bottleneck', 'compute')
    l2_hit = getattr(best, 'l2_hit_rate', 0.0)
    order = getattr(best, 'order', '')
    partition = getattr(best, 'partition', '')
    odesc = f"[{order}]" if order else ""
    has_weights = (getattr(op, 'bytes_weights', 0) or 0) > 0

    if partition == 'gemv':
        # GEMV（M < 16，decode）
        if bn == 'DRAM':
            src = 'HBF' if has_weights else 'LPDDR'
            return f"{src}→计算(L2 miss·权重冲刷)"
        elif bn == 'L2':
            return "HBF→L2→L1→vector"
        return "HBF→L2→L1 + LPDDR→L1→vector(计算主导)"

    # GEMM tile（M ≥ 16，prefill）
    # 互联：B(权重) HBF→L2→L1；A(激活) LPDDR→L1 直达
    if bn == 'compute':
        return f"HBF→L2({l2_hit:.0%})→L1 + LPDDR→L1→计算主导{odesc}"
    return f"HBF→L2({l2_hit:.0%})→L1 + LPDDR→L1→瓶颈:{bn}{odesc}"


def _row(op, t_compute, t_memory, bound, resident, time_s, bw, eff=1.0,
         channel="tensor", path=(), data_path="", dram_traffic=0.0) -> dict:
    return {
        "op": op.name, "phase": op.phase, "layer": op.layer,
        "flops": op.flops, "bytes": op.bytes_total + op.bytes_write,
        "bytes_read": op.bytes_total, "bytes_write": op.bytes_write,
        "t_compute_s": t_compute, "t_memory_s": t_memory,
        "data_path": data_path, "dram_traffic": dram_traffic,
        "bound": bound, "resident": resident, "time_s": time_s,
        "bw": bw, "eff": eff, "gemm": op.gemm, "channel": channel,
        "path": path, "note": op.note,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def analyze(model_path, hw_path, cfg_path) -> dict:
    # 三层递进第 3 层的自检：闭式乘数 == 全模拟点集差（逐字节相等才继续）
    from mapping import cross_validate as _cv
    if _cv(verbose=False):
        raise RuntimeError("mapping.cross_validate 失败：闭式与 delta 全模拟不一致")

    spec = load_model_spec(model_path)
    run = load_run(cfg_path)
    hw = load_hardware(hw_path)

    validate_parallel(run, hw.device_count)
    validate_splittability(spec, run)          # 模型可切性（架构硬约束）
    ps = precision_scale(hw, run.precision)
    W = ps["word_bytes"]

    # 编译：算子库 + 架构图纸 → 逐层逐阶段算子列表（全量视角）
    ops = compile_ops(spec, run, W)
    # 权重精度：按 model YAML 的 weight_storage 组件精度缩放权重字节
    apply_weight_storage(ops, spec, W)
    # 分量口径（驻留用）：专家权重走 ep 切，注意力/稠密/嵌入走 tp 切。
    # 此处取【全量视角】（切分前、含精度）的专家权重量
    w_expert_full = sum(o.bytes_weights for o in ops
                        if o.phase == "prefill" and "expert" in o.name)
    # 切分策略：按 runtime 的 tp/dp/ep 把算子切成单卡视角（策略独立于算子公式）
    ops = shard_all(ops, run, spec.params)
    _tc = None  # 不含 tile：不建 tile cache
    rows = [eval_op(op, hw, ps["matrix_flops"], ps["vector_flops"],
                   word_bytes=W, comm_group=run.tp,
                   comm_group_ep=max(run.ep, 1), tile_cache=_tc) for op in ops]

    # 卡时间复用：需求超卡数 → 副本共卡分抢，一切时间按比例放大（不是错误）
    slowdown = resource_slowdown(run, hw.device_count)
    if slowdown > 1.0:
        for r in rows:
            r["t_compute_s"] *= slowdown
            r["t_memory_s"] *= slowdown
            r["time_s"] *= slowdown

    # 容量与参数量
    cap = summarize(spec, ops)
    params = estimate_params(spec)
    summary = {
        "params_total": params["params_total"],
        "params_active": params["params_active"],
        # 驻留（storage）：优先用 config 的 weight_storage.total_bytes（HF 标注的
        # 混精度实际存储），否则退回 总参数 × W
        "weights_bytes": model_weight_bytes(spec, W),
        "weights_expert_bytes": w_expert_full,
        "kv_peak_bytes": cap["kv_peak_bytes"],
    }
    # 每卡权重驻留（分量式，与切分规则一致）：
    #   非专家（注意力/稠密/嵌入）÷ tp + 专家 ÷ ep，共卡 dp 副本再 ×dp
    # KV = 复制或切分（kvH < tp 时 MQA/GQA 复制整份；kvH ≥ tp 时按头切分）
    ep_eff = max(run.ep, 1) if spec.is_moe else 1
    pc_weights = ((summary["weights_bytes"] - summary["weights_expert_bytes"]) / max(run.tp, 1)
                  + summary["weights_expert_bytes"] / ep_eff) * run.dp
    kvH = spec.params.get("num_key_value_heads") or spec.params.get("num_attention_heads") or 1
    kv_frac = 1.0 if kvH < run.tp else 1.0 / run.tp
    fits = check_fits(hw, pc_weights,
                      kv_bytes=summary["kv_peak_bytes"] * kv_frac, split=1)

    ttft = sum(r["time_s"] for r in rows if r["phase"] == "prefill")
    tpot = sum(r["time_s"] for r in rows if r["phase"] == "decode")


    return {
        "model": spec, "run": run, "hw": hw, "summary": summary,
        "ops": ops, "model_path": str(model_path), "hw_path": str(hw_path),
        "fits": fits, "rows": rows,
        "TTFT_s": ttft, "TPOT_s": tpot, "impl": spec.impl,
        "slowdown": slowdown,
        "op_report": op_report(spec, run, W),
    }



# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _fmt(v, unit=""):
    if isinstance(v, float):
        return f"{v:,.4g}{unit}"
    return f"{v}{unit}"


BOUND_CN = {"compute": "算力受限", "memory": "访存受限", "comm": "通信受限"}


def print_report(res: dict) -> str:
    mc, run, hw = res["model"], res["run"], res["hw"]
    lines = []
    ap = lines.append
    ap(f"# PerfModel 分析报告")
    kind = "MoE" if mc.is_moe else "Dense"
    impl = res.get("impl", "common")
    tag = f" · {impl} 算子族"
    ap(f"- 模型: {mc.name}（{kind}）{tag} × 硬件: {hw.name}"
       f"（{hw.device_count} 设备，用 {run.n_parallel} = dp{run.dp}×max(tp{run.tp},ep{run.ep})）")
    ap(f"- 配置: precision={run.precision} bs={run.B} S={run.S} So={run.So}"
       f" tp={run.tp} dp={run.dp} ep={run.ep}")
    ap("")
    ap("### 硬件")
    peaks = " / ".join(f"{k} {v/1e12:,.0f} TFLOPS" for k, v in hw.tensor_peak.items())
    ap(f"- Tensor 峰值: {peaks}")
    # v2：eff 表已废弃（效率从 tile 管线涌现）
    ap("- 存储层级（每卡私有，非共享池——跨 NPU 只能走互联）:")
    for nm, bw, cap in storage_breakdown(hw):
        bw_s = f"{bw/1e9:,.0f} GB/s" if bw else "容量级（未配带宽）"
        cap_s = (f"{cap/1e9:,.1f} GB" if cap >= 1e9
                 else f"{cap/1e6:,.0f} MB" if cap >= 1e6
                 else f"{cap/1e3:,.0f} KB")
        ap(f"    - {nm}: {bw_s}, {cap_s}")
    slowdown = res.get("slowdown", 1.0)
    if slowdown > 1.0:
        demand = run.dp * max(run.tp, run.ep)
        ap(f"- ⚠️ 卡时间复用：需求 dp×max(tp,ep) = {demand} > 卡数 {hw.device_count}，"
           f"副本共卡分抢 → 全部时间 ×{slowdown:g}（带宽/算力守恒，共卡不产生资源）")
    ap(f"- 互联: {hw.topology} × {hw.device_count} 设备，"
       f"{hw.link_bw_per_dir/1e9:.0f} GB/s/向 × {hw.link_count} 链路")
    ap(f"- LPDDR cache: {LPDDR_CACHE_HIT_RATE:.0%} 命中率, 命中延迟 {LPDDR_CACHE_HIT_LATENCY*1e9:.0f}ns"
       f"（有效延迟 {hw.lpddr_effective_latency*1e9:.0f}ns）")
    ap("")
    s = res["summary"]
    ap(f"- 参数: 总 {_fmt(s['params_total']/1e9, 'B')} /"
       f" 激活 {_fmt(s['params_active']/1e9, 'B')}")
    unsup = mc.params.get("unsupported") if hasattr(mc, "params") else None
    if unsup:
        ap("")
        ap("> ⚠️ **降级运行警告**：该模型声明了 v1 无法建模的机制，结果仅供参考")
        for k, v in unsup.items():
            ap(f">   - {k}: {v if not isinstance(v, list) else f'逐层不同（{len(v)} 项）'}")
    w_name = (hw.weights_level.type or "L3").upper() if hw.weights_level else "L3"
    a_name = (hw.activations_level.type or "L3").upper() if hw.activations_level else "L3"
    # 分量式驻留：非专家 ÷tp + 专家 ÷ep（与切分规则一致）；dp 副本再 ×dp
    ep_eff = max(run.ep, 1) if mc.is_moe else 1
    w_exp = s.get('weights_expert_bytes', 0.0)
    w_oth = s['weights_bytes'] - w_exp
    pc_w = (w_oth / max(run.tp, 1) + w_exp / ep_eff) * run.dp / 1e9
    kvH = mc.params.get("num_key_value_heads") or mc.params.get("num_attention_heads") or 1
    kv_frac = 1.0 if kvH < run.tp else 1.0 / run.tp
    pc_kv = s['kv_peak_bytes'] * kv_frac / 1e9
    w_cap = (hw.weights_level.capacity / 1e9) if hw.weights_level else 0
    a_cap = (hw.activations_level.capacity / 1e9) if hw.activations_level else 0
    ap(f"- 显存需求（每卡私有 L3；权重→{w_name}，激活/KV→{a_name}）: "
       f"权重 {_fmt(s['weights_bytes']/1e9, ' GB')}"
       f" = 非专家 {_fmt(w_oth/1e9, ' GB')}÷{run.tp} + 专家 {_fmt(w_exp/1e9, ' GB')}÷{ep_eff}"
       f"{'×dp' if run.dp > 1 else ''}"
       f" = 每卡 {_fmt(pc_w, ' GB')}/{w_cap:.0f} GB + "
       f"KV 总 {_fmt(s['kv_peak_bytes']/1e9, ' GB')}"
       f"（{'整份复制（MQA/GQA 头少于 tp）' if kv_frac == 1.0 else f'按头 ÷{run.tp}'}）"
       f" → 每卡 {_fmt(pc_kv, ' GB')}/{a_cap:.0f} GB"
       f" → {'✅ 装得下' if res['fits'] else '❌ 装不下'}")
    ap("")
    ap(f"## 指标")
    ap("")
    ap(f"| 指标 | 值 |")
    ap(f"|------|-----|")
    ap(f"| **TTFT** | **{_fmt(res['TTFT_s']*1e3, ' ms')}** |")
    ap(f"| **TPOT** | **{_fmt(res['TPOT_s']*1e3, ' ms/token')}** |")
    ap(f"| E2E（首 token+后续） | {_fmt((res['TTFT_s']+ (run.So-1)*res['TPOT_s'])*1e3, ' ms')} |")
    ap("")

    # ---- 三部分开销分解：通信 / 计算 / 访存（互斥，按各行取慢者的归属）----
    for phase_key, label in (("prefill", "TTFT"), ("decode", "TPOT")):
        rs = [r for r in res["rows"] if r["phase"] == phase_key]
        tt = sum(r["time_s"] for r in rs)
        if not rs or tt <= 0:
            continue
        # 三部分独立计算（瓶颈归属）：
        #   每个算子按其瓶颈归入一类，时间全额计入该类
        #   comm 行 → 通信；compute 赢 → 计算；memory 赢 → 访存
        #   三部分互斥且穷尽 → 总和 = Σ t_op = TTFT/TPOT
        t_comm = sum(r["time_s"] for r in rs if r["bound"] == "comm")
        t_comp = sum(r["time_s"] for r in rs if r["bound"] == "compute")
        t_mem = sum(r["time_s"] for r in rs if r["bound"] == "memory")
        ap(f"### {label} 三部分开销")
        ap("")
        ap("| 部分 | 耗时 | 占比 | 含义 |")
        ap("|------|-----:|-----:|------|")
        ap(f"| **通信** | {_fmt(t_comm*1e3, ' ms')} | {t_comm/tt*100:.1f}% |"
           f" 跨卡集合原语（层尾 allreduce 等，走互联链路）|")
        ap(f"| **计算** | {_fmt(t_comp*1e3, ' ms')} | {t_comp/tt*100:.1f}% |"
           f" NPU core 上的算子（roofline 算力段赢的行）|")
        ap(f"| **访存** | {_fmt(t_mem*1e3, ' ms')} | {t_mem/tt*100:.1f}% |"
           f" 权重/激活搬入（roofline 存储段赢的行：HBF/LPDDR/L1）|")
        ap(f"| 合计 | {_fmt(tt*1e3, ' ms')} | 100% | |")
        ap("")

    ap("### 计时口径")
    ap("")
    mode = "串行（t_comp + t_mem，搬完再算）" if STAGE_TIMING_SERIAL \
        else "重叠（max，双缓冲）"
    ap(f"两个指标均按 **op 级串行求和** 计算（算子内部口径：{mode}）：")
    ap("")
    ap("```")
    ap("t_op    = max( FLOPs / (峰值算力 × 该算子类别效率),  访存字节 / 驻留层带宽 )")
    ap("TTFT    = Σ t_op   (prefill 阶段全部算子)")
    ap("TPOT    = Σ t_op   (decode 阶段全部算子, KV 位置取 S + So/2 + 1)")
    ap("```")
    ap("")
    ap("**定义**：")
    ap("- `TTFT` = 首个 token 的预填充耗时；按 SGLang 报告的 TTFT 含义对齐")
    ap("  （本模型不模拟调度、batching 与队列，故不含排队时间）")
    ap("- `TPOT` = 解码阶段**单 token** 耗时；KV 位置取序列中位（D7 口径），")
    ap("  而非逐步积分，故为平均意义下的单步成本")
    ap("")
    ap("**假设（已知边界）**：")
    ap("- 算子**串行执行**、不重叠——贴合 GPU 单 stream 上 kernel 逐个执行的真实行为；")
    ap("  这也与\"v1 不做图执行模拟\"的范围界定一致（LLMCompass / tt-polaris 同此口径）")
    ap("- 若存在多 stream 并行调度，实际可达耗时可低于本值（本值为物理贴合的中性估计）")
    ap("- 不含 kernel 启动开销、显存带宽竞争、以及算子融合带来的收益")
    ap("")

    # --- GEMM 大/小判定明细（按 K 与 wave 界定）---
    gemm_rows, seen_g = [], set()
    for r in res["rows"]:
        if r["phase"] != "prefill":
            continue
        if not r.get("gemm") or r["op"] in seen_g:
            continue
        seen_g.add(r["op"])
        gemm_rows.append(r)
    if gemm_rows:
        ap("## GEMM 效率判定（roofline 简化版：不拆 tile，按 gemm 大小查 eff 表）")
        ap("")
        ap(f"- M ≥ 阵列 M 维({hw.tensor_size[0]}) → 大/小 GEMM 判定（eff 表）")
        ap(f"- M < 阵列 M 维({hw.tensor_size[0]}) → GEMV（vector 单元，不走脉动阵列）")
        ap(f"- 大 GEMM：waves = ⌈M/16⌉·⌈N/16⌉/核数 ≥ {hw.gemm_min_waves:g} 或 K ≥ {hw.gemm_min_k}（eff={hw.tensor_eff.get('large_gemm', 0.6)}）")
        ap(f"- 小 GEMM：其余（eff={hw.tensor_eff.get('small_gemm', 0.25)}）")
        ap("- 不考虑 L2：B 从 HBF 直达 L1，A/C 从 LPDDR 直达 L1")
        ap("")
        # v2：tile 配置表（替代旧的大/小 GEMM wave 判定）
        ap("| op | (M, N, K) | L1 tile | 涌现效率 | 瓶颈 |")
        ap("|----|-----------|---------|---------:|------|")
        for r in sorted(gemm_rows, key=lambda x: -x["time_s"]):
            M, N, K = r["gemm"]
            res_note = r.get("resident", "")
            ap(f"| `{r['op']}` | {M:,} × {N:,} × {K:,} | "
               f"{res_note} | {r['eff']:.2f} | {r['bound']} |")
        ap("")

    # 瓶颈分解（按算子聚合 prefill/decode）
    for phase in ("prefill", "decode"):
        n_layers = getattr(mc, "L", None) or getattr(mc, "L", 0)
        ap("")

        ap(f"## 逐算子分解（{phase}，按算子聚合 ×{n_layers} 层）")
        ap("")
        agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])
        chans: dict[str, str] = {}
        bounds: dict[str, str] = {}
        resid: dict[str, str] = {}
        rds: dict[str, float] = {}
        wrs: dict[str, float] = {}
        for r in res["rows"]:
            if r["phase"] != phase:
                continue
            a = agg[r["op"]]
            a[0] += r["time_s"]; a[1] += r["t_compute_s"]; a[2] += r["t_memory_s"]
            a[3] += r["bytes"]; a[4] += 1
            chans[r["op"]] = r.get("channel", "—")
            bounds[r["op"]] = r.get("bound", "—")
            resid[r["op"]] = r.get("resident", "—")
            rds[r["op"]] = rds.get(r["op"], 0.0) + r.get("bytes_read", 0.0)
            wrs[r["op"]] = wrs.get(r["op"], 0.0) + r.get("bytes_write", 0.0)
        total = sum(a[0] for a in agg.values()) or 1.0
        ap("| op | time(ms) | 占比 | 通道 | 供数级 | 读 | 写 | bound |")
        ap("|----|---------:|-----:|------|--------|----:|----:|-------|")
        for name, a in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            tc, tm = a[1], a[2]
            bound = bounds.get(name) or (
                "compute" if tc >= tm else ("comm" if a[1] == 0 and a[2] == 0 else "memory"))
            ch = chans.get(name, "—")
            ch_mark = {"tensor": "tensor", "vector": "**vector**", "—": "—"}.get(ch, ch)
            ap(f"| {name} | {a[0]*1e3:,.3f} | {a[0]/total*100:.1f}% | {ch_mark} | "
               f"{resid.get(name, '—')} | {rds.get(name, 0.0):,.3g} | "
               f"{wrs.get(name, 0.0):,.3g} | {bound} |")
        ap("")
        # 瓶颈占比
        n_comp = sum(1 for name, a in agg.items() if a[1] >= a[2] and a[1] > 0)
        n_mem = sum(1 for name, a in agg.items() if a[2] > a[1])
        ap(f"瓶颈分布: compute 主导 {n_comp} 类 / memory 主导 {n_mem} 类算子")
        ap("")
    # 启用算子报告（人工核对用）
    rep = res.get("op_report")
    if rep:
        ap("## 启用算子报告（核对用）")
        ap("")
        pl = rep["per_layer_enabled"]
        ap(f"- 层内算子 {len(pl)} 种（×{rep['layers']} 层，标注为启用层数）")
        for n, c in sorted(pl.items()):
            mark = f"×{c}" if c < rep["layers"] else f"全部 {c} 层"
            ap(f"    - {n}  {mark}")
        ap(f"- 全局算子 {len(rep['global_enabled'])} 种: "
           + ", ".join(rep["global_enabled"]))
        if rep["skipped"]:
            ap(f"- 跳过（本模型不适用）: " + ", ".join(rep["skipped"]))
        ap("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser("PerfModel v1")
    p.add_argument("-m", "--model", required=True)
    p.add_argument("-a", "--arch", required=True)
    p.add_argument("-c", "--config", required=True)
    p.add_argument("-o", "--output", default=None, help="可选：报告写文件")
    p.add_argument("--out", "--artifacts", dest="artifacts", default=None,
                   help="产物目录（硬件图/执行图/roofline/报告）；不给则只打印报告")
    p.add_argument("--phase", default="both",
                   choices=["both", "prefill", "decode"],
                   help="roofline 出哪些阶段（默认 both：prefill + decode 各一张）")
    args = p.parse_args()

    res = analyze(args.model, args.arch, args.config)
    report = print_report(res)
    print(report)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\n报告已写入 {args.output}", file=sys.stderr)

    # 产物：硬件图 / 执行图 / roofline / 报告
    if args.artifacts:
        from utils import build_all
        from utils.cache import dir_digest
        ops_ver = dir_digest(Path(__file__).parent / "ops")
        print("", file=sys.stderr)
        made = build_all(
            res,
            out_dir=args.artifacts,
            hw_path=args.arch,
            model_path=args.model,
            cfg_path=args.config,
            ops_module_version=ops_ver,
            report_md=report,
            phase=("prefill", "decode") if args.phase == "both" else args.phase,
            log=lambda m: print("  " + m, file=sys.stderr),
        )
        print(f"\n产物目录: {args.artifacts}", file=sys.stderr)
        for k, v in made.items():
            if isinstance(v, (list, tuple)):
                print(f"  {k:10s}", file=sys.stderr)
                for item in v:
                    print(f"             {item}", file=sys.stderr)
            else:
                print(f"  {k:10s} {v}", file=sys.stderr)


if __name__ == "__main__":
    main()
