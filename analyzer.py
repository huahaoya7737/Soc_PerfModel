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
                      memory_path, precision_scale, storage_breakdown)
from ops.compiler import (apply_weight_storage, compile_ops, estimate_params,
                          load_model_spec, load_run, model_weight_bytes,
                          op_report, resource_slowdown, summarize,
                          validate_parallel, validate_splittability)
from sharding import is_shard_op, shard_all

_tile_cache = None  # v2 tile 搜索缓存

# vector 通道算子（v2：走 vector 峰值，无 eff 因子）
_VECTOR_OPS = {
    "attn_norm", "ffn_norm", "final_norm", "kv_norm", "rmsnorm", "layernorm",
    "dsa_q_a_norm", "dsa_kv_a_norm", "mlp_act", "hc_pre_attn", "hc_post_attn",
    "hc_pre_ffn", "hc_post_ffn", "dsa_sparse_softmax", "sparse_attn_softmax",
    "attn_softmax", "glm_router", "router", "kda_o_norm",
}


# ---------------------------------------------------------------------------
# 每算子 roofline
# ---------------------------------------------------------------------------
def eval_op(op, hw: HwInfo, mat_flops: float, vec_flops: float,
            word_bytes: float = 2.0, comm_group: int | None = None,
            comm_group_ep: int | None = None) -> dict:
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
    is_comm = op.name in ("allreduce", "all2all", "all_gather", "reduce_scatter")
    if is_comm:
        from hw_model import link_level
        N = comm_group if comm_group else hw.device_count
        if op.name == "all2all":
            N = comm_group_ep if comm_group_ep else hw.device_count
        link = link_level(hw, N)
        # path：LINK 搬运 + LPDDR 中转（读出/写回）
        path = []
        if link and link.bandwidth > 0:
            path.append(("LINK", link.bandwidth, op.bytes_total,
                         link.latency + op.bytes_total / link.bandwidth))
        l3 = hw.activations_level or hw.dram
        if l3 and l3.bandwidth > 0:
            path.append((l3.name, l3.bandwidth, op.bytes_total,
                         l3.latency + op.bytes_total / l3.bandwidth))
        # 归约计算（flops > 0 时走 vector）
        t_compute = 0.0
        if op.flops > 0:
            vec_peak = vec_flops * 0.5  # vector × default eff
            t_compute = op.flops / vec_peak if vec_peak > 0 else 0.0
        # roofline：max(计算, 各搬运道)
        t_mem = max((t for _, _, _, t in path), default=0.0)
        t = (t_compute + t_mem) if STAGE_TIMING_SERIAL else max(t_compute, t_mem)
        # bound 判定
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

    # ---- v2 统一流水线：DRAM → L2 → L1 → 计算单元 ----
    # 所有算子走同一管线（GEMM 用 search_tiling，vector 用 vector_tile）
    # 管线给出总时间（含 DRAM→L2 和 L2→L1），不再 max(t_compute, t_memory)
    if op.gemm and op.flops > 0:
        global _tile_cache
        if _tile_cache is None:
            from tiling import TileCache
            _tile_cache = TileCache()
        M_g, N_g, K_g = op.gemm
        tile_result = _tile_cache.get_or_search(hw, int(M_g), int(N_g), int(K_g),
                                                word_bytes)
        if tile_result and tile_result.best:
            gemm_flops = 2.0 * M_g * N_g * K_g
            scale = op.flops / gemm_flops if gemm_flops > 0 else 1.0
            t_pipeline = tile_result.best.total_time * scale
            channel = "tensor"
            eff = tile_result.implied_eff
            bn = tile_result.best.bottleneck
            # 管线即总时间——不走 max(t_compute, t_memory)
            bound = "compute" if bn == "compute" else "memory"
            return _row(op, t_compute=t_pipeline, t_memory=0.0, bound=bound,
                        resident=f"pipeline[{tile_result.best.M_t},{tile_result.best.N_t},{tile_result.best.K_t}] {bn}",
                        time_s=t_pipeline, bw=0.0, eff=eff, channel=channel)
        else:
            channel = "tensor"
            flops_capacity = mat_flops
            eff = 1.0
            t_compute = op.flops / flops_capacity if op.flops and flops_capacity else 0.0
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
            bound = "compute" if bn == "compute" else "memory"
            return _row(op, t_compute=t_pipeline, t_memory=0.0, bound=bound,
                        resident=f"vector_pipeline {bn}",
                        time_s=t_pipeline, bw=0.0, eff=eff, channel=channel)
        else:
            flops_capacity = mat_flops
            eff = 1.0
            t_compute = op.flops / flops_capacity if op.flops and flops_capacity else 0.0

    # 访存侧：总流量 = 读入 + 写回（真实端到端：数据读到片上、算完写回 DRAM）
    traffic = op.bytes_total + op.bytes_write

    # 数据本地性（elementwise）：输入由本卡上一环节产出（无需其他 core
    # 供数）→ 激活走 L1；其余（跨卡依赖 / LPDDR 驻留）→ L3
    path = memory_path(hw, traffic, bytes_weights=op.bytes_weights,
                       elementwise=is_shard_op(op.name))
    # 逐级耗时取最大者（流水线口径：最慢那一级决定）
    t_memory = max((t for _n, _b, _lt, t in path), default=0.0)
    # 供数级/生效带宽：从 path 推导（L3 时显示介质名）
    l3_media = [n for n, _b, _lt, _t in path if n.startswith("L3")]
    if l3_media:
        resident = "+".join(dict.fromkeys(
            (n.split(":", 1)[1] if ":" in n else n).upper() for n in l3_media))
    elif path:
        resident = path[0][0]
    else:
        resident = "—"
    bw = max(path, key=lambda e: e[3])[1] if path else 0.0

    # 计时口径：串行（搬完再算）或重叠（双缓冲）
    if STAGE_TIMING_SERIAL:
        time_s = t_compute + t_memory
    else:
        time_s = max(t_compute, t_memory)
    bound = "compute" if t_compute >= t_memory else "memory"
    return _row(op, t_compute, t_memory, bound, resident, time_s, bw, eff, channel, path)


def _row(op, t_compute, t_memory, bound, resident, time_s, bw, eff=1.0,
         channel="tensor", path=()) -> dict:
    return {
        "op": op.name, "phase": op.phase, "layer": op.layer,
        "flops": op.flops, "bytes": op.bytes_total + op.bytes_write,
        "bytes_read": op.bytes_total, "bytes_write": op.bytes_write,
        "t_compute_s": t_compute, "t_memory_s": t_memory,
        "bound": bound, "resident": resident, "time_s": time_s,
        "bw": bw, "eff": eff, "gemm": op.gemm, "channel": channel,
        "path": path, "note": op.note,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def analyze(model_path, hw_path, cfg_path) -> dict:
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
    rows = [eval_op(op, hw, ps["matrix_flops"], ps["vector_flops"],
                   word_bytes=W, comm_group=run.tp,
                   comm_group_ep=max(run.ep, 1)) for op in ops]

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

    # 保存 tile 搜索结果（v2 产物）
    if _tile_cache is not None and _tile_cache._mem:
        tile_dir = Path("artifacts/tile")
        tile_dir.mkdir(parents=True, exist_ok=True)
        _tile_cache.save(str(tile_dir / f"{spec.name}_tile.json"))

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
    if hw.tensor_eff:
        ap("- 效率因子: " + " / ".join(f"{k} {v:.2f}" for k, v in hw.tensor_eff.items()))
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
    from hw_model import STAGE_IGNORE_L2, STAGE_IGNORE_L3_CACHE
    shielded = [x for x, on in (("L2", STAGE_IGNORE_L2),
                                 ("L3 cache (with_cache)", STAGE_IGNORE_L3_CACHE)) if on]
    if shielded:
        ap(f"- 本阶段屏蔽（hw_model 开关，config 完整保留）: {', '.join(shielded)}")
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
        t_comm = sum(r["time_s"] for r in rs if r["bound"] == "comm")
        # 计算段赢的行（含通信行排除后 max(t_comp, t_mem) = t_comp）
        t_comp = sum(min(r["time_s"], r["t_compute_s"]) for r in rs
                     if r["bound"] != "comm")
        # 访存段赢的行：t_op - t_comp（每行超出计算的部分）
        t_mem = sum(max(0.0, r["time_s"] - r["t_compute_s"]) for r in rs
                    if r["bound"] != "comm")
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
        ap("## GEMM 判定（K ≥ %d 且 wave ≥ %g → 大 GEMM）"
           % (hw.gemm_min_k, hw.gemm_min_waves))
        ap("")
        ap(f"- wave = ceil(M/{hw.tensor_size[0]}) × ceil(N/{hw.tensor_size[1]}) ÷ {hw.npu_core_count} 核"
           f"（阵列块 = tensor core 一次 pass 的输出）")
        ap("- K ≥ %d = 数据复用下限；wave ≥ %g = 流水填满（用户定义）"
           % (hw.gemm_min_k, hw.gemm_min_waves))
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
    # --- 数据通路（按路径汇总，供核对）---
    path_agg: dict[tuple, dict] = {}
    phase_rows = [r for r in res["rows"] if r["phase"] == "prefill"
                  and r["bound"] != "comm"]          # 通信不走存储层级，单列
    p_total = sum(r["time_s"] for r in
                  [x for x in res["rows"] if x["phase"] == "prefill"]) or 1.0
    for r in phase_rows:
        seq = tuple(dict.fromkeys(              # HBF+LPDDR 双介质去重
            "DRAM" if n.startswith("L3") else n
            for n, _b, _lt, _t in r.get("path", []))) or ("L1",)
        k = (seq, r["channel"])
        e = path_agg.setdefault(k, {"t": 0.0, "rd": 0.0, "wr": 0.0, "ops": set(),
                                    "bw": {}})
        e["t"] += r["time_s"]
        e["rd"] += r.get("bytes_read", 0.0)
        e["wr"] += r.get("bytes_write", 0.0)
        e["bw"][r["bound"]] = e["bw"].get(r["bound"], 0.0) + r["time_s"]
        e["ops"].add(r["op"])
    if path_agg:
        ap("## 数据通路（prefill，按路径去重）")
        ap("")
        ap("数据从 L3（按角色分流：权重→HBF，激活/KV→LPDDR）直达 L1 → 计算单元，"
           "结果写回。按「存储序列 + 计算单元」去重；瓶颈是结果，在构成列标出。")
        ap("")
        ap("| 路径 | 计算单元 | 占比 | 瓶颈构成 | 读 | 写 | 算子 |")
        ap("|------|---------|-----:|---------|----:|----:|------|")
        for (seq, ch), e in sorted(path_agg.items(), key=lambda kv: -kv[1]["t"]):
            pth = " → ".join(list(seq) + ["计算"])
            names = ", ".join(sorted(e["ops"])[:5])
            if len(e["ops"]) > 5:
                names += f" 等 {len(e['ops'])} 个"
            gt = e["t"] or 1.0
            mixed = " / ".join(
                f"{BOUND_CN.get(bk, bk)} {bt / gt * 100:.0f}%"
                for bk, bt in sorted(e["bw"].items(), key=lambda kv: -kv[1])
                if bt / gt >= 0.01)
            ap(f"| {pth} | {ch} | {e['t'] / p_total * 100:.1f}% | {mixed} | "
               f"{e['rd']:,.3g} | {e['wr']:,.3g} | {names} |")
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
