"""单屏终端视图（Rich）。支持持续刷新（Live）和单次快照渲染（便于测试与查看）。"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import handoff as handoff_mod
from .models import gib_str
from .schedule import fmt


def _fmt_ts(ts: Optional[float], tz) -> str:
    if ts is None:
        return "未知"
    return datetime.fromtimestamp(ts, tz).strftime("%H:%M:%S")


def _fmt_iso_hms(raw: Optional[str], tz) -> str:
    if not raw:
        return "未知"
    s = str(raw).strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).astimezone(tz).strftime("%H:%M:%S")
    except Exception:
        return s[11:19] if len(s) >= 19 else s


def _short_log_name(path_s: Optional[str]) -> str:
    if not path_s:
        return ""
    s = str(path_s).strip()
    if len(s) <= 32:
        return s
    return s.replace("\\", "/").rsplit("/", 1)[-1]


def _container_state_label(s, launchable: bool = False) -> tuple[str, str]:
    """返回 (展示文字, rich 样式)。"""
    if s is None:
        return "采样中", ""
    t_running = bool(getattr(s, "train_pids", None)) or bool(getattr(s, "in_flight_jobs", None)) or s.work_state == "训练运行中"
    q_halt = getattr(s, "queue_halt_reason", None)
    w_alive = bool(getattr(s, "worker_alive", False)) or s.work_state == "队列等待中"
    w_tag = ""
    if getattr(s, "worker_kind", "") == "mogb_race":
        w_tag = f"[竞跑{s.worker_id or '?'}]"
    elif getattr(s, "worker_kind", "") == "shard":
        w_tag = f"[分片{s.worker_id or '?'}]"
    elif getattr(s, "worker_kind", "") == "queue":
        w_tag = "[队列]"
    if getattr(s, "handoff_waiting", False):
        return f"{w_tag}等待交接", "bold yellow"
    if t_running:
        if q_halt:
            return f"{w_tag}收尾中，暂停新派发", "bold yellow"
        return f"{w_tag}训练运行中", "bold green"
    if w_alive:
        if q_halt:
            return f"{w_tag}队列存活，已暂停新派发", "bold yellow"
        if launchable:
            return f"{w_tag}队列存活，当前无训练，待派发", "cyan"
        return f"{w_tag}队列存活，当前无训练，等显存", "cyan"
    return "无队列", ""


def build_view(snap: dict):
    now: datetime = snap["now"]
    tz = now.tzinfo
    mode_str = "定时申请" if snap["apply"] else "只看卡"
    sp = snap.get("shard_plan")
    sharded = bool(sp is not None and getattr(sp, "valid", False))
    mogb_race_on = bool(snap.get("mogb_race_enabled"))
    if snap.get("unknown_schema_readonly"):
        mode_badge = "只读显示（未知契约版本 · 保留取件）"
    elif mogb_race_on:
        mode_badge = "MOGB 双卡竞跑（只读监控 + 本机收件 · 零护航）"
    else:
        mode_badge = f"{mode_str} · {'双卡分片' if sharded else '单队列'}"
    win = snap["window"]
    if win is None:
        win_str = "无有效窗口（已结束）"
    else:
        win_str = f"{fmt(win.start)} ~ {fmt(win.end) if win.end else '不限'} ({'窗口内' if snap['in_window'] else '未到点'})"

    # 1. 顶部概览（明确区分监控端申请状态与容器端训练状态、状态格式版本与契约版本）
    hdr = Table.grid(padding=(0, 2))
    hdr.add_column(style="bold cyan")
    hdr.add_column()
    hdr.add_column(style="bold cyan")
    hdr.add_column()
    hdr.add_row("任务 / 模式", f"{snap['task']} / {mode_badge}", "当前时间", fmt(now))
    if not mogb_race_on:
        hdr.add_row("工作窗口", win_str, "下次平台检查", fmt(snap["next_platform"]))

    # 监控端申请状态 vs 容器端训练状态分开呈现；平台 CPU 配额满单列为“新申请受限”
    quota_restr = snap.get("quota_restricted_reason")
    if snap.get("dispatch_halted"):
        monitor_apply_txt = f"[严重告警-监控申请已暂停] {snap['phase']}"
    elif quota_restr:
        monitor_apply_txt = f"新申请受限（{quota_restr}）"
    else:
        monitor_apply_txt = f"正常（{snap['phase']}）"
    samples = snap.get("samples", {})
    cards = snap["cards"]
    launchable_by_inst: dict[str, bool] = {}
    for rw in cards.values():
        rv = rw.verdict
        rr = rw.reading
        is_l = bool(rv and rv.ok is True and not getattr(rv, "shield_pending_release", False) and int(getattr(rr, "shield_mib", 0) or 0) == 0)
        for iname in rw.instances:
            launchable_by_inst[iname] = is_l
    c_parts_summary = []
    for iname, s in sorted(samples.items()):
        st_lbl, _ = _container_state_label(s, launchable=launchable_by_inst.get(iname, False))
        c_parts_summary.append(f"{iname}:{st_lbl}")
    container_train_txt = "；".join(c_parts_summary) if c_parts_summary else (snap["resume"].get("phase") or "等待采样")
    hdr.add_row("监控端申请状态", monitor_apply_txt, "容器端训练状态", container_train_txt)
    if quota_restr and not mogb_race_on:
        hdr.add_row("新申请受限", quota_restr, "说明", "平台配额满仅限制新开实例，不影响现有容器内队列运行")

    swap_str = "—"
    if snap["apply"] and snap.get("on_bad_card") == "swap":
        swap_str = f"窗 {snap.get('swaps_used', 0)}/{snap.get('swaps_max', 0)}"
        if snap.get("swaps_1h_max"):
            swap_str += f" · 时 {snap.get('swaps_1h', 0)}/{snap['swaps_1h_max']}"
        if snap.get("swaps_24h_max"):
            swap_str += f" · 日 {snap.get('swaps_24h', 0)}/{snap['swaps_24h_max']}"
        if snap.get("sticky_streak", 0) >= 2 and snap.get("sticky_uuid"):
            swap_str += f"（连续 {snap['sticky_streak']} 次同卡 {snap['sticky_uuid'][:12]}…）"
    if not mogb_race_on:
        hdr.add_row(
            "采样频率",
            f"容器显存每 {snap.get('sample_s', 5)}s / 平台每 {snap.get('poll_s', 30)}s / 容器CSV每 60s",
            "换卡配额",
            swap_str,
        )

    pre = snap["pre"]
    if not mogb_race_on:
        if pre is None:
            hdr.add_row("平台申请前可见", "尚未读取", "配额状态", "未知")
        else:
            lvl_map = {
                "per_card": "逐卡显存可见",
                "count_only": "仅卡数/配额可见（申请前显存未知、进程未知）",
                "quota_only": "仅配额可见（申请前显存未知、逐卡未知）",
                "unknown": "未知",
            }
            q_parts = [f"{k}: {u}/{l}" for k, (u, l) in pre.quotas.items()]
            c_parts = [f"{k}: {v}" for k, v in pre.free_counts.items()]
            quota_txt = "；".join(q_parts + c_parts) if (q_parts or c_parts) else "无配额数据"
            hdr.add_row("平台申请前可见", lvl_map.get(pre.level, pre.level), "配额与池状态", quota_txt)
    elif pre is not None:
        q_parts = [f"{k}:{u}/{l}" for k, (u, l) in pre.quotas.items()]
        c_parts = [f"{k}:{v}" for k, v in pre.free_counts.items()]
        quota_txt = "；".join(q_parts + c_parts) if (q_parts or c_parts) else "—"
        hdr.add_row("配额与池状态", quota_txt, "下次平台检查", fmt(snap["next_platform"]))

    ps = snap["peaks"]
    if ps is not None:
        if not ps.readable:
            peaks_txt = f"待复核：测峰状态未知（{ps.error or '结果目录不可读'}）"
        else:
            p_items = [f"{m}={v / (1024**3):.2f}GiB" for m, v in sorted(ps.pilot_peaks.items())]
            wave_total = getattr(ps, "wave_total", 0) or (len(ps.pending) if ps.pending is not None else 0)
            wave_done_set = getattr(ps, "wave_completed_ids", None)
            if wave_total > 0:
                if wave_done_set is None:
                    wave_done_set = ps.completed_ids & {j.id for j in ps.pending}
                w_done = len(wave_done_set)
                w_rem = max(0, wave_total - w_done)
                e5_done = {m: sum(1 for j in ps.pending if j.method == m and j.id in wave_done_set) for m in ("ADB", "DA-ADB", "MOGB")}
                e5_txt = f"E5(ADB {e5_done['ADB']}, DA-ADB {e5_done['DA-ADB']}, MOGB {e5_done['MOGB']})"
                scanned = getattr(ps, "scanned_total", 0) or len(ps.completed_ids)
                hist_note = f"；历史回执 {scanned} 份" if scanned != w_done else ""
                peaks_txt = f"本波 {w_done}/{wave_total}（剩 {w_rem} 场；{e5_txt}{hist_note}；首场：{', '.join(p_items) if p_items else '待测'}）"
            else:
                peaks_txt = f"可读（已完成 {len(ps.completed_ids)} 份；首场实测：{', '.join(p_items) if p_items else '尚无首场峰值'}）"
        hdr.add_row("本波进度与测峰", peaks_txt, "数据来源", ps.source or "—")

    pub = snap.get("mogb_publication")
    if isinstance(pub, dict):
        pub_txt = (
            f"训练完成 {pub.get('trained_status', '0/45')} | "
            f"已取回: {pub.get('received_status', '待取回')} | "
            f"远端已确认: {pub.get('remote_status', '未发布')}"
        )
        inbox_txt = pub.get("inbox_dir") or "—"
        hdr.add_row("MOGB 交付三态", pub_txt, "本机收件箱(支持手工)", inbox_txt)

    fw = snap.get("mogb_focus_watch")
    if isinstance(fw, dict):
        f_role = fw.get("focus_role")
        if f_role:
            gap_v = fw.get("gap_mib")
            gap_lbl = "已达启动门槛" if fw.get("threshold_met") else (f"差 {gap_v:,} MiB" if gap_v is not None else "待计算")
            cad_lbl = f"加密 {fw.get('sample_interval_s', 2):g}s（门槛下4GiB内）" if fw.get("within_4gib") else f"观察 {fw.get('sample_interval_s', 5):g}s"
            fw_txt = (
                f"盯守卡 {f_role}（空闲 {fw.get('focus_free_mib')} MiB / 预算 {fw.get('focus_budget_mib')} MiB）"
                f" | 候选 {fw.get('candidate_run_id') or '—'} | {gap_lbl}"
            )
            hdr.add_row("单卡焦点盯守", fw_txt, "采样节奏", f"{cad_lbl} / 非焦点 {fw.get('non_focus_sample_interval_s', 15):g}s")
        else:
            hdr.add_row("单卡焦点盯守", fw.get("reason") or "当前无空闲候选卡", "采样节奏", "正常巡检")

    lc_info = snap.get("mogb_large_card")
    if isinstance(lc_info, dict):
        hunt = lc_info.get("hunt") or {}
        rep = lc_info.get("candidate_report") or {}
        if rep:
            lc_txt = (
                f"实例 {rep.get('instance_name')} | UUID {rep.get('gpu_uuid') or '?'} | "
                f"空闲 {rep.get('free_mib')} MiB / 预算 {rep.get('budget_mib')} MiB | "
                f"{rep.get('handoff_status', '')}（核验 {rep.get('verified_at', '')}）"
            )
        elif hunt:
            lc_txt = hunt.get("reason") or f"状态 {hunt.get('status')}（余大设置 {hunt.get('large_remaining_total', '?')} 场）"
        else:
            lc_txt = "待低峰检查（OOS 50%/75%、SO 75%，规划区间 47–67 GiB）"
        hdr.add_row("大设置低峰整卡", lc_txt, "低峰窗 / 规划区间", f"{hunt.get('low_peak_window', '00:00-08:00')} · 47–67 GiB(+4GiB余量)")

    c_ver = snap.get("contract_schema_version")
    st_ver = snap.get("status_schema_version", 2)
    ver_txt = f"状态格式 v{st_ver} / 训练契约 {f'v{c_ver}' if c_ver is not None else '未读'}"
    if sp is not None:
        ver_txt += f" · {sp.summary()}"
    if snap.get("sync_summary") or sp is not None:
        drift_txt = "严重告警（监控申请暂停）" if snap.get("dispatch_halted") else ("一致 / 监控中")
        ops_ts = _fmt_ts(snap.get("last_ops_status_ts"), tz) if snap.get("last_ops_status_ts") else "待写入"
        rcpt_ts = _fmt_ts(getattr(ps, "read_at", None), tz) if (ps is not None and getattr(ps, "read_at", None)) else "未知"
        hdr.add_row("契约与分片版本", f"{ver_txt}（{snap.get('sync_summary') or '—'}）", "漂移 / 时间戳", f"{drift_txt} · status@{ops_ts} · 回执@{rcpt_ts}")

    # 2. 物理卡表（MOGB 竞跑模式使用紧凑 6 列减少换行，确保整屏同时显示下方交接时间线与最近事件）
    if mogb_race_on:
        card_tbl = Table(title="物理卡视图（MOGB 双卡竞跑 · 四态：等待显存 / 已认领复核 / 实际训练 / 已归档）", expand=True, show_lines=False)
        for col, ratio in (
            ("卡 / 实例 / 时间", 2),
            ("显存 / 预算 / 外部", 3),
            ("最近完成 / 候选", 3),
            ("Worker / 训练(PID)", 3),
            ("四态判断与等待/缺口", 5),
        ):
            card_tbl.add_column(col, overflow="fold", ratio=ratio)
    else:
        card_tbl = Table(title="物理卡视图（分片映射 · 三类显存与采样时间 · 最近完成 / 当前训练与PID / 下一候选 / 等待原因）", expand=True, show_lines=False)
        for col in ("分片 / 关联实例", "采样 / 回执时间", "UUID / 型号", "显存（实测 / 护航 / 预计）", "预算 B / 外部进程", "最近完成 / 下一候选", "当前训练(PID) / 队列状态", "判断与等待原因"):
            card_tbl.add_column(col, overflow="fold")

    if not cards:
        unknown_reason = "申请前显存未知（需进入已分配实例后通过 nvidia-smi 检测）" if (pre and pre.level in ("quota_only", "count_only")) else "暂无已分配卡或候选卡读数"
        if mogb_race_on:
            card_tbl.add_row("—", "未知", "—", "—", unknown_reason)
        else:
            card_tbl.add_row("—", "—", "未知", "未知 / 未知", "未知", "—", "—", unknown_reason)
    else:
        receipt_ts_str = _fmt_ts(getattr(ps, "read_at", None), tz) if (ps is not None and getattr(ps, "read_at", None)) else "未知"
        sorted_rows = sorted(
            cards.values(),
            key=lambda rw: (getattr(rw, "shard_id", None) or "ZZ", rw.reading.uuid or ""),
        )
        for row in sorted_rows:
            r = row.reading
            v = row.verdict
            sid = getattr(row, "shard_id", None) or (v.shard_id if v else None)
            inst_txt = ", ".join(sorted(row.instances)) if row.instances else "（未分配）"
            shard_inst = f"分片 {sid}\n{inst_txt}" if sid else f"{'未映射分片' if sharded else '单队列'}\n{inst_txt}"

            r_meta = getattr(row, "race_meta", None)
            race_mode = isinstance(r_meta, dict) and r_meta.get("mode") == "mogb_race"
            vram_ts_str = _fmt_ts(getattr(r, "vram_sampled_at", None) or r.sampled_at, tz)
            proc_ts_str = _fmt_ts(getattr(r, "proc_sampled_at", None), tz)
            ts_txt = f"显存: {vram_ts_str}\n进程: {proc_ts_str}\n回执: {receipt_ts_str}"
            if race_mode and r_meta.get("worker_updated_at"):
                ts_txt += f"\nworker: {_fmt_iso_hms(r_meta['worker_updated_at'], tz)}"

            shield_m = int(getattr(r, "shield_mib", 0) or 0)
            proj_m = r.projected_free_mib()
            if race_mode and shield_m == 0:
                mem_txt = (
                    f"实测空闲: {r.free_mib if r.free_mib is not None else '未知'} MiB ({gib_str(r.free_mib)} / {gib_str(r.total_mib)})\n"
                    f"护航: 0 MiB（竞跑禁护航）"
                )
            else:
                mem_txt = (
                    f"实测空闲:\n{r.free_mib if r.free_mib is not None else '未知'} / {r.total_mib if r.total_mib is not None else '未知'} MiB "
                    f"({gib_str(r.free_mib)} / {gib_str(r.total_mib)})\n"
                    f"护航实占: {shield_m} MiB" + ("（竞跑禁护航）" if race_mode else "") + "\n"
                    f"释放后预计 {proj_m if proj_m is not None else '未知'} MiB"
                )
            b_mib = v.budget_mib if (v and v.budget_mib is not None) else None
            b_floor = getattr(v, "budget_floor_mib", None) if v else None
            if b_mib is not None:
                floor_lbl = f"下限 ≥{b_floor:,} MiB" if b_floor is not None else "已测无26G下限"
                budget_txt = f"预算 B: {b_mib} MiB ({gib_str(b_mib)})\n{floor_lbl}"
                if getattr(r, "ours_used_mib", 0) > 0:
                    budget_txt += f"\n[含本队实占 {r.ours_used_mib} MiB]"
                if r.budget_limit_gib is not None:
                    budget_txt += f"\n[上限 {r.budget_limit_gib:g} GiB]"
            else:
                budget_txt = "预算 B: 待复核"
            if r.procs is None or r.procs_trusted is False:
                proc_txt = "外部进程: 待复核" + (f" ({r.procs}?)" if r.procs is not None else "")
            else:
                proc_txt = f"外部进程: {r.procs}"
            budget_proc_txt = f"{budget_txt}\n{proc_txt}"

            uuid_model = f"{r.uuid or '未知'}\n{r.model or ''}".strip()

            # 最近完成（来自共享盘去重回执；竞跑模式按实际执行卡 gpu_uuid 过滤）与下一候选 run
            allowed_ids = None
            if (not race_mode) and sharded and sid and sp is not None and sid in sp.shards:
                allowed_ids = sp.shards[sid].run_ids
            last_comp = (
                ps.last_completed_run(allowed_ids=allowed_ids, executor_gpu_uuid=(r.uuid if race_mode else None))
                if (ps is not None and ps.readable and hasattr(ps, "last_completed_run"))
                else None
            )
            if last_comp is None and race_mode and ps is not None and ps.readable and hasattr(ps, "last_completed_run"):
                last_comp = ps.last_completed_run()
            if last_comp:
                lc_ts = f" ({_fmt_ts(last_comp['completed_at'], tz)})" if last_comp.get("completed_at") else ""
                last_comp_line = f"最近完成: {last_comp['id']}{lc_ts}"
            else:
                last_comp_line = "最近完成: 无"
            if v is not None and v.job_id:
                cand_line = f"下一候选: {v.job_id}\n{v.gate}"
            elif v is not None and v.gate:
                cand_line = f"下一候选: {v.gate}"
            else:
                cand_line = "下一候选: —"
            run_cand_txt = f"{last_comp_line}\n{cand_line}"

            # 当前训练（含 PID）与 worker 存活 / 训练子进程活跃 / 暂停派发 分别展示
            samp = getattr(row, "sample", None)
            if samp is None and row.instances:
                for iname in sorted(row.instances):
                    if iname in samples:
                        samp = samples[iname]
                        break
            pend_rel = bool(v and (getattr(v, "shield_pending_release", False) or (v.ok is True and shield_m > 0)))
            launchable = bool(v and v.ok is True and not pend_rel and shield_m == 0)
            review_req = bool(v is None or v.ok is None or getattr(v, "review_required", False))

            run_parts = []
            if samp is not None:
                if_jobs = list(getattr(samp, "in_flight_jobs", []) or [])
                rm = list(getattr(samp, "running_methods", []) or [])
                t_pids = list(getattr(samp, "train_pids", []) or [])
                if if_jobs:
                    j_labels = []
                    for jb in if_jobs:
                        jm = jb.get("method") or "?"
                        jid = jb.get("id") or ""
                        jpid = jb.get("pid")
                        js = jb.get("shard")
                        pid_s = f" PID={jpid}" if jpid is not None else ""
                        j_labels.append(f"{jm}({jid}{pid_s}" + (f"·分片{js}" if js else "") + ")")
                    run_parts.append("当前训练: " + "; ".join(j_labels))
                elif rm:
                    pid_s = f" (PID {','.join(str(x) for x in t_pids)})" if t_pids else ""
                    run_parts.append("当前训练: " + ", ".join(rm) + pid_s)
                else:
                    run_parts.append("当前训练: 无")

                w_alive = bool(getattr(samp, "worker_alive", False)) or samp.work_state == "队列等待中"
                t_act = bool(t_pids) or bool(if_jobs) or samp.work_state == "训练运行中"
                q_halt = getattr(samp, "queue_halt_reason", None)
                q_disp = getattr(samp, "queue_dispatching", None)
                h_wait = bool(getattr(samp, "handoff_waiting", False))
                l_info = (snap.get("shard_launchers") or {}).get(sid) if sid else None
                exp_ws = l_info.get("worker_script_name") if isinstance(l_info, dict) else None

                w_lbl = "存活" if w_alive else "未运行"
                t_lbl = f"活跃(PID {','.join(str(x) for x in t_pids)})" if (t_act and t_pids) else ("活跃" if t_act else "无")
                if q_halt:
                    p_lbl = f"是（{q_halt}）"
                elif q_disp is False and not h_wait:
                    p_lbl = "是"
                else:
                    p_lbl = "否"
                run_parts.append(f"worker: {w_lbl} | 训练子进程: {t_lbl} | 暂停派发: {p_lbl}")

                if h_wait:
                    run_parts.append(f"状态: 等待交接（等待旧队列释放锁 → {exp_ws or '新 worker'}）")
                elif q_halt:
                    prefix_s = "收尾中，暂停新派发" if t_act else "队列存活，已暂停新派发"
                    run_parts.append(f"状态: {prefix_s}")
                elif t_act:
                    run_parts.append("状态: 训练运行中")
                elif w_alive:
                    run_parts.append("状态: 队列存活，当前无训练，待派发" if launchable else "状态: 队列存活，当前无训练，等显存")
                else:
                    run_parts.append("状态: 无队列")
                if getattr(samp, "worker_log", None):
                    run_parts.append(f"日志: {_short_log_name(samp.worker_log) if race_mode else samp.worker_log}")
                h_ids = list(l_info.get("held_run_ids") or []) if isinstance(l_info, dict) else []
                if h_ids and not race_mode:
                    run_parts.append(f"隔离: {', '.join(h_ids)}")
            else:
                run_parts.append("—")
            run_txt = "\n".join(run_parts)

            if race_mode:
                w_st_code = r_meta.get("worker_state")
                stage_c = r_meta.get("stage")
                stage_zh = str(r_meta.get("stage_zh") or r_meta.get("worker_state_zh") or "待复核")
                if r_meta.get("halted") or w_st_code == "halted" or stage_c == "halted":
                    verdict_txt = Text(f"[共享队列已暂停] {v.reason}", style="bold red")
                elif review_req or r_meta.get("worker_stale") or stage_c == "stale":
                    verdict_txt = Text(v.reason, style="yellow")
                elif stage_c == "training":
                    verdict_txt = Text(f"[实际训练] {v.reason}", style="bold green")
                elif stage_c == "archived" or w_st_code == "complete":
                    verdict_txt = Text(f"[已归档] {v.reason}", style="bold cyan")
                elif stage_c == "claimed_rechecking" or w_st_code in ("claimed_rechecking_vram", "waiting_for_owner", "waiting_for_owner_or_backoff", "scanning"):
                    verdict_txt = Text(f"[{stage_zh}] {v.reason}", style="bold yellow")
                else:
                    verdict_txt = Text(f"[{stage_zh}] {v.reason}", style="bold red")
            elif review_req:
                r_msg = v.reason if (v and v.reason) else "待复核"
                if not r_msg.startswith("待复核"):
                    r_msg = f"待复核：{r_msg}"
                verdict_txt = Text(r_msg, style="yellow")
            elif pend_rel:
                verdict_txt = Text(f"待释放护航并复核：释放护航后预计达标，须先释放护航并重新采样后再确认（{v.reason}）", style="bold yellow")
            elif launchable:
                verdict_txt = Text(f"可启动（显存达标）：{v.reason}", style="bold green")
            else:
                verdict_txt = Text(f"等待显存：{v.reason}", style="bold red")

            if mogb_race_on:
                uuid_short = (r.uuid[:18] + "…") if (r.uuid and len(r.uuid) > 19) else (r.uuid or "未知")
                wk_hms = _fmt_iso_hms(r_meta["worker_updated_at"], tz) if (race_mode and r_meta.get("worker_updated_at")) else "—"
                col_card = f"卡 {sid or '?'} ({inst_txt})\n{uuid_short}\n采:{vram_ts_str} 心跳:{wk_hms}"
                sh_allowed = bool(race_mode and r_meta.get("shield_allowed"))
                if sh_allowed:
                    sh_lbl = f"护航:{shield_m} MiB(柔性锁)" if shield_m > 0 else "护航:0(柔性观察)"
                else:
                    sh_lbl = f"护航:{shield_m}(竞跑禁护航)"
                col_mem = f"空闲:{r.free_mib if r.free_mib is not None else '?'} MiB ({gib_str(r.free_mib)})\n{budget_txt.replace(chr(10), ' · ')}\n{sh_lbl} | {proc_txt}"
                col_cand = f"近完:{last_comp['id'] if last_comp else '无'}\n候选:{v.job_id if (v and v.job_id) else '—'}"
                if v and v.estimate_mib:
                    col_cand += f"\n估值:{v.estimate_mib:,}+4G={v.job_need_mib or '?'} MiB"
                card_tbl.add_row(col_card, col_mem, col_cand, run_txt, verdict_txt)
            else:
                card_tbl.add_row(
                    shard_inst,
                    ts_txt,
                    uuid_model,
                    mem_txt,
                    budget_proc_txt,
                    run_cand_txt,
                    run_txt,
                    verdict_txt,
                )

    # 3. 申请与实例跟踪表（按实例展示 worker、训练状态与日志路径）
    req_tbl = Table(title="平台申请与本账号实例状态（按实例识别 worker、训练子进程与日志）", expand=True)
    for col in ("名称", "来源/分片", "状态", "容器 worker / 状态 / 余时", "日志路径", "物理卡UUID"):
        req_tbl.add_column(col, overflow="fold")
    reqs = snap["requests"]
    tracked_names = {t.name for t in reqs} | {t.name for t in snap["closed"]}
    plat_by_name = {p.name: p for p in snap.get("plat_reqs", [])}
    extra_plat = [p for p in snap.get("plat_reqs", []) if p.name not in tracked_names]
    inst_res = snap.get("instance_resume", {})
    if not reqs and not snap["closed"] and not extra_plat:
        req_tbl.add_row("—", "—", "无活动申请或运行中实例", "—", "—", "—")
    else:
        for t in reqs:
            style = "bold green" if t.state in ("显存达标", "可运行") else ("yellow" if "等待" in t.state or "对账" in t.state else "cyan")
            s = samples.get(t.name)
            p_info = plat_by_name.get(t.name)
            ws, ws_style = _container_state_label(s, launchable=launchable_by_inst.get(t.name, False))
            rt = f" / 余{p_info.remain_time}" if (p_info and p_info.remain_time) else ""
            sid = sp.shard_id_for_gpu(t.card_uuid) if (sharded and t.card_uuid) else None
            log_p = (s.worker_log if s and s.worker_log else None) or (inst_res.get(t.name) or {}).get("log") or "—"
            req_tbl.add_row(
                t.name,
                f"{t.window_id}" + (f" / 分片{sid}" if sid else ""),
                Text(t.state, style=style),
                Text(f"{ws}{rt}", style=ws_style),
                log_p,
                t.card_uuid or "待检测",
            )
        for p in extra_plat:
            s = samples.get(p.name)
            cuuid = (s.visible_uuids[0] if (s and s.visible_uuids) else "采样中/未知")
            ws, ws_style = _container_state_label(s, launchable=launchable_by_inst.get(p.name, False))
            rt = f" / 余{p.remain_time}" if p.remain_time else ""
            sid = sp.shard_id_for_gpu(cuuid) if (sharded and cuuid.startswith("GPU-")) else None
            log_p = (s.worker_log if s and s.worker_log else None) or (inst_res.get(p.name) or {}).get("log") or "—"
            req_tbl.add_row(
                p.name,
                f"已有实例（只读）" + (f" / 分片{sid}" if sid else ""),
                f"{p.platform_status}（{p.state.value}）",
                Text(f"{ws}{rt}", style=ws_style),
                log_p,
                cuuid,
            )
        for t in snap["closed"]:
            req_tbl.add_row(t.name, t.window_id, f"{t.state}（{t.close_reason}）", "—", "—", t.card_uuid or "—")

    # MOGB 竞跑且无在途新申请时，物理卡表已完整覆盖 A/B 双卡，省略冗余实例与历史已释放表，让下方阻塞/交接时间线/最近事件一屏可见
    parts = [Panel(hdr, title="AIStation A800 显存监控与双卡分片调度（AGW v2）", border_style="cyan"), card_tbl]
    if (not mogb_race_on) or reqs:
        parts.append(req_tbl)

    # 4. 阻塞与告警面板
    if snap["blockers"]:
        b_lines = "\n".join(f"• {v}" for v in snap["blockers"].values())
        parts.append(Panel(b_lines, title="当前阻塞 / 严重告警", border_style="yellow"))

    # 5. 续跑与分片衔接面板（MOGB 竞跑模式单行精简）
    if inst_res and not mogb_race_on:
        lines = []
        for iname, info in sorted(inst_res.items()):
            lines.append(f"• {iname} | 阶段：{info.get('phase', '—')} | 说明：{info.get('detail', '')}" + (f" | 日志：{info['log']}" if info.get("log") else ""))
        parts.append(Panel("\n".join(lines), title="NDOS 分片/实例衔接", border_style="magenta"))
    elif not mogb_race_on:
        rsd = snap["resume"]
        if rsd.get("phase") and rsd.get("phase") != "未启用":
            r_txt = f"阶段：{rsd.get('phase')} | 实例：{rsd.get('instance', '—')} | 说明：{rsd.get('detail', '')}"
            if rsd.get("log"):
                r_txt += f"\n队列日志：{rsd['log']}（容器每 60s 写入 reports/gpu_monitor.csv）"
            parts.append(Panel(r_txt, title="NDOS 续跑衔接", border_style="magenta"))

    # 5.5 分片 A（MOGB）连续交接时间线诊断面板
    ht_eps = list(snap.get("handoff_timeline") or [])
    if ht_eps:
        ht_sum = handoff_mod.summarize_timeline(ht_eps)
        ht_tbl = Table(
            title=f"MOGB 交接时间线（{ht_sum['conclusion']}）",
            expand=True,
            show_lines=False,
        )
        for col in ("上场退出 → 下场启动", "退出前/后实测空闲", "护航峰值/释放/复核", "首次达标 / 启动 / 首占", "OOM", "诊断结论"):
            ht_tbl.add_column(col, overflow="fold")
        for ep_raw in ht_eps[-5:]:
            ep = handoff_mod.classify_episode(ep_raw)
            p_txt = f"{ep.get('prev_run_id') or '?'} @{_fmt_ts(ep.get('prev_exit_at'), tz)}\n→ {ep.get('next_run_id') or '未启动'} @{_fmt_ts(ep.get('next_spawn_at'), tz)}"
            need_lbl = f"{ep.get('need_mib')} MiB" if ep.get("need_mib") is not None else "未知"
            f_txt = f"{ep.get('free_before_exit_mib') if ep.get('free_before_exit_mib') is not None else '?'} → {ep.get('free_after_exit_mib') if ep.get('free_after_exit_mib') is not None else '?'} MiB\n(门槛 {need_lbl})"
            s_txt = f"峰 {ep.get('shield_peak_mib') or 0} / 放 {ep.get('shield_released_mib') or 0}\n复核 {ep.get('post_release_free_mib') if ep.get('post_release_free_mib') is not None else '—'} MiB"
            gpu_s = (
                f"{ep.get('next_first_gpu_mib')} MiB ({ep.get('cold_start_s')}s)"
                if ep.get("next_first_gpu_at") else "—"
            )
            t_txt = (
                f"达标: {_fmt_ts(ep.get('first_reached_need_at'), tz)}\n"
                f"启动: {ep.get('exit_to_spawn_s') if ep.get('exit_to_spawn_s') is not None else '—'}s\n"
                f"首占: {gpu_s}"
            )
            oom_txt = Text(f"是({ep.get('oom_detail') or 'OOM'})", style="bold red") if ep.get("oom_detected") else Text("否", style="green")
            d_style = "bold green" if ep["diagnosis"] == "smooth_handoff" else ("bold red" if ep["diagnosis"] == "crowded_after_spawn" else "bold yellow")
            ht_tbl.add_row(p_txt, f_txt, s_txt, t_txt, oom_txt, Text(ep["diagnosis_zh"], style=d_style))
        parts.append(ht_tbl)

    # 6. 最近事件
    if snap["events"]:
        evs = snap["events"][-4:] if mogb_race_on else snap["events"]
        ev_lines = "\n".join(f"[{_fmt_ts(ts, tz)}] {msg}" for ts, msg in evs)
        parts.append(Panel(ev_lines, title="最近事件", border_style="dim"))

    return Group(*parts)


def render_text(snap: dict, width: int = 160) -> str:
    console = Console(width=width, record=True, force_terminal=False)
    console.print(build_view(snap))
    return console.export_text()
