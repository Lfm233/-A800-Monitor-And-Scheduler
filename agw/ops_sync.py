"""AGW v2 三方状态单一来源（ops/status.json）生成与 GitHub `ops-status` 分支定时推送。

- 每 5 分钟原子更新 `ops/status.json`：含各卡状态、运行中任务、按方法统计的完成数/剩余数、
  各方法实测平均单次耗时、ETA（剩余任务估计 GPU 时间 ÷ 近 6 小时平均有效并发数）及分级报警列表。
- 每 30 分钟将 `ops/status.json` 与新增完成的 `result.json` 推送到独立分支 `ops-status`（严禁推送到 main/master）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import handoff as handoff_mod
from .pool import PoolAlert, SharedTaskPool

FORBIDDEN_BRANCHES = {"main", "master"}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def compute_effective_concurrency_6h(done_map: dict[str, dict], running_claims: list, now: float) -> float:
    """估算近 6 小时平均有效并发数（累计有效训练秒数 ÷ 观测窗口秒数）。"""
    win_s = 6 * 3600.0
    win_start = now - win_s
    gpu_busy_s = 0.0
    earliest = now

    for rec in done_map.values():
        fin = float(rec.get("finished_at") or 0.0)
        dur = float(rec.get("duration_s") or 0.0)
        if fin <= win_start or dur <= 0:
            continue
        st = max(win_start, fin - dur)
        earliest = min(earliest, st)
        gpu_busy_s += max(0.0, min(now, fin) - st)

    for cl in running_claims:
        st = max(win_start, float(getattr(cl, "started_at", now)))
        if st < now:
            earliest = min(earliest, st)
            gpu_busy_s += max(0.0, now - st)

    span = max(60.0, min(win_s, now - earliest)) if gpu_busy_s > 0 else win_s
    if gpu_busy_s <= 0:
        return float(len(running_claims)) if running_claims else 0.0
    return round(gpu_busy_s / span, 3)


def build_ops_status(
    pool: SharedTaskPool,
    alerts: list[PoolAlert],
    dispatch_halted: bool = False,
    contract_info: Optional[dict] = None,
    now: Optional[float] = None,
) -> dict:
    """从共享任务池汇总生成 ops/status.json 完整结构，保证完成数与 done/ 逐项严格一致。"""
    t = time.time() if now is None else now
    manifest_raw, jobs = pool.load_manifest()
    done_map = pool.list_done()
    claims = pool.list_claims()
    hb_a = pool.read_heartbeat("A")
    hb_b = pool.read_heartbeat("B")

    # 按方法汇总完成数、剩余数与实测平均单次耗时
    by_method: dict[str, dict] = {}
    durations_by_method: dict[str, list[float]] = {}
    for j in jobs:
        m = by_method.setdefault(j.method, {"completed": 0, "remaining": 0, "avg_duration_s": None})
        if j.run_key in done_map:
            m["completed"] += 1
            dur = done_map[j.run_key].get("duration_s")
            if isinstance(dur, (int, float)) and dur > 0:
                durations_by_method.setdefault(j.method, []).append(float(dur))
        else:
            m["remaining"] += 1

    all_durs: list[float] = []
    for method, durs in durations_by_method.items():
        if durs:
            by_method[method]["avg_duration_s"] = round(sum(durs) / len(durs), 1)
            all_durs.extend(durs)
    global_avg = (sum(all_durs) / len(all_durs)) if all_durs else None

    eff_conc = compute_effective_concurrency_6h(done_map, claims, t)
    rem_gpu_s = 0.0
    has_est = False
    for method, stats in by_method.items():
        avg_m = stats["avg_duration_s"] if stats["avg_duration_s"] is not None else global_avg
        if avg_m is not None and stats["remaining"] > 0:
            rem_gpu_s += stats["remaining"] * avg_m
            has_est = True
    eta_s = round(rem_gpu_s / eff_conc, 1) if (has_est and eff_conc > 0) else None

    cards_out = {}
    for label, hb in (("A", hb_a), ("B", hb_b)):
        if hb is None:
            cards_out[label] = {"present": False}
        else:
            cards_out[label] = {
                "present": True,
                "container_id": hb.container_id,
                "gpu_uuid": hb.gpu_uuid,
                "budget_mib": hb.budget_bytes // (1024 ** 2),
                "free_mib": hb.free_bytes // (1024 ** 2),
                "running": hb.running,
                "heartbeat_at": _iso(hb.timestamp),
                "fresh": pool.is_heartbeat_fresh(hb, t),
            }

    completed_keys = sorted(done_map.keys())
    c_info = dict(contract_info or {})
    if "contract_schema_version" not in c_info and "schema_version" in c_info:
        c_info["contract_schema_version"] = c_info.pop("schema_version")
    return {
        "status_schema_version": 2,
        "schema_version": 2,
        "updated_at": _iso(t),
        "dispatch_halted": bool(dispatch_halted),
        "manifest_sha256": pool.manifest_sha256(),
        "manifest_total": len(jobs),
        "cards": cards_out,
        "running_jobs": [c.to_dict() for c in claims],
        "completed_total": len(completed_keys),
        "completed_run_keys": completed_keys,
        "remaining_total": sum(v["remaining"] for v in by_method.values()),
        "by_method": by_method,
        "effective_concurrency_6h": eff_conc,
        "eta_s": eta_s,
        "contract": c_info,
        "alerts": [
            {"severity": a.severity, "code": a.code, "message": a.message, "at": _iso(a.at or t)}
            for a in alerts
        ],
    }


STATUS_SCHEMA_VERSION = 2


def build_controller_ops_status(
    cards: dict,
    peaks,
    resume_state: dict,
    alerts: list[PoolAlert],
    dispatch_halted: bool = False,
    contract_info: Optional[dict] = None,
    swaps_1h: int = 0,
    swaps_24h: int = 0,
    now: Optional[float] = None,
    shard_plan=None,
    samples: Optional[dict] = None,
    instance_resume: Optional[dict] = None,
    monitor_apply: Optional[dict] = None,
    shard_launchers: Optional[dict] = None,
    handoff_timeline: Optional[list] = None,
    race_snap=None,
    mogb_race_cfg: Optional[dict] = None,
    mogb_publication: Optional[dict] = None,
    mogb_large_card: Optional[dict] = None,
    mogb_focus_watch: Optional[dict] = None,
) -> dict:
    """由控制器当前状态生成 ops/status.json（兼容单队列与双卡分片模式）。

    明确区分：
    - `status_schema_version`（状态文件自身格式版本）与 `contract.contract_schema_version`（训练端接口契约版本）；
    - 本波进度严格按 `本波清单 ∩ 有效完成回执` 计数（如 126/244，剩 118），并与扫描到的历史回执数（如 322）区分；
    - 监控端申请状态（`monitor_apply`）与各容器/物理卡端训练状态（`cards`、`instances`）分开呈现；
    - 每张卡分别展示建议项、正在运行的方法/在途任务、队列是否仍派发及暂停原因，并按 GPU UUID 匹配分片，不受枚举顺序影响。
    """
    t = time.time() if now is None else now
    samples = samples or {}
    instance_resume = instance_resume or {}
    shard_launchers = shard_launchers or {}
    sharded = bool(shard_plan is not None and getattr(shard_plan, "valid", False))

    by_method: dict[str, dict] = {}
    wave_done_ids: list[str] = []
    wave_total = 0
    scanned_total = 0
    receipt_conflicts = []
    dup_count = 0

    if peaks and peaks.readable:
        scanned_total = int(getattr(peaks, "scanned_total", 0) or len(peaks.completed_ids))
        receipt_conflicts = list(getattr(peaks, "receipt_conflicts", []) or [])
        dup_count = int(getattr(peaks, "duplicate_receipt_count", 0) or 0)
        if peaks.pending is not None:
            wave_ids = {j.id for j in peaks.pending}
            wave_total = len(wave_ids)
            raw_wave_done = getattr(peaks, "wave_completed_ids", None)
            done_set = set(raw_wave_done) if raw_wave_done else set(peaks.completed_ids & wave_ids)
            wave_done_ids = sorted(done_set)
            for j in peaks.pending:
                m = by_method.setdefault(j.method, {"completed": 0, "remaining": 0, "avg_duration_s": None})
                if j.id in done_set:
                    m["completed"] += 1
                else:
                    m["remaining"] += 1
        else:
            wave_done_ids = sorted(peaks.completed_ids)

    e5_summary = {
        m: by_method.get(m, {}).get("completed", 0)
        for m in ("ADB", "DA-ADB", "MOGB")
    }

    by_shard: dict[str, dict] = {}
    if shard_plan is not None and getattr(shard_plan, "shards", None):
        done_set = set(wave_done_ids)
        for sid, sp in sorted(shard_plan.shards.items()):
            sc = sum(1 for rid in sp.run_ids if rid in done_set)
            st_tot = len(sp.run_ids)
            by_shard[sid] = {
                "gpu_uuid": sp.gpu_uuid,
                "methods": list(sp.methods),
                "total": st_tot,
                "completed": sc,
                "remaining": max(0, st_tot - sc),
                "launcher_configured": sid in shard_launchers,
            }

    cards_out: dict[str, dict] = {}
    unmapped_idx = 0
    for uuid_k, row in cards.items():
        r = row.reading
        v = row.verdict
        gpu_uuid = r.uuid or uuid_k
        matched_shard = (
            getattr(row, "shard_id", None)
            or (shard_plan.shard_id_for_gpu(gpu_uuid) if sharded else None)
        )
        if matched_shard:
            label = matched_shard
        elif sharded:
            unmapped_idx += 1
            label = f"UNMAPPED_{unmapped_idx}"
        else:
            label = chr(ord("A") + unmapped_idx) if unmapped_idx < 2 else f"C{unmapped_idx + 1}"
            unmapped_idx += 1

        inst_list = sorted(row.instances)
        primary_inst = inst_list[0] if inst_list else None
        samp = samples.get(primary_inst) if primary_inst else None
        if samp is None:
            for iname in inst_list:
                if iname in samples:
                    samp = samples[iname]
                    break

        in_flight = list(getattr(samp, "in_flight_jobs", []) or []) if samp else []
        if not in_flight and r.active_jobs:
            in_flight = [
                {"id": a.id, "method": a.method, "pid": getattr(a, "pid", None), "pilot": a.pilot, "estimate_bytes": a.estimate_bytes}
                for a in r.active_jobs
            ]
        run_methods = list(getattr(samp, "running_methods", []) or []) if samp else []
        if not run_methods and in_flight:
            for it in in_flight:
                m_n = it.get("method")
                if m_n and m_n not in run_methods:
                    run_methods.append(m_n)

        w_alive = bool(getattr(samp, "worker_alive", False)) if samp else False
        w_kind = getattr(samp, "worker_kind", "") if samp else ""
        w_id = getattr(samp, "worker_id", None) if samp else None
        w_log = getattr(samp, "worker_log", None) if samp else None
        t_pids = list(getattr(samp, "train_pids", []) or []) if samp else []
        q_disp = getattr(samp, "queue_dispatching", None) if samp else None
        q_halt = getattr(samp, "queue_halt_reason", None) if samp else None
        w_state = getattr(samp, "work_state", "") if samp else ""
        h_wait = bool(getattr(samp, "handoff_waiting", False)) if samp else False
        nw_alive = bool(getattr(samp, "new_worker_alive", False)) if samp else False
        train_active = bool(t_pids) or bool(in_flight) or w_state == "训练运行中"
        dispatch_paused = bool(q_halt) or (q_disp is False and not h_wait)

        shield_mib = int(getattr(r, "shield_mib", 0) or 0)
        proj_free = r.projected_free_mib()
        pend_rel = bool(v and (getattr(v, "shield_pending_release", False) or (v.ok is True and shield_mib > 0)))
        launchable = bool(v and v.ok is True and not pend_rel and shield_mib == 0)
        review_req = bool(v is None or v.ok is None or getattr(v, "review_required", False))
        race_meta = getattr(row, "race_meta", None)
        race_mode = isinstance(race_meta, dict) and race_meta.get("mode") == "mogb_race"
        if race_mode:
            w_st_code = race_meta.get("worker_state")
            stage_code = race_meta.get("stage")
            if race_meta.get("halted") or w_st_code == "halted" or stage_code == "halted":
                display_status = "共享队列已暂停"
                c_state = "共享队列已暂停（HALTED.json）"
            elif race_meta.get("worker_stale") or review_req or stage_code == "stale":
                display_status = "待复核"
                c_state = "待复核（状态过期，禁止自动清锁）"
            elif stage_code == "training":
                display_status = "实际训练"
                c_state = f"训练运行中（实际训练 · 角色 {race_meta.get('role') or '?'} · {race_meta.get('worker_run_id') or '?'}）"
            elif stage_code == "archived":
                arch_id = race_meta.get("archived_run_id") or "?"
                display_status = "已归档"
                c_state = f"已归档（{arch_id}）"
            elif stage_code == "claimed_rechecking" or w_st_code == "claimed_rechecking_vram":
                display_status = "已认领复核"
                c_state = "已认领，二次显存复核中"
            elif w_st_code in ("waiting_for_owner", "waiting_for_owner_or_backoff"):
                display_status = str(race_meta.get("worker_state_zh") or "另一卡已认领")
                c_state = display_status
            elif w_st_code == "complete" or stage_code == "complete":
                display_status = "已归档"
                c_state = "本批 MOGB 已完成"
            elif w_st_code == "waiting_for_vram" or stage_code == "waiting_vram":
                display_status = "等待显存"
                c_state = "队列存活，当前无训练，等显存" if (w_alive and not train_active) else "等待显存"
            else:
                display_status = str(race_meta.get("stage_zh") or race_meta.get("worker_state_zh") or "等待显存")
                c_state = display_status
            launchable = False
            pend_rel = False
        else:
            if review_req:
                display_status = "待复核"
            elif pend_rel:
                display_status = "待释放护航并复核"
            elif launchable:
                display_status = "可启动"
            else:
                display_status = "等待显存"

            if h_wait:
                c_state = "等待交接"
            elif train_active:
                c_state = "收尾中，暂停新派发" if q_halt else "训练运行中"
            elif w_alive or w_state == "队列等待中":
                if q_halt:
                    c_state = "队列存活，已暂停新派发"
                elif launchable:
                    c_state = "队列存活，当前无训练，待派发"
                else:
                    c_state = "队列存活，当前无训练，等显存"
            else:
                c_state = "无队列"

        allowed_ids = None
        if (not race_mode) and sharded and matched_shard and shard_plan is not None:
            sp_obj = shard_plan.shards.get(matched_shard)
            if sp_obj is not None:
                allowed_ids = sp_obj.run_ids
        last_comp_raw = (
            peaks.last_completed_run(
                allowed_ids=allowed_ids,
                executor_gpu_uuid=(gpu_uuid if race_mode else None),
            )
            if (peaks and peaks.readable and hasattr(peaks, "last_completed_run"))
            else None
        )
        if last_comp_raw is None and race_mode and peaks and peaks.readable and hasattr(peaks, "last_completed_run"):
            last_comp_raw = peaks.last_completed_run()
        last_comp = (
            {
                "id": last_comp_raw["id"],
                "method": last_comp_raw.get("method"),
                "gpu_uuid": last_comp_raw.get("gpu_uuid"),
                "completed_at": _iso(last_comp_raw["completed_at"]) if last_comp_raw.get("completed_at") else None,
            }
            if last_comp_raw else None
        )
        next_cand_id = (v.job_id if v else "") or None
        next_cand = (
            {
                "id": next_cand_id,
                "method": (v.method if v else "") or None,
                "estimate_mib": v.estimate_mib if v else None,
                "job_need_mib": getattr(v, "job_need_mib", None) if v else None,
                "need_mib": v.need_mib if v else None,
                "gate": v.gate if v else "",
            }
            if next_cand_id else None
        )

        vram_ts = getattr(r, "vram_sampled_at", None) or r.sampled_at
        proc_ts = getattr(r, "proc_sampled_at", None)
        receipt_ts = getattr(peaks, "read_at", None) if peaks else None

        l_info = shard_launchers.get(matched_shard) if matched_shard else None
        held_ids = list(l_info.get("held_run_ids") or []) if isinstance(l_info, dict) else []
        exp_wscript = l_info.get("worker_script_name") if isinstance(l_info, dict) else None
        cards_out[label] = {
            "present": True,
            "shard": matched_shard,
            "gpu_uuid": gpu_uuid,
            "instances": inst_list,
            "raw_free_mib": r.free_mib,
            "free_mib": r.free_mib,
            "shield_mib": shield_mib,
            "projected_free_mib": proj_free,
            "total_mib": r.total_mib,
            "ours_used_mib": int(getattr(r, "ours_used_mib", 0) or 0),
            "budget_mib": v.budget_mib if v else None,
            "budget_floor_mib": getattr(v, "budget_floor_mib", 26624) if v else 26624,
            "budget_limit_gib": r.budget_limit_gib,
            "job_need_mib": getattr(v, "job_need_mib", None) if v else None,
            "need_mib": v.need_mib if v else None,
            "verdict_ok": v.ok if v else None,
            "launchable": launchable,
            "shield_pending_release": pend_rel,
            "review_required": review_req,
            "stage": race_meta.get("stage") if race_mode else None,
            "stage_zh": race_meta.get("stage_zh") if race_mode else None,
            "gap_mib": race_meta.get("gap_mib") if race_mode else None,
            "effective_threshold_mib": race_meta.get("effective_threshold_mib") if race_mode else None,
            "within_4gib": bool(race_meta.get("within_4gib", False)) if race_mode else False,
            "display_status": display_status,
            "verdict_reason": v.reason if v else "待复核",
            "wait_reason": v.reason if v else "待复核",
            "last_completed_run": last_comp,
            "last_completed_run_id": last_comp["id"] if last_comp else None,
            "next_candidate_run": next_cand,
            "next_candidate_run_id": next_cand_id,
            "suggested_job_id": next_cand_id,
            "suggested_method": (v.method if v else "") or None,
            "suggested_estimate_mib": v.estimate_mib if v else None,
            "suggested_gate": v.gate if v else "",
            "running_methods": run_methods,
            "in_flight_jobs": in_flight,
            "current_training_runs": in_flight,
            "held_run_ids": held_ids,
            "worker_kind": w_kind,
            "worker_id": w_id,
            "worker_alive": w_alive,
            "train_active": train_active,
            "train_pids": t_pids,
            "dispatch_paused": dispatch_paused,
            "dispatch_pause_reason": q_halt,
            "new_worker_alive": nw_alive,
            "handoff_waiting": h_wait,
            "expected_worker_script": exp_wscript,
            "worker_log": w_log,
            "container_state": c_state,
            "queue_dispatching": q_disp,
            "queue_halt_reason": q_halt,
            "launcher_configured": (matched_shard in shard_launchers) if matched_shard else False,
            "sampled_at": _iso(r.sampled_at) if r.sampled_at else None,
            "vram_sampled_at": _iso(vram_ts) if vram_ts else None,
            "proc_sampled_at": _iso(proc_ts) if proc_ts else None,
            "receipt_read_at": _iso(receipt_ts) if receipt_ts else None,
            "mogb_race": race_meta if race_mode else None,
        }

    # 按键排序确保输出稳定（A, B, ...）
    cards_out = {k: cards_out[k] for k in sorted(cards_out.keys())}

    instances_out: dict[str, dict] = {}
    card_by_uuid = {c.get("gpu_uuid"): c for c in cards_out.values() if c.get("gpu_uuid")}
    for iname, samp in sorted(samples.items()):
        gpu0 = samp.gpus[0] if samp.gpus else None
        sid = shard_plan.shard_id_for_gpu(gpu0.uuid) if (sharded and gpu0) else None
        ir = instance_resume.get(iname) or {}
        c_match = card_by_uuid.get(gpu0.uuid) if gpu0 else None
        t_running = bool(samp.train_pids) or bool(samp.in_flight_jobs) or samp.work_state == "训练运行中"
        inst_disp_paused = bool(samp.queue_halt_reason) or (samp.queue_dispatching is False and not getattr(samp, "handoff_waiting", False))
        if getattr(samp, "handoff_waiting", False):
            st_lbl = "等待交接"
        elif t_running:
            st_lbl = "收尾中，暂停新派发" if samp.queue_halt_reason else "训练运行中"
        elif samp.worker_alive or samp.work_state == "队列等待中":
            if samp.queue_halt_reason:
                st_lbl = "队列存活，已暂停新派发"
            elif c_match and c_match.get("launchable"):
                st_lbl = "队列存活，当前无训练，待派发"
            else:
                st_lbl = "队列存活，当前无训练，等显存"
        else:
            st_lbl = "无队列"
        instances_out[iname] = {
            "shard": sid,
            "gpu_uuid": gpu0.uuid if gpu0 else None,
            "worker_kind": samp.worker_kind,
            "worker_id": samp.worker_id,
            "worker_alive": samp.worker_alive,
            "train_active": t_running,
            "dispatch_paused": inst_disp_paused,
            "dispatch_pause_reason": samp.queue_halt_reason,
            "new_worker_alive": bool(getattr(samp, "new_worker_alive", False)),
            "handoff_waiting": bool(getattr(samp, "handoff_waiting", False)),
            "worker_log": samp.worker_log or ir.get("log"),
            "train_pids": list(samp.train_pids or []),
            "running_methods": list(samp.running_methods or []),
            "in_flight_jobs": list(samp.in_flight_jobs or []),
            "container_state": st_lbl,
            "queue_dispatching": samp.queue_dispatching,
            "queue_halt_reason": samp.queue_halt_reason,
            "resume_action": ir.get("phase"),
            "resume_detail": ir.get("detail"),
            "vram_sampled_at": _iso(samp.vram_sampled_at) if getattr(samp, "vram_sampled_at", None) else (_iso(samp.sampled_at) if samp.sampled_at else None),
            "proc_sampled_at": _iso(samp.proc_sampled_at) if getattr(samp, "proc_sampled_at", None) else None,
        }

    wave_completed = len(wave_done_ids)
    wave_remaining = max(0, wave_total - wave_completed) if wave_total > 0 else sum(v["remaining"] for v in by_method.values())
    active_training_cards = sum(
        1 for c in cards_out.values()
        if c.get("container_state", "").startswith(("训练", "收尾中")) or bool(c.get("in_flight_jobs"))
    )

    c_info = dict(contract_info or {})
    if "contract_schema_version" not in c_info and "schema_version" in c_info:
        c_info["contract_schema_version"] = c_info.pop("schema_version")

    ht_list = [handoff_mod.classify_episode(e) for e in (handoff_timeline or [])]
    ht_summary = handoff_mod.summarize_timeline(ht_list)
    mogb_race_active = bool((mogb_race_cfg or {}).get("enabled", False))
    race_out = None
    if mogb_race_active or race_snap is not None:
        race_out = {
            "enabled": mogb_race_active,
            "worker": (mogb_race_cfg or {}).get("worker"),
            "launcher": (mogb_race_cfg or {}).get("launcher"),
            "resource_revision": (mogb_race_cfg or {}).get("resource_revision"),
            "concurrent_distinct_runs": bool((mogb_race_cfg or {}).get("concurrent_distinct_runs", False)),
            "legacy_launchers_enabled": bool((mogb_race_cfg or {}).get("legacy_launchers_enabled", False)),
            "unique_runs": int((mogb_race_cfg or {}).get("unique_runs") or 45),
            "readable": bool(race_snap.readable) if race_snap else False,
            "read_at": _iso(race_snap.read_at) if (race_snap and race_snap.read_at) else None,
            "enabled_file": bool(race_snap.enabled_file) if race_snap else False,
            "statuses": dict(race_snap.statuses) if (race_snap and race_snap.readable) else {},
            "claims": dict(race_snap.claims) if (race_snap and race_snap.readable) else {},
            "backoffs": dict(race_snap.backoffs) if (race_snap and race_snap.readable) else {},
            "fallbacks": dict(getattr(race_snap, "fallbacks", None) or {}) if (race_snap and race_snap.readable) else {},
            "halted": race_snap.halted if (race_snap and race_snap.readable) else None,
            "failed_runs": list(race_snap.failed_runs) if (race_snap and race_snap.readable) else [],
            "monitor_csv": dict(race_snap.monitor_csv) if (race_snap and race_snap.readable) else {},
            "error": race_snap.error if race_snap else None,
        }

    return {
        "status_schema_version": STATUS_SCHEMA_VERSION,
        "schema_version": STATUS_SCHEMA_VERSION,
        "mode": "mogb_race" if mogb_race_active else ("sharded" if sharded else "single_queue"),
        "updated_at": _iso(t),
        "receipt_read_at": _iso(peaks.read_at) if (peaks and getattr(peaks, "read_at", None)) else None,
        "dispatch_halted": bool(dispatch_halted),
        "monitor_apply": dict(monitor_apply or {"dispatch_halted": bool(dispatch_halted)}),
        "cards": cards_out,
        "instances": instances_out,
        "resume": dict(resume_state or {}),
        "mogb_race": race_out,
        "mogb_focus_watch": dict(mogb_focus_watch) if isinstance(mogb_focus_watch, dict) else None,
        "mogb_publication": dict(mogb_publication) if isinstance(mogb_publication, dict) else None,
        "mogb_large_card": dict(mogb_large_card) if isinstance(mogb_large_card, dict) else None,
        "handoff_timeline": {
            "summary": ht_summary,
            "episodes": ht_list[-15:],
        },
        "wave_total": wave_total,
        "wave_completed": wave_completed,
        "wave_remaining": wave_remaining,
        "wave_progress": f"{wave_completed}/{wave_total}" if wave_total > 0 else str(wave_completed),
        "completed_total": wave_completed,
        "completed_run_keys": wave_done_ids,
        "remaining_total": wave_remaining,
        "scanned_receipts_total": scanned_total,
        "duplicate_receipt_count": dup_count,
        "receipt_conflicts": receipt_conflicts,
        "e5_summary": e5_summary,
        "by_method": by_method,
        "by_shard": by_shard,
        "effective_concurrency_6h": float(active_training_cards) if active_training_cards > 0 else (1.0 if resume_state.get("phase") == "训练已开始" else 0.0),
        "eta_s": None,
        "swaps_1h": int(swaps_1h),
        "swaps_24h": int(swaps_24h),
        "contract": c_info,
        "alerts": [
            {"severity": a.severity, "code": a.code, "message": a.message, "at": _iso(a.at or t)}
            for a in alerts
        ],
    }


def write_ops_status(out_path: str | Path, status: dict) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class OpsBranchPublisher:
    """将 ops/status.json 与已完成 result.json 定时推送到独立分支 `ops-status`（严禁推送到 main/master）。"""

    def __init__(self, work_dir: str | Path, remote_url: Optional[str] = None, branch: str = "ops-status"):
        if branch in FORBIDDEN_BRANCHES:
            raise ValueError(f"安全护栏：禁止向 {branch} 分支推送运维状态，必须使用独立分支 ops-status")
        self.work_dir = Path(work_dir)
        self.remote_url = remote_url
        self.branch = branch

    def push(self, status_path: Path, result_files: Optional[list[Path]] = None) -> tuple[bool, str]:
        if self.branch in FORBIDDEN_BRANCHES:
            return False, f"拒绝推送到受保护分支 {self.branch}"
        if not self.remote_url:
            return False, "未配置 ops-status 远程 Git 仓库地址，跳过推送（本地 ops/status.json 已更新）"

        self.work_dir.mkdir(parents=True, exist_ok=True)
        git_dir = self.work_dir / ".git"

        def _git(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                ["git", "-c", "core.hooksPath=", "-c", "http.version=HTTP/1.1", *args],
                cwd=str(self.work_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )

        if not git_dir.exists():
            _git("init")
            _git("checkout", "-B", self.branch)
            _git("remote", "add", "origin", self.remote_url)
        else:
            _git("checkout", "-B", self.branch)
            _git("remote", "set-url", "origin", self.remote_url)

        dst_status = self.work_dir / "ops" / "status.json"
        dst_status.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(status_path, dst_status)
        add_paths = ["ops/status.json"]

        tl_src = status_path.parent / "handoff_timeline.json"
        if tl_src.is_file():
            dst_tl = self.work_dir / "ops" / "handoff_timeline.json"
            shutil.copyfile(tl_src, dst_tl)
            add_paths.append("ops/handoff_timeline.json")

        for rf in (result_files or []):
            if rf.is_file():
                rel_name = rf.parent.name
                dst_r = self.work_dir / "results" / rel_name / "result.json"
                dst_r.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rf, dst_r)

        if (self.work_dir / "results").exists():
            add_paths.append("results")
        _git("add", *add_paths)
        diff_res = _git("diff", "--cached", "--quiet")
        if diff_res.returncode == 0:
            return True, f"{self.branch} 无新增变更"

        c_res = _git(
            "-c", "user.name=agw-ops",
            "-c", "user.email=agw-ops@local",
            "commit", "-m", f"ops: sync status ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')})",
        )
        if c_res.returncode != 0:
            return False, f"git commit 失败：{c_res.stderr.strip()[:120]}"
        p_res = _git("push", "--no-verify", "-u", "origin", f"HEAD:refs/heads/{self.branch}")
        if p_res.returncode != 0:
            return False, f"git push 失败：{p_res.stderr.strip()[:120]}"
        return True, f"已推送至分支 {self.branch}"
