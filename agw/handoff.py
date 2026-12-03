"""分片 A（MOGB）连续交接时间线管理、三类根因诊断与报告输出。

每条交接记录（episode）覆盖同一条完整时间线：
- 上场退出（prev_exit_at / prev_run_id）
- 退出前后实测空闲（free_before_exit_mib / free_after_exit_mib）
- 护航持有峰值、释放量及释放后 nvidia-smi 实测复核（shield_peak_mib / shield_released_mib / post_release_free_mib）
- 首次达到本场准入门槛时间（first_reached_need_at）
- 下场进程启动（next_spawn_at / next_run_id / next_pid）
- 首次出现 GPU 占用（next_first_gpu_at / next_first_gpu_mib）
- 是否发生 OOM（oom_detected / oom_detail）

据此将每次交接明确区分为：
1. insufficient_after_exit（释放后本来就不够）
2. sufficient_then_missed_dispatch（曾经够但派发慢了）
3. crowded_after_spawn（启动后才被挤占）
4. smooth_handoff（顺畅接续）
5. observing（观测中）
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DIAGNOSIS_LABELS = {
    "insufficient_after_exit": "释放后本来就不够",
    "sufficient_then_missed_dispatch": "曾经够但派发慢了",
    "crowded_after_spawn": "启动后才被挤占",
    "smooth_handoff": "顺畅接续",
    "observing": "观测中",
}


def _iso(ts: Optional[float]) -> Optional[str]:
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat(timespec="milliseconds")


def _fmt_hms(ts: Optional[float]) -> str:
    if not isinstance(ts, (int, float)) or ts <= 0:
        return "—"
    return datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")


def classify_episode(ep: dict) -> dict:
    """根据同一条时间线的客观事件，计算三类根因标记与主诊断结论。"""
    out = dict(ep)
    raw_need = out.get("need_mib")
    need = int(raw_need) if isinstance(raw_need, (int, float)) and raw_need > 0 else None
    f_after = out.get("free_after_exit_mib")
    first_need = out.get("first_reached_need_at")
    dropped_before = out.get("dropped_below_need_before_spawn_at")
    next_spawn = out.get("next_spawn_at")
    next_gpu = out.get("next_first_gpu_at")
    oom = bool(out.get("oom_detected"))
    min_cold = out.get("min_free_during_cold_start_mib")
    free_spawn = out.get("free_at_next_spawn_mib")
    ext_jump = int(out.get("cold_start_ext_jump_mib") or 0)
    next_failed_early = bool(out.get("next_failed_early"))

    # 1) 释放后本来就不够：上场刚退出时实测空闲 < 本场准入门槛
    flag_insufficient = (need is not None and f_after is not None and int(f_after) < need)

    # 2) 曾经够但派发慢了：在 next_spawn 之前曾达到 >= need（退出即达标或护航释放复核达标），但下场尚未启动前显存又跌破 need
    flag_missed = bool(
        first_need is not None
        and dropped_before is not None
        and (next_spawn is None or float(dropped_before) < float(next_spawn))
    )

    # 3) 启动后才被挤占：下场进程已启动后发生 OOM，或冷启动空窗内外部显存突增导致空闲跌破所需/早退
    crowded_cold = bool(
        next_spawn is not None
        and (
            oom
            or (
                next_failed_early
                and free_spawn is not None
                and min_cold is not None
                and int(free_spawn) - int(min_cold) >= 2048
            )
            or (
                ext_jump >= 4096
                and need is not None
                and min_cold is not None
                and int(min_cold) < max(4096, need - 4096)
                and next_gpu is None
            )
        )
    )
    flag_crowded = crowded_cold

    # 计算耗时指标
    prev_exit = out.get("prev_exit_at")
    if isinstance(prev_exit, (int, float)) and isinstance(next_spawn, (int, float)):
        out["exit_to_spawn_s"] = round(max(0.0, float(next_spawn) - float(prev_exit)), 2)
    if isinstance(next_spawn, (int, float)) and isinstance(next_gpu, (int, float)):
        out["cold_start_s"] = round(max(0.0, float(next_gpu) - float(next_spawn)), 2)
    if isinstance(prev_exit, (int, float)) and isinstance(first_need, (int, float)):
        out["exit_to_need_s"] = round(max(0.0, float(first_need) - float(prev_exit)), 2)
    if isinstance(first_need, (int, float)) and isinstance(next_spawn, (int, float)):
        out["need_to_spawn_s"] = round(float(next_spawn) - float(first_need), 2)

    # 主诊断优先级：启动后才被挤占 > 曾经够但派发慢了 > 释放后本来就不够 > 顺畅接续 > 观测中
    if flag_crowded:
        diag = "crowded_after_spawn"
    elif flag_missed:
        diag = "sufficient_then_missed_dispatch"
    elif flag_insufficient:
        diag = "insufficient_after_exit"
    elif next_spawn is not None and next_gpu is not None and not oom:
        diag = "smooth_handoff"
    else:
        diag = "observing"

    out["flags"] = {
        "insufficient_after_exit": flag_insufficient,
        "sufficient_then_missed_dispatch": flag_missed,
        "crowded_after_spawn": flag_crowded,
    }
    out["diagnosis"] = diag
    out["diagnosis_zh"] = DIAGNOSIS_LABELS[diag]
    if not out.get("uncontinued_reason"):
        if diag == "crowded_after_spawn":
            out["uncontinued_reason"] = f"下场子进程启动后被外部挤占/OOM（{out.get('oom_detail') or '冷启动显存突降'}）"
        elif diag == "sufficient_then_missed_dispatch":
            out["uncontinued_reason"] = (
                f"曾达启动门槛（需 {need} MiB）但在 worker 接续派发前又失去显存"
                if need is not None else "曾达启动门槛但在交接派发前又失去显存"
            )
        elif diag == "insufficient_after_exit":
            def_s = f"，差 {max(0, need - int(f_after))} MiB" if (need is not None and f_after is not None) else ""
            out["uncontinued_reason"] = f"归档/退出后容量不足（空闲 {f_after} MiB < 门槛 {need} MiB{def_s}）"
        elif diag == "smooth_handoff":
            out["uncontinued_reason"] = None
    if not out.get("prev_exit_iso") and prev_exit:
        out["prev_exit_iso"] = _iso(prev_exit)
    if not out.get("first_reached_need_iso") and first_need:
        out["first_reached_need_iso"] = _iso(first_need)
    if not out.get("next_spawn_iso") and next_spawn:
        out["next_spawn_iso"] = _iso(next_spawn)
    if not out.get("next_first_gpu_iso") and next_gpu:
        out["next_first_gpu_iso"] = _iso(next_gpu)
    return out


def merge_episodes(existing: list[dict], incoming: list[dict], max_keep: int = 50) -> list[dict]:
    """按 episode_id 合并时间线（保留最完整字段与去重事件序列），按 prev_exit_at 升序排列。"""
    by_id: dict[str, dict] = {}
    for src in (existing or [], incoming or []):
        for raw in src:
            if not isinstance(raw, dict) or not raw.get("episode_id"):
                continue
            eid = str(raw["episode_id"])
            cur = by_id.get(eid)
            if cur is None:
                by_id[eid] = dict(raw)
                continue
            merged = dict(cur)
            for k, v in raw.items():
                if k == "events":
                    ev_cur = list(merged.get("events") or [])
                    seen = {(round(float(e.get("ts") or 0), 2), e.get("type"), e.get("run_id")) for e in ev_cur if isinstance(e, dict)}
                    for e in (v or []):
                        if not isinstance(e, dict):
                            continue
                        sig = (round(float(e.get("ts") or 0), 2), e.get("type"), e.get("run_id"))
                        if sig not in seen:
                            seen.add(sig)
                            ev_cur.append(e)
                    ev_cur.sort(key=lambda x: float(x.get("ts") or 0))
                    merged["events"] = ev_cur[-80:]
                elif k == "shield_cycles":
                    c_cur = list(merged.get("shield_cycles") or [])
                    if isinstance(v, list) and len(v) >= len(c_cur):
                        merged[k] = list(v)
                elif k in ("shield_peak_mib", "shield_released_mib", "cold_start_ext_jump_mib"):
                    merged[k] = max(int(merged.get(k) or 0), int(v or 0))
                elif k in ("oom_detected", "next_failed_early"):
                    merged[k] = bool(merged.get(k)) or bool(v)
                elif k in ("first_reached_need_at", "dropped_below_need_before_spawn_at", "next_spawn_at", "next_first_gpu_at"):
                    if v is not None:
                        old_v = merged.get(k)
                        merged[k] = min(float(old_v), float(v)) if isinstance(old_v, (int, float)) else float(v)
                elif k == "min_free_during_cold_start_mib":
                    if v is not None:
                        old_v = merged.get(k)
                        merged[k] = min(int(old_v), int(v)) if old_v is not None else int(v)
                elif v is not None:
                    merged[k] = v
            by_id[eid] = merged

    result = [classify_episode(ep) for ep in by_id.values()]
    result.sort(key=lambda x: (float(x.get("prev_exit_at") or 0.0), str(x.get("episode_id") or "")))
    return result[-max_keep:]


def summarize_timeline(episodes: list[dict]) -> dict:
    """汇总连续交接记录并给出是否值得改训练端的客观统计结论。"""
    classified = [classify_episode(e) for e in (episodes or [])]
    counts = {k: 0 for k in DIAGNOSIS_LABELS}
    flag_counts = {
        "insufficient_after_exit": 0,
        "sufficient_then_missed_dispatch": 0,
        "crowded_after_spawn": 0,
        "oom_detected": 0,
    }
    exit_to_spawn = []
    cold_starts = []
    for ep in classified:
        counts[ep["diagnosis"]] = counts.get(ep["diagnosis"], 0) + 1
        fl = ep.get("flags") or {}
        for fk in ("insufficient_after_exit", "sufficient_then_missed_dispatch", "crowded_after_spawn"):
            if fl.get(fk):
                flag_counts[fk] += 1
        if ep.get("oom_detected"):
            flag_counts["oom_detected"] += 1
        if isinstance(ep.get("exit_to_spawn_s"), (int, float)):
            exit_to_spawn.append(float(ep["exit_to_spawn_s"]))
        if isinstance(ep.get("cold_start_s"), (int, float)):
            cold_starts.append(float(ep["cold_start_s"]))

    total = len(classified)
    if total == 0:
        conclusion = "尚无已捕获的交接记录（等待分片 A 上一场训练退出后自动记录）。"
    elif counts["crowded_after_spawn"] > 0:
        conclusion = (
            f"已捕获 {total} 次交接：出现 {counts['crowded_after_spawn']} 次「启动后才被挤占」"
            f"（OOM {flag_counts['oom_detected']} 次），说明冷启动空窗期间被外部抢占是主要风险，值得考虑在训练端引入显存接力棒。"
        )
    elif counts["sufficient_then_missed_dispatch"] > 0:
        conclusion = (
            f"已捕获 {total} 次交接：出现 {counts['sufficient_then_missed_dispatch']} 次「曾经够但派发慢了」，"
            "说明释放后曾达标但 worker 派发窗口被抢占，建议优先缩短派发延迟或由训练端持棒衔接。"
        )
    elif counts["insufficient_after_exit"] > 0 and counts["smooth_handoff"] == 0:
        conclusion = (
            f"已捕获 {total} 次交接：均为「释放后本来就不够」（{counts['insufficient_after_exit']} 次），"
            "说明上场退出后卡上总空闲仍低于本场准入门槛。"
        )
    elif counts["smooth_handoff"] == total:
        conclusion = (
            f"已捕获 {total} 次交接：全部「顺畅接续」（0 次 OOM），当前无需改动训练端代码。"
        )
    else:
        conclusion = (
            f"已捕获 {total} 次交接：顺畅 {counts['smooth_handoff']} / 不够 {counts['insufficient_after_exit']} / "
            f"派发慢 {counts['sufficient_then_missed_dispatch']} / 启动后被挤占 {counts['crowded_after_spawn']} / 观测中 {counts['observing']}。"
        )

    return {
        "total_episodes": total,
        "counts": counts,
        "flag_counts": flag_counts,
        "avg_exit_to_spawn_s": round(sum(exit_to_spawn) / len(exit_to_spawn), 2) if exit_to_spawn else None,
        "avg_cold_start_s": round(sum(cold_starts) / len(cold_starts), 2) if cold_starts else None,
        "conclusion": conclusion,
        "latest_episode": classified[-1] if classified else None,
    }


def format_timeline_markdown(episodes: list[dict]) -> str:
    """将连续交接记录格式化为可直接汇报的 Markdown 表格与结论。"""
    summary = summarize_timeline(episodes)
    classified = [classify_episode(e) for e in (episodes or [])]
    lines = [
        "### 分片 A（MOGB）连续交接时间线记录",
        "",
        f"- **汇总结论**：{summary['conclusion']}",
        f"- **统计**：共 {summary['total_episodes']} 次 | 释放后本来就不够 {summary['counts']['insufficient_after_exit']} | "
        f"曾经够但派发慢了 {summary['counts']['sufficient_then_missed_dispatch']} | "
        f"启动后才被挤占 {summary['counts']['crowded_after_spawn']} | 顺畅接续 {summary['counts']['smooth_handoff']} | 观测中 {summary['counts']['observing']}",
        "",
        "| # | 上场退出 → 下场启动 | 退出前/后实测空闲 (MiB) | 护航峰值 / 释放 / 复核 (MiB) | 首次达标 | 启动耗时 / 冷启动 | 首次 GPU 占用 | OOM | 结论 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, ep in enumerate(classified, 1):
        prev_s = f"{ep.get('prev_run_id') or '?'} @{_fmt_hms(ep.get('prev_exit_at'))}"
        next_s = f"{ep.get('next_run_id') or '未启动'} @{_fmt_hms(ep.get('next_spawn_at'))}"
        fb = ep.get("free_before_exit_mib")
        fa = ep.get("free_after_exit_mib")
        need_s = f"{ep.get('need_mib')}" if ep.get("need_mib") is not None else "未知"
        free_s = f"{fb if fb is not None else '?'} → {fa if fa is not None else '?'} (需 {need_s})"
        sh_s = f"{ep.get('shield_peak_mib') or 0} / {ep.get('shield_released_mib') or 0} / {ep.get('post_release_free_mib') if ep.get('post_release_free_mib') is not None else '—'}"
        reach_s = _fmt_hms(ep.get("first_reached_need_at"))
        dur_s = f"{ep.get('exit_to_spawn_s') if ep.get('exit_to_spawn_s') is not None else '—'}s / {ep.get('cold_start_s') if ep.get('cold_start_s') is not None else '—'}s"
        gpu_s = f"{ep.get('next_first_gpu_mib')} MiB @{_fmt_hms(ep.get('next_first_gpu_at'))}" if ep.get("next_first_gpu_at") else "—"
        oom_s = f"是({ep.get('oom_detail') or 'OOM'})" if ep.get("oom_detected") else "否"
        lines.append(f"| {i} | {prev_s} → {next_s} | {free_s} | {sh_s} | {reach_s} | {dur_s} | {gpu_s} | {oom_s} | {ep['diagnosis_zh']} |")
    return "\n".join(lines)


def load_handoff_timeline(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("episodes"), list):
            return [classify_episode(e) for e in data["episodes"] if isinstance(e, dict)]
        if isinstance(data, list):
            return [classify_episode(e) for e in data if isinstance(e, dict)]
    except Exception:
        return []
    return []


def write_handoff_timeline(path: str | Path, episodes: list[dict]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    classified = [classify_episode(e) for e in (episodes or [])]
    payload = {
        "schema_version": 1,
        "summary": summarize_timeline(classified),
        "episodes": classified,
    }
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


class MogbHandoffTracker:
    """零侵入监控端 MOGB 双卡交接追踪器（不依赖容器内 shield 进程）。

    以训练子进程（live_train_subprocess）为“实际训练”唯一判据，自动记录每张卡从一场结束/归档到
    下一场启动之间的耗时、显存变化轨迹、是否曾达门槛、以及未接续根因（容量不足 vs 达标后交接失显存）。
    """

    def __init__(self, archived_banner_s: float = 20.0, max_episodes: int = 50):
        self.archived_banner_s = max(5.0, float(archived_banner_s))
        self.max_episodes = max(10, int(max_episodes))
        self._last_training: dict[str, dict] = {}
        self._open_episode: dict[str, dict] = {}
        self._closed_episodes: list[dict] = []
        self._recent_archived: dict[str, dict] = {}
        self._known_completed: set[str] = set()

    def recent_archived_for(self, role: Optional[str], now: float) -> Optional[dict]:
        if not role:
            return None
        info = self._recent_archived.get(role)
        if not info:
            return None
        if now - float(info.get("detected_at", 0.0)) > self.archived_banner_s:
            self._recent_archived.pop(role, None)
            return None
        return dict(info)

    def observe(self, now: float, cards: dict, peaks=None, race_snap=None) -> dict:
        """在每轮 _evaluate 后调用；返回 {'need_refresh_receipts': bool, 'archived_roles': list[str]}。"""
        done_ids = (
            set(getattr(peaks, "completed_ids", None) or set())
            if (peaks is not None and getattr(peaks, "readable", False))
            else set()
        )
        newly_done = done_ids - self._known_completed if self._known_completed else set()
        if done_ids:
            self._known_completed |= done_ids

        need_refresh = False
        archived_roles: list[str] = []

        for row in (cards or {}).values():
            rm = getattr(row, "race_meta", None)
            if not (isinstance(rm, dict) and rm.get("mode") == "mogb_race"):
                continue
            role = rm.get("role") or getattr(row, "shard_id", None)
            if not role:
                continue
            r = row.reading
            samp = getattr(row, "sample", None)
            live_train = bool(rm.get("live_train_subprocess"))
            t_pids = list(getattr(samp, "train_pids", []) or []) if samp else []
            run_id = rm.get("worker_run_id") or (row.verdict.job_id if row.verdict else None) or None
            free_m = r.free_mib
            bud_m = row.verdict.budget_mib if (row.verdict and row.verdict.budget_mib is not None) else rm.get("worker_budget_mib")
            eff_avail = min(free_m, bud_m) if (free_m is not None and bud_m is not None) else free_m
            eff_thr = rm.get("effective_threshold_mib") or rm.get("worker_need_mib")
            ours_m = int(getattr(r, "ours_used_mib", 0) or 0)
            stage = rm.get("stage")

            prev_tr = self._last_training.get(role)
            open_ep = self._open_episode.get(role)

            if live_train:
                # 若此卡之前有未闭环的交接 episode，且现在拉起了新训练子进程 -> 记录下场启动！
                if open_ep is not None and open_ep.get("next_spawn_at") is None:
                    open_ep["next_spawn_at"] = now
                    open_ep["next_run_id"] = run_id
                    open_ep["next_pid"] = t_pids[0] if t_pids else None
                    open_ep["free_at_next_spawn_mib"] = free_m
                    if ours_m > 0:
                        open_ep["next_first_gpu_at"] = now
                        open_ep["next_first_gpu_mib"] = ours_m
                    open_ep.setdefault("events", []).append({
                        "ts": now,
                        "type": "next_spawn",
                        "run_id": run_id,
                        "pid": open_ep["next_pid"],
                        "free_mib": free_m,
                        "budget_mib": bud_m,
                    })
                    self._closed_episodes.append(classify_episode(open_ep))
                    self._closed_episodes = self._closed_episodes[-self.max_episodes:]
                    self._open_episode.pop(role, None)
                    self._recent_archived.pop(role, None)
                self._last_training[role] = {
                    "run_id": run_id,
                    "gpu_uuid": r.uuid,
                    "free_mib": free_m,
                    "ours_used_mib": ours_m,
                    "last_seen_at": now,
                }
                continue

            # 当前无实际训练子进程：若上一拍还在训练 -> 捕获“一场结束”并开启新交接 episode
            if prev_tr is not None:
                prev_rid = prev_tr.get("run_id") or "unknown"
                ep_id = f"mogb-{role}-{prev_rid}-{int(now)}"
                ep = {
                    "episode_id": ep_id,
                    "source": "mogb_race_monitor",
                    "role": role,
                    "gpu_uuid": r.uuid or prev_tr.get("gpu_uuid"),
                    "prev_run_id": prev_rid,
                    "prev_exit_at": now,
                    "prev_archived_at": now if (prev_rid in done_ids) else None,
                    "free_before_exit_mib": prev_tr.get("free_mib"),
                    "free_after_exit_mib": free_m,
                    "budget_after_exit_mib": bud_m,
                    "need_mib": eff_thr if (run_id and run_id != prev_rid) else None,
                    "next_candidate_run_id": run_id if (run_id and run_id != prev_rid) else None,
                    "first_reached_need_at": None,
                    "dropped_below_need_before_spawn_at": None,
                    "next_claim_at": None,
                    "next_spawn_at": None,
                    "next_run_id": None,
                    "next_pid": None,
                    "next_first_gpu_at": None,
                    "next_first_gpu_mib": None,
                    "oom_detected": False,
                    "vram_samples": [{
                        "ts": now,
                        "free_mib": free_m,
                        "budget_mib": bud_m,
                        "need_mib": eff_thr,
                        "stage": stage,
                    }],
                    "events": [{
                        "ts": now,
                        "type": "prev_exit",
                        "run_id": prev_rid,
                        "free_mib": free_m,
                        "budget_mib": bud_m,
                    }],
                }
                if ep["need_mib"] is not None and eff_avail is not None and eff_avail >= ep["need_mib"]:
                    ep["first_reached_need_at"] = now
                if open_ep is not None:
                    self._closed_episodes.append(classify_episode(open_ep))
                    self._closed_episodes = self._closed_episodes[-self.max_episodes:]
                self._open_episode[role] = ep
                self._last_training.pop(role, None)
                need_refresh = True
                if prev_rid in done_ids:
                    self._recent_archived[role] = {"run_id": prev_rid, "archived_at": _iso(now), "detected_at": now}
                    archived_roles.append(role)
                open_ep = ep

            # 更新当前开放的交接 episode（跟踪归档确认、下一候选门槛重读、是否曾达标后失显存、认领复核）
            if open_ep is not None:
                prev_rid = open_ep.get("prev_run_id")
                if prev_rid and prev_rid in done_ids and open_ep.get("prev_archived_at") is None:
                    open_ep["prev_archived_at"] = now
                    open_ep.setdefault("events", []).append({"ts": now, "type": "archived", "run_id": prev_rid, "free_mib": free_m})
                    self._recent_archived[role] = {"run_id": prev_rid, "archived_at": _iso(now), "detected_at": now}
                    archived_roles.append(role)
                    need_refresh = True
                if run_id and run_id != prev_rid:
                    open_ep["next_candidate_run_id"] = run_id
                    if eff_thr is not None:
                        open_ep["need_mib"] = int(eff_thr)
                        if open_ep.get("free_after_exit_mib") is not None:
                            open_ep["deficit_after_exit_mib"] = max(0, int(eff_thr) - int(open_ep["free_after_exit_mib"]))
                cur_need = open_ep.get("need_mib")
                if cur_need is not None and eff_avail is not None:
                    if eff_avail >= cur_need:
                        if open_ep.get("first_reached_need_at") is None:
                            open_ep["first_reached_need_at"] = now
                            open_ep.setdefault("events", []).append({
                                "ts": now,
                                "type": "reached_threshold",
                                "run_id": open_ep.get("next_candidate_run_id"),
                                "free_mib": free_m,
                                "budget_mib": bud_m,
                                "need_mib": cur_need,
                            })
                    elif open_ep.get("first_reached_need_at") is not None and open_ep.get("dropped_below_need_before_spawn_at") is None:
                        open_ep["dropped_below_need_before_spawn_at"] = now
                        open_ep["uncontinued_reason"] = (
                            f"曾达启动门槛（需 {cur_need:,} MiB），但在交接派发前失去显存（跌至空闲 {free_m} MiB / 预算 {bud_m} MiB，差 {cur_need - eff_avail:,} MiB）"
                        )
                        open_ep.setdefault("events", []).append({
                            "ts": now,
                            "type": "lost_vram_before_spawn",
                            "run_id": open_ep.get("next_candidate_run_id"),
                            "free_mib": free_m,
                            "budget_mib": bud_m,
                            "need_mib": cur_need,
                        })
                if stage == "claimed_rechecking" and open_ep.get("next_claim_at") is None:
                    open_ep["next_claim_at"] = now
                    open_ep.setdefault("events", []).append({
                        "ts": now,
                        "type": "claimed_rechecking",
                        "run_id": run_id,
                        "free_mib": free_m,
                    })
                # 记录关键显存变化轨迹（避免重复写相同值）
                vs = open_ep.setdefault("vram_samples", [])
                if not vs or vs[-1].get("free_mib") != free_m or vs[-1].get("stage") != stage:
                    vs.append({"ts": now, "free_mib": free_m, "budget_mib": bud_m, "need_mib": cur_need, "stage": stage})
                    if len(vs) > 40:
                        del vs[:-40]
            elif newly_done:
                # 兜底：若某场在本工具刚重启前完成并被本次新扫描到归档，也触发一次“已归档”提示
                for rid in sorted(newly_done):
                    rec = (getattr(peaks, "completed_records", None) or {}).get(rid) or {}
                    if rec.get("gpu_uuid") and rec.get("gpu_uuid") == r.uuid:
                        self._recent_archived[role] = {"run_id": rid, "archived_at": _iso(now), "detected_at": now}
                        archived_roles.append(role)

        return {"need_refresh_receipts": need_refresh, "archived_roles": archived_roles}

    def episodes(self) -> list[dict]:
        out = list(self._closed_episodes)
        for ep in self._open_episode.values():
            out.append(classify_episode(ep))
        out.sort(key=lambda x: (float(x.get("prev_exit_at") or 0.0), str(x.get("episode_id") or "")))
        return out[-self.max_episodes:]


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path(__file__).resolve().parents[1] / "ops" / "handoff_timeline.json")
    eps = load_handoff_timeline(target)
    print(format_timeline_markdown(eps))
