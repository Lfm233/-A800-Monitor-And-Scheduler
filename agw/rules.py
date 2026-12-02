"""“显存够用”的判断。与 ndos-revision/scripts/wave1_queue.py (c47c3d7) 的准入算式保持严格一致。

核心规则：
1. 首场测峰（ADB / DA-ADB / MOGB 固定 BANKING 75%、seed 40）允许共享 GPU（外部进程数继续展示但不构成阻塞）；
   预算 B ≥ 26 GiB（26,624 MiB）且本实验尚无活动任务时即可启动，首场预留 `B - 4 GiB`，留出 4 GiB 余量。
2. 普通任务须同时满足：
   - 预算 B ≥ 26 GiB（默认 `min(total, free + 本队列活动进程实占)`，若有 NDOS_GPU_BUDGET_FILE 等平台上限取较小值；外部进程占用不加回）；
   - `活动任务估计显存之和 + 新任务估计值 ≤ B - 4 GiB`；
   - `实时空闲显存 ≥ 新任务估计值 + 4 GiB`。
3. 同一队列测峰期间只跑首场（首场运行中即使仍有大量空闲显存也等待首场结束）。
4. 按 1..6 档优先级扫描，同档优先启动当前能放下的最大任务；大任务放不下时继续向后找。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

from .models import ActiveAttempt, GIB, GIB_MIB, MIB, GpuReading, Verdict, ceil_div, gib_str

EXTERNAL = ("MOGB", "DA-ADB", "ADB")       # 与 wave1_queue.EXTERNAL 相同
PILOT_ORDER = ("ADB", "DA-ADB", "MOGB")    # ("banking", 75, 40, method) 字典序
MIN_BUDGET_BYTES = 26 * GIB                # 26 GiB = 26,624 MiB
MARGIN_BYTES = 4 * GIB                     # 4 GiB = 4,096 MiB 空闲余量


def exclusive_status(r: GpuReading) -> tuple[Optional[bool], str]:
    """返回外部 GPU 计算进程状态说明（E5 下仅用于界面展示，不阻塞准入）。"""
    if r.procs is None or r.procs_trusted is False:
        return None, "外部进程数待复核"
    if r.procs == 0:
        return True, "无外部进程"
    return False, f"有 {r.procs} 个计算进程"


def staleness(r: GpuReading, max_age_s: float, now: Optional[float] = None) -> Optional[str]:
    now = time.time() if now is None else now
    vram_ts = r.vram_sampled_at if r.vram_sampled_at is not None else r.sampled_at
    if vram_ts is None:
        return "无显存采样时间"
    v_age = now - vram_ts
    if v_age > max_age_s:
        return f"显存采样已过期（{int(v_age)} 秒前）"
    if r.proc_sampled_at is not None:
        p_age = now - r.proc_sampled_at
        if p_age > max_age_s:
            return f"进程采样已过期（{int(p_age)} 秒前）"
    return None


def evidence_inconsistency(r: GpuReading) -> Optional[str]:
    """检查显存、进程与护航证据是否自洽；不一致时返回原因并交由上层显示“待复核”。"""
    if r.total_mib is not None and r.free_mib is not None:
        if r.free_mib < 0 or r.free_mib > r.total_mib:
            return f"显存证据不一致（实测空闲 {r.free_mib} MiB 超出总显存 {r.total_mib} MiB）"
    if r.total_mib is not None and r.free_mib is not None and r.used_mib is not None and r.total_mib > 0:
        if (r.free_mib + r.used_mib) > r.total_mib + 1024:
            return f"显存证据不一致（实测空闲 {r.free_mib} + 已用 {r.used_mib} > 总显存 {r.total_mib} MiB）"
    if r.shield_mib > 0 and r.used_mib is not None and r.shield_mib > r.used_mib + 1024:
        return f"护航证据不一致（护航实占 {r.shield_mib} MiB > 显存已用 {r.used_mib} MiB）"
    return None


def pilot_need_bytes(total_mib: int = 81920) -> int:
    return MIN_BUDGET_BYTES


def ordinary_budget_bytes(peak_reserved_bytes: int, extra_bytes: int = 0, method: str = "") -> int:
    extra = extra_bytes or (GIB if method == "SLMM+nearest" else 0)
    return math.ceil(1.15 * peak_reserved_bytes) + extra


def effective_free_mib(r: GpuReading, include_shield: bool = True) -> Optional[int]:
    if r.free_mib is None:
        return None
    val = r.free_mib + (max(0, r.shield_mib) if include_shield else 0)
    if r.total_mib is not None:
        val = min(r.total_mib, val)
    return val


def compute_budget_bytes(r: GpuReading, include_shield: bool = True) -> Optional[int]:
    """与 wave1_queue.available_budget 完全一致：
    默认取 min(total, free + 本队列活动进程实占)，外部进程占用不加回；若有更低平台预算上限取较小值。
    """
    eff_free = effective_free_mib(r, include_shield=include_shield)
    if eff_free is None:
        return None
    base_mib = eff_free + max(0, r.ours_used_mib or 0)
    if r.total_mib is not None:
        base_mib = min(r.total_mib, base_mib)
    budget = base_mib * MIB
    if r.budget_limit_gib is not None:
        try:
            lim = float(r.budget_limit_gib)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(lim) or lim < 0:
            return 0
        budget = min(budget, int(lim * GIB))
    return budget


# ---------------------------------------------------------------- 通用配置档

@dataclass
class GenericProfile:
    min_free_gib: float = 20.0
    require_no_procs: bool = False

    def evaluate(self, r: GpuReading, max_age_s: float, now=None, include_shield: bool = True) -> Verdict:
        need_mib = math.ceil(self.min_free_gib * GIB_MIB)
        gate = f"通用实验：空闲 ≥ {need_mib} MiB" + ("，且无外部计算进程" if self.require_no_procs else "")
        stale = staleness(r, max_age_s, now)
        if stale:
            return Verdict(None, f"待复核：{stale}", gate, "通用", need_mib, self.require_no_procs)
        eff_free = effective_free_mib(r, include_shield=include_shield)
        if eff_free is None:
            return Verdict(None, "待复核：空闲显存未知", gate, "通用", need_mib, self.require_no_procs)
        excl, excl_txt = exclusive_status(r)
        budget_b = compute_budget_bytes(r, include_shield=include_shield)
        budget_mib = (budget_b // MIB) if budget_b is not None else eff_free
        proj_mib = eff_free if (include_shield and r.shield_mib > 0) else None
        reasons = []
        ok = True
        if eff_free < need_mib:
            ok = False
            reasons.append(f"空闲 {eff_free} MiB < {need_mib} MiB")
        if self.require_no_procs:
            if excl is None:
                ok = None if ok else ok
                reasons.append(excl_txt)
            elif excl is False:
                ok = False
                reasons.append(excl_txt)
        if ok:
            reasons.append(f"空闲 {eff_free} MiB ≥ {need_mib} MiB" + ("，" + excl_txt if self.require_no_procs else ""))
        return Verdict(ok, "；".join(reasons), gate, "通用", need_mib, self.require_no_procs, excl_txt,
                       budget_mib=budget_mib, estimate_mib=max(0, need_mib - 4096), projected_free_mib=proj_mib)


# ---------------------------------------------------------------- NDOS E5 配置档

@dataclass
class PendingJob:
    id: str
    method: str
    pilot: bool
    estimate_bytes: Optional[int] = None   # 非外部方法的估计值（来自 P2 峰值 ×1.15，SLMM+nearest 已加 1 GiB）
    extra_bytes: int = 0
    priority: int = 5
    case: tuple = ()


@dataclass
class PeakStatus:
    readable: bool                          # 结果目录能否读取
    pilot_peaks: dict = field(default_factory=dict)  # method -> peak_reserved_bytes（仅已有正式首场结果的方法）
    completed_ids: set = field(default_factory=set)
    pending: Optional[list] = None          # list[PendingJob]，有清单时含 1..6 档全部任务
    read_at: Optional[float] = None
    error: Optional[str] = None
    source: str = ""
    wave_completed_ids: set = field(default_factory=set)   # 本波清单 ∩ 有效完成回执
    wave_total: int = 0
    scanned_total: int = 0                                 # 扫描到的全部有效完成回执（含历史 P1/P2/D）
    receipt_conflicts: list = field(default_factory=list)  # 同一 run_id 不同内容的冲突回执
    duplicate_receipt_count: int = 0                       # 同一 run_id 内容完全一致的重复备份计数
    shards_raw: Optional[dict] = None                      # 共享盘 queue_shards.json 原始内容
    shards_path: Optional[str] = None
    shards_error: Optional[str] = None
    completed_records: dict = field(default_factory=dict)  # run_id -> 去重后有效回执元数据（含 completed_at / mtime / method）

    def last_completed_run(self, allowed_ids: Optional[set[str] | frozenset[str]] = None,
                           executor_gpu_uuid: Optional[str] = None) -> Optional[dict]:
        """按共享盘去重后的有效完成回执，返回本卡/本分片最近完成的 run（排除冲突回执；可按实际执行卡 gpu_uuid 过滤）。"""
        if not self.readable or not self.completed_records:
            return None
        scope = self.wave_completed_ids if self.wave_total > 0 else self.completed_ids
        best_key = None
        best_rec = None
        for jid, rec in self.completed_records.items():
            if scope and jid not in scope:
                continue
            if allowed_ids is not None and jid not in allowed_ids:
                continue
            if executor_gpu_uuid and rec.get("gpu_uuid") and rec.get("gpu_uuid") != executor_gpu_uuid:
                continue
            ts = rec.get("completed_at")
            if ts is None:
                ts = rec.get("mtime")
            ts_val = float(ts) if isinstance(ts, (int, float)) else 0.0
            sort_key = (1 if ts is not None else 0, ts_val, jid)
            if best_key is None or sort_key > best_key:
                best_key = sort_key
                best_rec = {
                    "id": jid,
                    "method": rec.get("method"),
                    "gpu_uuid": rec.get("gpu_uuid"),
                    "completed_at": float(ts) if isinstance(ts, (int, float)) else None,
                }
        return best_rec

    def mogb_completed_count(self) -> int:
        """按唯一 run_id 统计已持久化完成的 MOGB 场次（来自共享盘去重回执）。"""
        if not self.readable:
            return 0
        scope = self.wave_completed_ids if self.wave_total > 0 else self.completed_ids
        if self.pending is not None:
            return sum(1 for j in self.pending if j.method == "MOGB" and j.id in scope)
        return sum(1 for jid in scope if str(jid).endswith("-MOGB"))


def job_estimate_bytes(job: PendingJob, ps: Optional[PeakStatus], budget_bytes: Optional[int] = None) -> Optional[int]:
    """返回单个任务的准入估计显存（字节），与 wave1_queue.estimate + next_job 首场预留完全一致。"""
    pilot_peaks = ps.pilot_peaks if ps else {}
    if job.method in EXTERNAL:
        peak = pilot_peaks.get(job.method)
        if peak is not None:
            return ordinary_budget_bytes(peak, job.extra_bytes, job.method)
        if job.pilot:
            eff_b = max(MIN_BUDGET_BYTES, budget_bytes or MIN_BUDGET_BYTES)
            return eff_b - MARGIN_BYTES
        return None
    if job.pilot and job.estimate_bytes is None:
        eff_b = max(MIN_BUDGET_BYTES, budget_bytes or MIN_BUDGET_BYTES)
        return eff_b - MARGIN_BYTES
    if job.estimate_bytes is None:
        return None
    return job.estimate_bytes + job.extra_bytes


def head_jobs(ps: PeakStatus, budget_bytes: Optional[int] = None,
              allowed_ids: Optional[set[str] | frozenset[str]] = None) -> list[PendingJob]:
    """返回按队列优先级（1..6 档，同档大估值优先，再按 case 字典序）排列的未完成待跑任务。
    当传入 allowed_ids（分片归属集合）时，先按分片筛选候选任务，再参与后续准入规则。
    """
    if ps.pending is not None:
        done_ids = ps.wave_completed_ids if ps.wave_total > 0 else ps.completed_ids
        out = []
        for j in ps.pending:
            if allowed_ids is not None and j.id not in allowed_ids:
                continue
            if j.id in done_ids or j.id in ps.completed_ids:
                continue
            est = job_estimate_bytes(j, ps, budget_bytes)
            if est is None:
                continue  # 尚无首场测峰结果的外部方法普通场次暂不放行
            out.append((j.priority, -est, j.case or (j.id,), j.id, j))
        out.sort(key=lambda x: x[:4])
        return [x[4] for x in out]

    # 无本地清单时，按 wave1_queue 外部方法优先级推断：
    # 档 2：ADB / DA-ADB / MOGB 首场测峰；档 4：MOGB / DA-ADB 其余；档 5：ADB 其余
    fallback: list[tuple[int, int, tuple, str, PendingJob]] = []
    for m in PILOT_ORDER:
        if m not in ps.pilot_peaks:
            jb = PendingJob(f"P3w1-banking-75-40-{m}", m, True, priority=2, case=("banking", 75, 40, m))
            if allowed_ids is not None and jb.id not in allowed_ids:
                continue
            est = job_estimate_bytes(jb, ps, budget_bytes) or (22 * GIB)
            fallback.append((2, -est, jb.case, jb.id, jb))
    for m in EXTERNAL:
        if m in ps.pilot_peaks:
            prio = 4 if m in ("MOGB", "DA-ADB") else 5
            jb = PendingJob(f"P3w1-*-{m}", m, False, priority=prio, case=("", 0, 0, m))
            est = job_estimate_bytes(jb, ps, budget_bytes) or 0
            fallback.append((prio, -est, jb.case, jb.id, jb))
    fallback.sort(key=lambda x: x[:4])
    return [x[4] for x in fallback]


def _format_gate(job: PendingJob, est_mib: int, ps: Optional[PeakStatus]) -> str:
    pilot_peaks = ps.pilot_peaks if ps else {}
    if job.pilot and job.method not in pilot_peaks:
        return f"{job.method} 首次测峰（BANKING 75%、seed 40）：预留估值 {est_mib} MiB ({gib_str(est_mib)}) + 4 GiB 余量"
    return f"{job.method}（优先级 P{job.priority}）：估值 {est_mib} MiB ({gib_str(est_mib)}) + 4 GiB 余量"


@dataclass
class NdosProfile:
    when_peaks_unknown: str = "assume_pilot"   # assume_pilot：按首场共享卡 26 GiB 门槛保守判断；block：显示待复核
    accept_any_pending: bool = True             # 默认与 wave1_queue.next_job 一致：大任务放不下时继续向后找可运行任务
    live_engine: object = None                  # 可选：直连本机 wave1_queue.py 的 LiveQueueEngine（单一数据源）

    def evaluate(self, r: GpuReading, ps: Optional[PeakStatus], max_age_s: float, now=None,
                 include_shield: bool = True,
                 allowed_ids: Optional[set[str] | frozenset[str]] = None,
                 shard_id: Optional[str] = None) -> Verdict:
        stale = staleness(r, max_age_s, now)
        if stale:
            return Verdict(None, f"待复核：{stale}", "NDOS E5", "", shard_id=shard_id,
                           raw_free_mib=r.free_mib, review_required=True)
        incons = evidence_inconsistency(r)
        if incons:
            return Verdict(None, f"待复核：{incons}", "NDOS E5", "", shard_id=shard_id,
                           raw_free_mib=r.free_mib, review_required=True)
        eff_free = effective_free_mib(r, include_shield=include_shield)
        if eff_free is None:
            return Verdict(None, "待复核：空闲显存未知", "NDOS E5", "", shard_id=shard_id,
                           raw_free_mib=r.free_mib, review_required=True)

        excl, excl_txt = exclusive_status(r)
        if self.live_engine is not None and r.total_mib is not None:
            try:
                budget_b = self.live_engine.available_budget(r.total_mib, eff_free, r.ours_used_mib or 0, r.budget_limit_gib)
            except Exception:  # noqa: BLE001
                budget_b = compute_budget_bytes(r, include_shield=include_shield)
        else:
            budget_b = compute_budget_bytes(r, include_shield=include_shield)
        assert budget_b is not None
        budget_mib = budget_b // MIB
        eff_free_b = eff_free * MIB
        proj_mib = eff_free if (include_shield and r.shield_mib > 0) else None
        shield_hint = (
            f"（实测空闲 {r.free_mib} MiB + 护航 {r.shield_mib} MiB → 预计 {eff_free} MiB）"
            if proj_mib is not None else ""
        )

        active: list[ActiveAttempt] = list(r.active_jobs or [])
        active_ids = {a.id for a in active}
        reserved_b = sum(max(0, a.estimate_bytes) for a in active)

        # 规则 1 & 5-6：若本队列首场测峰正在进行，即使仍有大量空闲显存也等待首场结束（外部用户进程不触发此限制）
        active_pilots = [a for a in active if a.pilot]
        if active_pilots:
            ap = active_pilots[0]
            ap_est_mib = ceil_div(ap.estimate_bytes, MIB) if ap.estimate_bytes else max(0, budget_mib - 4096)
            return Verdict(
                False,
                f"首场测峰 {ap.id} 正在进行，本队列等待首场结束（空闲 {eff_free} MiB，预算 B = {budget_mib} MiB，{excl_txt}）",
                f"{ap.method} 首场测峰运行中（估值 {ap_est_mib} MiB）",
                ap.method,
                MIN_BUDGET_BYTES // MIB,
                False,
                excl_txt,
                budget_mib=budget_mib,
                estimate_mib=ap_est_mib,
                projected_free_mib=proj_mib,
                job_id=ap.id,
                shard_id=shard_id,
            )

        prefix = ""
        if ps is None or not ps.readable:
            if self.when_peaks_unknown == "block":
                return Verdict(None, "待复核：测峰状态未知（结果目录不可读）", "NDOS E5", "",
                               budget_mib=budget_mib, projected_free_mib=proj_mib, shard_id=shard_id)
            prefix = "测峰状态未知，按首场共享卡 26 GiB 门槛判断；"
            candidates_all = [PendingJob("P3w1-banking-75-40-?", "未知方法", True, priority=2, case=("banking", 75, 40, "?"))]
        else:
            raw_jobs = head_jobs(ps, budget_b, allowed_ids=allowed_ids)
            if not raw_jobs and not active:
                done_lbl = f"分片 {shard_id} 已无待跑场次" if shard_id else "队列中已无待跑场次"
                return Verdict(False, done_lbl, "已全部完成", "",
                               budget_mib=budget_mib, projected_free_mib=proj_mib, shard_id=shard_id)
            candidates_all = [j for j in raw_jobs if j.id not in active_ids]
            if not candidates_all:
                return Verdict(False, f"当前 {len(active)} 场任务运行中，其余待跑需等首场测峰结果发布（{excl_txt}）",
                               "等待运行中任务结束", "", MIN_BUDGET_BYTES // MIB, False, excl_txt,
                               budget_mib=budget_mib, projected_free_mib=proj_mib, shard_id=shard_id)

        # 过滤出在当前 active 状态下允许尝试的任务（首场测峰要求本实验当前无活动任务 active == []）
        eligible: list[tuple[PendingJob, int]] = []
        for j in candidates_all:
            if j.pilot and active:
                continue
            req_b = job_estimate_bytes(j, ps, budget_b)
            if req_b is not None:
                eligible.append((j, req_b))

        if not eligible:
            j_wait = candidates_all[0]
            est_m = ceil_div(job_estimate_bytes(j_wait, ps, budget_b) or (22 * GIB), MIB)
            return Verdict(
                False,
                prefix + f"本队列已有 {len(active)} 场活动任务，首场测峰 {j_wait.method} 须等本队列活动任务结束后单独运行（{excl_txt}）",
                _format_gate(j_wait, est_m, ps),
                j_wait.method,
                MIN_BUDGET_BYTES // MIB,
                False,
                excl_txt,
                budget_mib=budget_mib,
                estimate_mib=est_m,
                projected_free_mib=proj_mib,
                job_id=j_wait.id,
                shard_id=shard_id,
            )

        # 规则 1 & 2：总预算门槛 B >= 26 GiB (26,624 MiB)
        j0, req0 = eligible[0]
        est0_mib = ceil_div(req0, MIB)
        gate0 = _format_gate(j0, est0_mib, ps)
        floor_mib = MIN_BUDGET_BYTES // MIB
        is_unknown_pilot0 = j0.pilot and j0.method not in (ps.pilot_peaks if ps else {})
        job_need0_mib = floor_mib if is_unknown_pilot0 else ceil_div(req0 + MARGIN_BYTES, MIB)
        raw_free_str = f"{r.free_mib:,}" if r.free_mib is not None else "未知"
        if budget_b < MIN_BUDGET_BYTES:
            need_m = floor_mib if is_unknown_pilot0 else max(floor_mib, job_need0_mib)
            if r.budget_limit_gib is not None and (not math.isfinite(r.budget_limit_gib) or r.budget_limit_gib * GIB < MIN_BUDGET_BYTES):
                why = (
                    f"实测空闲 {raw_free_str} MiB，本场需 {job_need0_mib:,} MiB，另需满足预算 ≥{floor_mib:,} MiB"
                    f"（预算 B = {budget_mib} MiB ({gib_str(budget_mib)}) < 26624 MiB，平台容器预算上限 {r.budget_limit_gib:g} GiB，{excl_txt}）"
                )
            else:
                why = (
                    f"实测空闲 {raw_free_str} MiB，本场需 {job_need0_mib:,} MiB，另需满足预算 ≥{floor_mib:,} MiB"
                    f"（预算 B = {budget_mib} MiB < 26624 MiB{shield_hint}；可共卡，{excl_txt}）"
                )
            return Verdict(False, prefix + why, gate0, j0.method, need_m, False, excl_txt,
                           budget_mib=budget_mib, estimate_mib=est0_mib, projected_free_mib=proj_mib,
                           job_id=j0.id, shard_id=shard_id, job_need_mib=job_need0_mib,
                           budget_floor_mib=floor_mib, raw_free_mib=r.free_mib)

        # 规则 2 & 3：若直连了本机 wave1_queue.py 引擎，直接由上游 next_job 选出最优可运行任务；否则用内置等价扫描
        scan_list = eligible if self.accept_any_pending else eligible[:1]
        if self.live_engine is not None and self.accept_any_pending:
            try:
                chosen = self.live_engine.select_next(
                    [j for j, _ in eligible],
                    (ps.pilot_peaks if ps else {}),
                    active,
                    budget_b,
                    eff_free_b,
                )
            except Exception:  # noqa: BLE001
                chosen = "FALLBACK"
            if chosen != "FALLBACK":
                if chosen is not None:
                    chosen_id, req_b = chosen
                    j = next((jb for jb, _ in eligible if jb.id == chosen_id), eligible[0][0])
                    est_mib = ceil_div(req_b, MIB)
                    is_unknown_pilot = j.pilot and j.method not in (ps.pilot_peaks if ps else {})
                    need_mib = floor_mib if is_unknown_pilot else ceil_div(req_b + MARGIN_BYTES, MIB)
                    skip_note = f"队首 {j0.method} 暂放不下，顺延放行 {j.method}；" if j.id != j0.id else ""
                    pend_rel = bool(include_shield and r.shield_mib > 0)
                    reason = (
                        f"{skip_note}实测空闲 {raw_free_str} MiB，本场需 {need_mib:,} MiB，预算 B = {budget_mib} MiB ≥ 26624 MiB"
                        f"{shield_hint}（可共卡，{excl_txt}）"
                    )
                    return Verdict(
                        True,
                        prefix + reason,
                        _format_gate(j, est_mib, ps),
                        j.method,
                        need_mib,
                        False,
                        excl_txt,
                        budget_mib=budget_mib,
                        estimate_mib=est_mib,
                        projected_free_mib=proj_mib,
                        job_id=j.id,
                        shard_id=shard_id,
                        job_need_mib=need_mib,
                        budget_floor_mib=floor_mib,
                        raw_free_mib=r.free_mib,
                        shield_pending_release=pend_rel,
                    )
                scan_list = []

        for idx, (j, req_b) in enumerate(scan_list):
            cond_budget = (reserved_b + req_b <= budget_b - MARGIN_BYTES)
            cond_free = (eff_free_b >= req_b + MARGIN_BYTES)
            if cond_budget and cond_free:
                est_mib = ceil_div(req_b, MIB)
                is_unknown_pilot = j.pilot and j.method not in (ps.pilot_peaks if ps else {})
                need_mib = floor_mib if is_unknown_pilot else ceil_div(req_b + MARGIN_BYTES, MIB)
                skip_note = f"队首 {j0.method} 暂放不下，顺延放行 {j.method}；" if idx > 0 else ""
                pend_rel = bool(include_shield and r.shield_mib > 0)
                reason = (
                    f"{skip_note}实测空闲 {raw_free_str} MiB，本场需 {need_mib:,} MiB，预算 B = {budget_mib} MiB ≥ 26624 MiB"
                    f"{shield_hint}（可共卡，{excl_txt}）"
                )
                return Verdict(
                    True,
                    prefix + reason,
                    _format_gate(j, est_mib, ps),
                    j.method,
                    need_mib,
                    False,
                    excl_txt,
                    budget_mib=budget_mib,
                    estimate_mib=est_mib,
                    projected_free_mib=proj_mib,
                    job_id=j.id,
                    shard_id=shard_id,
                    job_need_mib=need_mib,
                    budget_floor_mib=floor_mib,
                    raw_free_mib=r.free_mib,
                    shield_pending_release=pend_rel,
                )

        # 无任务可启动：保留原有两条准入判断，同时显式列出预算下限、本场所需空闲、实测空闲和预算
        usable_mib = (budget_b - MARGIN_BYTES) // MIB
        if reserved_b + req0 > budget_b - MARGIN_BYTES:
            res_mib = ceil_div(reserved_b, MIB)
            sum_mib = ceil_div(reserved_b + req0, MIB)
            need_m = ceil_div(reserved_b + req0 + MARGIN_BYTES, MIB)
            why = (
                f"实测空闲 {raw_free_str} MiB，本场需 {job_need0_mib:,} MiB，另需满足预算 ≥{floor_mib:,} MiB"
                f"（预算 B = {budget_mib} MiB{shield_hint}；活动估值 {res_mib} MiB + 新任务估值 {est0_mib} MiB = {sum_mib} MiB > "
                f"B - 4 GiB ({usable_mib} MiB)，{excl_txt}）"
            )
        elif eff_free_b < req0 + MARGIN_BYTES:
            need_m = ceil_div(req0 + MARGIN_BYTES, MIB)
            why = (
                f"实测空闲 {raw_free_str} MiB，本场需 {job_need0_mib:,} MiB，另需满足预算 ≥{floor_mib:,} MiB"
                f"（空闲 {eff_free} MiB < {need_m} MiB；预算 B = {budget_mib} MiB{shield_hint}，可共卡，{excl_txt}）"
            )
        else:
            need_m = max(floor_mib, job_need0_mib)
            why = (
                f"实测空闲 {raw_free_str} MiB，本场需 {job_need0_mib:,} MiB，另需满足预算 ≥{floor_mib:,} MiB"
                f"（预算 B = {budget_mib} MiB{shield_hint}；上游 wave1_queue.next_job 判定暂不放行，{excl_txt}）"
            )
        return Verdict(
            False,
            prefix + why,
            gate0,
            j0.method,
            need_m,
            False,
            excl_txt,
            budget_mib=budget_mib,
            estimate_mib=est0_mib,
            projected_free_mib=proj_mib,
            job_id=j0.id,
            shard_id=shard_id,
            job_need_mib=job_need0_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=r.free_mib,
        )
