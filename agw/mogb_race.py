"""MOGB 双卡竞跑只读监控与本机安全收件模块（严格遵循 monitor_contract.json runtime.mogb_race）。

核心原则：
1. 监控端不再自行计算 MOGB 准入，直接只读展示 `status-{A,B}.json` 中 worker 给出的状态、本场需求与原因；
2. 严禁自动清锁（不删除/修改 `claims/<run_id>` 或 `owner.json`）；状态过期时展示上次更新时间并提示核实 PID 与子进程；
3. 抢到锁后的 `claimed_rechecking_vram` 绝不显示为“正在训练”，仅 `training`（或确认活跃训练子进程）显示正在训练；
4. 本机收件在拥有 `sampler` 的线程上串行调用 `ops.mogb.receive_local.receive`，断线自动切到另一张卡重试；
   预览包与不足 45 场绝不触发上传；容器绝不接收 GitHub 凭据；保留手工下载到同一 `inbox` 目录的入口。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .models import GIB_MIB, MIB, GpuReading, Verdict, ceil_div, gib_str

RACE_MARKER = "__AGW_MOGB_RACE__"

_RACE_READ_PY = r"""
import glob, json, os, sys
root = sys.argv[1]
res_rel = sys.argv[2] if len(sys.argv) > 2 else ""
roles = [x for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["A", "B"]) if x]
st_tpl = sys.argv[4] if len(sys.argv) > 4 else "status-{ROLE}.json"
halt_name = sys.argv[5] if len(sys.argv) > 5 else "HALTED.json"
if not os.path.isdir(root):
    print("__AGW_MOGB_RACE__" + json.dumps({"readable": False, "error": f"目录不存在或不可读: {root}"}))
    sys.exit(0)
def rj(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None
statuses = {}
for role in roles:
    sp = os.path.join(root, st_tpl.replace("{ROLE}", role))
    if os.path.isfile(sp):
        obj = rj(sp)
        if isinstance(obj, dict):
            obj["_mtime"] = os.path.getmtime(sp)
            statuses[role] = obj
claims = {}
cdir = os.path.join(root, "claims")
if os.path.isdir(cdir):
    for d in sorted(os.listdir(cdir)):
        op = os.path.join(cdir, d, "owner.json")
        if os.path.isfile(op):
            obj = rj(op)
            if isinstance(obj, dict):
                obj["_mtime"] = os.path.getmtime(op)
                claims[d] = obj
        elif os.path.isdir(os.path.join(cdir, d)):
            claims[d] = {"run_id": d, "_missing_owner": True, "_mtime": os.path.getmtime(os.path.join(cdir, d))}
backoffs = {}
bdir = os.path.join(root, "backoff")
if os.path.isdir(bdir):
    for fn in sorted(os.listdir(bdir)):
        if fn.endswith(".json"):
            bp = os.path.join(bdir, fn)
            obj = rj(bp)
            if isinstance(obj, dict):
                backoffs[fn[:-5]] = obj
fallbacks = {}
fbdir = os.path.join(root, "fallback")
if os.path.isdir(fbdir):
    for fn in sorted(os.listdir(fbdir)):
        if fn.endswith(".json"):
            fbp = os.path.join(fbdir, fn)
            obj = rj(fbp)
            if isinstance(obj, dict):
                fallbacks[fn[:-5]] = obj
halted = None
hp = os.path.join(root, halt_name)
if os.path.isfile(hp):
    halted = rj(hp) or {"raw": open(hp, encoding="utf-8", errors="replace").read(300)}
res_root = os.path.normpath(os.path.join(root, res_rel)) if res_rel else os.path.normpath(os.path.join(root, "..", "managed-jobs", "mogb-race-v1"))
failed_runs = []
fdir = os.path.join(res_root, "runs", "failed")
if os.path.isdir(fdir):
    for fp in sorted(glob.glob(os.path.join(fdir, "*-try*", "failure.json")))[-30:]:
        obj = rj(fp)
        if isinstance(obj, dict):
            rid = os.path.basename(os.path.dirname(fp)).rsplit("-try", 1)[0]
            failed_runs.append({
                "id": rid,
                "attempt": obj.get("attempt"),
                "oom": bool(obj.get("oom")),
                "counted_retry": obj.get("counted_retry"),
                "external_evidence": bool(obj.get("external_evidence")),
                "reason": str(obj.get("reason") or "")[:120],
                "at": obj.get("at"),
                "gpu_uuid": obj.get("gpu_uuid"),
            })
monitor_csv = {}
for role in roles:
    cp = os.path.join(res_root, f"gpu_monitor-{role}.csv")
    if os.path.isfile(cp):
        try:
            lns = [x for x in open(cp, encoding="utf-8", errors="replace").read().splitlines() if x.strip()]
            if len(lns) >= 2:
                monitor_csv[role] = lns[-1][:300]
        except Exception:
            pass
print("__AGW_MOGB_RACE__" + json.dumps({
    "readable": True,
    "root": root,
    "result_root": res_root,
    "enabled_file": os.path.isfile(os.path.join(root, "ENABLED")),
    "statuses": statuses,
    "claims": claims,
    "backoffs": backoffs,
    "fallbacks": fallbacks,
    "halted": halted,
    "failed_runs": failed_runs,
    "monitor_csv": monitor_csv,
    "preview_exists": os.path.isfile(os.path.join(root, "mogb-preview.zip")),
    "full_archive_exists": os.path.isfile(os.path.join(root, "mogb-45-receipts.zip")),
}, ensure_ascii=False))
""".strip()

_RACE_READ_Z = base64.b64encode(zlib.compress(_RACE_READ_PY.encode("utf-8"), 9)).decode("ascii")
_RACE_LOADER = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{_RACE_READ_Z}')))"


def race_state_command(race_cfg: dict) -> str:
    """生成容器内只读采集 MOGB 竞跑状态的命令（不写不删任何锁或状态文件）。"""
    import shlex

    root = str(race_cfg.get("root") or "")
    res_rel = str(race_cfg.get("result_root") or "../managed-jobs/mogb-race-v1")
    roles = ",".join(str(r) for r in (race_cfg.get("roles") or ["A", "B"]))
    st_tpl = str(race_cfg.get("state") or "status-{ROLE}.json")
    halt_name = str(race_cfg.get("halt") or "HALTED.json")
    args = " ".join(shlex.quote(x) for x in (root, res_rel, roles, st_tpl, halt_name))
    return f'_r="{_RACE_LOADER}"; (command -v python3 >/dev/null 2>&1 && python3 -c "$_r" {args} || python -c "$_r" {args}) 2>&1'


def parse_race_state(output: str, read_at: Optional[float] = None) -> "MogbRaceSnapshot":
    now = time.time() if read_at is None else read_at
    for ln in (output or "").splitlines():
        if RACE_MARKER in ln:
            raw = ln.split(RACE_MARKER, 1)[1].strip()
            try:
                doc = json.loads(raw)
                return MogbRaceSnapshot.from_dict(doc, read_at=now)
            except Exception as e:  # noqa: BLE001
                return MogbRaceSnapshot(readable=False, read_at=now, error=f"解析竞跑状态失败：{e}")
    return MogbRaceSnapshot(readable=False, read_at=now, error="竞跑状态读取无输出")


def _parse_iso_ts(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None
    return None


@dataclass
class MogbRaceSnapshot:
    readable: bool
    read_at: float
    root: str = ""
    result_root: str = ""
    enabled_file: bool = False
    statuses: dict[str, dict] = field(default_factory=dict)
    claims: dict[str, dict] = field(default_factory=dict)
    backoffs: dict[str, dict] = field(default_factory=dict)
    fallbacks: dict[str, dict] = field(default_factory=dict)
    halted: Optional[dict] = None
    failed_runs: list[dict] = field(default_factory=list)
    monitor_csv: dict[str, str] = field(default_factory=dict)
    preview_exists: bool = False
    full_archive_exists: bool = False
    error: Optional[str] = None
    source: str = ""

    @classmethod
    def from_dict(cls, doc: dict, read_at: Optional[float] = None, source: str = "") -> "MogbRaceSnapshot":
        now = time.time() if read_at is None else read_at
        if not isinstance(doc, dict) or not doc.get("readable"):
            return cls(
                readable=False,
                read_at=now,
                error=str((doc or {}).get("error") or "竞跑目录不可读"),
                source=source,
            )
        return cls(
            readable=True,
            read_at=now,
            root=str(doc.get("root") or ""),
            result_root=str(doc.get("result_root") or ""),
            enabled_file=bool(doc.get("enabled_file", False)),
            statuses=dict(doc.get("statuses") or {}),
            claims=dict(doc.get("claims") or {}),
            backoffs=dict(doc.get("backoffs") or {}),
            fallbacks=dict(doc.get("fallbacks") or {}),
            halted=doc.get("halted") if isinstance(doc.get("halted"), dict) else None,
            failed_runs=list(doc.get("failed_runs") or []),
            monitor_csv=dict(doc.get("monitor_csv") or {}),
            preview_exists=bool(doc.get("preview_exists", False)),
            full_archive_exists=bool(doc.get("full_archive_exists", False)),
            source=source,
        )

    def active_backoffs(self, now: float) -> dict[str, dict]:
        out = {}
        for rid, bo in (self.backoffs or {}).items():
            ra = bo.get("retry_after")
            if isinstance(ra, (int, float)) and float(ra) > now:
                out[rid] = bo
        return out


WORKER_STATE_ZH = {
    "waiting_for_vram": "等待显存",
    "waiting_for_owner": "另一卡已认领",
    "waiting_for_owner_or_backoff": "另一卡已认领 / 退避等待",
    "claimed_rechecking_vram": "已认领，二次显存复核中",
    "scanning": "扫描候选中",
    "training": "训练运行中",
    "halted": "共享队列已暂停",
    "complete": "本批 MOGB 已完成",
}


def build_race_verdict(
    role: Optional[str],
    r: GpuReading,
    race_snap: Optional[MogbRaceSnapshot],
    race_cfg: dict,
    admission_cfg: Optional[dict] = None,
    samp: Any = None,
    now: Optional[float] = None,
    stale_s: float = 90.0,
) -> tuple[Verdict, dict]:
    """直接按共享盘 status-{ROLE}.json + claims + HALTED.json 构建只读展示 Verdict，不自行重复计算准入。"""
    t = time.time() if now is None else now
    ad = admission_cfg or {}
    floor_gib = int(ad.get("min_budget_gib", 26) or 26)
    margin_gib = int(ad.get("margin_gib", 4) or 4)
    floor_mib = floor_gib * GIB_MIB
    margin_mib = margin_gib * GIB_MIB
    raw_free = r.free_mib
    raw_free_s = f"{raw_free:,}" if raw_free is not None else "未知"

    meta: dict[str, Any] = {
        "mode": "mogb_race",
        "role": role,
        "worker_state": None,
        "worker_state_zh": "待复核",
        "worker_run_id": None,
        "worker_pid": None,
        "worker_host": None,
        "worker_updated_at": None,
        "worker_stale": False,
        "worker_stale_age_s": None,
        "worker_estimate_mib": None,
        "worker_need_mib": None,
        "worker_free_mib": None,
        "worker_budget_mib": None,
        "claims": {},
        "active_backoffs": {},
        "halted": None,
        "recovery_cmd": (
            f"bash {race_cfg.get('root', '')}/{race_cfg.get('launcher', 'run-mogb-race.sh')} {role}"
            if (race_cfg.get("root") and role) else None
        ),
    }

    if race_snap is None or not race_snap.readable:
        err = race_snap.error if race_snap else "尚未读取共享盘竞跑状态"
        v = Verdict(
            None,
            f"待复核：未读到 MOGB 竞跑状态（{err}）",
            "MOGB 竞跑（读取中）",
            "MOGB",
            budget_mib=None,
            raw_free_mib=raw_free,
            budget_floor_mib=floor_mib,
            shard_id=role,
            review_required=True,
        )
        return v, meta

    meta["claims"] = {
        rid: {
            "role": c.get("role"),
            "gpu_uuid": c.get("gpu_uuid"),
            "pid": c.get("pid"),
            "host": c.get("host"),
            "at": c.get("at"),
            "estimate_bytes": c.get("estimate_bytes"),
        }
        for rid, c in sorted((race_snap.claims or {}).items())
    }
    act_bo = race_snap.active_backoffs(t)
    meta["active_backoffs"] = {
        rid: {"retry_after": bo.get("retry_after"), "reason": bo.get("reason")}
        for rid, bo in sorted(act_bo.items())
    }
    meta["halted"] = race_snap.halted

    st = race_snap.statuses.get(role) if role else None
    if not isinstance(st, dict):
        reason = f"待复核：缺少 status-{role or '?'}.json（请核实 worker 进程与子进程，禁止自动清锁）"
        meta["worker_stale"] = True
        v = Verdict(
            None,
            reason,
            "MOGB 竞跑",
            "MOGB",
            raw_free_mib=raw_free,
            budget_floor_mib=floor_mib,
            shard_id=role,
            review_required=True,
        )
        return v, meta

    w_state = str(st.get("state") or "unknown")
    w_run_id = st.get("run_id") or None
    w_pid = st.get("pid")
    w_host = st.get("host")
    w_updated_raw = st.get("updated_at")
    w_updated_ts = _parse_iso_ts(w_updated_raw)
    if w_updated_ts is None and isinstance(st.get("_mtime"), (int, float)):
        w_updated_ts = float(st["_mtime"])
    age_s = (t - w_updated_ts) if w_updated_ts is not None else None
    is_stale = bool(age_s is not None and age_s > stale_s and w_state != "complete")

    est_bytes = st.get("estimate_bytes")
    est_mib = ceil_div(int(est_bytes), MIB) if isinstance(est_bytes, (int, float)) and est_bytes > 0 else None
    # 若未来 worker 直接在 status-{ROLE}.json 给出 need_mib / required_free_mib / need_bytes，优先直接透传！
    w_explicit_need = st.get("need_mib") or st.get("required_free_mib")
    w_explicit_need_b = st.get("need_bytes") or st.get("required_free_bytes")
    if isinstance(w_explicit_need, (int, float)) and w_explicit_need > 0:
        job_need_mib = int(w_explicit_need)
    elif isinstance(w_explicit_need_b, (int, float)) and w_explicit_need_b > 0:
        job_need_mib = ceil_div(int(w_explicit_need_b), MIB)
    elif est_mib is not None:
        job_need_mib = est_mib + margin_mib
    else:
        job_need_mib = None

    w_free_mib = int(st["free_mib"]) if isinstance(st.get("free_mib"), (int, float)) else None
    w_budget_b = st.get("budget_bytes")
    w_budget_mib = int(w_budget_b) // MIB if isinstance(w_budget_b, (int, float)) and w_budget_b >= 0 else None
    w_reason_extra = str(st.get("reason") or "").strip()

    meta.update({
        "worker_state": w_state,
        "worker_state_zh": WORKER_STATE_ZH.get(w_state, f"worker:{w_state}"),
        "worker_run_id": w_run_id,
        "worker_pid": w_pid,
        "worker_host": w_host,
        "worker_updated_at": w_updated_raw,
        "worker_stale": is_stale,
        "worker_stale_age_s": round(age_s, 1) if age_s is not None else None,
        "worker_estimate_mib": est_mib,
        "worker_need_mib": job_need_mib,
        "worker_free_mib": w_free_mib,
        "worker_budget_mib": w_budget_mib,
    })

    # 候选门槛描述完全取自 worker 上报的 run_id 与 estimate_bytes
    if w_run_id and est_mib is not None:
        gate = f"MOGB（worker 候选 {w_run_id}）：估值 {est_mib:,} MiB ({gib_str(est_mib)}) + {margin_gib} GiB 余量"
    elif w_run_id:
        gate = f"MOGB（worker 候选 {w_run_id}）"
    else:
        gate = "MOGB 双卡竞跑"

    eff_budget_mib = w_budget_mib if w_budget_mib is not None else (
        (raw_free + int(r.ours_used_mib or 0)) if raw_free is not None else None
    )
    need_part = f"本场需 {job_need_mib:,} MiB" if job_need_mib is not None else "本场需求待 worker 报告"
    bud_part = f"worker 预算 B = {eff_budget_mib:,} MiB" if eff_budget_mib is not None else "预算未知"
    w_free_part = f"worker 报空闲 {w_free_mib:,} MiB" if w_free_mib is not None else ""

    # 1) 共享队列 HALTED.json
    if race_snap.halted is not None or w_state == "halted":
        h_doc = race_snap.halted or {}
        h_reason = str(h_doc.get("reason") or w_reason_extra or "见 HALTED.json")[:140]
        h_run = h_doc.get("run_id") or w_run_id or ""
        meta["worker_state_zh"] = "共享队列已暂停（HALTED.json）"
        v = Verdict(
            False,
            f"共享队列已暂停（HALTED.json：{h_run} {h_reason}；禁止自动清锁，请人工核查）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 2) 状态文件过期 -> 待复核（显示上次更新时间，核实 PID 和子进程，严禁自动清锁）
    if is_stale:
        ts_lbl = str(w_updated_raw or "未知")
        meta["worker_state_zh"] = "状态过期（待复核）"
        t_pids = list(getattr(samp, "train_pids", []) or []) if samp else []
        v = Verdict(
            None,
            f"待复核：status-{role}.json 已过期 {int(age_s or 0)}s（上次更新 {ts_lbl}；worker PID={w_pid}，容器训练子进程={t_pids or '无'}；请核实 PID 与子进程后再处理，禁止自动清锁）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
            review_required=True,
        )
        return v, meta

    # 3) 认领后二次显存检查（严禁显示为“正在训练”！）
    if w_state == "claimed_rechecking_vram":
        v = Verdict(
            False,
            f"已认领 {w_run_id or '?'}，正在执行二次显存复核（尚未开始训练；实测空闲 {raw_free_s} MiB，{need_part}，{bud_part}）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 4) 另一卡已认领 / 退避等待
    if w_state in ("waiting_for_owner", "waiting_for_owner_or_backoff"):
        c_desc = [
            f"{rid}(角色 {c.get('role') or '?'} / {str(c.get('gpu_uuid') or '')[:14]})"
            for rid, c in sorted((race_snap.claims or {}).items())
        ]
        bo_desc = [
            f"{rid}(退避至 {int(max(0, float(bo['retry_after']) - t))}s 后)"
            for rid, bo in sorted(act_bo.items())
        ]
        detail_parts = []
        if c_desc:
            detail_parts.append("当前认领: " + ", ".join(c_desc))
        if bo_desc:
            detail_parts.append("外部 OOM 退避: " + ", ".join(bo_desc))
        if w_reason_extra:
            detail_parts.append(w_reason_extra)
        detail = "；".join(detail_parts) or "等待其他卡释放认领或退避结束"
        lbl = "另一卡已认领" if (c_desc and not bo_desc) else "另一卡已认领 / 退避等待"
        meta["worker_state_zh"] = lbl
        v = Verdict(
            False,
            f"{lbl}（{detail}；实测空闲 {raw_free_s} MiB，{bud_part}；保留 worker 等待下一场竞争）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 5) 正在训练（直接显示实际 GPU UUID、角色和 run_id）
    if w_state == "training":
        gpu_actual = st.get("gpu_uuid") or r.uuid or "未知"
        t_pids = list(getattr(samp, "train_pids", []) or []) if samp else []
        pid_hint = f"，PID={','.join(str(x) for x in t_pids)}" if t_pids else ""
        v = Verdict(
            False,
            f"训练运行中：角色 {role} · {w_run_id or '?'}（实际卡 {gpu_actual}{pid_hint}；实测空闲 {raw_free_s} MiB，{bud_part}）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 6) 等待显存（直接展示 worker 上报的本场需求、实测空闲与预算）
    if w_state == "waiting_for_vram":
        extra_s = f"；{w_reason_extra}" if w_reason_extra else ""
        wf_s = f"，{w_free_part}" if w_free_part else ""
        v = Verdict(
            False,
            f"等待显存（worker 报告）：实测空闲 {raw_free_s} MiB，{need_part}（{bud_part}{wf_s}，预算下限参考 ≥{floor_mib:,} MiB{extra_s}）",
            gate,
            "MOGB",
            need_mib=job_need_mib,
            budget_mib=eff_budget_mib,
            estimate_mib=est_mib,
            job_id=str(w_run_id or ""),
            shard_id=role,
            job_need_mib=job_need_mib,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 7) 全部完成
    if w_state == "complete":
        comp_n = st.get("completed", race_cfg.get("unique_runs", 45))
        v = Verdict(
            False,
            f"本批 MOGB 已全部完成（{comp_n}/{race_cfg.get('unique_runs', 45)}）",
            "MOGB 已全部完成",
            "MOGB",
            budget_mib=eff_budget_mib,
            job_id="",
            shard_id=role,
            budget_floor_mib=floor_mib,
            raw_free_mib=raw_free,
        )
        return v, meta

    # 8) scanning 或 Codex 未来新增的任意状态：无损透传展示！
    extra_s = f"：{w_reason_extra}" if w_reason_extra else ""
    v = Verdict(
        False,
        f"{meta['worker_state_zh']}{extra_s}（实测空闲 {raw_free_s} MiB，{need_part}，{bud_part}）",
        gate,
        "MOGB",
        need_mib=job_need_mib,
        budget_mib=eff_budget_mib,
        estimate_mib=est_mib,
        job_id=str(w_run_id or ""),
        shard_id=role,
        job_need_mib=job_need_mib,
        budget_floor_mib=floor_mib,
        raw_free_mib=raw_free,
    )
    return v, meta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_zip_summary(zip_path: Path) -> Optional[dict]:
    if not zip_path.is_file():
        return None
    try:
        sha = _sha256_file(zip_path)
        run_ids: list[str] = []
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                parts = info.filename.split("/")
                if len(parts) == 3 and parts[0] == "results" and parts[2] == "result.json":
                    run_ids.append(parts[1])
        run_ids.sort()
        return {
            "path": str(zip_path),
            "name": zip_path.name,
            "size_bytes": zip_path.stat().st_size,
            "sha256": sha,
            "count": len(run_ids),
            "run_ids": run_ids,
            "mtime": zip_path.stat().st_mtime,
        }
    except Exception as e:  # noqa: BLE001
        return {"path": str(zip_path), "name": zip_path.name, "error": f"{type(e).__name__}: {e}"}


def inspect_publication_state(
    repo_dir: Optional[str | Path],
    mogb_trained_completed: int = 0,
    mogb_total: int = 45,
    last_receive_event: Optional[dict] = None,
) -> dict:
    """检查并分开返回 MOGB 交付三态：训练完成 / 已取回 / 远端已确认。
    支持自动取回或用户手工下载到同一 `artifacts/mogb-publication/inbox` 目录。
    """
    base = Path(repo_dir) / "artifacts" / "mogb-publication" if repo_dir else None
    inbox = (base / "inbox") if base else None
    pub_file = (base / "PUBLISHED") if base else None

    full_info = inspect_zip_summary(inbox / "mogb-45-receipts.zip") if inbox else None
    preview_info = inspect_zip_summary(inbox / "mogb-preview.zip") if inbox else None

    # 兼容用户手工下载的其他 .zip 放入 inbox 目录
    manual_zips = []
    if inbox and inbox.is_dir():
        for zp in sorted(inbox.glob("*.zip")):
            if zp.name not in ("mogb-45-receipts.zip", "mogb-preview.zip"):
                s = inspect_zip_summary(zp)
                if s:
                    manual_zips.append(s)

    pub_commit = None
    if pub_file and pub_file.is_file():
        raw_c = pub_file.read_text(encoding="ascii", errors="ignore").strip().splitlines()
        if raw_c and re.fullmatch(r"[0-9a-f]{40}", raw_c[0].strip()):
            pub_commit = raw_c[0].strip()

    full_ready = bool(full_info and not full_info.get("error") and full_info.get("count") == mogb_total)
    if full_ready:
        received_status = f"已取回完整包 ({full_info['count']}/{mogb_total}, sha={full_info['sha256'][:12]})"
    elif preview_info and not preview_info.get("error"):
        received_status = f"已取回预览包 ({preview_info['count']} 场, sha={preview_info['sha256'][:12]}；完整包待齐 {mogb_total} 场)"
    elif manual_zips:
        received_status = f"收件箱发现手工包 ({manual_zips[-1]['name']}, {manual_zips[-1].get('count', '?')} 场)"
    else:
        received_status = "待取回（pending）"

    remote_status = f"远端已确认 ({pub_commit[:12]})" if pub_commit else f"未发布（须满 {mogb_total} 场由本机发布器推送）"

    return {
        "inbox_dir": str(inbox) if inbox else None,
        "trained_completed": int(mogb_trained_completed),
        "trained_total": int(mogb_total),
        "trained_status": f"{mogb_trained_completed}/{mogb_total}",
        "received_full": full_info,
        "received_preview": preview_info,
        "manual_zips": manual_zips,
        "received_full_ready": full_ready,
        "received_status": received_status,
        "remote_confirmed": bool(pub_commit),
        "published_commit": pub_commit,
        "remote_status": remote_status,
        "last_receive": dict(last_receive_event) if isinstance(last_receive_event, dict) else None,
    }


def _load_upstream_receive(repo_dir: str) -> Callable:
    repo_str = str(Path(repo_dir).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from ops.mogb.receive_local import receive  # type: ignore[import-not-found]

    return receive


class MogbLocalReceiver:
    """在拥有 sampler 的线程上串行调用 `ops.mogb.receive_local.receive`，支持双卡容错与预览包验证。"""

    def __init__(
        self,
        repo_dir: Optional[str],
        interval_s: float = 60.0,
        receive_fn: Optional[Callable] = None,
        logger: Optional[Callable[[str], None]] = None,
    ):
        self.repo_dir = repo_dir
        self.interval_s = max(10.0, float(interval_s))
        self._receive_fn = receive_fn
        self._log = logger or (lambda _m: None)
        self._busy = False
        self.next_poll_at: float = 0.0
        self.last_event: Optional[dict] = None
        self.receive_calls: int = 0

    def _get_receive_fn(self) -> Callable:
        if self._receive_fn is not None:
            return self._receive_fn
        if not self.repo_dir:
            raise RuntimeError("未配置 sync.repo_dir，无法导入 ops.mogb.receive_local.receive")
        return _load_upstream_receive(self.repo_dir)

    def run_once(self, sampler, targets: list, preview: bool = False, now: Optional[float] = None) -> dict:
        """串行执行一次取件；若某张卡断线/失败，自动在另一张可用卡重试。同一时间只运行一个取件操作。"""
        t = time.time() if now is None else now
        if self._busy:
            return {"status": "busy", "at": t, "preview": preview}
        if not targets:
            return {"status": "no_target", "at": t, "preview": preview}
        self._busy = True
        try:
            try:
                fn = self._get_receive_fn()
            except Exception as e:  # noqa: BLE001
                ev = {"status": "error", "at": t, "preview": preview, "errors": [f"导入取件模块失败: {type(e).__name__}: {e}"]}
                self.last_event = ev
                self._log(f"[MOGB取件失败] {ev['errors'][0]}")
                return ev
            errors: list[str] = []
            for req in targets:
                self.receive_calls += 1
                try:
                    res = fn(sampler, req, preview=preview)
                    if res == "pending":
                        ev = {"status": "pending", "via": getattr(req, "name", str(req)), "at": t, "preview": preview}
                        self.last_event = ev
                        return ev
                    p = Path(str(res))
                    info = inspect_zip_summary(p) or {"path": str(p)}
                    ev = {
                        "status": "received",
                        "via": getattr(req, "name", str(req)),
                        "at": t,
                        "preview": preview,
                        "path": str(p),
                        "sha256": info.get("sha256"),
                        "count": info.get("count"),
                        "run_ids": info.get("run_ids"),
                    }
                    self.last_event = ev
                    tag = "预览包" if preview else "完整收件包"
                    self._log(
                        f"[MOGB取件] 经 {ev['via']} 成功取回{tag}：{ev.get('count')} 场，"
                        f"sha256={str(ev.get('sha256') or '')[:16]}，路径 {ev['path']}"
                    )
                    return ev
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{getattr(req, 'name', str(req))}: {type(e).__name__}: {e}")
                    continue
            ev = {"status": "error", "at": t, "preview": preview, "errors": errors}
            self.last_event = ev
            self._log(f"[MOGB取件失败] 所有可用卡重试失败：{'；'.join(errors)[:200]}")
            return ev
        finally:
            self._busy = False

    def poll_if_due(self, sampler, targets: list, now: float) -> Optional[dict]:
        """每 60 秒在任一可用卡串行检查完整包（preview=False）；返回 pending 时下次再查。"""
        if now < self.next_poll_at or not targets:
            return None
        self.next_poll_at = now + self.interval_s
        return self.run_once(sampler, targets, preview=False, now=now)
