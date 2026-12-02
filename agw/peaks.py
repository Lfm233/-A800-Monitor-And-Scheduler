"""读取 E5 测峰结果、有效完成回执（含重复备份去重与冲突检测）及共享盘分片清单（queue_shards.json）。

结果目录可在本机（source=local）或容器/共享盘（source=container，经 JupyterLab 终端在实例内同时扫描共享盘恢复目录与 `/tmp/ndos-p2-newcard`）：
- 自动递归扫描最多 6 层子目录中的正式 `results/<job_id>/result.json`（跳过 attempts / failed / active 临时目录）；
- 同一 run_id 的内容完全一致的备份只计一次；若同一 run_id 出现内容不同的多份回执，单列冲突告警并排除出有效完成集合；
- 同步读取共享盘恢复目录下的 `queue_shards.json`（若存在），供双卡分片按 GPU UUID 匹配；
- 进度严格按“本波清单 ∩ 有效完成回执”计数（如 322 份历史完成 ID 中仅 126 份属于本波 244 场，剩 118 场）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import time
from typing import Optional

from .rules import EXTERNAL, PeakStatus, PendingJob

SKIP_DIRS = {"attempts", "failed", "active", ".git", "__pycache__", ".venv", "venv"}

REMOTE_SCRIPT = r'''
import datetime, hashlib, json, os, sys
shard_name = sys.argv[1] if len(sys.argv) > 1 else ""
roots = [p for p in sys.argv[2:] if p]
if not roots or not os.path.isdir(roots[0]):
    print("__AGW_PEAKS__" + json.dumps({"readable": False, "error": "目录不存在或不可读"})); sys.exit(0)
def _parse_ts(val):
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            return float(s)
        except Exception:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.datetime.fromisoformat(s).timestamp()
        except Exception:
            return None
    return None
skip = {"attempts", "failed", "active", ".git", "__pycache__", ".venv", "venv"}
jobs = {}
digests = {}
paths_by_id = {}
conflicts = {}
dup_count = 0
for root in roots:
    if not os.path.isdir(root):
        continue
    base_depth = root.rstrip("/").count("/")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip("/").count("/") - base_depth
        dirnames[:] = [d for d in dirnames if d not in skip and depth < 6]
        if "result.json" in filenames and os.path.basename(os.path.dirname(dirpath)) == "results":
            f = os.path.join(dirpath, "result.json")
            try:
                r = json.load(open(f, encoding="utf-8"))
                mt = os.path.getmtime(f)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            jid = os.path.basename(dirpath)
            if r.get("run_id") and str(r.get("run_id")) != jid:
                conflicts.setdefault(jid, {"run_id": jid, "paths": [], "digests": [], "reason": f"run_id 不匹配({r.get('run_id')})"})
                conflicts[jid]["paths"].append(f)
                continue
            canon = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            dig = hashlib.sha256(canon).hexdigest()
            paths_by_id.setdefault(jid, []).append(f)
            if jid in digests:
                if digests[jid] == dig:
                    dup_count += 1
                    continue
                c = conflicts.setdefault(jid, {"run_id": jid, "paths": list(paths_by_id[jid][:-1]), "digests": [digests[jid]], "reason": "同一 run_id 存在内容冲突的多份完成回执"})
                if f not in c["paths"]:
                    c["paths"].append(f)
                if dig not in c["digests"]:
                    c["digests"].append(dig)
                continue
            digests[jid] = dig
            g = r.get("gpu") or {}
            comp_ts = None
            for tk in ("finished_at", "completed_at", "ended_at", "timestamp"):
                comp_ts = _parse_ts(r.get(tk))
                if comp_ts is not None:
                    break
            jobs[jid] = {k: r.get(k) for k in ("stage", "dataset", "ratio", "seed", "method", "gpu_uuid", "container_id")}
            jobs[jid]["peak"] = g.get("peak_reserved_bytes")
            jobs[jid]["digest"] = dig[:16]
            jobs[jid]["completed_at"] = comp_ts if comp_ts is not None else mt
            jobs[jid]["mtime"] = mt
for c_jid in list(conflicts.keys()):
    jobs.pop(c_jid, None)
shards_raw = None
shards_path = None
shards_error = None
if shard_name:
    sp = shard_name if shard_name.startswith("/") else os.path.join(roots[0], shard_name)
    if os.path.isfile(sp):
        shards_path = sp
        try:
            shards_raw = json.load(open(sp, encoding="utf-8"))
        except Exception as e:
            shards_error = f"读取分片清单失败：{type(e).__name__}: {e}"
print("__AGW_PEAKS__" + json.dumps({
    "readable": True,
    "jobs": jobs,
    "conflicts": list(conflicts.values()),
    "duplicate_count": dup_count,
    "shards_raw": shards_raw,
    "shards_path": shards_path,
    "shards_error": shards_error,
}))
'''


def remote_command(root: str, globs: list[str] | None = None, extra_root: str = "/tmp/ndos-p2-newcard",
                   shard_manifest: Optional[str] = "queue_shards.json") -> str:
    sm_arg = shlex.quote(shard_manifest or "")
    args_str = f"{sm_arg} {shlex.quote(root)}" + (f" {shlex.quote(extra_root)}" if extra_root else "")
    return f"_agw_s={shlex.quote(REMOTE_SCRIPT)}; (command -v python3 >/dev/null 2>&1 && python3 -c \"$_agw_s\" {args_str} || python -c \"$_agw_s\" {args_str}) 2>&1"


def _parse_receipt_ts(val) -> Optional[float]:
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            return float(s)
        except Exception:
            pass
        try:
            from datetime import datetime
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None
    return None


def scan_local(root: str, globs: list[str] | None = None,
               extra_roots: Optional[list[str]] = None,
               shard_manifest: Optional[str] = "queue_shards.json") -> dict:
    if not os.path.isdir(root):
        return {"readable": False, "error": "目录不存在或不可读"}
    roots = [root] + [r for r in (extra_roots or []) if r and os.path.isdir(r)]
    jobs: dict[str, dict] = {}
    digests: dict[str, str] = {}
    paths_by_id: dict[str, list[str]] = {}
    conflicts: dict[str, dict] = {}
    dup_count = 0

    for cur_root in roots:
        root_norm = os.path.abspath(cur_root)
        base_depth = root_norm.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root_norm):
            depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and depth < 6]
            if "result.json" in filenames and os.path.basename(os.path.dirname(dirpath)) == "results":
                f = os.path.join(dirpath, "result.json")
                try:
                    with open(f, encoding="utf-8") as fp:
                        r = json.load(fp)
                    mt = os.path.getmtime(f)
                except Exception:
                    continue
                if not isinstance(r, dict):
                    continue
                jid = os.path.basename(dirpath)
                if r.get("run_id") and str(r.get("run_id")) != jid:
                    c = conflicts.setdefault(jid, {"run_id": jid, "paths": [], "digests": [], "reason": f"run_id 不匹配({r.get('run_id')})"})
                    c["paths"].append(f)
                    continue
                canon = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                dig = hashlib.sha256(canon).hexdigest()
                paths_by_id.setdefault(jid, []).append(f)
                if jid in digests:
                    if digests[jid] == dig:
                        dup_count += 1
                        continue
                    c = conflicts.setdefault(jid, {
                        "run_id": jid,
                        "paths": list(paths_by_id[jid][:-1]),
                        "digests": [digests[jid]],
                        "reason": "同一 run_id 存在内容冲突的多份完成回执",
                    })
                    if f not in c["paths"]:
                        c["paths"].append(f)
                    if dig not in c["digests"]:
                        c["digests"].append(dig)
                    continue
                digests[jid] = dig
                g = r.get("gpu") or {}
                comp_ts = None
                for tk in ("finished_at", "completed_at", "ended_at", "timestamp"):
                    comp_ts = _parse_receipt_ts(r.get(tk))
                    if comp_ts is not None:
                        break
                jobs[jid] = {k: r.get(k) for k in ("stage", "dataset", "ratio", "seed", "method", "gpu_uuid", "container_id")}
                jobs[jid]["peak"] = g.get("peak_reserved_bytes")
                jobs[jid]["digest"] = dig[:16]
                jobs[jid]["completed_at"] = comp_ts if comp_ts is not None else mt
                jobs[jid]["mtime"] = mt

    for c_jid in list(conflicts.keys()):
        jobs.pop(c_jid, None)

    shards_raw = None
    shards_path = None
    shards_error = None
    if shard_manifest:
        sp = shard_manifest if os.path.isabs(shard_manifest) else os.path.join(root, shard_manifest)
        if os.path.isfile(sp):
            shards_path = sp
            try:
                with open(sp, encoding="utf-8") as fp:
                    shards_raw = json.load(fp)
            except Exception as e:  # noqa: BLE001
                shards_error = f"读取分片清单失败：{type(e).__name__}: {e}"

    return {
        "readable": True,
        "jobs": jobs,
        "conflicts": list(conflicts.values()),
        "duplicate_count": dup_count,
        "shards_raw": shards_raw,
        "shards_path": shards_path,
        "shards_error": shards_error,
    }


def parse_remote(output: str) -> dict:
    for line in output.splitlines():
        if line.startswith("__AGW_PEAKS__"):
            return json.loads(line[len("__AGW_PEAKS__"):])
    return {"readable": False, "error": "读取脚本无输出"}


def load_manifest(path: Optional[str], e5_only: bool = False) -> Optional[list[PendingJob]]:
    if not path:
        return None
    if not os.path.isabs(path):
        from .config import TOOL_ROOT

        cand = os.path.join(str(TOOL_ROOT), path)
        if os.path.isfile(cand):
            path = cand
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    items = []
    for j in data["jobs"]:
        if e5_only and j.get("method") not in EXTERNAL:
            continue
        case = (j.get("dataset", ""), int(j.get("ratio", 0)), int(j.get("seed", 0)), j.get("method", ""))
        items.append(
            PendingJob(
                j["id"],
                j["method"],
                bool(j["pilot"]),
                j.get("estimate_bytes"),
                j.get("extra_bytes", 0),
                int(j.get("priority", 5)),
                case=case,
            )
        )
    return items


def to_status(scan: dict, source: str, manifest: Optional[list] = None, now: Optional[float] = None,
              precompleted_non_e5: bool = False) -> PeakStatus:
    now = time.time() if now is None else now
    if not scan.get("readable"):
        return PeakStatus(False, read_at=now, error=scan.get("error"), source=source)

    conflicts = list(scan.get("conflicts") or [])
    conflict_ids = {str(c.get("run_id")) for c in conflicts if c.get("run_id")}
    pilots: dict[str, int] = {}
    valid_done: set[str] = set()
    completed_records: dict[str, dict] = {}
    for jid, r in (scan.get("jobs") or {}).items():
        if jid in conflict_ids:
            continue
        valid_done.add(jid)
        comp_ts = None
        for tk in ("completed_at", "finished_at", "ended_at", "timestamp", "mtime"):
            comp_ts = _parse_receipt_ts(r.get(tk))
            if comp_ts is not None:
                break
        pk = r.get("peak")
        if pk is None and isinstance(r.get("gpu"), dict):
            pk = r["gpu"].get("peak_reserved_bytes")
        completed_records[jid] = {
            "id": jid,
            "method": r.get("method"),
            "stage": r.get("stage"),
            "dataset": r.get("dataset"),
            "ratio": r.get("ratio"),
            "seed": r.get("seed"),
            "peak": pk,
            "gpu_uuid": r.get("gpu_uuid"),
            "container_id": r.get("container_id"),
            "completed_at": comp_ts,
            "mtime": _parse_receipt_ts(r.get("mtime")),
            "digest": r.get("digest"),
        }
        if (r.get("method") in EXTERNAL and r.get("stage") in ("P3w1", "variant", None)
                and (r.get("dataset"), r.get("ratio"), r.get("seed")) == ("banking", 75, 40)
                and isinstance(pk, int)):
            pilots[r["method"]] = pk

    scanned_total = len(valid_done)
    if manifest:
        wave_ids = {jb.id for jb in manifest}
        wave_done = set(valid_done & wave_ids)
        if precompleted_non_e5:
            for jb in manifest:
                if jb.method not in EXTERNAL and jb.id not in conflict_ids:
                    wave_done.add(jb.id)
                    valid_done.add(jb.id)
        wave_total = len(wave_ids)
    else:
        wave_done = set(valid_done)
        wave_total = 0

    return PeakStatus(
        True,
        pilot_peaks=pilots,
        completed_ids=valid_done,
        pending=manifest,
        read_at=now,
        source=source,
        wave_completed_ids=wave_done,
        wave_total=wave_total,
        scanned_total=scanned_total,
        receipt_conflicts=conflicts,
        duplicate_receipt_count=int(scan.get("duplicate_count") or 0),
        shards_raw=scan.get("shards_raw"),
        shards_path=scan.get("shards_path"),
        shards_error=scan.get("shards_error"),
        completed_records=completed_records,
    )
