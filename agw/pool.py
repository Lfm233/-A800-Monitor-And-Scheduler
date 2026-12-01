"""AGW v2 双卡共享任务池、原子认领（O_EXCL）、派发规则、故障回收与一致性校验。

目录结构（默认 `/stu26-1085/ndos-queue/`）：
- manifest.json         : 全部任务及其优先级、显存估计值、冻结标签与 SHA-256（由 Codex 生成）
- claims/<run_key>.json : 原子认领记录（O_EXCL），含 container_id、gpu_uuid、pid、started_at、heartbeat_at
- done/<run_key>.json   : 完成标记（含 git_commit、config_sha256、duration_s 等）
- heartbeat/<card>.json : 每张卡每 30 秒写入的心跳（GPU UUID、预算 B、空闲显存、运行中任务及估值）
- runs/failed/          : 失联或 OOM 失败尝试归档；与 OOM 共用 retry_count <= 2 上限

职责边界：本模块只负责任务池协调、准入派发、故障回收与启动前校验，绝不修改实验代码或冻结标签。
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .models import GIB, MIB

HEARTBEAT_INTERVAL_S = 30.0
HEARTBEAT_FRESH_S = 60.0
CLAIM_STALE_S = 600.0        # 10 分钟未更新且进程不存在 -> 判定失败
MAX_RETRIES = 2              # 与 OOM 共用最多重试 2 次上限
MIN_BUDGET_BYTES = 26 * GIB
MARGIN_BYTES = 4 * GIB


def make_run_key(method: str, dataset: str, ratio: int, seed: int) -> str:
    """规范化 run_key = (方法, 数据集, 比例, seed) 为跨平台安全文件名。"""
    raw = f"{method}__{dataset}__{int(ratio)}__{int(seed)}"
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", raw)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class PoolJob:
    run_key: str
    job_id: str
    method: str
    dataset: str
    ratio: int
    seed: int
    priority: int
    pilot: bool = False
    estimate_bytes: Optional[int] = None
    frozen_tag: Optional[str] = None
    git_commit: Optional[str] = None
    config_sha256: Optional[str] = None

    @property
    def sort_case(self) -> tuple:
        return (self.dataset, self.ratio, self.seed, self.method)


@dataclass
class CardHeartbeat:
    card: str
    container_id: str
    gpu_uuid: str
    budget_bytes: int
    free_bytes: int
    running: list[dict] = field(default_factory=list)   # [{"run_key", "job_id", "pilot", "estimate_bytes"}]
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "card": self.card,
            "container_id": self.container_id,
            "gpu_uuid": self.gpu_uuid,
            "budget_bytes": int(self.budget_bytes),
            "free_bytes": int(self.free_bytes),
            "running": list(self.running),
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CardHeartbeat":
        return cls(
            card=str(d["card"]),
            container_id=str(d.get("container_id", "")),
            gpu_uuid=str(d.get("gpu_uuid", "")),
            budget_bytes=int(d.get("budget_bytes", 0)),
            free_bytes=int(d.get("free_bytes", 0)),
            running=list(d.get("running") or []),
            timestamp=float(d.get("timestamp", 0.0)),
        )


@dataclass
class ClaimRecord:
    run_key: str
    job_id: str
    card: str
    container_id: str
    gpu_uuid: str
    pid: int
    estimate_bytes: int
    started_at: float
    heartbeat_at: float
    pilot: bool = False
    attempt_dir: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "run_key": self.run_key,
            "job_id": self.job_id,
            "card": self.card,
            "container_id": self.container_id,
            "gpu_uuid": self.gpu_uuid,
            "pid": int(self.pid),
            "estimate_bytes": int(self.estimate_bytes),
            "started_at": float(self.started_at),
            "heartbeat_at": float(self.heartbeat_at),
            "pilot": bool(self.pilot),
            "attempt_dir": self.attempt_dir,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ClaimRecord":
        return cls(
            run_key=str(d["run_key"]),
            job_id=str(d.get("job_id", d["run_key"])),
            card=str(d.get("card", "")),
            container_id=str(d.get("container_id", "")),
            gpu_uuid=str(d.get("gpu_uuid", "")),
            pid=int(d.get("pid", 0)),
            estimate_bytes=int(d.get("estimate_bytes", 0)),
            started_at=float(d.get("started_at", 0.0)),
            heartbeat_at=float(d.get("heartbeat_at", d.get("started_at", 0.0))),
            pilot=bool(d.get("pilot", False)),
            attempt_dir=d.get("attempt_dir"),
        )


@dataclass
class PoolAlert:
    severity: str       # "critical" | "info"
    code: str
    message: str
    at: float = 0.0


@dataclass
class PreflightExpected:
    frozen_commit: Optional[str] = None
    manifest_sha256: Optional[str] = None
    bert_sha256: Optional[str] = None
    expected_image: Optional[str] = None
    worker_sha256: Optional[str] = None


@dataclass
class PreflightActual:
    frozen_commit: Optional[str] = None
    manifest_sha256: Optional[str] = None
    bert_sha256: Optional[str] = None
    image: Optional[str] = None
    worker_sha256: Optional[str] = None


def verify_worker_preflight(expected: PreflightExpected, actual: PreflightActual) -> list[PoolAlert]:
    """第 3.2 节与第 5.4 节：worker 启动前逐项核对冻结 commit、manifest SHA、BERT SHA、镜像名、worker SHA。
    任何一项不一致均返回 critical 告警，调用方必须拒绝启动并停止派发。
    """
    now = time.time()
    alerts: list[PoolAlert] = []
    checks = [
        ("frozen_commit_mismatch", "冻结标签 commit", expected.frozen_commit, actual.frozen_commit),
        ("manifest_sha_mismatch", "manifest SHA-256", expected.manifest_sha256, actual.manifest_sha256),
        ("bert_sha_mismatch", "BERT 权重 SHA-256", expected.bert_sha256, actual.bert_sha256),
        ("image_mismatch", "容器镜像名", expected.expected_image, actual.image),
        ("worker_sha_mismatch", "worker 脚本 SHA-256", expected.worker_sha256, actual.worker_sha256),
    ]
    for code, label, exp, got in checks:
        if exp and got != exp:
            alerts.append(PoolAlert(
                severity="critical",
                code=code,
                message=f"启动前校验失败：{label} 不一致（期望 {exp}，实际 {got or '缺失'}），拒绝启动并停止派发",
                at=now,
            ))
    return alerts


def required_bytes_for_job(job: PoolJob, budget_bytes: int, pilot_peaks: Optional[dict[str, int]] = None) -> Optional[int]:
    """返回该任务在当前预算下所需的估计显存（字节）。"""
    if job.estimate_bytes is not None:
        return int(job.estimate_bytes)
    if pilot_peaks and job.method in pilot_peaks:
        import math

        return math.ceil(1.15 * int(pilot_peaks[job.method]))
    if job.pilot:
        if budget_bytes < MIN_BUDGET_BYTES:
            return None
        return budget_bytes - MARGIN_BYTES
    return None


def can_card_fit(hb: CardHeartbeat, job: PoolJob, pilot_peaks: Optional[dict[str, int]] = None) -> Optional[int]:
    """沿用现有双准入规则判断单卡是否能放下任务 job。
    能放下则返回所需 estimate_bytes；放不下则返回 None。
    """
    if hb.budget_bytes < MIN_BUDGET_BYTES:
        return None
    if any(bool(r.get("pilot")) for r in hb.running):
        return None
    if job.pilot and hb.running:
        return None
    req = required_bytes_for_job(job, hb.budget_bytes, pilot_peaks)
    if req is None:
        return None
    reserved = sum(int(r.get("estimate_bytes") or 0) for r in hb.running)
    if reserved + req <= hb.budget_bytes - MARGIN_BYTES and hb.free_bytes >= req + MARGIN_BYTES:
        return req
    return None


class SharedTaskPool:
    """共享盘统一任务池（支持本地文件系统与容器共享盘挂载目录）。"""

    def __init__(self, root: str | Path, clock: Callable[[], float] = time.time):
        self.root = Path(root)
        self.clock = clock
        self.manifest_path = self.root / "manifest.json"
        self.claims_dir = self.root / "claims"
        self.done_dir = self.root / "done"
        self.heartbeat_dir = self.root / "heartbeat"
        self.failed_dir = self.root / "runs" / "failed"
        self.retries_dir = self.root / "retries"
        for d in (self.claims_dir, self.done_dir, self.heartbeat_dir, self.failed_dir, self.retries_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ manifest 读取
    def manifest_sha256(self) -> Optional[str]:
        return sha256_file(self.manifest_path)

    def load_manifest(self) -> tuple[dict, list[PoolJob]]:
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        jobs: list[PoolJob] = []
        for item in raw.get("jobs", []):
            if "run_key" in item and isinstance(item["run_key"], str):
                rk = item["run_key"]
            elif "run_key" in item and isinstance(item["run_key"], (list, tuple)) and len(item["run_key"]) == 4:
                rk = make_run_key(*item["run_key"])
            else:
                rk = make_run_key(item["method"], item["dataset"], int(item["ratio"]), int(item["seed"]))
            jobs.append(PoolJob(
                run_key=rk,
                job_id=str(item.get("id") or rk),
                method=str(item["method"]),
                dataset=str(item["dataset"]),
                ratio=int(item["ratio"]),
                seed=int(item["seed"]),
                priority=int(item.get("priority", 5)),
                pilot=bool(item.get("pilot", False)),
                estimate_bytes=int(item["estimate_bytes"]) if item.get("estimate_bytes") is not None else None,
                frozen_tag=item.get("frozen_tag") or raw.get("frozen_tag"),
                git_commit=item.get("git_commit") or raw.get("git_commit"),
                config_sha256=item.get("config_sha256") or raw.get("config_sha256"),
            ))
        return raw, jobs

    # ------------------------------------------------------------------ 心跳
    def write_heartbeat(self, hb: CardHeartbeat) -> None:
        now = self.clock()
        hb.timestamp = hb.timestamp or now
        _atomic_write_json(self.heartbeat_dir / f"{hb.card}.json", hb.to_dict())
        # 同步刷新该卡当前所有 claim 文件里的 heartbeat_at
        for cl in self.list_claims():
            if cl.card == hb.card:
                cl.heartbeat_at = hb.timestamp
                _atomic_write_json(self.claims_dir / f"{cl.run_key}.json", cl.to_dict())

    def read_heartbeat(self, card: str) -> Optional[CardHeartbeat]:
        p = self.heartbeat_dir / f"{card}.json"
        if not p.is_file():
            return None
        try:
            return CardHeartbeat.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return None

    def is_heartbeat_fresh(self, hb: Optional[CardHeartbeat], now: Optional[float] = None) -> bool:
        if hb is None:
            return False
        t = self.clock() if now is None else now
        return (t - hb.timestamp) <= HEARTBEAT_FRESH_S

    # ------------------------------------------------------------------ 原子认领 / 完成 / 重试计数
    def try_claim_atomic(self, claim: ClaimRecord) -> bool:
        """原子操作（O_EXCL）创建 claims/<run_key>.json；已存在则返回 False。"""
        target = self.claims_dir / f"{claim.run_key}.json"
        if (self.done_dir / f"{claim.run_key}.json").is_file():
            return False
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        payload = json.dumps(claim.to_dict(), ensure_ascii=False, indent=2).encode("utf-8")
        try:
            fd = os.open(str(target), flags)
        except OSError as e:
            if e.errno == errno.EEXIST:
                return False
            raise
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        return True

    def list_claims(self) -> list[ClaimRecord]:
        out = []
        for p in sorted(self.claims_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                out.append(ClaimRecord.from_dict(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return out

    def list_done(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for p in sorted(self.done_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rk = str(d.get("run_key") or p.stem)
                out[rk] = d
            except Exception:
                continue
        return out

    def mark_done(self, run_key: str, record: dict) -> None:
        payload = dict(record)
        payload["run_key"] = run_key
        payload.setdefault("finished_at", self.clock())
        _atomic_write_json(self.done_dir / f"{run_key}.json", payload)
        cl = self.claims_dir / f"{run_key}.json"
        if cl.is_file():
            try:
                cl.unlink()
            except OSError:
                pass

    def get_retry_count(self, run_key: str) -> int:
        p = self.retries_dir / f"{run_key}.json"
        if not p.is_file():
            return 0
        try:
            return int(json.loads(p.read_text(encoding="utf-8")).get("retry_count", 0))
        except Exception:
            return 0

    def increment_retry(self, run_key: str, reason: str, kind: str = "stale_claim") -> int:
        p = self.retries_dir / f"{run_key}.json"
        prev = {"run_key": run_key, "retry_count": 0, "history": []}
        if p.is_file():
            try:
                prev = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        prev["retry_count"] = int(prev.get("retry_count", 0)) + 1
        prev.setdefault("history", []).append({"at": self.clock(), "kind": kind, "reason": reason})
        _atomic_write_json(p, prev)
        return prev["retry_count"]

    # ------------------------------------------------------------------ 故障回收（3.1）与合并一致性（3.3）
    def reap_stale_claims(
        self,
        is_pid_alive: Callable[[str, int], bool],
        now: Optional[float] = None,
    ) -> tuple[list[str], list[PoolAlert]]:
        """第 3.1 节：claim 心跳超过 10 分钟未更新且对应进程不存在 -> 归档 runs/failed/，删 claim，retry_count + 1；
        与 OOM 共用最多重试 2 次上限；耗尽后发 critical 告警并停止派发。
        """
        t = self.clock() if now is None else now
        reclaimed: list[str] = []
        alerts: list[PoolAlert] = []
        for cl in self.list_claims():
            age = t - cl.heartbeat_at
            if age <= CLAIM_STALE_S:
                continue
            if is_pid_alive(cl.container_id, cl.pid):
                continue
            rc = self.increment_retry(cl.run_key, f"claim 心跳过期 {int(age)}s 且进程 {cl.pid} 已退出", kind="stale_claim")
            fail_dest = self.failed_dir / f"{cl.run_key}-try{rc}"
            fail_dest.mkdir(parents=True, exist_ok=True)
            if cl.attempt_dir and Path(cl.attempt_dir).exists():
                dst_run = fail_dest / "attempt"
                if dst_run.exists():
                    shutil.rmtree(dst_run)
                shutil.move(cl.attempt_dir, str(dst_run))
            _atomic_write_json(fail_dest / "failure.json", {
                "run_key": cl.run_key,
                "attempt": rc,
                "card": cl.card,
                "pid": cl.pid,
                "reason": f"worker 心跳超 {int(CLAIM_STALE_S)}s 未更新且进程不存在",
                "oom": False,
                "at": t,
            })
            cl_path = self.claims_dir / f"{cl.run_key}.json"
            if cl_path.is_file():
                cl_path.unlink()
            if rc > MAX_RETRIES:
                alerts.append(PoolAlert(
                    severity="critical",
                    code="retry_exhausted",
                    message=f"任务 {cl.run_key} 失败次数已达上限（retry_count={rc} > {MAX_RETRIES}），停止派发并报警",
                    at=t,
                ))
            else:
                reclaimed.append(cl.run_key)
        return reclaimed, alerts

    def check_done_consistency(self, expected_git_commit: Optional[str] = None,
                               expected_config_sha: Optional[str] = None) -> list[PoolAlert]:
        """第 3.3 节：核对 done/ 目录无重复 run_key、且 git_commit 与 config_sha256 全部一致。"""
        now = self.clock()
        alerts: list[PoolAlert] = []
        seen_keys: dict[str, list[str]] = {}
        commits: set[str] = set()
        cfg_shas: set[str] = set()

        for p in sorted(self.done_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                alerts.append(PoolAlert("critical", "done_corrupt", f"done 文件损坏 {p.name}: {e}", now))
                continue
            rk = str(d.get("run_key") or p.stem)
            seen_keys.setdefault(rk, []).append(p.name)
            if d.get("git_commit"):
                commits.add(str(d["git_commit"]))
            if d.get("config_sha256"):
                cfg_shas.add(str(d["config_sha256"]))

        for rk, files in seen_keys.items():
            if len(files) > 1:
                alerts.append(PoolAlert("critical", "duplicate_done", f"重复完成记录：{rk} 对应多个文件 {files}", now))
        if expected_git_commit:
            bad = [c for c in commits if c != expected_git_commit]
            if bad:
                alerts.append(PoolAlert("critical", "git_commit_drift", f"done/ 中存在不一致 git_commit：{bad}（期望 {expected_git_commit}）", now))
        elif len(commits) > 1:
            alerts.append(PoolAlert("critical", "git_commit_drift", f"done/ 中存在多个不同 git_commit：{sorted(commits)}", now))
        if expected_config_sha:
            bad_c = [c for c in cfg_shas if c != expected_config_sha]
            if bad_c:
                alerts.append(PoolAlert("critical", "config_sha_drift", f"done/ 中存在不一致 config_sha256：{bad_c}", now))
        elif len(cfg_shas) > 1:
            alerts.append(PoolAlert("critical", "config_sha_drift", f"done/ 中存在多个不同 config_sha256：{sorted(cfg_shas)}", now))
        return alerts

    # ------------------------------------------------------------------ 派发规则（第 2 节 & 第 3.4 节）
    def select_and_claim(
        self,
        card: str,
        my_hb: CardHeartbeat,
        pid: int,
        pilot_peaks: Optional[dict[str, int]] = None,
        now: Optional[float] = None,
    ) -> Optional[tuple[PoolJob, ClaimRecord]]:
        """按第 2 节四条规则为指定卡（A 或 B）扫描并原子认领下一个可执行任务。
        - 第 3.4 节：若卡 A 与卡 B 的 GPU UUID 相同，视为单卡，只允许卡 A 派发，卡 B 返回 None；
        - 第 2.1/2.3 节：两张卡都能放下时由卡 A 认领；
        - 第 2.2 节：卡 B 认领前必读卡 A 最近 60 秒心跳确认 A 放不下；A 心跳过期按“A 放不下”处理，且跳过已有 claims/；
        - 第 2.4 节：队首大任务两张卡都放不下时，继续向后扫描更小任务补位。
        """
        t = self.clock() if now is None else now
        _, jobs = self.load_manifest()
        done_keys = set(self.list_done().keys())
        claimed_keys = {c.run_key for c in self.list_claims()}

        hb_a: Optional[CardHeartbeat] = None
        a_fresh = False
        if card == "B":
            hb_a = self.read_heartbeat("A")
            # 第 3.4 节：同物理卡 UUID 视为单卡，只留卡 A 派发
            if hb_a is not None and hb_a.gpu_uuid and my_hb.gpu_uuid and hb_a.gpu_uuid == my_hb.gpu_uuid:
                return None
            a_fresh = self.is_heartbeat_fresh(hb_a, t)

        # 按优先级从小到大、同档可放下估值从大到小排序
        def _rank(j: PoolJob):
            est = required_bytes_for_job(j, my_hb.budget_bytes, pilot_peaks) or 0
            return (j.priority, -est, j.sort_case, j.run_key)

        for job in sorted(jobs, key=_rank):
            if job.run_key in done_keys or job.run_key in claimed_keys:
                continue
            if self.get_retry_count(job.run_key) > MAX_RETRIES:
                continue
            my_req = can_card_fit(my_hb, job, pilot_peaks)
            if my_req is None:
                continue
            if card == "B" and a_fresh and hb_a is not None:
                # 若卡 A 心跳新鲜且 A 能放下该任务 -> 由 A 认领，B 让出
                if can_card_fit(hb_a, job, pilot_peaks) is not None:
                    continue
            claim = ClaimRecord(
                run_key=job.run_key,
                job_id=job.job_id,
                card=card,
                container_id=my_hb.container_id,
                gpu_uuid=my_hb.gpu_uuid,
                pid=pid,
                estimate_bytes=my_req,
                started_at=t,
                heartbeat_at=t,
                pilot=job.pilot,
            )
            if self.try_claim_atomic(claim):
                return job, claim
        return None

    def any_card_can_fit_any_pending(
        self,
        heartbeats: list[CardHeartbeat],
        pilot_peaks: Optional[dict[str, int]] = None,
    ) -> tuple[bool, int]:
        """返回 (是否任一卡能放下任一待跑任务, 剩余未完成且未耗尽重试的任务总数)。"""
        _, jobs = self.load_manifest()
        done_keys = set(self.list_done().keys())
        claimed_keys = {c.run_key for c in self.list_claims()}
        pending = [
            j for j in jobs
            if j.run_key not in done_keys and self.get_retry_count(j.run_key) <= MAX_RETRIES
        ]
        unclaimed = [j for j in pending if j.run_key not in claimed_keys]
        for hb in heartbeats:
            for j in unclaimed:
                if can_card_fit(hb, j, pilot_peaks) is not None:
                    return True, len(pending)
        return False, len(pending)
