"""本机实验仓库（ndos-revision）与 Windows 监控端三层自动同步模块。

第一层（单一数据源）：
- 监听本机 `scripts/wave1_queue.py` 变化（mtime / SHA-256），动态导入其 `available_budget`、`next_job`、
  `estimate`、`jobs_and_peaks`，并可选自动刷新 `state/wave1_manifest.json`，避免两套准入公式脱节。

第二层（本机 ↔ 容器版本漂移告警）：
- 记录本机 `scripts/wave1_queue.py` 与 `scripts/wave1_train.py` 的 SHA-256，与容器 `/tmp/ndos-p2-newcard`
  实采哈希比对；一旦本机 Codex 刚修完而容器/共享盘备份仍是旧版，立刻在监控面板亮黄灯提示。

第三层（跨 Agent 共享接口契约）：
- 热监听并加载本机仓库根目录的 `monitor_contract.json`（仅含通用接口约定，不含任何个人或集群隐私）；
  若 `schema_version` 超过当前监控端支持版本，主动发告警提示同步升级。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import re

SUPPORTED_CONTRACT_SCHEMA = 5


def validate_contract(data: Any) -> tuple[Optional[int], Optional[str]]:
    """校验 monitor_contract.json（唯一接口契约来源）：
    - v1：向下兼容；
    - v2：校验 runtime.shard_manifest、full_queue_start_blocked_when_sharded、shard_launchers 与 log_patterns；
    - v3 / v4 / v5：兼容 v2 并校验 runtime.mogb_race（含 revision-3/4 双卡并行、backoff、setting_fallback、按设置估算等字段）；
    - 未知版本（>SUPPORTED_CONTRACT_SCHEMA）：返回错误用于切入只读显示并告警，但不停止本机取件。
    """
    if not isinstance(data, dict):
        return None, "契约内容必须为 JSON 对象"
    raw_ver = data.get("schema_version")
    if isinstance(raw_ver, bool) or not isinstance(raw_ver, int):
        return None, f"无效的契约版本字段：{raw_ver!r}"
    if raw_ver < 1 or raw_ver > SUPPORTED_CONTRACT_SCHEMA:
        return raw_ver, f"不支持的契约版本 v{raw_ver}（当前支持 v1..v{SUPPORTED_CONTRACT_SCHEMA}，已切入只读显示并继续取件）"

    rt = data.get("runtime")
    if raw_ver == 1:
        if rt is not None and not isinstance(rt, dict):
            return raw_ver, "契约 v1 的 runtime 字段必须为对象"
        return raw_ver, None

    # v2..v4 强校验
    if not isinstance(rt, dict):
        return raw_ver, f"契约 v{raw_ver} 缺少 runtime 对象"
    sm = rt.get("shard_manifest")
    if not isinstance(sm, str) or not sm.strip():
        return raw_ver, f"契约 v{raw_ver} 缺少有效的 runtime.shard_manifest"
    if "full_queue_start_blocked_when_sharded" in rt and not isinstance(rt["full_queue_start_blocked_when_sharded"], bool):
        return raw_ver, f"契约 v{raw_ver} 的 runtime.full_queue_start_blocked_when_sharded 必须为布尔值"
    launchers = rt.get("shard_launchers")
    if not isinstance(launchers, dict):
        return raw_ver, f"契约 v{raw_ver} 缺少 runtime.shard_launchers 对象"
    for sid, lcfg in launchers.items():
        if not isinstance(sid, str) or not sid.strip() or not isinstance(lcfg, dict):
            return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid!r}] 格式无效"
        en = lcfg.get("entry_script_name")
        if not isinstance(en, str) or not en.strip():
            return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid}] 缺少 entry_script_name"
        if "existing_checkout_flag" in lcfg and lcfg["existing_checkout_flag"] is not None:
            if not isinstance(lcfg["existing_checkout_flag"], str) or not lcfg["existing_checkout_flag"].strip():
                return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid}].existing_checkout_flag 无效"
        if "methods" in lcfg and lcfg["methods"] is not None:
            if not isinstance(lcfg["methods"], list) or not all(isinstance(m, str) and m.strip() for m in lcfg["methods"]):
                return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid}].methods 必须为字符串列表"
        for opt_s in ("worker_script_name", "log_path"):
            if opt_s in lcfg and lcfg[opt_s] is not None:
                if not isinstance(lcfg[opt_s], str) or not lcfg[opt_s].strip():
                    return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid}].{opt_s} 必须为非空字符串"
        if "held_run_ids" in lcfg and lcfg["held_run_ids"] is not None:
            if not isinstance(lcfg["held_run_ids"], list) or not all(isinstance(x, str) and x.strip() for x in lcfg["held_run_ids"]):
                return raw_ver, f"契约 v{raw_ver} 的 shard_launchers[{sid}].held_run_ids 必须为字符串列表"

    if raw_ver >= 3:
        mr = rt.get("mogb_race")
        if not isinstance(mr, dict):
            return raw_ver, f"契约 v{raw_ver} 缺少 runtime.mogb_race 对象"
        if "enabled" in mr and not isinstance(mr["enabled"], bool):
            return raw_ver, f"契约 v{raw_ver} 的 mogb_race.enabled 必须为布尔值"
        for req_s in ("root", "worker", "launcher", "state", "claim", "halt"):
            if not isinstance(mr.get(req_s), str) or not mr[req_s].strip():
                return raw_ver, f"契约 v{raw_ver} 的 mogb_race.{req_s} 无效"
        roles = mr.get("roles")
        if not isinstance(roles, list) or not roles or not all(isinstance(x, str) and x.strip() for x in roles):
            return raw_ver, f"契约 v{raw_ver} 的 mogb_race.roles 必须为非空字符串列表"
        if "unique_runs" in mr and (isinstance(mr["unique_runs"], bool) or not isinstance(mr["unique_runs"], int) or mr["unique_runs"] <= 0):
            return raw_ver, f"契约 v{raw_ver} 的 mogb_race.unique_runs 必须为正整数"
        if "legacy_launchers_enabled" in mr and not isinstance(mr["legacy_launchers_enabled"], bool):
            return raw_ver, f"契约 v{raw_ver} 的 mogb_race.legacy_launchers_enabled 必须为布尔值"

    lp = data.get("log_patterns")
    if lp is not None:
        if not isinstance(lp, dict):
            return raw_ver, f"契约 v{raw_ver} 的 log_patterns 必须为对象"
        for k, pat in lp.items():
            if not isinstance(pat, str):
                return raw_ver, f"契约 v{raw_ver} 的 log_patterns[{k}] 必须为字符串"
            try:
                re.compile(pat)
            except re.error as e:
                return raw_ver, f"契约 v{raw_ver} 的 log_patterns[{k}] 正则无效：{e}"
    return raw_ver, None


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LiveQueueEngine:
    """对本机 `wave1_queue.py` 的轻量包装，直接调用上游 `available_budget` 与 `next_job`。"""

    def __init__(self, mod: Any, sha256: str, source_path: str):
        self.mod = mod
        self.sha256 = sha256
        self.source_path = source_path
        self.gib = int(getattr(mod, "GIB", 1024 ** 3))
        self.external = tuple(getattr(mod, "EXTERNAL", ("MOGB", "DA-ADB", "ADB")))

    def available_budget(self, total_mib: int, free_mib: int, ours_used_mib: int,
                         budget_limit_gib: Optional[float] = None) -> int:
        procs = []
        if ours_used_mib > 0:
            procs.append({"pid": 1, "used_mib": int(ours_used_mib), "ours": True, "group": 1})
        if budget_limit_gib is None:
            return int(self.mod.available_budget(int(total_mib), int(free_mib), procs, None))
        # 通过临时文件复用上游对 NaN / 负值 / 截断的精确处理逻辑
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(str(budget_limit_gib))
            tpath = Path(tf.name)
        try:
            return int(self.mod.available_budget(int(total_mib), int(free_mib), procs, tpath))
        finally:
            try:
                tpath.unlink()
            except OSError:
                pass

    def select_next(self, todo_jobs: list, pilot_peaks: dict[str, int], active_attempts: list,
                    budget_bytes: int, free_bytes: int) -> Optional[tuple[str, int]]:
        """直接调用 `wave1_queue.next_job`，返回 `(job_id, required_bytes)` 或 `None`。"""
        JobCls = self.mod.Job
        AttemptCls = self.mod.Attempt
        peaks_map: dict[tuple, int] = {}
        for m, pk in (pilot_peaks or {}).items():
            peaks_map[(m, None)] = int(pk)

        # 构造上游 Job 与合成 peaks（使 estimate(job, peaks) 与上游 100% 同源）
        orig_estimate = self.mod.estimate
        est_override: dict[str, Optional[int]] = {}
        upstream_todo = []
        id_map: dict[str, Any] = {}
        for j in todo_jobs:
            ds, ratio, seed, method = (
                j.case if len(j.case) == 4 else ("banking", 75, 40, j.method)
            )
            stage = "P3w1" if j.id.startswith("P3w1-") else ("P2-fix" if j.id.startswith("P2-fix-") else "P2-regen")
            uj = JobCls(int(j.priority), stage, str(ds), int(ratio), int(seed), str(method))
            upstream_todo.append(uj)
            id_map[uj.id] = j.id
            if j.method not in self.external and j.estimate_bytes is not None:
                est_override[uj.id] = int(j.estimate_bytes) + int(j.extra_bytes or 0)

        upstream_active = []
        for a in active_attempts:
            is_pilot = bool(a.pilot)
            ds, ratio, seed = ("banking", 75, 40) if is_pilot else ("oos", 25, 40)
            uj_a = JobCls(2 if is_pilot else 4, "P3w1", ds, ratio, seed, str(a.method))
            upstream_active.append(AttemptCls(None, uj_a, 0, Path("."), int(a.estimate_bytes)))

        def _patched_estimate(job_obj, pk_dict):
            if job_obj.id in est_override:
                return est_override[job_obj.id]
            return orig_estimate(job_obj, pk_dict)

        self.mod.estimate = _patched_estimate
        try:
            res = self.mod.next_job(upstream_todo, peaks_map, upstream_active, int(budget_bytes), int(free_bytes))
        finally:
            self.mod.estimate = orig_estimate
        if not res:
            return None
        chosen_job, required_bytes = res
        return id_map.get(chosen_job.id, chosen_job.id), int(required_bytes)


@dataclass
class SyncState:
    repo_dir: Optional[str] = None
    queue_sha: Optional[str] = None
    train_sha: Optional[str] = None
    contract_sha: Optional[str] = None
    contract_schema_version: Optional[int] = None
    contract: dict = field(default_factory=dict)
    contract_error: Optional[str] = None
    engine_error: Optional[str] = None
    last_checked_at: Optional[float] = None

    def local_hashes(self) -> dict[str, str]:
        out = {}
        if self.queue_sha:
            out["wave1_queue.py"] = self.queue_sha
        if self.train_sha:
            out["wave1_train.py"] = self.train_sha
        return out

    def runtime_cfg(self) -> dict:
        rt = self.contract.get("runtime") if isinstance(self.contract, dict) else None
        return rt if isinstance(rt, dict) else {}

    def admission_cfg(self) -> dict:
        ad = self.contract.get("admission") if isinstance(self.contract, dict) else None
        return ad if isinstance(ad, dict) else {}

    def is_unknown_schema_version(self) -> bool:
        return bool(
            isinstance(self.contract_schema_version, int)
            and self.contract_schema_version > SUPPORTED_CONTRACT_SCHEMA
        )

    def shard_manifest_name(self) -> Optional[str]:
        if (self.contract_error and not self.is_unknown_schema_version()) or not isinstance(self.contract_schema_version, int) or self.contract_schema_version < 2:
            return None
        sm = self.runtime_cfg().get("shard_manifest")
        return str(sm).strip() if isinstance(sm, str) and sm.strip() else None

    def full_queue_start_blocked_when_sharded(self) -> bool:
        if isinstance(self.contract_schema_version, int) and self.contract_schema_version >= 2:
            if self.is_unknown_schema_version():
                return True
            if not self.contract_error:
                return bool(self.runtime_cfg().get("full_queue_start_blocked_when_sharded", True))
        return False

    def shard_launchers(self) -> dict[str, dict]:
        if (self.contract_error and not self.is_unknown_schema_version()) or not isinstance(self.contract_schema_version, int) or self.contract_schema_version < 2:
            return {}
        sl = self.runtime_cfg().get("shard_launchers")
        return {str(k): dict(v) for k, v in sl.items() if isinstance(v, dict)} if isinstance(sl, dict) else {}

    def mogb_race_cfg(self) -> dict:
        """读取 monitor_contract.json 中的 runtime.mogb_race（唯一来源；未知高版本下也只读保留）。"""
        if (self.contract_error and not self.is_unknown_schema_version()) or not isinstance(self.contract_schema_version, int) or self.contract_schema_version < 3:
            return {}
        mr = self.runtime_cfg().get("mogb_race")
        return dict(mr) if isinstance(mr, dict) else {}

    def mogb_race_enabled(self) -> bool:
        return bool(self.mogb_race_cfg().get("enabled", False))

    def legacy_launchers_enabled(self) -> bool:
        if self.is_unknown_schema_version():
            return False
        mr = self.mogb_race_cfg()
        if mr.get("enabled"):
            return bool(mr.get("legacy_launchers_enabled", False))
        return True

    def log_patterns(self) -> dict[str, str]:
        lp = self.contract.get("log_patterns") if isinstance(self.contract, dict) else None
        return {str(k): str(v) for k, v in lp.items() if isinstance(v, str)} if isinstance(lp, dict) else {}

    def summary(self) -> str:
        if not self.repo_dir:
            return "未绑定本机仓库（使用内置规则）"
        parts = []
        if self.queue_sha:
            parts.append(f"queue:{self.queue_sha[:8]}")
        if self.train_sha:
            parts.append(f"train:{self.train_sha[:8]}")
        if self.contract_schema_version is not None:
            parts.append(f"契约v{self.contract_schema_version}")
        elif self.contract:
            v = self.contract.get("schema_version", "?")
            parts.append(f"契约v{v}")
        if self.engine_error:
            parts.append(f"引擎回退({self.engine_error})")
        elif self.contract_error:
            parts.append(f"契约告警({self.contract_error})")
        return " | ".join(parts) if parts else "初始化中"


class QueueRepoSync:
    """定时检测本机实验仓库变更，热重载调度引擎、任务清单与跨 Agent 接口契约。"""

    def __init__(self, cfg, manifest_path: Optional[str] = None, logger: Optional[Callable[[str], None]] = None):
        self.cfg = cfg
        self.manifest_path = manifest_path
        self.logger = logger or (lambda _m: None)
        self.state = SyncState(repo_dir=cfg.repo_dir)
        self.engine: Optional[LiveQueueEngine] = None
        self._mtimes: dict[str, float] = {}
        self._next_check: float = 0.0

    def _log(self, msg: str):
        self.logger(msg)

    def _load_queue_module(self, q_path: Path, sha: str) -> Optional[LiveQueueEngine]:
        sys.modules.setdefault("fcntl", types.SimpleNamespace())
        mod_name = f"_agw_live_wave1_queue_{sha[:12]}"
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(q_path)
        sys.modules[mod_name] = mod
        # 直接从源码字节编译执行，彻底绕过 __pycache__/*.pyc 在同秒同长度改写时的陈旧字节码缓存
        exec(compile(q_path.read_text(encoding="utf-8"), str(q_path), "exec"), mod.__dict__)
        for req_fn in ("available_budget", "next_job", "estimate", "Job", "Attempt"):
            if not hasattr(mod, req_fn):
                raise RuntimeError(f"wave1_queue.py 缺少接口 {req_fn}")
        return LiveQueueEngine(mod, sha, str(q_path))

    def _try_export_manifest(self, repo: Path, engine: LiveQueueEngine) -> bool:
        if not self.cfg.auto_export_manifest or not self.manifest_path:
            return False
        if not hasattr(engine.mod, "jobs_and_peaks"):
            return False
        try:
            jobs, peaks = engine.mod.jobs_and_peaks(repo)
            items = [
                {
                    "id": j.id,
                    "priority": j.priority,
                    "stage": j.stage,
                    "dataset": j.dataset,
                    "ratio": j.ratio,
                    "seed": j.seed,
                    "method": j.method,
                    "pilot": j.pilot,
                    "estimate_bytes": engine.mod.estimate(j, peaks),
                }
                for j in jobs
            ]
            out_p = Path(self.manifest_path)
            if not out_p.is_absolute():
                from .config import TOOL_ROOT

                out_p = TOOL_ROOT / out_p
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"total": len(items), "jobs": items}, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, out_p)
            return True
        except Exception as e:  # noqa: BLE001
            self._log(f"[同步] 自动刷新任务清单跳过（保留现有清单）：{type(e).__name__}: {e}")
            return False

    def poll(self, now: float, force: bool = False) -> dict[str, bool]:
        """返回 {'queue_changed': bool, 'train_changed': bool, 'contract_changed': bool, 'manifest_exported': bool}。"""
        changed = {"queue_changed": False, "train_changed": False, "contract_changed": False, "manifest_exported": False}
        if not self.cfg.enabled or not self.cfg.repo_dir:
            return changed
        if not force and now < self._next_check:
            return changed
        self._next_check = now + max(10, int(self.cfg.check_interval_s))
        self.state.last_checked_at = now
        self.state.repo_dir = self.cfg.repo_dir

        repo = Path(self.cfg.repo_dir)
        if not repo.is_dir():
            self.state.engine_error = "仓库目录不存在"
            return changed

        # 1. 检测 scripts/wave1_queue.py（每 60s 直接按 SHA-256 精确比对，不受 Windows mtime 粒度影响）
        q_path = repo / self.cfg.queue_relpath
        if q_path.is_file():
            new_sha = sha256_file(q_path)
            if new_sha and new_sha != self.state.queue_sha:
                prev_sha = self.state.queue_sha
                self.state.queue_sha = new_sha
                changed["queue_changed"] = True
                if self.cfg.use_live_engine:
                    try:
                        eng = self._load_queue_module(q_path, new_sha)
                        self.engine = eng
                        self.state.engine_error = None
                        if prev_sha is not None:
                            changed["manifest_exported"] = self._try_export_manifest(repo, eng)
                            self._log(f"[同步] 检测到本机 wave1_queue.py 更新（{prev_sha[:8]} → {new_sha[:8]}），已热重载调度引擎")
                        else:
                            self._log(f"[同步] 已直连本机 wave1_queue.py 调度引擎（sha256={new_sha[:8]}）")
                    except Exception as e:  # noqa: BLE001
                        self.state.engine_error = f"{type(e).__name__}: {e}"
                        self._log(f"[同步] 本机 wave1_queue.py 加载失败，暂沿用内置准入规则：{e}")

        # 2. 检测 scripts/wave1_train.py（用于本机↔容器漂移检测）
        t_path = repo / self.cfg.train_relpath
        if t_path.is_file():
            new_tsha = sha256_file(t_path)
            if new_tsha and new_tsha != self.state.train_sha:
                prev_tsha = self.state.train_sha
                self.state.train_sha = new_tsha
                changed["train_changed"] = True
                if prev_tsha is not None:
                    self._log(f"[同步] 检测到本机 wave1_train.py 更新（{prev_tsha[:8]} → {new_tsha[:8]}），请确认集群备份已同步")

        # 3. 检测 monitor_contract.json（第三层共享接口契约）
        c_path = repo / self.cfg.contract_relpath
        if c_path.is_file():
            new_csha = sha256_file(c_path)
            if new_csha and new_csha != self.state.contract_sha:
                prev_csha = self.state.contract_sha
                self.state.contract_sha = new_csha
                changed["contract_changed"] = True
                try:
                    data = json.loads(c_path.read_text(encoding="utf-8"))
                    ver, err = validate_contract(data)
                    self.state.contract_schema_version = ver
                    if err:
                        self.state.contract_error = err
                        self._log(f"[契约] 告警：{self.state.contract_error}")
                    else:
                        self.state.contract = data
                        self.state.contract_error = None
                        if prev_csha is not None:
                            self._log(f"[契约] 检测到 monitor_contract.json 更新（v{ver}，{new_csha[:8]}），已自动热应用")
                except Exception as e:  # noqa: BLE001
                    self.state.contract_error = f"解析失败：{type(e).__name__}"
                    self._log(f"[契约] 解析 monitor_contract.json 失败：{e}")
        return changed
