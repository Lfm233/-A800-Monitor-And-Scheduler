"""MOGB 容器内短时显存占位与训练端交接协议（纯模拟验证版，生产队列默认禁用）。

设计原则：
1. 生产 A/B 队列显存占位保持禁用，优先使用平台支持的资源预留或独享/近空闲 A800 实例；
2. 仅当平台允许容器内短时占位且与训练端对齐契约、并通过本模块全部模拟验收后，才评估启用；
3. 五项硬约束：
   - 同一 GPU UUID 强绑定（跨卡绝不消费）；
   - 指定唯一 run_id 强绑定（不得被其他 run_id 复用，若该 run_id 已被认领或完成立即撤回释放）；
   - 确定性释放信号握手（hold_grant.json -> release_request.json -> 占位子进程彻底退出并写 released.json）；
   - 释放后必须基于真实 nvidia-smi 空闲与预算执行同源 resource_rules.fits() 复核，不通过绝不强启；
   - 多重超时自清理（租约心跳 lease_ttl_s、单次持有上限 max_hold_s、释放后接续宽限 post_release_grace_s）。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import mogb_race as race_mod
from .models import GIB_MIB, MIB


GRANT_FILE = "hold_grant.json"
RELEASE_REQ_FILE = "release_request.json"
RELEASED_FILE = "released.json"


def _atomic_write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


@dataclass
class HoldGrant:
    grant_id: str
    role: str
    gpu_uuid: str
    run_id: str
    estimate_bytes: int
    measured_setting: bool
    margin_gib: int
    held_mib: int
    holder_pid: int
    created_at: float
    lease_expires_at: float
    hard_expires_at: float
    state: str = "HOLDING"  # HOLDING | RELEASE_REQUESTED | RELEASED | HANDOFF_OK | HANDOFF_FAILED | EXPIRED | ABORTED

    def to_dict(self) -> dict:
        return {
            "protocol_version": 1,
            "grant_id": self.grant_id,
            "role": self.role,
            "gpu_uuid": self.gpu_uuid,
            "run_id": self.run_id,
            "estimate_bytes": int(self.estimate_bytes),
            "measured_setting": bool(self.measured_setting),
            "margin_gib": int(self.margin_gib),
            "held_mib": int(self.held_mib),
            "holder_pid": int(self.holder_pid),
            "created_at": float(self.created_at),
            "lease_expires_at": float(self.lease_expires_at),
            "hard_expires_at": float(self.hard_expires_at),
            "state": self.state,
        }


@dataclass
class SimHoldGPU:
    """模拟物理卡显存状态（总显存、外部占用、占位子进程占用、训练进程占用）。"""
    gpu_uuid: str
    total_mib: int = 81920
    external_used_mib: int = 0
    holder_used_mib: int = 0
    train_used_mib: int = 0
    holder_alive: bool = False
    train_alive: bool = False

    def free_mib(self) -> int:
        return max(0, self.total_mib - self.external_used_mib - self.holder_used_mib - self.train_used_mib)

    def budget_mib(self) -> int:
        # 预算 B = 实测空闲 + 我方训练占用（不含占位进程，释放后 holder_used_mib 必须为 0）
        return min(self.total_mib, self.free_mib() + self.train_used_mib)


@dataclass
class ShortHoldCoordinator:
    """容器内短时占位与训练端交接状态机（仅用于模拟验收，严禁直接用于未对齐契约的生产队列）。"""

    handoff_dir: Path
    gpu: SimHoldGPU
    role: str
    lease_ttl_s: float = 30.0
    max_hold_s: float = 300.0
    post_release_grace_s: float = 15.0
    min_headroom_mib: int = 2048
    unknown_floor_gib: int = 26
    grant: Optional[HoldGrant] = None
    released_at: Optional[float] = None
    events: list[dict] = field(default_factory=list)

    def _rec(self, ts: float, kind: str, **kw: Any):
        self.events.append({"ts": float(ts), "kind": kind, **kw})

    def start_hold(
        self,
        now: float,
        grant_id: str,
        run_id: str,
        estimate_bytes: int,
        measured_setting: bool,
        hold_mib: int,
        holder_pid: int,
        margin_gib: int = 4,
    ) -> tuple[bool, str]:
        if self.gpu.train_alive:
            return False, "当前卡上已有训练进程，禁止短时占位"
        if self.grant is not None and self.grant.state == "HOLDING":
            return False, "已有活跃占位句柄，禁止重复占位"
        avail = self.gpu.free_mib() - self.min_headroom_mib
        actual_hold = min(int(hold_mib), max(0, avail))
        if actual_hold <= 0:
            return False, f"扣除安全缓冲 {self.min_headroom_mib} MiB 后无可用占位空间"
        self.gpu.holder_used_mib = actual_hold
        self.gpu.holder_alive = True
        self.grant = HoldGrant(
            grant_id=grant_id,
            role=self.role,
            gpu_uuid=self.gpu.gpu_uuid,
            run_id=run_id,
            estimate_bytes=int(estimate_bytes),
            measured_setting=bool(measured_setting),
            margin_gib=int(margin_gib),
            held_mib=actual_hold,
            holder_pid=int(holder_pid),
            created_at=now,
            lease_expires_at=now + self.lease_ttl_s,
            hard_expires_at=now + self.max_hold_s,
            state="HOLDING",
        )
        for fn in (RELEASE_REQ_FILE, RELEASED_FILE):
            p = self.handoff_dir / fn
            if p.exists():
                p.unlink()
        _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
        self._rec(now, "hold_started", grant_id=grant_id, run_id=run_id, gpu_uuid=self.gpu.gpu_uuid, held_mib=actual_hold)
        return True, f"已为 {run_id} 短时占位 {actual_hold} MiB"

    def renew_lease(self, now: float) -> bool:
        if self.grant is None or self.grant.state != "HOLDING":
            return False
        if now >= self.grant.hard_expires_at:
            self.check_timeouts(now)
            return False
        self.grant.lease_expires_at = min(self.grant.hard_expires_at, now + self.lease_ttl_s)
        _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
        return True

    def _release_holder_process(self, now: float, reason: str, new_state: str):
        released_mib = self.gpu.holder_used_mib
        self.gpu.holder_used_mib = 0
        self.gpu.holder_alive = False
        self.released_at = now
        if self.grant is not None:
            self.grant.state = new_state
            _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
            _atomic_write_json(self.handoff_dir / RELEASED_FILE, {
                "protocol_version": 1,
                "grant_id": self.grant.grant_id,
                "role": self.role,
                "gpu_uuid": self.gpu.gpu_uuid,
                "run_id": self.grant.run_id,
                "holder_pid": self.grant.holder_pid,
                "holder_exited": True,
                "released_mib": released_mib,
                "released_at": now,
                "reason": reason,
            })
        self._rec(now, "holder_released", reason=reason, new_state=new_state, released_mib=released_mib, free_after_mib=self.gpu.free_mib())

    def check_timeouts(self, now: float, run_claimed_elsewhere: bool = False, run_completed: bool = False) -> Optional[str]:
        if self.grant is None:
            return None
        if self.grant.state == "HOLDING":
            if run_completed or run_claimed_elsewhere:
                reason = "目标 run 已完成" if run_completed else "目标 run 已被另一卡认领"
                self._release_holder_process(now, reason=reason, new_state="ABORTED")
                return reason
            if now >= self.grant.hard_expires_at:
                self._release_holder_process(now, reason="达到单次最长占位上限（max_hold_s）自动退出", new_state="EXPIRED")
                return "max_hold_timeout"
            if now >= self.grant.lease_expires_at:
                self._release_holder_process(now, reason="监控端租约心跳超时（lease_ttl_s）自动退出", new_state="EXPIRED")
                return "lease_timeout"
            if self.gpu.free_mib() < self.min_headroom_mib:
                self._release_holder_process(
                    now,
                    reason=f"外部显存波峰导致剩余空闲 {self.gpu.free_mib()} MiB < 最小缓冲 {self.min_headroom_mib} MiB，主动退让退出",
                    new_state="ABORTED",
                )
                return "external_pressure_yield"
        elif self.grant.state == "RELEASED":
            if self.released_at is not None and not self.gpu.train_alive and (now - self.released_at) > self.post_release_grace_s:
                self.grant.state = "HANDOFF_FAILED"
                _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
                self._rec(now, "post_release_grace_timeout", run_id=self.grant.run_id, free_mib=self.gpu.free_mib())
                return "post_release_grace_timeout"
        return None

    def worker_request_release_and_recheck(
        self,
        now: float,
        worker_gpu_uuid: str,
        worker_run_id: str,
        worker_pid: int,
        external_spike_after_release_mib: int = 0,
    ) -> tuple[bool, str, dict]:
        """训练端侧握手：
        1) 强校验同一 GPU UUID 与指定 run_id；
        2) 写入 release_request.json 触发占位子进程彻底退出；
        3) 确认 holder_exited=True 且 holder_used_mib==0；
        4) 用释放后的真实 nvidia-smi 空闲与预算重新执行同源 fits() 复核，达标才允许启动训练。
        """
        grant_doc = _read_json(self.handoff_dir / GRANT_FILE)
        if not grant_doc or self.grant is None:
            return False, "缺少有效 hold_grant.json", {}
        if grant_doc.get("state") != "HOLDING":
            return False, f"占位句柄状态为 {grant_doc.get('state')}，不可消费", {"state": grant_doc.get("state")}
        if grant_doc.get("gpu_uuid") != worker_gpu_uuid:
            self._rec(now, "reject_uuid_mismatch", expected=grant_doc.get("gpu_uuid"), actual=worker_gpu_uuid)
            return False, f"GPU UUID 不匹配（grant={grant_doc.get('gpu_uuid')} ≠ worker={worker_gpu_uuid}）", {"reason": "uuid_mismatch"}
        if grant_doc.get("run_id") != worker_run_id:
            self._rec(now, "reject_run_mismatch", expected=grant_doc.get("run_id"), actual=worker_run_id)
            return False, f"run_id 不匹配（grant={grant_doc.get('run_id')} ≠ worker={worker_run_id}）", {"reason": "run_id_mismatch"}

        # 1) 训练端发出确定性释放信号
        self.grant.state = "RELEASE_REQUESTED"
        _atomic_write_json(self.handoff_dir / RELEASE_REQ_FILE, {
            "protocol_version": 1,
            "grant_id": self.grant.grant_id,
            "role": self.role,
            "gpu_uuid": worker_gpu_uuid,
            "run_id": worker_run_id,
            "worker_pid": int(worker_pid),
            "requested_at": now,
        })
        self._rec(now, "release_requested", grant_id=self.grant.grant_id, run_id=worker_run_id, worker_pid=worker_pid)

        # 2) 占位子进程收到信号后彻底退出（0 MiB 残留）并写入 released.json
        self._release_holder_process(now, reason=f"收到训练端 {worker_run_id} (PID {worker_pid}) 释放信号", new_state="RELEASED")
        rel_doc = _read_json(self.handoff_dir / RELEASED_FILE)
        if not (rel_doc and rel_doc.get("holder_exited") is True and not self.gpu.holder_alive and self.gpu.holder_used_mib == 0):
            return False, "占位子进程退出未确认，拒绝启动", {"reason": "holder_not_exited"}

        # 可选模拟：释放后、复核前外部进程抢占了显存
        if external_spike_after_release_mib > 0:
            self.gpu.external_used_mib += int(external_spike_after_release_mib)

        # 3) 释放后真实显存复核（同源 resource_rules.fits 公式）
        real_free_mib = self.gpu.free_mib()
        real_budget_mib = self.gpu.budget_mib()
        fits_ok = race_mod.same_source_fits(
            estimate_bytes=self.grant.estimate_bytes,
            measured=self.grant.measured_setting,
            free_bytes=real_free_mib * MIB,
            budget_bytes=real_budget_mib * MIB,
            unknown_floor_gib=self.unknown_floor_gib,
            margin_gib=self.grant.margin_gib,
        )
        need_mib = (self.grant.estimate_bytes + MIB - 1) // MIB + self.grant.margin_gib * GIB_MIB
        detail = {
            "grant_id": self.grant.grant_id,
            "gpu_uuid": worker_gpu_uuid,
            "run_id": worker_run_id,
            "real_free_mib": real_free_mib,
            "real_budget_mib": real_budget_mib,
            "need_mib": need_mib,
            "holder_exited": True,
            "fits_after_release": fits_ok,
        }
        if not fits_ok:
            self.grant.state = "HANDOFF_FAILED"
            _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
            self._rec(now, "post_release_recheck_failed", **detail)
            return (
                False,
                f"释放后真实显存复核未通过（实测空闲 {real_free_mib} MiB / 预算 {real_budget_mib} MiB < 需 {need_mib} MiB），放弃本次启动并记录失显存原因",
                detail,
            )

        # 4) 复核通过：训练子进程正式启动
        self.gpu.train_alive = True
        self.gpu.train_used_mib = min(real_free_mib, max(1024, (self.grant.estimate_bytes // MIB) // 2))
        self.grant.state = "HANDOFF_OK"
        _atomic_write_json(self.handoff_dir / GRANT_FILE, self.grant.to_dict())
        self._rec(now, "handoff_confirmed_training", **detail)
        return True, f"释放后实测复核通过（空闲 {real_free_mib} MiB ≥ {need_mib} MiB），训练子进程已启动", detail
