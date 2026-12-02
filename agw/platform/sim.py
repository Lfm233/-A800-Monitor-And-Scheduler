"""模拟平台与模拟容器采样器：用于复现需求文档第 7 节全部 9 类验收情形与状态迁移。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .. import smi
from ..models import ContainerSample, GpuReading, Precheck, ReqState, RequestInfo, Source
from .base import Capabilities, Platform, PlatformError, Sampler, SubmitUncertain


@dataclass
class SimCard:
    uuid: str
    model: str = "NVIDIA A800-SXM4-80GB"
    total_mib: int = 81920
    free_mib: int = 81920
    procs: list = field(default_factory=list)   # list[(pid, used_mib)] 外部进程
    ours_used_mib: int = 0                      # 本队列活动训练进程实占 MiB
    budget_limit_gib: Optional[float] = None    # 模拟 NDOS_GPU_BUDGET_FILE 平台容器预算上限 (GiB)
    active_jobs: list = field(default_factory=list)  # list[ActiveAttempt | dict]
    index: int = 0
    node: str = "node-1"
    selectable: bool = False


class SimPlatform(Platform):
    def __init__(
        self,
        clock: Callable[[], float],
        precheck_level: str = "quota_only",
        cards: Optional[list[SimCard]] = None,
        quotas: Optional[dict] = None,
        free_counts: Optional[dict] = None,
        can_pin_card: bool = False,
        native_queue: bool = True,
        auto_allocate_on_submit: bool = False,
        allocate_card_uuid: Optional[str] = None,
    ):
        self.clock = clock
        self.logged_in = True
        self.network_error: Optional[str] = None
        self.precheck_level = precheck_level
        self.cards: dict[str, SimCard] = {c.uuid: c for c in (cards or [])}
        self.quotas = dict(quotas if quotas is not None else {"CPU": (0.0, 2.0), "GPU": (0.0, 2.0)})
        self.free_counts = dict(free_counts if free_counts is not None else {"A800": 1})
        self.cluster_vgpu_used: Optional[int] = 226
        self.caps = Capabilities(
            per_card_visible=(precheck_level == "per_card"),
            procs_visible=(precheck_level == "per_card"),
            can_pin_card=can_pin_card,
            native_queue=native_queue,
            submit_supported=True,
            withdraw_supported=True,
            release_supported=True,
            real=False,
        )
        self.requests: list[RequestInfo] = []
        self.instance_card: dict[str, str] = {}   # instance_name -> uuid
        self.submit_count = 0
        self.withdraw_count = 0
        self.release_count = 0
        self.fail_next_submit_uncertain = False   # 模拟：平台其实已建单，但客户端收到超时
        self.auto_allocate_on_submit = auto_allocate_on_submit
        self.allocate_card_uuid = allocate_card_uuid
        self.allocate_by_least_vgpu = False   # True 时模拟平台按当前最少本账号挂载数的卡分配（用于验证双槽蛙跳破同卡循环）
        self._seq = 100

    def check_login(self) -> bool:
        if self.network_error:
            raise PlatformError("network", self.network_error)
        return self.logged_in

    def precheck(self) -> Precheck:
        if self.network_error:
            raise PlatformError("network", self.network_error)
        now = self.clock()
        if self.precheck_level == "per_card":
            readings = []
            for c in self.cards.values():
                used = sum(u for _, u in c.procs)
                readings.append(
                    GpuReading(
                        source=Source.PLATFORM.value,
                        sampled_at=now,
                        uuid=c.uuid,
                        model=c.model,
                        total_mib=c.total_mib,
                        free_mib=c.free_mib,
                        used_mib=max(c.total_mib - c.free_mib, used),
                        procs=len(c.procs),
                        procs_used_mib=used,
                        procs_trusted=True,
                        node=c.node,
                        index=c.index,
                        selectable=c.selectable,
                        ours_used_mib=c.ours_used_mib,
                        budget_limit_gib=c.budget_limit_gib,
                        active_jobs=list(c.active_jobs),
                    )
                )
            return Precheck("per_card", cards=readings, quotas=dict(self.quotas), sampled_at=now)
        if self.precheck_level == "count_only":
            return Precheck("count_only", free_counts=dict(self.free_counts), quotas=dict(self.quotas),
                            sampled_at=now, cluster_vgpu_used=self.cluster_vgpu_used)
        return Precheck("quota_only", quotas=dict(self.quotas), sampled_at=now, cluster_vgpu_used=self.cluster_vgpu_used)

    def list_requests(self) -> list[RequestInfo]:
        if self.network_error:
            raise PlatformError("network", self.network_error)
        return [RequestInfo(**r.__dict__) for r in self.requests if r.state not in (ReqState.WITHDRAWN, ReqState.RELEASED)]

    def submit(self, name: str, template, card_type: str, target=None) -> Optional[str]:
        if self.network_error:
            raise PlatformError("network", self.network_error)
        self._seq += 1
        self.submit_count += 1
        rid = f"req-{self._seq}"
        if self.auto_allocate_on_submit:
            iid = f"wp-{self._seq}"
            req = RequestInfo(
                request_id=rid,
                name=name,
                platform_status="RUNNING",
                state=ReqState.ALLOCATED,
                instance_id=iid,
                created_by_tool=True,
                entry_url=f"https://10.130.71.2:32206/jupyter/{iid}/lab",
                created_at=self.clock(),
                card_type=card_type,
            )
            if self.allocate_by_least_vgpu and self.cards:
                counts = {u: 0 for u in self.cards}
                for r0 in self.requests:
                    if r0.state not in (ReqState.WITHDRAWN, ReqState.RELEASED) and r0.name in self.instance_card:
                        cu = self.instance_card[r0.name]
                        if cu in counts:
                            counts[cu] += 1
                chosen = min(self.cards.keys(), key=lambda u: counts[u])
            else:
                chosen = self.allocate_card_uuid or (target.uuid if target else None) or next(iter(self.cards), None)
            if chosen:
                self.instance_card[name] = chosen
            if self.allocate_by_least_vgpu and "CPU" in self.quotas:
                u, lim = self.quotas["CPU"]
                self.quotas["CPU"] = (u + 1.0, lim)
        else:
            req = RequestInfo(
                request_id=rid,
                name=name,
                platform_status="QUEUING",
                state=ReqState.QUEUED,
                instance_id=None,
                created_by_tool=True,
                entry_url=None,
                created_at=self.clock(),
                card_type=card_type,
            )
        self.requests.append(req)
        if self.fail_next_submit_uncertain:
            self.fail_next_submit_uncertain = False
            raise SubmitUncertain("模拟网络抖动：POST 响应超时（平台实际已接单）")
        return rid

    def allocate(self, name: str, uuid: str):
        for r in self.requests:
            if r.name == name:
                self._seq += 1
                r.instance_id = r.instance_id or f"wp-{self._seq}"
                r.platform_status = "RUNNING"
                r.state = ReqState.ALLOCATED
                r.entry_url = f"https://10.130.71.2:32206/jupyter/{r.instance_id}/lab"
                self.instance_card[name] = uuid
                return
        raise KeyError(name)

    def withdraw(self, request_id: str) -> None:
        self.withdraw_count += 1
        for r in self.requests:
            if r.request_id == request_id:
                r.state = ReqState.WITHDRAWN
                r.platform_status = "WITHDRAWN"
                return

    def release(self, instance_id: str) -> None:
        self.release_count += 1
        for r in self.requests:
            if r.instance_id == instance_id:
                r.state = ReqState.RELEASED
                r.platform_status = "DELETED"
                self.instance_card.pop(r.name, None)
                if self.allocate_by_least_vgpu and "CPU" in self.quotas:
                    u, lim = self.quotas["CPU"]
                    self.quotas["CPU"] = (max(0.0, u - 1.0), lim)
                return


class SimSampler(Sampler):
    def __init__(self, platform: SimPlatform, clock: Callable[[], float]):
        self.platform = platform
        self.clock = clock
        self.sample_Fails: set[str] = set()
        self.shared_readable = True
        self.marker_exists = True
        self.entry_check_ok = True
        self.forbid_path_clean: set[str] = set()   # 空集合表示默认全部干净；放入实例名表示该实例已有 /tmp/ndos-p2-newcard
        self.image_version = "2.7.1+cu126 12.6"
        self.completed_jobs: dict[str, dict] = {}
        self.running_queues: dict[str, str] = {}   # instance_name -> cmdline
        self.shared_lock_owner: Optional[dict] = None
        self.launched_logs: dict[str, list[str]] = {}
        self.launch_calls: list[tuple[str, str]] = []
        self.active_shields: dict[str, int] = {}   # instance_name -> held_mib
        self.code_hashes: dict[str, dict[str, str]] = {}  # instance_name -> {filename: sha256}
        self.shards_raw: Optional[dict] = None
        self.shards_path: Optional[str] = None
        self.shards_error: Optional[str] = None
        self.receipt_conflicts: list[dict] = []
        self.duplicate_receipt_count: int = 0
        self.worker_logs: dict[str, str] = {}
        self.queue_halt_reasons: dict[str, str] = {}
        self.checkout_status: dict[str, tuple[bool, bool, bool]] = {}  # inst -> (exists, restored, idle)
        self.handoff_episodes: dict[str, list[dict]] = {}  # inst -> list[episode_dict]
        self.mogb_race_doc: Optional[dict] = None  # 模拟共享盘 mogb-race-v1 状态快照
        self.env_verify_docs: dict[str, dict] = {}  # inst -> 环境核验结果（torch/cuda/shared_dir/ready_marker）

    def sample(self, req: RequestInfo) -> ContainerSample:
        now = self.clock()
        if req.name in self.sample_Fails:
            return ContainerSample(False, now, error="模拟容器终端响应超时")
        uuid = self.platform.instance_card.get(req.name)
        if not uuid or uuid not in self.platform.cards:
            return ContainerSample(False, now, error="实例尚未绑定 GPU")
        c = self.platform.cards[uuid]
        wlines = [self.running_queues[req.name]] if self.running_queues.get(req.name) else []
        held = self.active_shields.get(req.name, 0)
        apps = [(c.uuid, pid, used) for pid, used in c.procs]
        own_pids = []
        if c.ours_used_mib > 0:
            apps.append((c.uuid, 88881, c.ours_used_mib))
            own_pids.append(88881)
        s_info = None
        raw_free = c.free_mib
        if held > 0:
            raw_free = max(0, c.free_mib - held)
            apps.append((c.uuid, 99991, held))
            s_info = {"pid": 99991, "uuid": c.uuid, "held_mib": held, "started_at": now - 10, "updated_at": now}
        act_list = []
        for a in c.active_jobs:
            if isinstance(a, dict):
                act_list.append(a)
            else:
                act_list.append({"id": a.id, "method": a.method, "pilot": a.pilot, "est": a.estimate_bytes, "gpu": c.uuid})
        ck = self.checkout_status.get(req.name)
        meta_info = {
            "budget_limit_gib": c.budget_limit_gib,
            "own_pids": own_pids,
            "active": act_list,
            "hashes": dict(self.code_hashes.get(req.name) or {}),
            "worker_log": self.worker_logs.get(req.name),
            "queue_halt_reason": self.queue_halt_reasons.get(req.name),
            "checkout_exists": ck[0] if ck else None,
            "checkout_restored": ck[1] if ck else None,
            "checkout_idle": ck[2] if ck else None,
            "handoff_episodes": list(self.handoff_episodes.get(req.name) or []),
        }
        raw = smi.render(
            [{"index": 0, "uuid": c.uuid, "model": c.model, "total": c.total_mib, "free": raw_free}],
            apps,
            work_lines=wlines,
            shield_info=s_info,
            meta_info=meta_info,
        )
        return smi.parse(raw, sampled_at=now, source="容器 nvidia-smi")

    def run(self, req: RequestInfo, command: str, timeout_s: int = 30) -> tuple[int, str]:
        m = re.search(r": agw:(\w+)\s*$", command)
        tag = m.group(1) if m else ""
        if tag == "mogb_race":
            if self.mogb_race_doc is None:
                return 0, "__AGW_MOGB_RACE__" + json.dumps({"readable": False, "error": "模拟竞跑目录未配置"})
            return 0, "__AGW_MOGB_RACE__" + json.dumps(self.mogb_race_doc, ensure_ascii=False)
        if tag == "mogb_env":
            doc = self.env_verify_docs.get(req.name) or {
                "host": f"sim-{req.name}",
                "python": "3.11.7",
                "torch": "2.7.1+cu126",
                "cuda": "12.6",
                "cuda_available": True,
                "shared_dir": bool(self.shared_readable),
                "ready_marker": bool(self.marker_exists),
            }
            return 0, "__AGW_MOGB_ENV__" + json.dumps(doc, ensure_ascii=False)
        if tag in ("peaks", "completed"):
            if not self.shared_readable:
                return 0, "__AGW_PEAKS__" + json.dumps({"readable": False, "error": "共享盘未挂载或不可读"})
            return 0, "__AGW_PEAKS__" + json.dumps({
                "readable": True,
                "jobs": self.completed_jobs,
                "conflicts": list(self.receipt_conflicts),
                "duplicate_count": int(self.duplicate_receipt_count),
                "shards_raw": self.shards_raw,
                "shards_path": self.shards_path or ("/stu26-1085/ndos-p3-fast-resume/wave1-109/queue_shards.json" if self.shards_raw is not None else None),
                "shards_error": self.shards_error,
            })
        if tag == "existing_checkout":
            ck = self.checkout_status.get(req.name)
            if ck is None:
                return (0, "__DIRTY_OR_BUSY__") if req.name in self.forbid_path_clean else (0, "__ABSENT__")
            exists, restored, idle = ck
            if not exists:
                return 0, "__ABSENT__"
            if restored and idle and not self.running_queues.get(req.name):
                return 0, "__EXISTING_IDLE__"
            return 0, "__DIRTY_OR_BUSY__"
        if tag == "image":
            return 0, self.image_version
        if tag in ("mount", "shared"):
            return (0, "__OK__") if self.shared_readable else (1, "")
        if tag == "marker":
            return (0, "__OK__") if self.marker_exists else (1, "")
        if tag == "entry_check":
            return (0, "WAVE1_BACKUP_ACCESS_OK") if self.entry_check_ok else (1, "check failed")
        if tag == "forbid_path":
            return (1, "") if req.name in self.forbid_path_clean else (0, "__CLEAN__")
        if tag in ("queue_local", "queue_other", "busy"):
            return 0, self.running_queues.get(req.name, "")
        if tag == "stop_idle":
            cur = self.running_queues.get(req.name, "")
            if "wave1_train" in cur or "dasm_osr" in cur:
                return 0, "__BUSY__"
            self.running_queues.pop(req.name, None)
            return 0, "__STOPPED__"
        if tag == "shield_touch":
            uuid = self.platform.instance_card.get(req.name)
            c = self.platform.cards.get(uuid) if uuid else None
            if c and req.name not in self.active_shields:
                self.active_shields[req.name] = max(0, c.free_mib - 8192)
                return 0, "__SHIELD_STARTED__"
            if c and req.name in self.active_shields:
                self.active_shields[req.name] = max(0, c.free_mib - 8192)
            return 0, "__SHIELD_TOUCHED__"
        if tag == "shield_stop":
            self.active_shields.pop(req.name, None)
            return 0, "__SHIELD_STOPPED__"
        if tag == "recent_logs":
            return 0, ""
        if tag == "lock_acquire":
            if self.shared_lock_owner is not None:
                return 0, "__HELD__\n" + json.dumps(self.shared_lock_owner, ensure_ascii=False)
            self.shared_lock_owner = {"instance": req.name}
            return 0, "__LOCKED__"
        if tag == "launch":
            log_m = re.search(r">\s*['\"]?([^'\"\s]+(?:\.log))['\"]?", command)
            log_p = log_m.group(1) if log_m else "/stu26-1085/agw-resume.log"
            self.launched_logs[log_p] = []
            if "run-training-shard-b" in command:
                self.running_queues[req.name] = "python scripts/wave1_shard.py --worker B"
            else:
                self.running_queues[req.name] = "python wave1_queue.py"
            self.launch_calls.append((req.name, log_p))
            if not hasattr(self, "launch_commands"):
                self.launch_commands = []
            self.launch_commands.append((req.name, command, log_p))
            return 0, "__PID__43210"
        if tag == "progress":
            log_p = next(iter(self.launched_logs), "")
            lines = "\n".join(self.launched_logs.get(log_p, []))
            alive = self.running_queues.get(req.name, "")
            return 0, f"{lines}\n__ALIVE__\n{alive}"
        return 0, ""
