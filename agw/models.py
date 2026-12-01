"""数据模型。显存内部一律用 MiB 整数（来自 nvidia-smi 的 nounits 输出）或字节整数；GiB 只用于显示。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

MIB = 1024 ** 2
GIB_MIB = 1024          # 1 GiB = 1024 MiB
GIB = 1024 ** 3


def gib_str(mib: Optional[int]) -> str:
    if mib is None:
        return "未知"
    return f"{mib / GIB_MIB:.1f} GiB"


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class Source(str, Enum):
    PLATFORM = "平台页面"
    CONTAINER = "容器 nvidia-smi"
    SIM = "模拟"


@dataclass
class ActiveAttempt:
    """本队列在某张 GPU 上正在运行的活动任务记录。"""
    id: str
    method: str
    pilot: bool = False
    estimate_bytes: int = 0
    pid: Optional[int] = None


@dataclass
class GpuReading:
    """一次对某张物理卡的读数。字段为 None 表示未知。"""
    source: str
    sampled_at: Optional[float]           # epoch 秒
    uuid: Optional[str] = None
    model: Optional[str] = None
    total_mib: Optional[int] = None
    free_mib: Optional[int] = None         # nvidia-smi 实测空闲 MiB（不含护航加回）
    used_mib: Optional[int] = None
    procs: Optional[int] = None            # 外部 GPU 计算进程数；None = 不可见
    procs_used_mib: Optional[int] = None   # 列出的进程显存之和
    procs_trusted: Optional[bool] = None   # 进程列表是否可信
    node: Optional[str] = None             # 平台上的节点 / 资源组（脱敏后）
    index: Optional[int] = None
    instance_ids: list = field(default_factory=list)  # 关联到的实例
    selectable: bool = False               # 平台是否允许申请时指定这张卡
    shield_mib: int = 0                    # 本工具显存护航暂持 MiB（选卡可预计释放后可用，交接时先释放再复核）
    ours_used_mib: int = 0                 # 本队列活动训练进程当前实际占用 MiB（计算预算 B 时加回）
    budget_limit_gib: Optional[float] = None  # 平台/NDOS_GPU_BUDGET_FILE 给容器的预算上限（GiB）
    active_jobs: list = field(default_factory=list)   # list[ActiveAttempt]
    note: str = ""
    vram_sampled_at: Optional[float] = None           # 显存采样时间（epoch 秒）
    proc_sampled_at: Optional[float] = None           # 进程采样时间（epoch 秒）

    def __post_init__(self):
        if self.vram_sampled_at is None and self.sampled_at is not None:
            self.vram_sampled_at = self.sampled_at
        if self.proc_sampled_at is None and self.sampled_at is not None and self.procs is not None:
            self.proc_sampled_at = self.sampled_at

    def key(self) -> str:
        return self.uuid or f"{self.source}:{self.node}:{self.index}"

    def projected_free_mib(self) -> Optional[int]:
        if self.free_mib is None:
            return None
        val = self.free_mib + max(0, self.shield_mib)
        if self.total_mib is not None:
            val = min(self.total_mib, val)
        return val


@dataclass
class Precheck:
    """申请前从平台能看到什么。level: per_card / count_only / quota_only / unknown"""
    level: str
    cards: list = field(default_factory=list)          # list[GpuReading]
    free_counts: dict = field(default_factory=dict)    # 卡型 -> 空闲卡数
    quotas: dict = field(default_factory=dict)         # 名称 -> (used, limit)
    sampled_at: Optional[float] = None
    error: Optional[str] = None
    cluster_vgpu_used: Optional[int] = None            # 集群共享槽位总占用（用于感知集群负载变化）


class ReqState(str, Enum):
    NONE = "无申请"
    SUBMITTING = "提交中"
    UNCERTAIN = "提交结果待对账"
    ACCEPTED = "平台已接单"
    QUEUED = "等待分配"
    CREATING = "已分配，实例创建中"
    ALLOCATED = "已分配，等待显存"
    RUNNABLE = "显存达标"
    FAILED = "平台失败"
    WITHDRAWN = "已撤回"
    RELEASED = "已释放"
    GONE = "实例已不存在"


ACTIVE_REQ_STATES = {ReqState.SUBMITTING, ReqState.UNCERTAIN, ReqState.ACCEPTED, ReqState.QUEUED,
                     ReqState.CREATING, ReqState.ALLOCATED, ReqState.RUNNABLE}


@dataclass
class RequestInfo:
    """平台上的一份申请 / 实例（开发环境或训练任务）。"""
    request_id: Optional[str]
    name: str
    platform_status: str                   # 平台原始状态文字（枚举，不含个人信息）
    state: ReqState
    instance_id: Optional[str] = None
    created_by_tool: bool = False
    entry_url: Optional[str] = None        # JupyterLab 入口
    created_at: Optional[float] = None
    card_type: Optional[str] = None
    remain_time: Optional[str] = None      # 平台剩余时长（防超时回收提示）


@dataclass
class ContainerSample:
    ok: bool
    sampled_at: float
    gpus: list = field(default_factory=list)      # list[GpuReading]
    error: Optional[str] = None
    visible_uuids: list = field(default_factory=list)
    work_state: str = ""                          # 训练运行中 / 队列等待中 / 无队列
    code_hashes: dict = field(default_factory=dict)  # 容器内 /tmp/ndos-p2-newcard/scripts/{wave1_queue,wave1_train}.py SHA-256
    worker_kind: str = ""                         # "shard" | "queue" | ""
    worker_id: Optional[str] = None               # 如 "B" / "A" / "full"
    worker_alive: bool = False
    worker_pids: list = field(default_factory=list)
    worker_cmdline: str = ""
    worker_cmdlines: list = field(default_factory=list)
    worker_log: Optional[str] = None              # 如 "/tmp/ndos-shard-b-adb.log" / "/tmp/ndos-shard-a-handoff.log"
    handoff_waiting: bool = False                 # 等待旧队列释放锁（新分片 worker 尚未启动）
    new_worker_alive: bool = False                # 契约声明的新分片 worker 脚本（如 wave1_shard_a.py）已启动
    handoff_log_exists: bool = False              # 容器内已存在交接日志（如 /tmp/ndos-shard-a-handoff.log）
    train_pids: list = field(default_factory=list)
    running_methods: list = field(default_factory=list)
    in_flight_jobs: list = field(default_factory=list)  # [{"id", "method", "pilot", "estimate_bytes"}]
    queue_dispatching: Optional[bool] = None      # True 仍在派发 / False 已暂停新派发(如非OOM失败后收尾或无队列)
    queue_halt_reason: Optional[str] = None       # 非 OOM 失败后停止新派发/收尾原因
    log_halt_reason: Optional[str] = None         # 仅来自本 worker 自身日志的非 OOM 失败原因
    log_halt_run_id: Optional[str] = None         # 触发日志非 OOM 失败的 run_id
    disk_failed_non_oom: list = field(default_factory=list)  # [{"id", "reason", "mtime"}]
    worker_started_at: Optional[float] = None
    checkout_exists: Optional[bool] = None
    checkout_restored: Optional[bool] = None
    checkout_idle: Optional[bool] = None
    vram_sampled_at: Optional[float] = None
    proc_sampled_at: Optional[float] = None
    handoff_episodes: list = field(default_factory=list)  # 容器内 0.5s 观察进程采集的连续交接时间线记录


@dataclass
class Verdict:
    ok: Optional[bool]          # True 显存达标 / False 等待显存 / None 待复核
    reason: str
    gate: str                   # 待跑方法与估值门槛描述
    method: str = ""            # 对应待跑方法
    need_mib: Optional[int] = None            # 启动门槛所需有效显存（含预算下限 26,624 MiB）
    exclusive_required: bool = False
    exclusive_status: str = ""  # 外部进程提示（仅展示，不作为 E5 阻塞条件）
    budget_mib: Optional[int] = None          # 容器预算 B (MiB)
    estimate_mib: Optional[int] = None        # 当前待跑任务估值 (MiB)
    projected_free_mib: Optional[int] = None  # 若有护航，释放护航后的预计空闲 (MiB)
    job_id: str = ""                          # 对应的建议任务 run_id
    shard_id: Optional[str] = None            # 命中的分片标识（如 "A" / "B"）
    job_need_mib: Optional[int] = None        # 本场候选任务所需空闲（估值 + 4 GiB 余量）
    budget_floor_mib: int = 26624             # 预算下限（26 GiB = 26,624 MiB）
    raw_free_mib: Optional[int] = None        # 实测空闲 MiB（不含护航）
    shield_pending_release: bool = False      # True：释放护航后预计达标，须先释放并重新采样后再显示“可启动”
    review_required: bool = False             # True：采样过期或证据不一致，须显示“待复核”


def to_dict(obj):
    return asdict(obj)
