"""持久化状态与跨进程锁。

- 每个任务一把锁（state/<task>.lock，msvcrt 非阻塞锁），防止双开；
- 状态文件 state/<task>.json 原子写入，记录窗口、申请名称/ID/状态/实例 ID、换卡次数、通知去重。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

try:
    import msvcrt  # Windows
except ImportError:  # pragma: no cover
    msvcrt = None
    import fcntl


class AlreadyRunning(RuntimeError):
    pass


class TaskLock:
    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            if msvcrt:
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            self.fh = None
            raise AlreadyRunning(f"另一个控制器已在运行（锁 {self.path}）。")
        return self

    def release(self):
        if self.fh:
            try:
                if msvcrt:
                    self.fh.seek(0)
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self.fh.close()
            self.fh = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *a):
        self.release()


@dataclass
class TrackedRequest:
    name: str
    window_id: str
    request_id: Optional[str] = None
    instance_id: Optional[str] = None
    state: str = "提交中"
    created_by_tool: bool = True
    submitted_at: Optional[float] = None
    uncertain_since: Optional[float] = None
    reconcile_tries: int = 0
    entry_url: Optional[str] = None
    card_uuid: Optional[str] = None
    closed: bool = False           # 已撤回 / 已释放 / 失败 / 完成，不再计入活动申请
    close_reason: str = ""


@dataclass
class TaskState:
    task: str
    anchor_ts: Optional[float] = None         # mode=now 的起点
    window_id: Optional[str] = None
    requests: list = field(default_factory=list)   # list[TrackedRequest]
    swaps: dict = field(default_factory=dict)      # window_id -> 次数
    swap_timestamps: list = field(default_factory=list)  # 近 24 小时换卡时间戳（用于每小时 3 次 / 每天 20 次限频）
    no_fit_since: Optional[float] = None           # 两张卡均放不下任何任务时的起点（满 30 分钟才申请/换卡）
    dispatch_halted: bool = False                  # 严重告警（哈希漂移/重试耗尽/重复完成）触发的停止派发标志
    last_swap_ts: Optional[float] = None
    notified: list = field(default_factory=list)   # 通知去重键
    phase: str = "监控中"
    done_window: Optional[str] = None              # 本窗口已完成（到达可运行）
    resume: dict = field(default_factory=dict)     # 续跑状态
    last_ok: dict = field(default_factory=dict)    # 各数据源最近一次成功时间
    blockers: list = field(default_factory=list)
    seq: int = 0
    sticky_uuid: Optional[str] = None              # 最近一次机动抽卡分到的物理卡 UUID
    sticky_streak: int = 0                         # 连续抽到同一张物理卡的次数
    vgpu_at_swap: Optional[int] = None             # 上次换卡时集群共享槽位占用数

    def active_requests(self, window_id: Optional[str] = None):
        return [r for r in self.requests if not r.closed and (window_id is None or r.window_id == window_id)]


class StateStore:
    def __init__(self, state_dir: str, task: str):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{task}.json"
        self.lock = TaskLock(self.dir / f"{task}.lock")
        self.task = task

    def load(self) -> TaskState:
        if not self.path.exists():
            return TaskState(self.task)
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        reqs = [TrackedRequest(**r) for r in raw.pop("requests", [])]
        st = TaskState(**raw)
        st.requests = reqs
        return st

    def save(self, st: TaskState):
        # 保留全部活动申请 + 最近 25 条已关闭申请，防止长期运行后状态文件膨胀
        active = [r for r in st.requests if not r.closed]
        closed = [r for r in st.requests if r.closed][-25:]
        st.requests = active + closed
        data = asdict(st)
        tmp = self.path.with_suffix(".json.pending")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def stop_flag(self) -> Path:
        return self.dir / f"{self.task}.stop"
