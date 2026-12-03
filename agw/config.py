"""配置加载。YAML -> dataclass。缺省值即“安全默认”：不真实提交、不自动续跑、不自动换卡。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

TOOL_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PlatformCfg:
    url: str = "https://10.130.71.2:32206/index.html"
    mode: str = "web"                  # web（Playwright 操作已登录页面）/ sim
    browser: str = "msedge"            # msedge（系统 Edge）/ chrome / chromium
    headless: bool = False
    poll_s: int = 30                   # 平台页面刷新间隔
    min_poll_s: int = 15               # 不得低于此值（平台频率限制）
    max_backoff_s: int = 600
    submit_enabled: bool = False       # 真实提交总开关（本轮未授权，保持 false）
    name_prefix: str = "agw"           # 本工具新建请求/实例的名称前缀，用于对账


@dataclass
class TemplateCfg:
    kind: str = "dev"                  # dev 开发环境 / train 训练任务
    clone_from: Optional[str] = None   # 可指定以某个现有开发环境名称为克隆模板；留空自动取当前运行中或最近历史模板
    image: str = "torch2.7.1_cuda12.6-t3055:v7"
    mount: str = "/stu26-1085"
    workers: int = 1
    gpus: int = 1
    cpus: Optional[int] = None         # None = 以平台模板默认为准
    memory_gib: Optional[int] = None
    resource_group: Optional[str] = None
    network: Optional[str] = None
    extra: dict = field(default_factory=dict)


@dataclass
class WindowCfg:
    mode: str = "now"                  # now / range / daily
    start: Optional[str] = None        # range: "2026-11-29 22:00"；daily: "22:00"
    end: Optional[str] = None          # range: "2026-11-30 08:00"；daily: "08:00"（可跨零点）
    tz: str = "Asia/Taipei"
    deadline_minutes: Optional[int] = None   # mode=now 时可选的截止时长


@dataclass
class ProfileCfg:
    kind: str = "ndos_e5"              # generic / ndos_e5
    min_free_gib: float = 20.0         # generic
    require_no_procs: bool = False     # generic
    when_peaks_unknown: str = "assume_pilot"
    accept_any_pending: bool = True


@dataclass
class PeaksCfg:
    source: str = "container"          # container（在实例终端里读共享盘）/ local / none
    root: str = "/stu26-1085/ndos-p3-fast-resume/wave1-109"
    local_work_dir: str = "/tmp/ndos-p2-newcard"
    precompleted_non_e5: bool = False  # wave1-109 备份包在未解压前已完成前 109 场非外部方法任务
    globs: list = field(default_factory=lambda: ["results/*/result.json", "managed-jobs/*/results/*/result.json"])
    manifest: Optional[str] = None     # 可选：tools/export_manifest.py 生成的待跑清单（JSON）路径
    refresh_s: int = 300


@dataclass
class ApplyCfg:
    enabled: bool = False              # False = 只看卡
    card_types: list = field(default_factory=lambda: ["A800"])  # 允许卡型；默认只有 A800
    reuse_instances: list = field(default_factory=list)          # 优先复用的已有开发环境名称
    on_bad_card: str = "stay"          # stay 留卡等待 / swap 限次换卡
    max_swaps_per_window: int = 0
    swap_cooldown_s: int = 900
    swap_grace_s: int = 300            # 分到的卡持续不达标多久后才考虑换卡
    avoid_duplicate_uuid: bool = True  # 新申请实例若与本账号已有常驻实例分到同一张物理卡 UUID，视为不达标可继续换卡
    sticky_backoff: bool = True        # 连续多次抽到同一张忙卡时自动指数退避，并在检测到集群槽位变化时提前唤醒
    max_sticky_cooldown_s: int = 1200  # 同卡退避上限（默认 20 分钟）
    hold_distinct_bad_card: bool = False  # True 时若抽到不同于常驻实例的第 2 张物理卡，保留监控到下次换卡时刻再删旧建新
    stop_when_any_training: bool = True   # 若检测到本账号常驻实例已启动正式训练进程（wave1_train/dasm_osr），自动停止换卡并释放临时占用的抽卡实例
    max_active_slots: int = 1             # 允许本工具在账号空闲配额内同时维持的抽卡实例数（设为 2 可开启优胜驻守+机动侦察蛙跳抽卡）
    max_swaps_per_hour: int = 3           # v2 限频：每小时最多换卡 3 次
    max_swaps_per_day: int = 20           # v2 限频：每天最多换卡 20 次
    no_fit_wait_s: int = 0                # v2 申请门控：两张卡连续多少秒都放不下任何任务才允许新申/换卡（生产建议 1800s = 30 分钟）
    idle_release_s: int = 0               # v2 空闲释放：连续多少秒无运行中任务且无可执行任务则释放实例（生产建议 2700s = 45 分钟）
    on_expire: str = "withdraw_queued" # withdraw_queued 撤回仍在排队的本工具请求 / keep
    finish_at: str = "runnable"        # 到“可运行”即完成本次申请


@dataclass
class ShieldCfg:
    enabled: bool = False                 # 限时柔性显存护航开关
    trigger_free_mib: int = 28672         # 真实可用显存达到多少 MiB（默认 28 GiB）才启动护航
    max_ext_procs: int = 3                # 卡上外部进程数不超过多少个时才值得护航
    headroom_mib: int = 8192              # 始终给同卡运行中同学预留的安全缓冲余量（8 GiB）
    min_headroom_mib: int = 6144          # 外部波动低于此余量（6 GiB）时立即退让释放
    chunk_mib: int = 2048                 # 每次阶梯增减粒度（2 GiB）
    max_hold_mib: int = 65536             # 单卡最多护航上限（64 GiB）
    max_hold_s: int = 1800                # 单轮最长护航时间（默认 30 分钟），超时自动释放并冷却
    lease_ttl_s: int = 180                # 控制器断联超过 180 秒自动释放（防僵尸进程）
    cooldown_s: int = 900                 # 超时退让后的冷却时间（15 分钟）
    abort_below_mib: int = 20480          # 若总可用显存跌破 20 GiB 自动放弃护航
    handoff_observer: bool = False        # 开启后在容器内常驻 0 显存观察进程（训练期只观察不占显存），记录连续交接时间线并 0.5s 快反
    watch_interval_s: float = 0.5         # 观察进程轮询间隔（秒）
    worker_priority_grace_s: float = 10.0 # 上场退出或释放护航后已达标时，让现有 worker 优先派发的保护窗（不抢占）
    allow_in_mogb_race: bool = False      # 默认 MOGB 竞跑期禁用护航；仅当操作者显式为指定卡设为 true 时允许该卡柔性护航
    shard_overrides: dict = field(default_factory=dict)  # 按分片 ID（如 "A"）、物理卡 UUID 或实例名单独覆写护航参数

    def for_target(self, shard_id: Optional[str] = None, gpu_uuid: Optional[str] = None,
                   instance_name: Optional[str] = None) -> "ShieldCfg":
        """返回合并了分片/物理卡/实例级覆写后的生效护航配置（优先级：实例名 > GPU UUID > 分片 ID > 全局默认）。"""
        ov_map = self.shard_overrides if isinstance(self.shard_overrides, dict) else {}
        if not ov_map:
            return self
        merged: dict = {}
        for key in (shard_id, gpu_uuid, instance_name):
            if key and isinstance(ov_map.get(key), dict):
                merged.update(ov_map[key])
        if not merged:
            return self
        base = {
            "enabled": self.enabled,
            "trigger_free_mib": self.trigger_free_mib,
            "max_ext_procs": self.max_ext_procs,
            "headroom_mib": self.headroom_mib,
            "min_headroom_mib": self.min_headroom_mib,
            "chunk_mib": self.chunk_mib,
            "max_hold_mib": self.max_hold_mib,
            "max_hold_s": self.max_hold_s,
            "lease_ttl_s": self.lease_ttl_s,
            "cooldown_s": self.cooldown_s,
            "abort_below_mib": self.abort_below_mib,
            "handoff_observer": self.handoff_observer,
            "watch_interval_s": self.watch_interval_s,
            "worker_priority_grace_s": self.worker_priority_grace_s,
            "allow_in_mogb_race": self.allow_in_mogb_race,
            "shard_overrides": self.shard_overrides,
        }
        for k, v in merged.items():
            if k in base and k != "shard_overrides" and v is not None:
                base[k] = v
        return ShieldCfg(**base)


@dataclass
class PoolCfg:
    enabled: bool = False                 # v2 双卡共享盘任务池开关（Codex 部署 manifest.json 后开启）
    root: str = "/stu26-1085/ndos-queue"  # 共享盘统一任务池目录
    heartbeat_interval_s: int = 30
    heartbeat_fresh_s: int = 60
    claim_stale_s: int = 600
    max_retries: int = 2


@dataclass
class OpsCfg:
    status_path: str = "ops/status.json"
    status_interval_s: int = 300          # 每 5 分钟更新 ops/status.json
    push_enabled: bool = False            # 每 30 分钟推送到独立分支 ops-status（绝不推 main）
    push_interval_s: int = 1800
    git_remote: Optional[str] = None
    branch: str = "ops-status"
    work_dir: str = str(TOOL_ROOT / "state" / "ops-status-repo")


@dataclass
class SamplerCfg:
    mode: str = "jupyter"              # jupyter（JupyterLab 终端）/ sim
    interval_s: int = 5
    timeout_s: int = 20
    hidden_usage_tolerance_mib: int = 1024   # 已用显存比可见进程之和多出此值以上时，视为进程信息不可信


@dataclass
class ResumeCfg:
    enabled: bool = False              # 自动续跑开关（默认关闭）
    entry: str = "/stu26-1085/ndos-p3-fast-resume/wave1-109/run-training-adaptive.sh"
    resume_dir: str = "/stu26-1085/ndos-p3-fast-resume/wave1-109"
    backup_marker: Optional[str] = "READY"   # 备份标记文件（相对 resume_dir 或绝对路径）
    forbid_existing_path: Optional[str] = "/tmp/ndos-p2-newcard"  # 新卡启动前须确认该本地工作目录尚不存在
    handoff_idle_queue: bool = False   # True 时若其他常驻实例仅处于空等队列（无训练子进程），自动平滑停掉旧空等队列并接力启动新卡
    expected_image: str = "torch2.7.1_cuda12.6-t3055:v7"
    log_path: str = "agw-resume-{ts}.log"    # 相对 resume_dir
    lock_name: str = ".agw-resume.lock"      # 共享盘上的跨实例互斥锁（目录）
    queue_pattern: str = "wave1_queue.py"
    train_foreground_confirmed: bool = False # 训练任务模式：确认入口在前台维持任务生命周期


@dataclass
class SyncCfg:
    enabled: bool = True
    repo_dir: Optional[str] = None          # 本机实验仓库目录（如 D:/ai-oov实验/ndos-revision），留空则仅用内置规则
    queue_relpath: str = "scripts/wave1_queue.py"
    train_relpath: str = "scripts/wave1_train.py"
    contract_relpath: str = "monitor_contract.json"
    check_interval_s: int = 60
    auto_export_manifest: bool = True
    use_live_engine: bool = True
    check_container_drift: bool = True


@dataclass
class MogbLargeHuntCfg:
    """MOGB 修订 3 大设置（OOS 50%、OOS 75%、StackOverflow 75%）低峰期整卡申请与核验上报配置。"""
    enabled: bool = True                    # 仅在 apply.enabled=True 且 mogb_race.enabled=True 时生效
    low_peak_start: str = "00:00"           # 平台使用低峰起始时间（按 window.tz，默认 Asia/Taipei）
    low_peak_end: str = "08:00"             # 平台使用低峰结束时间
    planning_min_gib: int = 47              # 容量规划区间下限（仅规划参考，真实准入按各 run 最新估值 + 4 GiB 核验）
    planning_max_gib: int = 67              # 容量规划区间上限
    margin_gib: int = 4                     # 高峰任务保留余量（GiB）
    submit_cooldown_s: int = 300            # 两次尝试申请之间的最小冷却间隔（秒）
    max_candidates: int = 1                 # 整卡申请去重上限：同一时间至多 1 个大设置候选实例/排队请求
    name_prefix: str = "agw_mogb_large"


@dataclass
class Config:
    task: str = "ndos-e5"
    platform: PlatformCfg = field(default_factory=PlatformCfg)
    template: TemplateCfg = field(default_factory=TemplateCfg)
    window: WindowCfg = field(default_factory=WindowCfg)
    profile: ProfileCfg = field(default_factory=ProfileCfg)
    peaks: PeaksCfg = field(default_factory=PeaksCfg)
    apply: ApplyCfg = field(default_factory=ApplyCfg)
    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    shield: ShieldCfg = field(default_factory=ShieldCfg)
    sync: SyncCfg = field(default_factory=SyncCfg)
    pool: PoolCfg = field(default_factory=PoolCfg)
    ops: OpsCfg = field(default_factory=OpsCfg)
    resume: ResumeCfg = field(default_factory=ResumeCfg)
    mogb_large_hunt: MogbLargeHuntCfg = field(default_factory=MogbLargeHuntCfg)
    state_dir: str = str(TOOL_ROOT / "state")
    log_dir: str = str(TOOL_ROOT / "logs")
    notify: bool = True


def _fill(cls, data):
    if data is None:
        return cls()
    obj = cls()
    for k, v in data.items():
        if not hasattr(obj, k):
            raise ValueError(f"未知配置项 {cls.__name__}.{k}")
        cur = getattr(obj, k)
        if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
            setattr(obj, k, _fill(type(cur), v))
        else:
            setattr(obj, k, v)
    return obj


def load(path: Optional[str]) -> Config:
    if not path:
        return Config()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = _fill(Config, data)
    if cfg.platform.poll_s < cfg.platform.min_poll_s:
        cfg.platform.poll_s = cfg.platform.min_poll_s
    return cfg
