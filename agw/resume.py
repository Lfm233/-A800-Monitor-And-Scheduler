"""自动续跑衔接（支持无人值守旧空等队列平滑交接与五阶段生命周期跟踪）。

五阶段状态：
  - 等待显存 (WAITING_VRAM)
  - 显存达标 (CARD_OK)
  - 队列已启动 (QUEUE_STARTED)：`run-training-adaptive.sh --check` 通过表示备份可访问；队列 PID 存在表示调度器存活
  - 训练已开始 (TRAINING)：日志出现 `start P3w1-...`（或 `start P2-...`）才表示正式训练开始
  - 单场已完成 (RUN_COMPLETED)：日志出现 `complete <run_id>`

开启自动续跑时的启动检查顺序：
  1. 镜像（torch/CUDA）与共享盘挂载可写核对；
  2. 备份标记 `$b/READY` 与 `bash "$b/run-training-adaptive.sh" --check`（退出码为 0）；
  3. 新容器内 `/tmp/ndos-p2-newcard` 尚不存在；
  4. 核对共享盘最新已完成场次；
  5. 检查本实例与其他实例队列状态：
     - 若其他实例已有真实训练子进程（`wave1_train` / `dasm_osr`），绝不抢占；
     - 若开启 `handoff_idle_queue` 且其他实例仅处于空等队列（无训练子进程），先平滑停止旧空等队列并确认已退出；
  6. 取得共享盘恢复目录的跨实例互斥锁 `.agw-resume.lock`；
  7. 调用无参数 `run-training-adaptive.sh` 一次（在独立会话内前台恢复备份并启动队列）。
任一状态不明：通知用户，绝不启动第二份。
"""
from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Optional

from .config import PeaksCfg, ResumeCfg
from .peaks import parse_remote, remote_command

OFF = "未启用"
WAITING_VRAM = "等待显存"
CARD_OK = "显存达标"
CHECKING = "续跑检查中"
BLOCKED = "续跑受阻"
QUEUE_STARTED = "队列已启动"
TRAINING = "训练已开始"
RUN_COMPLETED = "单场已完成"
QUEUE_EXITED = "队列已退出"

ALIVE_PROC_REGEX = "[r]un-training-(adaptive|shard-[A-Za-z0-9_-]+)|[w]ave1_queue|[w]ave1_shard|[w]ave1_train|[d]asm_osr"
TRAIN_PROC_REGEX = "[w]ave1_train|[d]asm_osr"
WORKER_PROC_REGEX = "[r]un-training-(adaptive|shard-[A-Za-z0-9_-]+)|[w]ave1_queue|[w]ave1_shard"


def q(s: str) -> str:
    return shlex.quote(s)


def tagged(cmd: str, tag: str) -> str:
    return f"{cmd} ; : agw:{tag}"


def manual_command(cfg: ResumeCfg) -> str:
    return f'b={q(cfg.resume_dir)} && bash "$b/run-training-adaptive.sh" --check && bash "$b/run-training-adaptive.sh"'


@dataclass
class ResumeResult:
    phase: str
    detail: str = ""
    checks: list = field(default_factory=list)   # [(名称, 通过?, 说明)]
    log_path: Optional[str] = None
    completed: Optional[int] = None


def _expected_versions(image: str):
    m = re.search(r"torch([\d.]+)_cuda([\d.]+)", image or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def run_checks(sampler, req, cfg: ResumeCfg, peaks_cfg: PeaksCfg, others: list, kind: str = "dev",
               owner: dict | None = None) -> ResumeResult:
    checks = []

    def step(name, ok, info=""):
        checks.append((name, ok, info))
        return ok

    def run(cmd, tag, timeout=60):
        try:
            return sampler.run(req, tagged(cmd, tag), timeout)
        except Exception as e:  # noqa: BLE001
            return (None, f"执行失败：{type(e).__name__}")

    if kind == "train" and not getattr(cfg, "train_foreground_confirmed", False):
        step("训练任务前台运行", False, "训练任务模式须确认启动脚本在前台维持任务生命周期")
        return ResumeResult(BLOCKED, "训练任务模式未确认前台运行", checks)

    torch_v, cuda_v = _expected_versions(cfg.expected_image)
    py_probe = (
        "for c in $(command -v python3 2>/dev/null) /opt/conda/bin/python3 /opt/conda/envs/*/bin/python "
        "/opt/conda/envs/*/bin/python3 /root/miniconda3/bin/python3 /root/miniconda3/envs/*/bin/python "
        "/usr/local/bin/python3; do "
        "[ -x \"$c\" ] && out=$(\"$c\" -c \"import torch;print(torch.__version__, torch.version.cuda)\" 2>/dev/null) "
        "&& [ -n \"$out\" ] && echo \"$out\" && exit 0; done; exit 1"
    )
    rc, out = run(py_probe, "image")
    got = out.strip().split()
    ok = rc == 0 and len(got) >= 2 and (torch_v is None or got[0].startswith(torch_v)) and (cuda_v is None or got[1] == cuda_v)
    if not step("镜像（torch/CUDA 版本）", ok, out.strip()[:80] if rc is not None else out):
        return ResumeResult(BLOCKED, "镜像核对未通过", checks)

    mount = "/" + cfg.resume_dir.strip("/").split("/")[0]
    rc, out = run(f"test -d {q(mount)} && test -w {q(cfg.resume_dir)} && echo __OK__", "mount")
    if not step("共享盘挂载", rc == 0 and "__OK__" in out, mount):
        return ResumeResult(BLOCKED, "共享盘不可写或未挂载", checks)

    if cfg.backup_marker:
        marker = cfg.backup_marker if cfg.backup_marker.startswith("/") else f"{cfg.resume_dir}/{cfg.backup_marker}"
        rc, out = run(f"test -f {q(marker)} && echo __OK__", "marker")
        if not step("备份标记", rc == 0 and "__OK__" in out, marker):
            return ResumeResult(BLOCKED, f"备份标记缺失：{marker}", checks)

    rc, out = run(f"bash {q(cfg.entry)} --check", "entry_check", timeout=180)
    chk_note = "WAVE1_BACKUP_ACCESS_OK" if "WAVE1_BACKUP_ACCESS_OK" in out else ((out.strip().splitlines() or [""])[-1][:120])
    if not step("入口 --check（备份可访问）", rc == 0, chk_note):
        return ResumeResult(BLOCKED, "入口 --check 未通过（退出码非 0，备份不可访问）", checks)

    forbid_path = getattr(cfg, "forbid_existing_path", None)
    if forbid_path:
        rc, out = run(f"test ! -e {q(forbid_path)} && echo __CLEAN__", "forbid_path")
        if not step(f"工作目录未占用 ({forbid_path})", rc == 0 and "__CLEAN__" in out, forbid_path):
            return ResumeResult(BLOCKED, f"新容器内 {forbid_path} 已存在，拒绝覆盖启动", checks)

    rc, out = run(remote_command(peaks_cfg.root, peaks_cfg.globs, getattr(peaks_cfg, "local_work_dir", "/tmp/ndos-p2-newcard")), "completed")
    scan = parse_remote(out) if rc is not None else {"readable": False}
    if not step("共享盘已完成场次", scan.get("readable", False),
                f"{len(scan.get('jobs', {}))} 份结果" if scan.get("readable") else "不可读"):
        return ResumeResult(BLOCKED, "无法核对共享盘最新已完成场次", checks)
    completed = len(scan["jobs"])

    rc, out = run(f"pgrep -af '{ALIVE_PROC_REGEX}' || true", "queue_local")
    if rc is None:
        step("本实例旧队列", False, "无法查询")
        return ResumeResult(BLOCKED, "本实例队列状态不明", checks, completed=completed)
    if out.strip():
        step("本实例旧队列", False, "已有队列进程在运行")
        return ResumeResult(BLOCKED, "本实例已有队列在运行，不启动第二份", checks, completed=completed)
    step("本实例旧队列", True, "无")

    stopped_old: list[str] = []
    for other in others:
        try:
            rc, out = sampler.run(other, tagged(f"pgrep -af '{ALIVE_PROC_REGEX}' || true", "queue_other"), 30)
        except Exception:  # noqa: BLE001
            rc, out = None, ""
        if rc is None:
            step(f"其他实例 {other.name} 旧队列", False, "无法查询")
            return ResumeResult(BLOCKED, f"实例 {other.name} 队列状态不明，不启动第二份", checks, completed=completed)
        if not out.strip():
            step(f"其他实例 {other.name} 旧队列", True, "无")
            continue
        # 若其他实例已有真实训练进程在跑，绝对不抢占
        if re.search(r"wave1_train|dasm_osr", out) or not getattr(cfg, "handoff_idle_queue", False):
            step(f"其他实例 {other.name} 旧队列", False, "已在续跑/训练")
            return ResumeResult(BLOCKED, f"实例 {other.name} 已有队列在运行，不启动第二份", checks, completed=completed)
        # 开启了 handoff_idle_queue 且确认对方仅为空等队列（无训练子进程）：平滑停止旧空等队列
        stop_cmd = (
            f"if pgrep -af '{TRAIN_PROC_REGEX}' >/dev/null 2>&1; then echo __BUSY__; "
            f"else pkill -TERM -f '[w]ave1_queue' 2>/dev/null || true; "
            f"pkill -TERM -f '[r]un-training-adaptive' 2>/dev/null || true; "
            f"sleep 2; "
            f"if pgrep -af '{ALIVE_PROC_REGEX}' >/dev/null 2>&1; then echo __STILL_ALIVE__; else echo __STOPPED__; fi; fi"
        )
        try:
            s_rc, s_out = sampler.run(other, tagged(stop_cmd, "stop_idle"), 30)
        except Exception:  # noqa: BLE001
            s_rc, s_out = None, ""
        if s_rc != 0 or "__STOPPED__" not in s_out or "__BUSY__" in s_out:
            step(f"交接停止旧空等队列 ({other.name})", False, s_out.strip()[:80])
            return ResumeResult(BLOCKED, f"无法安全停止 {other.name} 上的旧等待队列，放弃启动第二份", checks, completed=completed)
        stopped_old.append(other.name)
        step(f"交接停止旧空等队列 ({other.name})", True, "已确认旧等待队列平滑退出")

    lock = f"{cfg.resume_dir}/{cfg.lock_name}"
    owner_json = json.dumps(owner or {}, ensure_ascii=False)
    rc, out = run(f"mkdir {q(lock)} 2>/dev/null && printf %s {q(owner_json)} > {q(lock)}/owner.json && echo __LOCKED__ "
                  f"|| (echo __HELD__; cat {q(lock)}/owner.json 2>/dev/null)", "lock_acquire")
    if not step("跨实例互斥锁", rc == 0 and "__LOCKED__" in out, "已取得" if "__LOCKED__" in out else "锁已被持有或无法创建"):
        return ResumeResult(BLOCKED, f"恢复目录锁已被持有：{lock}（如确认无队列，请手动删除后重试）", checks, completed=completed)

    log = f"{cfg.resume_dir}/" + cfg.log_path.format(ts=time.strftime("%Y%m%d-%H%M%S"))
    rc, out = run(f"cd {q(cfg.resume_dir)} && nohup setsid bash {q(cfg.entry)} > {q(log)} 2>&1 < /dev/null & echo __PID__$!", "launch")
    if not step("调用入口", rc == 0 and "__PID__" in out, log):
        return ResumeResult(BLOCKED, "入口调用失败（锁已保留，请人工核查）", checks, log, completed)
    handoff_note = f"（已先停掉 {', '.join(stopped_old)} 上的空等队列）" if stopped_old else ""
    return ResumeResult(QUEUE_STARTED, f"已调用入口恢复备份并启动队列{handoff_note}，等待日志出现 start P3w1-", checks, log, completed)


def poll_progress(sampler, req, cfg: ResumeCfg, log_path: Optional[str]) -> tuple[str, str, list[str]]:
    """返回 (phase, detail, completed_ids)。
    - 队列 PID 存活且尚未出现 `start P3w1-...` -> 队列已启动
    - 日志出现 `start P3w1-...`（或 `start P2-...`）且当前在跑 -> 训练已开始
    - 日志最新事件为 `complete <id>`（且当前无活跃训练子进程） -> 单场已完成
    """
    log_cmd = (
        f"grep -E '^(start|complete|failed|completed cohort:) ' {q(log_path)} 2>/dev/null | tail -40 || true; "
        if log_path else ""
    )
    rc, out = sampler.run(
        req,
        tagged(
            f"{log_cmd}echo __ALIVE__; pgrep -af '{ALIVE_PROC_REGEX}' | head -4 || true",
            "progress",
        ),
        30,
    )
    head, _, alive = out.partition("__ALIVE__")
    events = re.findall(r"^(start|complete)\s+((?:P3w1|P2(?:-\w+)?)-\S+)", head, re.M)
    completed_ids = [jid for kind, jid in events if kind == "complete"]
    p3_starts = [jid for kind, jid in events if kind == "start" and jid.startswith("P3w1-")]
    any_starts = [jid for kind, jid in events if kind == "start"]
    has_train_proc = bool(re.search(TRAIN_PROC_REGEX, alive))

    if not alive.strip():
        if "completed cohort:" in head or (events and events[-1][0] == "complete" and not log_path):
            last_done = completed_ids[-1] if completed_ids else "全部场次"
            return RUN_COMPLETED, f"已完成 {last_done}（队列全部待跑已结束）", completed_ids
        return QUEUE_EXITED, "入口脚本与队列进程均已不在运行，请查看日志：" + (log_path or "容器内日志"), completed_ids

    if events:
        last_kind, last_id = events[-1]
        if last_kind == "complete" and not has_train_proc:
            return RUN_COMPLETED, f"已完成 {last_id}（累计完成 {len(completed_ids)} 场，队列继续等待下一场）", completed_ids
        if p3_starts or (any_starts and has_train_proc):
            cur_id = p3_starts[-1] if p3_starts else any_starts[-1]
            done_note = f"（已完成 {len(completed_ids)} 场，最近：{completed_ids[-1]}）" if completed_ids else ""
            return TRAINING, f"日志已出现 start {cur_id}{done_note}", completed_ids

    if not log_path and has_train_proc:
        return TRAINING, "检测到容器内训练子进程正在运行", completed_ids
    if "wave1_shard" in alive or "run-training-shard-" in alive:
        return QUEUE_STARTED, "分片调度器 worker PID 存活，排队/等待显存准入", completed_ids
    if "wave1_queue" in alive:
        return QUEUE_STARTED, "调度器队列 PID 存活，等待显存准入并输出 start P3w1-", completed_ids
    return QUEUE_STARTED, "正在恢复备份至 /tmp/ndos-p2-newcard 并初始化队列...", completed_ids


def run_shard_checks(
    sampler,
    req,
    cfg: ResumeCfg,
    peaks_cfg: PeaksCfg,
    shard_id: str,
    launcher: dict,
    kind: str = "dev",
    owner: dict | None = None,
) -> ResumeResult:
    """分片模式下的单分片启动核验（当前契约仅声明 B -> run-training-shard-b.sh）。

    安全边界：
    - `--check` 退出码为 0 仅证明共享盘备份可访问，不代表 worker 已启动；
    - 仅当工作目录已正确恢复且空闲（无 worker/训练进程、runs/active 为空）时，才允许携带 `--existing` 启动；
    - 本实例已存在 worker 或训练子进程时绝不重复启动；绝不干扰其他分片容器。
    """
    checks = []

    def step(name, ok, info=""):
        checks.append((name, ok, info))
        return ok

    def run(cmd, tag, timeout=60):
        try:
            return sampler.run(req, tagged(cmd, tag), timeout)
        except Exception as e:  # noqa: BLE001
            return (None, f"执行失败：{type(e).__name__}")

    entry_name = str(launcher.get("entry_script_name") or "").strip()
    if not entry_name:
        step(f"分片 {shard_id} 入口配置", False, "契约未声明 entry_script_name")
        return ResumeResult(BLOCKED, f"契约未声明分片 {shard_id} 启动入口，继续监测", checks)

    if kind == "train" and not getattr(cfg, "train_foreground_confirmed", False):
        step("训练任务前台运行", False, "训练任务模式须确认启动脚本在前台维持任务生命周期")
        return ResumeResult(BLOCKED, "训练任务模式未确认前台运行", checks)

    # 先确认本实例无运行中的 worker 或训练子进程
    rc, out = run(f"pgrep -af '{ALIVE_PROC_REGEX}' || true", "queue_local")
    if rc is None:
        step("本实例已有 worker 检查", False, "无法查询")
        return ResumeResult(BLOCKED, "本实例 worker 状态不明，继续监测不启动", checks)
    if out.strip():
        step("本实例已有 worker 检查", False, "worker 或训练进程已存活")
        return ResumeResult(BLOCKED, f"本实例已存在运行中的 worker/训练进程，继续监测不重复启动", checks)
    step("本实例已有 worker 检查", True, "无")

    torch_v, cuda_v = _expected_versions(cfg.expected_image)
    py_probe = (
        "for c in $(command -v python3 2>/dev/null) /opt/conda/bin/python3 /opt/conda/envs/*/bin/python "
        "/opt/conda/envs/*/bin/python3 /root/miniconda3/bin/python3 /root/miniconda3/envs/*/bin/python "
        "/usr/local/bin/python3; do "
        "[ -x \"$c\" ] && out=$(\"$c\" -c \"import torch;print(torch.__version__, torch.version.cuda)\" 2>/dev/null) "
        "&& [ -n \"$out\" ] && echo \"$out\" && exit 0; done; exit 1"
    )
    rc, out = run(py_probe, "image")
    got = out.strip().split()
    ok = rc == 0 and len(got) >= 2 and (torch_v is None or got[0].startswith(torch_v)) and (cuda_v is None or got[1] == cuda_v)
    if not step("镜像（torch/CUDA 版本）", ok, out.strip()[:80] if rc is not None else out):
        return ResumeResult(BLOCKED, "镜像核对未通过", checks)

    mount = "/" + cfg.resume_dir.strip("/").split("/")[0]
    rc, out = run(f"test -d {q(mount)} && test -w {q(cfg.resume_dir)} && echo __OK__", "mount")
    if not step("共享盘挂载", rc == 0 and "__OK__" in out, mount):
        return ResumeResult(BLOCKED, "共享盘不可写或未挂载", checks)

    if cfg.backup_marker:
        marker = cfg.backup_marker if cfg.backup_marker.startswith("/") else f"{cfg.resume_dir}/{cfg.backup_marker}"
        rc, out = run(f"test -f {q(marker)} && echo __OK__", "marker")
        if not step("备份标记", rc == 0 and "__OK__" in out, marker):
            return ResumeResult(BLOCKED, f"备份标记缺失：{marker}", checks)

    entry_path = entry_name if entry_name.startswith("/") else f"{cfg.resume_dir}/{entry_name}"
    rc, out = run(f"bash {q(entry_path)} --check", "entry_check", timeout=180)
    chk_note = "备份可访问（--check 退出 0）" if rc == 0 else ((out.strip().splitlines() or [""])[-1][:120])
    if not step(f"分片 {shard_id} 入口 --check（仅证明备份可访问）", rc == 0, chk_note):
        return ResumeResult(BLOCKED, f"分片 {shard_id} 入口 --check 未通过（备份不可访问）", checks)

    work_dir = getattr(cfg, "forbid_existing_path", None) or getattr(peaks_cfg, "local_work_dir", "/tmp/ndos-p2-newcard")
    existing_flag = str(launcher.get("existing_checkout_flag") or "").strip()
    launch_arg = ""
    if work_dir:
        ck_cmd = (
            f"if [ ! -e {q(work_dir)} ]; then echo __ABSENT__; "
            f"elif [ -f {q(work_dir + '/scripts/wave1_queue.py')} ] && "
            f"([ -d {q(work_dir + '/.git')} ] || [ -f {q(work_dir + '/.git')} ]) && "
            f"! pgrep -af '{ALIVE_PROC_REGEX}' >/dev/null 2>&1 && "
            f"[ -z \"$(ls -A {q(work_dir + '/runs/active')} 2>/dev/null)\" ]; then echo __EXISTING_IDLE__; "
            f"else echo __DIRTY_OR_BUSY__; fi"
        )
        rc, out = run(ck_cmd, "existing_checkout")
        if rc == 0 and "__ABSENT__" in out:
            step(f"工作目录检查 ({work_dir})", True, "目录不存在，按全新恢复启动")
        elif rc == 0 and "__EXISTING_IDLE__" in out and existing_flag:
            launch_arg = f" {q(existing_flag)}"
            step(f"工作目录检查 ({work_dir})", True, f"已正确恢复且空闲，允许附加 {existing_flag}")
        else:
            why_ck = "未正确恢复或非空闲，拒绝使用 --existing" if existing_flag else "工作目录已存在且契约未声明 --existing"
            step(f"工作目录检查 ({work_dir})", False, why_ck)
            return ResumeResult(BLOCKED, f"工作目录 {work_dir} {why_ck}", checks)

    lock = f"{cfg.resume_dir}/.agw-resume-shard-{shard_id.lower()}.lock"
    owner_json = json.dumps(owner or {"shard": shard_id}, ensure_ascii=False)
    rc, out = run(f"mkdir {q(lock)} 2>/dev/null && printf %s {q(owner_json)} > {q(lock)}/owner.json && echo __LOCKED__ "
                  f"|| (echo __HELD__; cat {q(lock)}/owner.json 2>/dev/null)", "lock_acquire")
    if not step(f"分片 {shard_id} 互斥锁", rc == 0 and "__LOCKED__" in out, "已取得" if "__LOCKED__" in out else "锁已被持有"):
        return ResumeResult(BLOCKED, f"分片 {shard_id} 锁已被持有：{lock}", checks)

    log = (
        str(launcher["log_path"])
        if isinstance(launcher.get("log_path"), str) and launcher["log_path"].strip()
        else (f"/tmp/ndos-shard-{shard_id.lower()}-adb.log" if shard_id.upper() == "B" else f"{cfg.resume_dir}/agw-shard-{shard_id.lower()}-{time.strftime('%Y%m%d-%H%M%S')}.log")
    )
    rc, out = run(f"cd {q(cfg.resume_dir)} && nohup setsid bash {q(entry_path)}{launch_arg} > {q(log)} 2>&1 < /dev/null & echo __PID__$!", "launch")
    if not step(f"调用分片 {shard_id} 入口", rc == 0 and "__PID__" in out, f"{entry_name}{launch_arg} -> {log}"):
        return ResumeResult(BLOCKED, f"分片 {shard_id} 入口调用失败", checks, log)
    return ResumeResult(QUEUE_STARTED, f"已调用分片 {shard_id} 入口（{entry_name}{launch_arg}），等待排队/显存准入", checks, log)
