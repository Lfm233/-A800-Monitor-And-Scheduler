"""命令行入口：
  agw probe               只读平台摸底（带脱敏与变更请求拦截）
  agw watch [-c cfg.yaml] 只看卡（强制关闭新申请）
  agw apply [-c cfg.yaml] 按窗口定时申请并监控
  agw status [-c cfg.yaml] 查看本地持久化状态与阻塞原因
  agw stop [-c cfg.yaml]  平滑停止等待（不影响已有实例与训练）
  agw forget <name> [-c]  人工核查确认平台无该不确定请求后清除对账阻塞
  agw mogb-receive [--preview] [-c cfg.yaml] 使用已登录采样器串行取回 MOGB 预览包或完整包
  agw sim [--case all|1..9] 运行模拟验收场景并输出终端视图
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.live import Live

from .config import Config, load
from .controller import Controller
from .notify import make_notifier
from .state import AlreadyRunning, StateStore
from .ui import build_view


def _run_loop(cfg: Config, once: bool = False, max_ticks: int = 0, config_path: str | None = None,
              force_apply: bool | None = None):
    console = Console()
    store = StateStore(cfg.state_dir, cfg.task)
    # 启动前清理上一次遗留的 stop 标记
    if store.stop_flag().exists():
        store.stop_flag().unlink()

    if cfg.platform.mode == "sim":
        from .platform.sim import SimCard, SimPlatform, SimSampler

        card = SimCard("GPU-00000000-0000-0000-0000-000000000001", free_mib=79000, procs=[])
        plat = SimPlatform(time.time, precheck_level="quota_only", cards=[card], auto_allocate_on_submit=True)
        samp = SimSampler(plat, time.time)
    else:
        from .platform.aistation_web import AIStationWebPlatform
        from .platform.jupyter import JupyterTerminalSampler

        plat = AIStationWebPlatform(cfg)
        samp = JupyterTerminalSampler(cfg.sampler, plat)

    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    logfile = str(Path(cfg.log_dir) / f"{cfg.task}.log")
    ctrl = Controller(cfg, plat, samp, store, notifier=make_notifier(cfg.notify), logfile=logfile,
                      config_path=config_path, force_apply=force_apply)
    try:
        ctrl.startup()
    except AlreadyRunning as e:
        console.print(f"[bold red]{e}[/bold red]")
        return 1

    ticks = 0
    try:
        if once:
            ctrl.tick()
            console.print(build_view(ctrl.snapshot()))
            return 0
        with Live(build_view(ctrl.snapshot()), console=console, refresh_per_second=1, screen=False, vertical_overflow="visible") as live:
            while True:
                res = ctrl.tick()
                live.update(build_view(ctrl.snapshot()))
                ticks += 1
                if res == "stop" or (max_ticks and ticks >= max_ticks):
                    break
                plat.sleep(1.0)
    except KeyboardInterrupt:
        ctrl.log("收到 Ctrl+C，控制器退出（不影响已有实例与训练）")
    finally:
        try:
            console.print(build_view(ctrl.snapshot()))
        except Exception:
            pass
        ctrl.shutdown()
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd == "probe":
        from .probe import main as probe_main

        return probe_main(rest)

    if cmd == "sim":
        ap = argparse.ArgumentParser(prog="agw sim")
        ap.add_argument("--case", default="all", help="all 或 1..9")
        ap.add_argument("--quiet-views", action="store_true", help="仅打印汇总，不展开每个视图面板")
        args = ap.parse_args(rest)
        from .scenarios import run_all_demos

        results = run_all_demos(args.case)
        all_ok = True
        for title, summary, ok, view in results:
            mark = "PASS" if ok else "FAIL"
            all_ok = all_ok and ok
            print(f"[{mark}] {title} -> {summary}")
            if not args.quiet_views:
                print(view)
        return 0 if all_ok else 1

    ap = argparse.ArgumentParser(prog=f"agw {cmd}")
    ap.add_argument("-c", "--config", default=None, help="YAML 配置文件路径")
    ap.add_argument("--once", action="store_true", help="仅采样刷新一轮后退出")
    ap.add_argument("--preview", action="store_true", help="mogb-receive 专用：取回并核验真实预览包（不触发上传）")
    ap.add_argument("extra", nargs="*")
    args = ap.parse_args(rest)
    cfg = load(args.config)

    if cmd == "mogb-receive":
        from .mogb_race import MogbLocalReceiver, inspect_publication_state
        from .platform.aistation_web import AIStationWebPlatform
        from .platform.jupyter import JupyterTerminalSampler

        plat = AIStationWebPlatform(cfg)
        samp = JupyterTerminalSampler(cfg.sampler, plat)
        try:
            for _ in range(90):
                if plat.check_login():
                    break
                plat.sleep(2.0)
            if not plat.check_login():
                print(json.dumps({"status": "login_required"}, ensure_ascii=False))
                return 2
            reqs = [r for r in plat.list_requests() if r.state.value in ("已分配，等待显存", "显存达标") or r.platform_status.upper() == "RUNNING"]
            recv = MogbLocalReceiver(cfg.sync.repo_dir, logger=lambda m: print(m, file=sys.stderr))
            ev = recv.run_once(samp, reqs, preview=bool(args.preview))
            pub = inspect_publication_state(cfg.sync.repo_dir, last_receive_event=ev)
            print(json.dumps({"event": ev, "publication": pub}, ensure_ascii=False, indent=2))
            return 0 if ev.get("status") in ("received", "pending") else 1
        finally:
            try:
                samp.close()
            except Exception:
                pass
            try:
                plat.close()
            except Exception:
                pass

    if cmd == "watch":
        cfg.apply.enabled = False
        return _run_loop(cfg, once=args.once, config_path=args.config, force_apply=False)
    if cmd == "apply":
        cfg.apply.enabled = True
        return _run_loop(cfg, once=args.once, config_path=args.config, force_apply=True)
    if cmd == "status":
        store = StateStore(cfg.state_dir, cfg.task)
        st = store.load()
        print(json.dumps(st.__dict__, default=lambda o: o.__dict__, ensure_ascii=False, indent=2))
        return 0
    if cmd == "stop":
        store = StateStore(cfg.state_dir, cfg.task)
        store.stop_flag().write_text("stop\n", encoding="utf-8")
        print(f"已写入停止信号：{store.stop_flag()}。运行中的控制器将在 1 秒内停止新申请并退出，已有实例与训练不受影响。")
        return 0
    if cmd == "forget":
        if not args.extra:
            print("用法: agw forget <请求名称> [-c config.yaml]")
            return 2
        target_name = args.extra[0]
        store = StateStore(cfg.state_dir, cfg.task)
        st = store.load()
        for r in st.requests:
            if r.name == target_name:
                r.closed = True
                r.close_reason = "人工确认未创建并清除"
        store.save(st)
        print(f"已标记关闭：{target_name}")
        return 0

    print(f"未知子命令：{cmd}\n\n{__doc__.strip()}")
    return 2
