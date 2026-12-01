"""内置模拟演示场景（对应需求文档第 7 节全部 9 项验收情形），可通过 `agw sim` 一键复现终端视图与状态变化。"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .config import Config
from .controller import Controller
from .models import ReqState, RequestInfo
from .platform.sim import SimCard, SimPlatform, SimSampler
from .state import StateStore, TrackedRequest
from .ui import render_text


class FakeClock:
    def __init__(self, start: float = 1795929600.0):  # 2026-11-29 13:20:00 +08:00
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float):
        self.t += seconds


def _make_ctrl(cfg: Config, plat: SimPlatform, samp: SimSampler, clock: FakeClock, tmp: str, notes: list):
    cfg.state_dir = str(Path(tmp) / "state")
    cfg.log_dir = str(Path(tmp) / "logs")
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    store = StateStore(cfg.state_dir, cfg.task)
    return Controller(cfg, plat, samp, store, clock=clock, notifier=lambda t, b: notes.append((t, b)),
                      logfile=str(Path(cfg.log_dir) / "agw.log"))


def run_all_demos(selected: str = "all") -> list[tuple[str, str, bool, str]]:
    """返回 [(场景编号与标题, 关键结论摘要, 是否通过, 渲染视图文本)]。"""
    out = []

    def want(code: str) -> bool:
        return selected in ("all", code)

    # 情形 1：80 GiB 卡仅空闲 8,966 MiB，有 4 个计算进程
    if want("1"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s1")
            c1 = SimCard("GPU-11111111-1111-1111-1111-111111111111", free_mib=8966,
                         procs=[(101, 20000), (102, 20000), (103, 20000), (104, 12954)])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[c1])
            plat.requests.append(RequestInfo("wp-1", "dev-1", "RUNNING", ReqState.ALLOCATED, "wp-1"))
            plat.instance_card["dev-1"] = c1.uuid
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()
            snap = ctrl.snapshot()
            v = snap["cards"][c1.uuid].verdict
            ok = (v.ok is False) and ("8966 MiB < 26624 MiB" in v.reason) and ("有 4 个计算进程" in v.reason)
            out.append(("1. 80 GiB 卡仅空闲 8,966 MiB + 4 个进程", v.reason, ok, render_text(snap)))
            ctrl.shutdown()

    # 情形 2：80 GiB 卡空闲 78 GiB，有 1 个外部计算进程（首场共享卡可启动 + 已测峰普通场次可共卡）
    if want("2"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s2")
            c2 = SimCard("GPU-22222222-2222-2222-2222-222222222222", free_mib=78 * 1024, procs=[(201, 2048)])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[c2])
            plat.requests.append(RequestInfo("wp-2", "dev-2", "RUNNING", ReqState.ALLOCATED, "wp-2"))
            plat.instance_card["dev-2"] = c2.uuid
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()
            v_pilot = ctrl.snapshot()["cards"][c2.uuid].verdict
            # 再模拟外部方法首场均已测峰（10 GiB），当前为普通场次
            for m in ("MOGB", "DA-ADB", "ADB"):
                samp.completed_jobs[f"P3w1-banking-75-40-{m}"] = {
                    "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": m,
                    "gpu": {"peak_reserved_bytes": 10 * 1024 ** 3},
                }
            ctrl.next_peaks = 0
            clk.advance(6)
            ctrl.tick()
            snap2 = ctrl.snapshot()
            v_ord = snap2["cards"][c2.uuid].verdict
            ok = (v_pilot.ok is True and "可共卡" in v_pilot.reason) and (v_ord.ok is True and "可共卡" in v_ord.reason)
            out.append(("2. 80 GiB 空闲 78 GiB + 1 外部进程（首场与普通场次均可共卡）", f"首场={v_pilot.reason} || 普通={v_ord.reason}", ok, render_text(snap2)))
            ctrl.shutdown()

    # 情形 3：48 GiB 卡 26 GiB 共享准入边界（26,623 MiB 无进程等待；26,624 MiB 含外部进程可启动）
    if want("3"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s3")
            c3 = SimCard("GPU-33333333-3333-3333-3333-333333333333", model="NVIDIA L40-48GB", total_mib=49152, free_mib=26623, procs=[])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[c3])
            plat.requests.append(RequestInfo("wp-3", "dev-3", "RUNNING", ReqState.ALLOCATED, "wp-3"))
            plat.instance_card["dev-3"] = c3.uuid
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()
            v_low = ctrl.snapshot()["cards"][c3.uuid].verdict
            c3.free_mib = 26624
            c3.procs = [(301, 12000)]
            clk.advance(6)
            ctrl.tick()
            snap_hi = ctrl.snapshot()
            v_hi = snap_hi["cards"][c3.uuid].verdict
            ok = (v_low.ok is False and v_low.need_mib == 26624) and (v_hi.ok is True and v_hi.need_mib == 26624 and v_hi.estimate_mib == 22528)
            out.append(("3. 26 GiB 首场边界（26,623 无进程等待 vs 26,624 含外部进程可启动）", f"26623->{v_low.ok}；26624->{v_hi.ok}", ok, render_text(snap_hi)))
            ctrl.shutdown()

    # 情形 4：页面只显示配额或卡数 -> 申请前显存未知 -> 到点提交一份 -> 分配进实例后报告实际 UUID 与显存
    if want("4"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s4")
            cfg.apply.enabled = True
            c4 = SimCard("GPU-44444444-4444-4444-4444-444444444444", free_mib=79000, procs=[])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[c4])
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()
            pre_txt = render_text(ctrl.snapshot())
            req_name = ctrl.st.active_requests()[0].name
            plat.allocate(req_name, c4.uuid)
            clk.advance(31)
            ctrl.tick()
            snap_after = ctrl.snapshot()
            view_after = render_text(snap_after, width=220)
            ok = ("申请前显存未知" in pre_txt and plat.submit_count == 1
                  and snap_after["requests"][0].state == "显存达标" and c4.uuid in view_after)
            out.append(("4. 仅配额可见 -> 到点提单 -> 入容器验卡达标", f"提交={plat.submit_count}次，状态={snap_after['requests'][0].state}", ok, view_after))
            ctrl.shutdown()

    # 情形 5：候选卡达标，实际分到另一张忙卡 -> 展示实际 UUID 与原因，留卡等待或限次换卡
    if want("5"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s5")
            cfg.apply.enabled = True
            cfg.apply.on_bad_card = "swap"
            cfg.apply.max_swaps_per_window = 1
            cfg.apply.swap_grace_s = 10
            good = SimCard("GPU-55555555-aaaa-aaaa-aaaa-aaaaaaaaaaaa", free_mib=80000, procs=[])
            busy = SimCard("GPU-55555555-bbbb-bbbb-bbbb-bbbbbbbbbbbb", free_mib=12000, procs=[(9, 68000)])
            plat = SimPlatform(clk, precheck_level="per_card", cards=[good, busy], auto_allocate_on_submit=True, allocate_card_uuid=busy.uuid)
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()   # 提交并立即分到 busy
            clk.advance(5)
            ctrl.tick()   # 采样发现是 busy
            clk.advance(15)
            ctrl.tick()   # 触发第1次换卡释放
            snap = ctrl.snapshot()
            ok = (plat.release_count == 1 and ctrl.st.swaps.get(ctrl.window.wid) == 1)
            out.append(("5. 候选达标但实分忙卡 -> 验出忙卡并限次换卡", f"释放次数={plat.release_count}，已用换卡={ctrl.st.swaps}", ok, render_text(snap)))
            ctrl.shutdown()

    # 情形 6：提交响应超时、双开或重启时请求已在排队 -> 对账跟踪原请求，最多一份活动申请
    if want("6"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s6")
            cfg.apply.enabled = True
            plat = SimPlatform(clk, precheck_level="quota_only")
            plat.fail_next_submit_uncertain = True
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()  # 提交超时 -> UNCERTAIN
            clk.advance(31)
            ctrl.tick()  # 对账找回原请求 -> 等待分配，不重复提交
            snap = ctrl.snapshot()
            ok = (plat.submit_count == 1 and len(ctrl.st.active_requests()) == 1 and ctrl.st.active_requests()[0].state == "等待分配")
            out.append(("6. 提交超时与重启对账（单活动申请保证）", f"平台总提交={plat.submit_count}，当前状态={ctrl.st.active_requests()[0].state}", ok, render_text(snap)))
            ctrl.shutdown()

    # 情形 7：两开发环境同 UUID 去重 + 旧实例已在续跑时不启动第二份
    if want("7"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s7")
            cfg.resume.enabled = True
            cfg.resume.backup_marker = "BACKUP_OK"
            shared_card = SimCard("GPU-77777777-7777-7777-7777-777777777777", free_mib=79000, procs=[])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[shared_card])
            plat.requests.append(RequestInfo("wp-a", "dev-a", "RUNNING", ReqState.ALLOCATED, "wp-a"))
            plat.requests.append(RequestInfo("wp-b", "dev-b", "RUNNING", ReqState.ALLOCATED, "wp-b"))
            plat.instance_card["dev-a"] = shared_card.uuid
            plat.instance_card["dev-b"] = shared_card.uuid
            samp = SimSampler(plat, clk)
            samp.running_queues["dev-b"] = "python3 scripts/wave1_queue.py"
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            try:
                ctrl.startup()
                ctrl.tick()
                snap = ctrl.snapshot()
                row = snap["cards"][shared_card.uuid]
                ok = (len(snap["cards"]) == 1 and row.instances == {"dev-a", "dev-b"}
                      and snap["resume"].get("phase") == "续跑受阻" and len(samp.launch_calls) == 0)
                out.append(("7. 双实例同 UUID 合并 + 旧实例已在续跑拦截", f"物理卡数={len(snap['cards'])}，实例={sorted(row.instances)}，续跑={snap['resume'].get('detail')}", ok, render_text(snap)))
            finally:
                ctrl.shutdown()

    # 情形 8：采样过期、登录失效、个人 CPU 配额已满 -> 展示原因与最近成功时间，恢复后继续
    if want("8"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s8")
            cfg.apply.enabled = True
            plat = SimPlatform(clk, precheck_level="quota_only", quotas={"CPU": (2.0, 2.0), "GPU": (0.06, 2.0)})
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()  # CPU 2/2 阻塞
            plat.logged_in = False
            clk.advance(31)
            ctrl.tick()  # 登录失效 + 显示最近一次成功时间
            snap_err = ctrl.snapshot()
            err_txt = render_text(snap_err)
            plat.logged_in = True
            plat.quotas["CPU"] = (1.0, 2.0)
            clk.advance(31)
            ctrl.tick()  # 恢复后自动提交
            ok = ("个人CPU配额已满" in err_txt and "登录失效" in err_txt and "最近一次成功" in err_txt and plat.submit_count == 1)
            out.append(("8. CPU 2/2 配额满 + 登录失效 + 恢复后继续", f"恢复后提交={plat.submit_count}次", ok, err_txt))
            ctrl.shutdown()

    # 情形 9：窗口到期时排队请求刚被分配 -> 保留已分配实例与训练，停止继续申请
    if want("9"):
        with tempfile.TemporaryDirectory() as tmp:
            clk, notes = FakeClock(), []
            cfg = Config(task="s9")
            cfg.apply.enabled = True
            cfg.window.deadline_minutes = 5
            c9 = SimCard("GPU-99999999-9999-9999-9999-999999999999", free_mib=79000, procs=[])
            plat = SimPlatform(clk, precheck_level="quota_only", cards=[c9])
            samp = SimSampler(plat, clk)
            ctrl = _make_ctrl(cfg, plat, samp, clk, tmp, notes)
            ctrl.startup()
            ctrl.tick()  # 窗口内提交排队
            req_name = ctrl.st.active_requests()[0].name
            plat.allocate(req_name, c9.uuid)   # 到期前刚被平台分配
            clk.advance(305)                   # 跨过 5 分钟截止线
            ctrl.tick()
            snap = ctrl.snapshot()
            ok = (plat.withdraw_count == 0 and plat.release_count == 0 and snap["requests"][0].state == "显存达标")
            out.append(("9. 到期时排队请求刚被分配 -> 保留实例不误撤回", f"撤回={plat.withdraw_count}，释放={plat.release_count}，状态={snap['requests'][0].state}", ok, render_text(snap)))
            ctrl.shutdown()

    return out
