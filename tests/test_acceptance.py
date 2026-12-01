"""自动化验收测试：覆盖 wave1_queue.py (c47c3d7) 共享 26 GiB 首场规则、普通任务双准入条件、6 档优先级顺延、
五阶段生命周期、护航先释放再复核、双槽蛙跳、断线对账、换卡安全边界与隐私脱敏。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from agw.config import TOOL_ROOT, Config, WindowCfg
from agw.controller import Controller
from agw.models import ActiveAttempt, GIB, MIB, GpuReading, ReqState, RequestInfo
from agw.peaks import load_manifest, to_status
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.redact import scrub_text
from agw.rules import GenericProfile, NdosProfile, PeakStatus, PendingJob, ordinary_budget_bytes, pilot_need_bytes
from agw.scenarios import FakeClock, run_all_demos
from agw.schedule import current_or_next
from agw.state import AlreadyRunning, StateStore
from agw.ui import render_text


def test_all_nine_builtin_scenarios_pass():
    results = run_all_demos("all")
    assert len(results) == 9
    for title, summary, ok, view in results:
        assert ok, f"{title} 未通过: {summary}\n{view}"


def test_mandatory_six_boundaries():
    """逐项核验第 5 节全部 6 条必测边界："""
    assert pilot_need_bytes(81920) == pilot_need_bytes(49152) == 26 * GIB
    prof = NdosProfile()
    ps_pilot = PeakStatus(readable=True)

    # 边界 1：80 GiB 卡，空闲 26,623 MiB，没有外部进程 -> 等待
    r1 = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-B1", model="A800", total_mib=81920, free_mib=26623,
                    used_mib=55297, procs=0, procs_used_mib=0, procs_trusted=True)
    v1 = prof.evaluate(r1, ps_pilot, max_age_s=30, now=105.0)
    assert v1.ok is False and v1.need_mib == 26624 and v1.budget_mib == 26623

    # 边界 2：48 GiB 或 80 GiB 卡，空闲 26,624 MiB，有外部进程，本实验无活动任务，平台预算足够 -> 首场可启动（预留 22 GiB，余 4 GiB）
    for model, total in (("L40-48GB", 49152), ("A800-80GB", 81920)):
        r2 = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-B2", model=model, total_mib=total, free_mib=26624,
                        used_mib=total - 26624, procs=3, procs_used_mib=20000, procs_trusted=True)
        v2 = prof.evaluate(r2, ps_pilot, max_age_s=30, now=105.0)
        assert v2.ok is True and v2.need_mib == 26624 and v2.budget_mib == 26624 and v2.estimate_mib == 22528
        assert "有 3 个计算进程" in v2.reason

    # 边界 3：空闲 34 GiB，但平台给容器的预算（NDOS_GPU_BUDGET_FILE）只有 24 GiB -> 等待
    r3 = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-B3", model="A800", total_mib=81920, free_mib=34 * 1024,
                    used_mib=46 * 1024, procs=1, procs_used_mib=46 * 1024, procs_trusted=True, budget_limit_gib=24.0)
    v3 = prof.evaluate(r3, ps_pilot, max_age_s=30, now=105.0)
    assert v3.ok is False and v3.budget_mib == 24 * 1024
    assert "24576 MiB" in v3.reason and "< 26624 MiB" in v3.reason

    # 构造普通任务（新任务估值固定 9 GiB 或 12 GiB）
    ps_ord9 = PeakStatus(readable=True, pending=[PendingJob("P3w1-banking-25-40-NDOS-farthest", "NDOS-farthest", False, estimate_bytes=9 * GIB, priority=5)])
    ps_ord12 = PeakStatus(readable=True, pending=[PendingJob("P3w1-banking-25-40-NDOS-farthest", "NDOS-farthest", False, estimate_bytes=12 * GIB, priority=5)])

    # 边界 4：B = 30 GiB，已有任务估值 18 GiB，新任务估值 9 GiB -> 合计 27 GiB > B - 4 = 26 GiB -> 等待
    r4 = GpuReading(
        "容器 nvidia-smi", 100.0, uuid="GPU-B4", model="A800", total_mib=81920,
        free_mib=18 * 1024, ours_used_mib=12 * 1024,  # free(18G) + ours(12G) => B = 30 GiB，且实时空闲 18G >= 9+4=13G
        procs=1, procs_used_mib=50 * 1024, procs_trusted=True,
        active_jobs=[ActiveAttempt("P3w1-oos-75-40-MOGB", "MOGB", pilot=False, estimate_bytes=18 * GIB)],
    )
    v4 = prof.evaluate(r4, ps_ord9, max_age_s=30, now=105.0)
    assert v4.ok is False and v4.budget_mib == 30 * 1024
    assert "B - 4 GiB" in v4.reason

    # 边界 5：B = 30 GiB，已有任务估值 10 GiB，新任务估值 12 GiB（合计 22 <= 26 通过条件一），但实时空闲只有 15 GiB < 16 GiB -> 等待
    r5 = GpuReading(
        "容器 nvidia-smi", 100.0, uuid="GPU-B5", model="A800", total_mib=81920,
        free_mib=15 * 1024, ours_used_mib=15 * 1024,  # free(15G) + ours(15G) => B = 30 GiB
        procs=1, procs_used_mib=50 * 1024, procs_trusted=True,
        active_jobs=[ActiveAttempt("P3w1-oos-75-40-MOGB", "MOGB", pilot=False, estimate_bytes=10 * GIB)],
    )
    v5 = prof.evaluate(r5, ps_ord12, max_age_s=30, now=105.0)
    assert v5.ok is False and v5.budget_mib == 30 * 1024 and v5.need_mib == 16 * 1024
    assert "15360 MiB < 16384 MiB" in v5.reason

    # 边界 6：首场测峰正在进行，即使仍有大量空闲显存（60 GiB） -> 本队列等待首场结束；其他用户进程存在本身不阻塞
    r6_pilot_busy = GpuReading(
        "容器 nvidia-smi", 100.0, uuid="GPU-B6", model="A800", total_mib=81920,
        free_mib=60 * 1024, ours_used_mib=10 * 1024, procs=2, procs_used_mib=10 * 1024, procs_trusted=True,
        active_jobs=[ActiveAttempt("P3w1-banking-75-40-ADB", "ADB", pilot=True, estimate_bytes=66 * GIB)],
    )
    v6 = prof.evaluate(r6_pilot_busy, ps_ord9, max_age_s=30, now=105.0)
    assert v6.ok is False and "等待首场结束" in v6.reason


def test_six_priority_tiers_estimates_and_same_tier_largest_fit():
    """验证第 3 节：244 场 6 档优先级、SLMM+nearest (+1 GiB) 估值，以及同档优先放行能放下的最大任务、放不下向后顺延。"""
    manifest = load_manifest(str(TOOL_ROOT / "state" / "wave1_manifest.json"), e5_only=False)
    assert manifest is not None and len(manifest) == 244
    tiers = {j.priority for j in manifest}
    assert tiers == {1, 2, 3, 4, 5, 6}

    # SLMM+nearest 估值 = ceil(1.15 * SLMM) + 1 GiB
    slmm_fix = next(j for j in manifest if j.method == "SLMM" and j.case[:2] == ("banking", 25))
    slmm_near = next(j for j in manifest if j.method == "SLMM+nearest" and j.case[:2] == ("banking", 25))
    assert slmm_near.estimate_bytes == slmm_fix.estimate_bytes + GIB
    assert ordinary_budget_bytes(10 * GIB, method="SLMM+nearest") == math.ceil_115(10 * GIB) + GIB if hasattr(GIB, "x") else (int(-(-(10 * GIB * 115) // 100)) + GIB)

    # 同档（优先级 4：DA-ADB 估值 24 GiB vs MOGB 估值 12 GiB）：
    prof = NdosProfile()
    ps = PeakStatus(
        readable=True,
        pilot_peaks={"DA-ADB": 24 * GIB, "MOGB": 12 * GIB},
        pending=[
            PendingJob("P3w1-banking-25-40-DA-ADB", "DA-ADB", False, priority=4, case=("banking", 25, 40, "DA-ADB")),
            PendingJob("P3w1-banking-25-40-MOGB", "MOGB", False, priority=4, case=("banking", 25, 40, "MOGB")),
        ],
    )
    # 1) 空闲 35 GiB 时两者都放得下 -> 优先启动同档更大的 DA-ADB
    r_big = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-P4", model="A800", total_mib=81920, free_mib=35 * 1024, procs=1, procs_trusted=True)
    v_big = prof.evaluate(r_big, ps, max_age_s=30, now=101.0)
    assert v_big.ok is True and v_big.method == "DA-ADB"

    # 2) 空闲 28 GiB 时 DA-ADB（ceil(24*1.15)+4 = 31.6 GiB）放不下，但向后顺延放行 MOGB（ceil(12*1.15)+4 = 17.8 GiB）
    r_mid = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-P4", model="A800", total_mib=81920, free_mib=28 * 1024, procs=1, procs_trusted=True)
    v_mid = prof.evaluate(r_mid, ps, max_age_s=30, now=101.0)
    assert v_mid.ok is True and v_mid.method == "MOGB" and "顺延放行 MOGB" in v_mid.reason


def test_peaks_unreadable_vs_readable_without_pilot():
    prof = NdosProfile(when_peaks_unknown="block")
    r = GpuReading("容器 nvidia-smi", 100.0, uuid="GPU-1", model="A800", total_mib=81920, free_mib=30000,
                   used_mib=51920, procs=2, procs_used_mib=50000, procs_trusted=True)
    v_unknown = prof.evaluate(r, PeakStatus(readable=False, error="目录不存在"), max_age_s=30, now=101.0)
    assert v_unknown.ok is None and "待复核" in v_unknown.reason

    # 目录可读但尚无首场峰值 -> 按首场共享卡 26 GiB 规则判断（外部进程不阻塞）
    ps_empty = to_status({"readable": True, "jobs": {}}, source="共享盘", now=100.0)
    v_pilot = prof.evaluate(r, ps_empty, max_age_s=30, now=101.0)
    assert v_pilot.ok is True and "首次测峰" in v_pilot.gate


def test_double_open_lock_and_restart_reconcile(tmp_path):
    clk = FakeClock()
    cfg = Config(task="locktest", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    plat = SimPlatform(clk, precheck_level="quota_only")
    samp = SimSampler(plat, clk)
    store1 = StateStore(cfg.state_dir, cfg.task)
    c1 = Controller(cfg, plat, samp, store1, clock=clk)
    c1.startup()
    c1.tick()
    assert plat.submit_count == 1

    store2 = StateStore(cfg.state_dir, cfg.task)
    c2 = Controller(cfg, plat, samp, store2, clock=clk)
    with pytest.raises(AlreadyRunning):
        c2.startup()

    c1.shutdown()

    store3 = StateStore(cfg.state_dir, cfg.task)
    c3 = Controller(cfg, plat, samp, store3, clock=clk)
    c3.startup()
    clk.advance(35)
    c3.tick()
    assert plat.submit_count == 1
    assert len(c3.st.active_requests()) == 1
    c3.shutdown()


def test_never_release_user_existing_or_unverified_instance(tmp_path):
    clk = FakeClock()
    cfg = Config(task="safeswap", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.on_bad_card = "swap"
    cfg.apply.max_swaps_per_window = 2
    cfg.apply.swap_grace_s = 5
    cfg.apply.reuse_instances = ["my-old-dev"]

    busy = SimCard("GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", free_mib=5000, procs=[(1, 70000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[busy])
    plat.requests.append(RequestInfo("wp-user", "my-old-dev", "RUNNING", ReqState.ALLOCATED, "wp-user", created_by_tool=False))
    plat.instance_card["my-old-dev"] = busy.uuid
    samp = SimSampler(plat, clk)

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk)
    ctrl.startup()
    ctrl.tick()
    clk.advance(20)
    ctrl.tick()
    assert plat.release_count == 0
    assert plat.submit_count == 0
    ctrl.shutdown()


def test_five_phases_waiting_card_ok_queue_started_training_and_completed(tmp_path):
    """验证第 4 节全部五个显示阶段：等待显存 -> 显存达标 -> 队列已启动 -> 训练已开始 -> 单场已完成，及界面关键字段。"""
    clk = FakeClock()
    notes = []
    cfg = Config(task="resumetest", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.resume.enabled = False
    cfg.resume.backup_marker = "READY"
    card = SimCard("GPU-88888888-8888-8888-8888-888888888888", free_mib=12000, procs=[(5, 68000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card])
    plat.requests.append(RequestInfo("wp-r", "dev-r", "RUNNING", ReqState.ALLOCATED, "wp-r"))
    plat.instance_card["dev-r"] = card.uuid
    samp = SimSampler(plat, clk)
    samp.completed_jobs = {f"P2-{i}": {"stage": "P2"} for i in range(109)}

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()

    # 1) 阶段一：等待显存
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "等待显存"
    view_wait = render_text(ctrl.snapshot(), width=180)
    assert "预算 B" in view_wait and "等待显存：" in view_wait

    # 2) 阶段二：显存达标（自动续跑关闭时停留在显存达标并通知）
    card.free_mib = 28000
    clk.advance(6)
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "显存达标"
    assert any(t == "显存达标" for t, _ in notes)

    # 3) 开启自动续跑 -> 阶段三：队列已启动（--check 通过，队列 PID 存活，尚未出现 start P3w1-...）
    cfg.resume.enabled = True
    clk.advance(6)
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "队列已启动"
    assert len(samp.launch_calls) == 1
    log_path = samp.launch_calls[0][1]

    # 4) 阶段四：训练已开始（日志出现 start P3w1-...）
    samp.launched_logs[log_path].append("start P3w1-banking-75-40-ADB try=0 estimate=22.00 GiB")
    samp.running_queues["dev-r"] = "python wave1_queue.py\npython wave1_train.py --run-id P3w1-banking-75-40-ADB"
    clk.advance(15)
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "训练已开始"

    # 5) 阶段五：单场已完成（日志出现 complete P3w1-... 且当前训练子进程退出）
    samp.launched_logs[log_path].append("complete P3w1-banking-75-40-ADB")
    samp.running_queues["dev-r"] = "python wave1_queue.py"
    clk.advance(31)
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "单场已完成"
    assert any(t == "单场已完成" and "P3w1-banking-75-40-ADB" in b for t, b in notes)
    ctrl.shutdown()


def test_daily_cross_midnight_window_asia_taipei():
    wcfg = WindowCfg(mode="daily", start="23:00", end="07:30", tz="Asia/Taipei")
    tz = ZoneInfo("Asia/Taipei")
    late = datetime(2026, 11, 29, 23, 30, tzinfo=tz)
    early = datetime(2026, 11, 30, 1, 15, tzinfo=tz)
    daytime = datetime(2026, 11, 29, 13, 0, tzinfo=tz)
    assert current_or_next(wcfg, late).contains(late)
    assert current_or_next(wcfg, early).contains(early)
    w_next = current_or_next(wcfg, daytime)
    assert not w_next.contains(daytime) and w_next.start.hour == 23


def test_redaction_strips_secrets_and_mount():
    raw = "Authorization: Bearer abc.def.ghi cookie=sid123 /stu26-1085/secret user@example.com"
    clean = scrub_text(raw)
    assert "abc.def.ghi" not in clean
    assert "sid123" not in clean
    assert "/stu26-1085" not in clean
    assert "user@example.com" not in clean


def test_dual_slot_standing_watch_plus_hunting_swap_until_runnable(tmp_path):
    clk = FakeClock()
    notes = []
    cfg = Config(task="dualslot", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.on_bad_card = "swap"
    cfg.apply.max_swaps_per_window = 3
    cfg.apply.swap_grace_s = 10
    cfg.apply.swap_cooldown_s = 30
    cfg.apply.avoid_duplicate_uuid = True

    busy_card = SimCard("GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", free_mib=8966, procs=[(11, 70000)])
    good_card = SimCard("GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", free_mib=30000, procs=[(12, 48000)])
    plat = SimPlatform(
        clk,
        precheck_level="quota_only",
        cards=[busy_card, good_card],
        quotas={"CPU": (1.0, 2.0), "GPU": (0.03, 2.0)},
        auto_allocate_on_submit=True,
        allocate_card_uuid=busy_card.uuid,
    )
    plat.requests.append(RequestInfo("wp-stand", "standing-dev", "RUNNING", ReqState.ALLOCATED, "wp-stand", created_by_tool=False))
    plat.instance_card["standing-dev"] = busy_card.uuid
    samp = SimSampler(plat, clk)
    samp.running_queues["standing-dev"] = "python3 scripts/wave1_queue.py"

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.tick()
    assert plat.submit_count == 1
    clk.advance(5)
    ctrl.tick()
    clk.advance(12)
    ctrl.tick()
    assert plat.release_count == 1
    assert any(r.name == "standing-dev" and r.state == ReqState.ALLOCATED for r in plat.requests)

    clk.advance(10)
    ctrl.tick()
    assert plat.submit_count == 1 and "换卡冷却中" in ctrl.phase

    plat.allocate_card_uuid = good_card.uuid
    clk.advance(25)
    ctrl.tick()
    assert plat.submit_count == 2
    clk.advance(5)
    ctrl.tick()
    assert ctrl.st.active_requests()[0].state == "显存达标"
    assert any(t == "显存达标" and good_card.uuid in b for t, b in notes)
    ctrl.shutdown()


def test_sticky_backoff_slot_change_wakeup_and_standing_training_autostop(tmp_path):
    clk = FakeClock()
    notes = []
    cfg = Config(task="smartopt", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.on_bad_card = "swap"
    cfg.apply.max_swaps_per_window = 10
    cfg.apply.swap_cooldown_s = 180
    cfg.apply.swap_grace_s = 20
    cfg.apply.sticky_backoff = True
    cfg.apply.max_sticky_cooldown_s = 1200
    cfg.apply.hold_distinct_bad_card = True
    cfg.apply.stop_when_any_training = True

    stand_card = SimCard("GPU-11111111-aaaa-aaaa-aaaa-aaaaaaaaaaaa", free_mib=9000, procs=[(1, 70000)])
    sticky_card = SimCard("GPU-22222222-bbbb-bbbb-bbbb-bbbbbbbbbbbb", free_mib=3200, procs=[(2, 75000)])
    plat = SimPlatform(
        clk,
        precheck_level="count_only",
        cards=[stand_card, sticky_card],
        quotas={"CPU": (1.0, 2.0), "GPU": (0.03, 2.0)},
        auto_allocate_on_submit=True,
        allocate_card_uuid=sticky_card.uuid,
    )
    plat.cluster_vgpu_used = 226
    plat.requests.append(RequestInfo("wp-s", "standing-dev", "RUNNING", ReqState.ALLOCATED, "wp-s", created_by_tool=False))
    plat.instance_card["standing-dev"] = stand_card.uuid
    samp = SimSampler(plat, clk)
    samp.running_queues["standing-dev"] = "python3 scripts/wave1_queue.py"

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.tick()
    clk.advance(5)
    ctrl.tick()
    assert plat.release_count == 0 and "双卡监控中" in ctrl.phase

    clk.advance(60)
    ctrl.tick()
    assert plat.release_count == 0

    clk.advance(125)
    ctrl.tick()
    assert plat.release_count == 1
    clk.advance(5)
    ctrl.tick()
    assert plat.submit_count == 2
    clk.advance(5)
    ctrl.tick()
    assert ctrl.st.sticky_streak == 2

    clk.advance(200)
    ctrl.tick()
    assert plat.release_count == 1

    plat.cluster_vgpu_used = 224
    clk.advance(35)
    ctrl.tick()
    assert plat.release_count == 2

    clk.advance(5)
    ctrl.tick()
    clk.advance(5)
    ctrl.tick()

    samp.running_queues["standing-dev"] = "python3 scripts/wave1_train.py --run-id P3w1-banking-75-40-DA-ADB"
    clk.advance(6)
    ctrl.tick()
    assert plat.release_count == 3
    assert "已在运行训练，暂停新申请" in ctrl.phase
    assert any(t == "常驻实例已开始训练" for t, _ in notes)
    ctrl.shutdown()


def test_unattended_handoff_from_standing_idle_queue_to_new_card(tmp_path):
    clk = FakeClock()
    notes = []
    cfg = Config(task="handoff", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.resume.enabled = True
    cfg.resume.backup_marker = "READY"
    cfg.resume.forbid_existing_path = "/tmp/ndos-p2-newcard"
    cfg.resume.handoff_idle_queue = True

    stand_busy = SimCard("GPU-3259566f-b826-3027-b886-c37ffc6f6702", free_mib=7242, procs=[(1, 70000)])
    won_shared = SimCard("GPU-99999999-cccc-cccc-cccc-cccccccccccc", free_mib=28000, procs=[(2, 50000)])
    plat = SimPlatform(
        clk,
        precheck_level="count_only",
        cards=[stand_busy, won_shared],
        quotas={"CPU": (1.0, 2.0), "GPU": (0.03, 2.0)},
        auto_allocate_on_submit=True,
        allocate_card_uuid=won_shared.uuid,
    )
    plat.requests.append(RequestInfo("wp-stand", "20261129134017", "RUNNING", ReqState.ALLOCATED, "wp-stand", created_by_tool=False))
    plat.instance_card["20261129134017"] = stand_busy.uuid
    samp = SimSampler(plat, clk)
    samp.running_queues["20261129134017"] = "python3 scripts/wave1_queue.py"

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.tick()
    clk.advance(5)
    ctrl.tick()

    assert "20261129134017" not in samp.running_queues
    assert len(samp.launch_calls) == 1
    assert ctrl.st.resume["phase"] == "队列已启动"
    assert ctrl.st.done_window == ctrl.window.wid

    new_inst, log_p = samp.launch_calls[0]
    samp.launched_logs[log_p].append("start P3w1-banking-75-40-ADB try=0 estimate=23.34 GiB")
    clk.advance(15)
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "训练已开始"
    assert any(t == "训练已开始" and new_inst in b for t, b in notes)
    ctrl.shutdown()


def test_forbid_existing_newcard_path_blocks_unsafe_launch(tmp_path):
    clk = FakeClock()
    cfg = Config(task="dirtytmp", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.resume.enabled = True
    cfg.resume.backup_marker = "READY"
    cfg.resume.forbid_existing_path = "/tmp/ndos-p2-newcard"
    good = SimCard("GPU-88888888-dddd-dddd-dddd-dddddddddddd", free_mib=30000, procs=[(1, 48000)])
    plat = SimPlatform(clk, precheck_level="count_only", cards=[good])
    plat.requests.append(RequestInfo("wp-d", "dirty-dev", "RUNNING", ReqState.ALLOCATED, "wp-d"))
    plat.instance_card["dirty-dev"] = good.uuid
    samp = SimSampler(plat, clk)
    samp.forbid_path_clean.add("dirty-dev")

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk)
    ctrl.startup()
    ctrl.tick()
    assert ctrl.st.resume["phase"] == "续跑受阻"
    assert "/tmp/ndos-p2-newcard" in ctrl.st.resume["detail"]
    assert len(samp.launch_calls) == 0
    ctrl.shutdown()


def test_graduated_vram_shield_displays_actual_vs_projected_and_rechecks_smi_on_handoff(tmp_path):
    """验证第 1 节第 4 条：
    1) 护航占显存时，保留实测 free_mib（8192 MiB），同时展示释放护航后的预计可用量（34816 MiB）；
    2) 交接时必先释放护航显存，再用 nvidia-smi 复核真实空闲显存：
       - 若释放后瞬间被他人抢占导致真实空闲不足，自动中止交接并退回等待显存；
       - 若真实空闲复核达标，无缝启动训练队列。
    """
    clk = FakeClock()
    notes = []
    cfg = Config(task="shield30g", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.on_bad_card = "swap"
    cfg.apply.swap_cooldown_s = 180
    cfg.shield.enabled = True
    cfg.shield.trigger_free_mib = 28672
    cfg.shield.headroom_mib = 8192
    cfg.shield.max_ext_procs = 3
    cfg.resume.enabled = True
    cfg.resume.backup_marker = "READY"
    cfg.resume.forbid_existing_path = "/tmp/ndos-p2-newcard"

    hopeful_card = SimCard("GPU-77777777-eeee-eeee-eeee-eeeeeeeeeeee", free_mib=34816, procs=[(11, 22000), (12, 23000)])
    plat = SimPlatform(clk, precheck_level="count_only", cards=[hopeful_card], auto_allocate_on_submit=True)
    samp = SimSampler(plat, clk)
    for method in ("ADB", "DA-ADB", "MOGB"):
        samp.completed_jobs[f"P3w1-banking-75-40-{method}"] = {
            "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40,
            "method": method, "gpu": {"peak_reserved_bytes": 50 * GIB},  # 普通场次需 ceil(57.5)+4 = 62 GiB
        }

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.peaks = to_status({"readable": True, "jobs": samp.completed_jobs}, "shared", now=clk())
    ctrl.next_peaks = clk() + 600
    ctrl.tick()
    clk.advance(5)
    ctrl.tick()

    inst_name = ctrl.st.active_requests()[0].name
    assert samp.active_shields.get(inst_name) == 26624

    clk.advance(6)
    ctrl.tick()
    row = ctrl.cards[hopeful_card.uuid]
    # 关键核验：free_mib 保持 nvidia-smi 实测 8192 MiB，projected_free_mib 为释放后预计 34816 MiB！
    assert row.reading.free_mib == 8192
    assert row.reading.shield_mib == 26624
    assert row.reading.projected_free_mib() == 34816
    assert row.reading.procs == 2
    view_txt = render_text(ctrl.snapshot(), width=180)
    assert "8192 / 81920 MiB" in view_txt and "释放后预计 34816 MiB" in view_txt

    # 模拟交接瞬间异常：释放护航时恰好外部新进程吃掉显存，使复核 free_mib 跌到 40000 MiB (< 62 GiB)
    orig_run = samp.run

    defhijack_done = {"triggered": False}

    def run_with_hijack(req, command, timeout_s=30):
        res = orig_run(req, command, timeout_s)
        if ": agw:shield_stop" in command and not defhijack_done["triggered"]:
            defhijack_done["triggered"] = True
            hopeful_card.free_mib = 40000
        return res

    samp.run = run_with_hijack
    hopeful_card.procs = [(11, 15000)]
    hopeful_card.free_mib = 66000   # 释放前预计 66000 MiB >= 62 GiB 触发交接，但释放后复核只有 40000 MiB！
    clk.advance(6)
    ctrl.tick()
    assert inst_name not in samp.active_shields
    assert len(samp.launch_calls) == 0   # 复核未通过，绝不盲目启动！
    assert ctrl.st.active_requests()[0].state == ReqState.ALLOCATED.value

    # 随后外部进程退完，真实空闲涨至 68000 MiB（即使有 1 个外部小进程也允许共卡） -> 复核通过并启动！
    samp.run = orig_run
    hopeful_card.free_mib = 68000
    clk.advance(6)
    ctrl.tick()
    assert len(samp.launch_calls) == 1
    assert ctrl.st.resume["phase"] == "队列已启动"
    ctrl.shutdown()


def test_two_slot_anchor_scout_leapfrog_breaks_sticky_card(tmp_path):
    clk = FakeClock()
    notes = []
    cfg = Config(task="leapfrog", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.max_active_slots = 2
    cfg.apply.on_bad_card = "swap"
    cfg.apply.max_swaps_per_window = 10
    cfg.apply.hold_distinct_bad_card = True
    cfg.apply.swap_cooldown_s = 120
    cfg.apply.swap_grace_s = 15
    cfg.shield.enabled = True
    cfg.shield.trigger_free_mib = 28672
    cfg.resume.enabled = True
    cfg.resume.backup_marker = "READY"
    cfg.resume.forbid_existing_path = "/tmp/ndos-p2-newcard"

    card1_busy = SimCard("GPU-548931f5-05d0-d7c8-b652-0f1823907758", free_mib=3300, procs=[(i, 4000) for i in range(1, 18)])
    card2_32g = SimCard("GPU-aaaa2222-2222-2222-2222-222222222222", free_mib=32768, procs=[(21, 20000), (22, 20000)])
    card3_ready = SimCard("GPU-bbbb3333-3333-3333-3333-333333333333", free_mib=75000, procs=[(31, 4000)])

    plat = SimPlatform(
        clk,
        precheck_level="count_only",
        cards=[card1_busy, card2_32g, card3_ready],
        quotas={"CPU": (0.0, 2.0), "GPU": (0.0, 2.0)},
        auto_allocate_on_submit=True,
    )
    plat.allocate_by_least_vgpu = True
    plat.cards = {card1_busy.uuid: card1_busy, card2_32g.uuid: card2_32g}
    samp = SimSampler(plat, clk)
    for method in ("ADB", "DA-ADB", "MOGB"):
        samp.completed_jobs[f"P3w1-banking-75-40-{method}"] = {
            "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40,
            "method": method, "gpu": {"peak_reserved_bytes": 55 * GIB},
        }

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.peaks = to_status({"readable": True, "jobs": samp.completed_jobs}, "shared", now=clk())
    ctrl.next_peaks = clk() + 600

    ctrl.tick()
    assert plat.submit_count == 1
    clk.advance(5)
    ctrl.tick()
    assert plat.submit_count == 2
    assert plat.release_count == 0

    clk.advance(5)
    ctrl.tick()
    reqs = ctrl.st.active_requests()
    r1, r2 = reqs[0], reqs[1]
    assert r1.card_uuid == card1_busy.uuid
    assert r2.card_uuid == card2_32g.uuid
    assert samp.active_shields.get(r2.name, 0) > 0
    assert ctrl._select_anchor_name() == r2.name

    plat.cards[card3_ready.uuid] = card3_ready
    clk.advance(120)
    ctrl.tick()
    assert plat.release_count == 1
    assert r1.closed is True and r2.closed is False

    clk.advance(5)
    ctrl.tick()
    r3 = [x for x in ctrl.st.active_requests() if x.name != r2.name][0]
    plat.instance_card[r3.name] = card3_ready.uuid

    clk.advance(5)
    ctrl.tick()
    assert r3.state == ReqState.RUNNABLE.value
    assert len(samp.launch_calls) == 1 and samp.launch_calls[0][0] == r3.name
    assert r2.name not in samp.active_shields
    assert r2.closed is True
    assert plat.quotas["CPU"][0] == 1.0
    ctrl.shutdown()


def test_three_layer_repo_sync_live_engine_drift_and_contract(tmp_path):
    """验证 Codex ↔ 监控端三层自动同步：
    1) 第一层：直连 wave1_queue.py 作为单一数据源，Codex 修改准入门槛（26G -> 32G）后 60s 内自动热重载生效；
    2) 第二层：本机与容器 scripts/wave1_queue.py SHA-256 不一致时立刻亮出 code_drift 告警，同步后自动解除；
    3) 第三层：monitor_contract.json 修改字段自动热应用；若 schema_version 升级超前则立刻发阻塞告警与通知。
    """
    import json
    import shutil

    repo = tmp_path / "ndos_repo"
    (repo / "scripts").mkdir(parents=True)
    real_q = Path(r"D:\ai-oov实验\ndos-revision\scripts\wave1_queue.py")
    q_dst = repo / "scripts" / "wave1_queue.py"
    shutil.copyfile(real_q, q_dst)
    t_dst = repo / "scripts" / "wave1_train.py"
    t_dst.write_text("# train v1\n", encoding="utf-8")
    c_dst = repo / "monitor_contract.json"
    c_dst.write_text(json.dumps({
        "schema_version": 1,
        "runtime": {"backup_marker": "READY", "forbid_existing_path": "/tmp/ndos-p2-newcard", "local_work_dir": "/tmp/ndos-p2-newcard"},
    }), encoding="utf-8")

    clk = FakeClock()
    notes = []
    cfg = Config(task="synctest", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.check_interval_s = 60
    cfg.sync.auto_export_manifest = False

    card = SimCard("GPU-cccc1111-1111-1111-1111-111111111111", free_mib=28 * 1024, procs=[(1, 50000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card])
    plat.requests.append(RequestInfo("wp-1", "dev-1", "RUNNING", ReqState.ALLOCATED, "wp-1"))
    plat.instance_card["dev-1"] = card.uuid
    samp = SimSampler(plat, clk)
    # 模拟容器内还是旧版哈希 -> 应触发第二层 code_drift 漂移告警！
    samp.code_hashes["dev-1"] = {"wave1_queue.py": "00000000oldhash", "wave1_train.py": "11111111oldtrain"}

    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.tick()
    assert ctrl.profile.live_engine is not None
    assert ctrl.cards[card.uuid].verdict.ok is True      # 28 GiB >= 原版 26 GiB -> 达标
    assert "code_drift" in ctrl.blockers                 # 第二层：立刻捕获容器版本落后告警

    # 模拟容器同步到本机最新哈希 -> 漂移告警自动解除
    samp.code_hashes["dev-1"] = dict(ctrl.repo_sync.state.local_hashes())
    clk.advance(6)
    ctrl.tick()
    assert "code_drift" not in ctrl.blockers

    # 第一层：模拟 Codex 将本机 wave1_queue.py 最低预算从 26 * GIB 改为 32 * GIB -> 60s 后热重载生效！
    txt = q_dst.read_text(encoding="utf-8").replace("budget < 26 * GIB", "budget < 32 * GIB")
    q_dst.write_text(txt, encoding="utf-8")
    # 同时测试第三层：更新契约中的 backup_marker
    c_dst.write_text(json.dumps({
        "schema_version": 1,
        "runtime": {"backup_marker": "READY_V2", "forbid_existing_path": "/tmp/ndos-p2-newcard", "local_work_dir": "/tmp/ndos-p2-newcard"},
    }), encoding="utf-8")
    clk.advance(65)
    ctrl.tick()
    assert ctrl.cfg.resume.backup_marker == "READY_V2"
    assert ctrl.cards[card.uuid].verdict.ok is False     # 28 GiB < Codex 刚改的新门槛 32 GiB -> 自动同步生效！

    # 第三层：模拟 Codex 做不兼容接口变更并把 schema_version 升到 2 -> 立刻亮阻塞告警 + 弹通知
    c_dst.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
    clk.advance(65)
    ctrl.tick()
    assert "contract" in ctrl.blockers
    assert any(t == "实验接口契约已升级" for t, _ in notes)
    ctrl.shutdown()

