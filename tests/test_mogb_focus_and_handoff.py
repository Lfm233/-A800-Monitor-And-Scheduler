"""MOGB 竞跑单卡焦点盯守、四态严格区分、零侵入交接时间线、75%场次校验与短时占位交接协议模拟验收。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from agw import handoff as handoff_mod
from agw import mogb_race as race_mod
from agw.config import Config
from agw.controller import Controller
from agw.hold_protocol import ShortHoldCoordinator, SimHoldGPU
from agw.models import GIB_MIB, GpuReading, RequestInfo, ReqState
from agw.peaks import load_manifest
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.scenarios import FakeClock
from agw.state import StateStore
from agw.ui import render_text

from tests.test_dual_shard_v2 import (
    INST_A,
    INST_B,
    REAL_MANIFEST_PATH,
    UUID_A,
    UUID_B,
)
from tests.test_mogb_race_v4 import (
    GIB,
    _iso_utc,
    _make_v4_repo,
    _real_v4_contract,
    _shard_raw,
)


def _setup_race_controller(tmp_path: Path, clk: FakeClock, free_a: int, free_b: int):
    contract = _real_v4_contract()
    repo = _make_v4_repo(tmp_path, contract)
    cfg = Config(state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"), notify=False)
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.peaks.precompleted_non_e5 = True
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.apply.enabled = True
    cfg.shield.enabled = False
    cfg.ops.status_path = str(tmp_path / "ops" / "status.json")
    cfg.ops.push_enabled = False

    plat = SimPlatform(
        clk,
        precheck_level="quota_only",
        cards=[SimCard(UUID_A, free_mib=free_a, procs=[]), SimCard(UUID_B, free_mib=free_b, procs=[])],
        quotas={"CPU": (2.0, 2.0), "GPU": (2.0, 2.0)},
    )
    for name, uid in ((INST_A, UUID_A), (INST_B, UUID_B)):
        plat.requests.append(RequestInfo(f"id-{name}", name, "RUNNING", ReqState.ALLOCATED, f"wp-{name}", False))
        plat.instance_card[name] = uid

    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.completed_jobs = {
        "P3w1-banking-25-40-MOGB": {"method": "MOGB", "dataset": "banking", "ratio": 25, "peak": int(13.5 * GIB), "gpu_uuid": UUID_A, "completed_at": clk() - 1200},
        "P3w1-banking-75-40-MOGB": {"method": "MOGB", "dataset": "banking", "ratio": 75, "peak": int(34.2 * GIB), "gpu_uuid": UUID_B, "completed_at": clk() - 900},
        "P3w1-oos-50-40-MOGB": {"method": "MOGB", "dataset": "oos", "ratio": 50, "peak": int(21.2 * GIB), "gpu_uuid": UUID_B, "completed_at": clk() - 600},
    }
    samp.running_queues[INST_A] = "python3 .../revision-4-empty-child/race.py A"
    samp.running_queues[INST_B] = "python3 .../revision-4-empty-child/race.py B"
    samp.mogb_race_doc = {
        "readable": True,
        "root": contract["runtime"]["mogb_race"]["root"],
        "enabled_file": True,
        "statuses": {
            "A": {
                "deployment_commit": "ab8ede36c66e837f9fd5493d93fb89b08c506675",
                "role": "A",
                "gpu_uuid": UUID_A,
                "pid": 84466,
                "updated_at": _iso_utc(clk()),
                "state": "waiting_for_vram",
                "run_id": "P3w1-oos-50-43-MOGB",
                "completed": 29,
                "free_mib": free_a,
                "budget_bytes": free_a * 1024 * 1024,
                "estimate_bytes": 25595635303,
            },
            "B": {
                "deployment_commit": "ab8ede36c66e837f9fd5493d93fb89b08c506675",
                "role": "B",
                "gpu_uuid": UUID_B,
                "pid": 47190,
                "updated_at": _iso_utc(clk()),
                "state": "waiting_for_vram",
                "run_id": "P3w1-oos-50-43-MOGB",
                "completed": 29,
                "free_mib": free_b,
                "budget_bytes": free_b * 1024 * 1024,
                "estimate_bytes": 25595635303,
            },
        },
        "claims": {},
        "backoffs": {},
        "fallbacks": {},
        "halted": None,
        "failed_runs": [],
    }
    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    return ctrl, plat, samp, cfg


def test_single_card_focus_hysteresis_and_near_threshold_fast_sampling(tmp_path):
    """验收 1：同一时刻只盯一张高空闲且无训练子进程的卡；512 MiB 滞回防抖；门槛下方 4 GiB 内加密至 2s，非焦点降频至 15s。"""
    clk = FakeClock(datetime(2026, 12, 3, 15, 0, 0, tzinfo=timezone.utc).timestamp())
    # P3w1-oos-50-43-MOGB: est=24410 MiB + 4096 = 28506 MiB
    ctrl, plat, samp, _cfg = _setup_race_controller(tmp_path, clk, free_a=12000, free_b=25200)
    ctrl.tick()

    fw = ctrl.mogb_focus_watch
    assert fw is not None
    assert fw["focus_role"] == "B"
    assert fw["focus_instance"] == INST_B
    assert fw["gap_mib"] == 28506 - 25200  # 3306 MiB <= 4096 MiB
    assert fw["within_4gib"] is True
    assert fw["sampling_mode"] == "fast_near_threshold"
    assert fw["sample_interval_s"] == 2.0
    assert fw["non_focus_sample_interval_s"] == 15.0
    # 焦点卡 B 下次采样加密至 2s，非焦点卡 A 降频至 15s（首次采样后由 _evaluate 收紧焦点卡）
    assert ctrl.next_sample[INST_B] <= clk() + 2.01
    # 模拟 UI 渲染包含单卡焦点盯守信息
    view = render_text(ctrl.snapshot())
    assert "单卡焦点盯守" in view
    assert "P3w1-oos-50-43-MOGB" in view

    # 防抖验证：A 仅比 B 高 300 MiB（< 512 MiB 滞回），焦点仍稳在 B 不横跳
    clk.advance(3)
    plat.cards[UUID_A].free_mib = 25500
    plat.cards[UUID_B].free_mib = 25200
    samp.mogb_race_doc["statuses"]["A"].update({"free_mib": 25500, "budget_bytes": 25500 * 1024 * 1024, "updated_at": _iso_utc(clk())})
    samp.mogb_race_doc["statuses"]["B"].update({"free_mib": 25200, "budget_bytes": 25200 * 1024 * 1024, "updated_at": _iso_utc(clk())})
    ctrl.next_sample[INST_A] = 0
    ctrl.next_sample[INST_B] = 0
    ctrl.tick()
    assert ctrl.mogb_focus_watch["focus_role"] == "B"

    # A 明显高出 B 1000 MiB（>= 512 MiB），焦点平滑切换到 A
    clk.advance(3)
    plat.cards[UUID_A].free_mib = 26200
    samp.mogb_race_doc["statuses"]["A"].update({"free_mib": 26200, "budget_bytes": 26200 * 1024 * 1024, "updated_at": _iso_utc(clk())})
    ctrl.next_sample[INST_A] = 0
    ctrl.tick()
    assert ctrl.mogb_focus_watch["focus_role"] == "A"
    assert ctrl.mogb_focus_watch["gap_mib"] == 28506 - 26200

    # A 开始实际训练子进程后 -> A 自动退出焦点候选，焦点立即切回空闲的 B
    clk.advance(3)
    samp.running_queues[INST_A] = (
        "python3 .../revision-4-empty-child/race.py A\n"
        "python3 /tmp/ndos/scripts/wave1_train.py --run-id P3w1-oos-50-43-MOGB --method MOGB"
    )
    samp.mogb_race_doc["statuses"]["A"].update({"state": "training", "updated_at": _iso_utc(clk())})
    samp.mogb_race_doc["claims"]["P3w1-oos-50-43-MOGB"] = {"role": "A", "gpu_uuid": UUID_A, "pid": 84466, "at": _iso_utc(clk())}
    ctrl.next_sample[INST_A] = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    assert ctrl.mogb_focus_watch["focus_role"] == "B"


def test_four_states_subprocess_grounded_and_handoff_timeline_diagnosis(tmp_path):
    """验收 2 & 3：严格区分 等待显存 / 已认领复核 / 实际训练（以训练子进程为准） / 已归档，并记录交接时间线区分容量不足与交接失显存。"""
    clk = FakeClock(datetime(2026, 12, 3, 15, 10, 0, tzinfo=timezone.utc).timestamp())
    ctrl, plat, samp, _cfg = _setup_race_controller(tmp_path, clk, free_a=30000, free_b=10000)

    # 阶段 1：worker 上报 state="training"，但容器内尚无实际训练子进程 -> 绝不显示“实际训练”，必须归为“已认领复核”
    samp.mogb_race_doc["statuses"]["A"].update({"state": "training", "run_id": "P3w1-oos-50-43-MOGB", "updated_at": _iso_utc(clk())})
    samp.mogb_race_doc["claims"]["P3w1-oos-50-43-MOGB"] = {"role": "A", "gpu_uuid": UUID_A, "pid": 84466, "at": _iso_utc(clk())}
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st1 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st1["cards"]["A"]["stage"] == "claimed_rechecking"
    assert st1["cards"]["A"]["display_status"] == "已认领复核"
    assert "实际训练" not in st1["cards"]["A"]["container_state"]

    # 阶段 2：实际训练子进程拉起 -> 切换为“实际训练”并确认认领+子进程+心跳三要素
    clk.advance(5)
    samp.running_queues[INST_A] = (
        "python3 .../revision-4-empty-child/race.py A\n"
        "python3 /tmp/ndos/scripts/wave1_train.py --run-id P3w1-oos-50-43-MOGB --method MOGB"
    )
    plat.cards[UUID_A].free_mib = 8000
    plat.cards[UUID_A].ours_used_mib = 22000
    samp.mogb_race_doc["statuses"]["A"].update({"free_mib": 8000, "budget_bytes": 30000 * 1024 * 1024, "updated_at": _iso_utc(clk())})
    ctrl.next_sample[INST_A] = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st2 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st2["cards"]["A"]["stage"] == "training"
    assert st2["cards"]["A"]["display_status"] == "实际训练"
    assert st2["cards"]["A"]["mogb_race"]["handoff_confirmed"]["all_confirmed"] is True

    # 阶段 3：A 结束并归档 P3w1-oos-50-43-MOGB；退出后短暂达标（30,000 >= 28,506），下一拍被外部抢占跌至 20,000（交接时失去显存！）
    clk.advance(60)
    samp.running_queues[INST_A] = "python3 .../revision-4-empty-child/race.py A"
    plat.cards[UUID_A].free_mib = 30000
    plat.cards[UUID_A].ours_used_mib = 0
    samp.completed_jobs["P3w1-oos-50-43-MOGB"] = {
        "method": "MOGB", "dataset": "oos", "ratio": 50, "peak": int(21.2 * GIB), "gpu_uuid": UUID_A, "completed_at": clk()
    }
    samp.mogb_race_doc["statuses"]["A"].update({
        "state": "waiting_for_vram",
        "run_id": "P3w1-oos-50-44-MOGB",
        "completed": 30,
        "free_mib": 30000,
        "budget_bytes": 30000 * 1024 * 1024,
        "estimate_bytes": 25595635303,
        "updated_at": _iso_utc(clk()),
    })
    ctrl.next_sample[INST_A] = 0
    ctrl.next_peaks = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st3 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st3["cards"]["A"]["stage"] == "archived"
    assert st3["cards"]["A"]["display_status"] == "已归档"
    assert "P3w1-oos-50-43-MOGB" in st3["cards"]["A"]["container_state"]

    # 4 秒后外部进程挤占，空闲从 30,000 跌至 20,000 -> 交接时间线精准诊断“曾经够但派发慢了（交接失去显存）”
    clk.advance(4)
    plat.cards[UUID_A].free_mib = 20000
    samp.mogb_race_doc["statuses"]["A"].update({
        "free_mib": 20000,
        "budget_bytes": 20000 * 1024 * 1024,
        "updated_at": _iso_utc(clk()),
    })
    ctrl.next_sample[INST_A] = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    eps = ctrl.handoff_timeline
    assert len(eps) == 1
    assert eps[0]["diagnosis"] == "sufficient_then_missed_dispatch"
    assert eps[0]["prev_run_id"] == "P3w1-oos-50-43-MOGB"
    assert "失去显存" in (eps[0].get("uncontinued_reason") or "")
    assert (tmp_path / "ops" / "handoff_timeline.json").is_file()

    # 30 秒后归档提示窗结束，且容量仍不足 -> 回到“等待显存”并显示缺口 8,506 MiB
    clk.advance(30)
    samp.mogb_race_doc["statuses"]["A"]["updated_at"] = _iso_utc(clk())
    ctrl.next_sample[INST_A] = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st4 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st4["cards"]["A"]["stage"] == "waiting_vram"
    assert st4["cards"]["A"]["display_status"] == "等待显存"
    assert st4["cards"]["A"]["gap_mib"] == 28506 - 20000


def test_75_percent_runs_verification_and_legacy_code_drift_non_blocking(tmp_path):
    """验收 4：近空闲 A800 按最新估值+4GiB 校验能跑哪些 75% 场次；mogb_race 模式下旧 wave1_queue.py 漂移不误锁 dispatch_halted。"""
    clk = FakeClock(datetime(2026, 12, 3, 15, 20, 0, tzinfo=timezone.utc).timestamp())
    ctrl, plat, samp, _cfg = _setup_race_controller(tmp_path, clk, free_a=9000, free_b=8000)
    # 注入旧容器 wave1_queue.py 哈希差异（与本机不同），在 mogb_race + legacy_launchers_enabled=false 下不应触发 dispatch_halted
    samp.code_hashes[INST_A] = {"wave1_queue.py": "6132fc58deadbeef"}
    ctrl.tick()
    assert ctrl.st.dispatch_halted is False
    assert "code_drift" not in ctrl.active_alerts

    # 校验 75% 场次（BANKING 75% / OOS 75% / StackOverflow 75%）
    r_cand = GpuReading(uuid="GPU-cand-75", model="NVIDIA A800-SXM4-80GB", total_mib=81920, free_mib=60000, procs=0, sampled_at=clk(), source="容器 nvidia-smi")
    rep = race_mod.verify_large_card_candidate(
        instance_name="agw_mogb_large_1203_1",
        instance_id="wp-cand-1",
        r=r_cand,
        env_info={"shared_dir": True, "ready_marker": True, "cuda_available": True},
        peaks=ctrl.peaks,
        race_cfg=ctrl.repo_sync.state.mogb_race_cfg(),
        race_snap=ctrl.race_snap,
        repo_dir=ctrl.cfg.sync.repo_dir,
        margin_gib=4,
        verified_at=clk(),
    )
    assert rep["reservation_preference"] == "platform_reservation_or_dedicated_instance"
    assert rep["remaining_75_total"] == 14  # 15 个 75% 场次中已完成 banking-75-40，剩余 14 场
    assert rep["fits_75_count"] > 0
    assert any("banking-75-" in rid for rid in rep["fits_75_run_ids"])
    assert rep["ready_for_codex_registration"] is True


def test_short_hold_handoff_protocol_simulation_all_guards(tmp_path):
    """验收 5：容器内短时占位交接协议全套模拟验证（同 UUID、指定 run_id、释放信号、释放后真实显存复核、超时/竞争自清理）。"""
    gpu = SimHoldGPU(gpu_uuid=UUID_A, total_mib=81920, external_used_mib=46000)  # 初始空闲 35,920 MiB
    coord = ShortHoldCoordinator(
        handoff_dir=tmp_path / "hold",
        gpu=gpu,
        role="A",
        lease_ttl_s=30.0,
        max_hold_s=300.0,
        post_release_grace_s=15.0,
        min_headroom_mib=2048,
    )
    now = 1000.0
    est_bytes = 25595635303  # 24,410 MiB (+ 4 GiB = 28,506 MiB)

    # 1) 启动短时占位（保留 >= 2 GiB 缓冲）
    ok, _ = coord.start_hold(now, "g-1", "P3w1-oos-50-43-MOGB", est_bytes, True, hold_mib=30000, holder_pid=7001)
    assert ok is True
    assert gpu.holder_alive is True and gpu.holder_used_mib == 30000
    assert gpu.free_mib() == 5920 >= 2048

    # 2) GPU UUID 或 run_id 不匹配 -> 严格拒绝，不误释放占位
    ok_bad_uuid, msg_u, _ = coord.worker_request_release_and_recheck(now + 2, UUID_B, "P3w1-oos-50-43-MOGB", 84466)
    assert ok_bad_uuid is False and "UUID 不匹配" in msg_u
    assert gpu.holder_alive is True
    ok_bad_run, msg_r, _ = coord.worker_request_release_and_recheck(now + 3, UUID_A, "P3w1-oos-50-44-MOGB", 84466)
    assert ok_bad_run is False and "run_id 不匹配" in msg_r
    assert gpu.holder_alive is True

    # 3) 正常握手：同 UUID + 同 run_id -> 释放占位 0 MiB -> 实测空闲 35,920 >= 28,506 -> 训练启动
    ok_go, _, det = coord.worker_request_release_and_recheck(now + 5, UUID_A, "P3w1-oos-50-43-MOGB", 84466)
    assert ok_go is True
    assert det["holder_exited"] is True and det["fits_after_release"] is True
    assert gpu.holder_alive is False and gpu.holder_used_mib == 0 and gpu.train_alive is True
    assert coord.grant.state == "HANDOFF_OK"

    # 4) 释放后被外部进程瞬时抢占 -> 二次复核拒绝启动（HANDOFF_FAILED，绝不盲目硬启 OOM）
    gpu2 = SimHoldGPU(gpu_uuid=UUID_B, total_mib=81920, external_used_mib=46000)
    coord2 = ShortHoldCoordinator(handoff_dir=tmp_path / "hold2", gpu=gpu2, role="B")
    assert coord2.start_hold(now, "g-2", "P3w1-oos-50-44-MOGB", est_bytes, True, hold_mib=30000, holder_pid=7002)[0]
    ok_spike, msg_s, det2 = coord2.worker_request_release_and_recheck(
        now + 5, UUID_B, "P3w1-oos-50-44-MOGB", 47190, external_spike_after_release_mib=12000
    )
    assert ok_spike is False
    assert det2["holder_exited"] is True and det2["fits_after_release"] is False
    assert gpu2.holder_alive is False and gpu2.train_alive is False
    assert coord2.grant.state == "HANDOFF_FAILED"
    assert "复核未通过" in msg_s

    # 5) 租约超时自动退出清理 + 外部波峰退让 + 另一卡认领自动撤回
    gpu3 = SimHoldGPU(gpu_uuid=UUID_A, total_mib=81920, external_used_mib=46000)
    coord3 = ShortHoldCoordinator(handoff_dir=tmp_path / "hold3", gpu=gpu3, role="A", lease_ttl_s=30.0)
    assert coord3.start_hold(now, "g-3", "P3w1-banking-75-41-MOGB", est_bytes, True, hold_mib=25000, holder_pid=7003)[0]
    assert coord3.check_timeouts(now + 31.0) == "lease_timeout"
    assert gpu3.holder_alive is False and gpu3.holder_used_mib == 0 and coord3.grant.state == "EXPIRED"

    assert coord3.start_hold(now + 40.0, "g-4", "P3w1-banking-75-41-MOGB", est_bytes, True, hold_mib=25000, holder_pid=7004)[0]
    assert coord3.check_timeouts(now + 45.0, run_claimed_elsewhere=True) == "目标 run 已被另一卡认领"
    assert gpu3.holder_alive is False and gpu3.holder_used_mib == 0 and coord3.grant.state == "ABORTED"


def test_peaks_failover_no_false_completed_and_compact_single_screen_ui(tmp_path):
    """验收 6（实机截图回归）：peaks 读取单卡失败自动切另一张卡；全失败绝不误报“全部15场已完成”或“0/45”；竞跑视图一屏完整显示下方事件与时间线。"""
    clk = FakeClock(datetime(2026, 12, 3, 16, 24, 0, tzinfo=timezone.utc).timestamp())
    ctrl, plat, samp, _cfg = _setup_race_controller(tmp_path, clk, free_a=43592, free_b=13947)
    # 1) 模拟所有卡临时 peaks 读取失败 -> 绝不误报“全部 15 场已完成”，且交付三态回退 worker completed（29/45 而非 0/45）
    orig_run = samp.run

    def fail_peaks(req, command, timeout_s=30):
        if "peaks" in command:
            raise RuntimeError("transient jupyter error")
        return orig_run(req, command, timeout_s)

    samp.run = fail_peaks  # type: ignore[method-assign]
    ctrl.tick()
    assert ctrl.large_card_hunt_state["status"] == "peaks_unknown"
    assert "全部 15 场已完成" not in ctrl.large_card_hunt_state["reason"]
    pub = ctrl._publication_state()
    assert pub["trained_completed"] == 29
    # 失败后 15s 快速重试（而非 300s）
    assert ctrl.next_peaks <= clk() + 15.1

    # 2) 仅第一张卡失败、第二张卡成功 -> 自动容错切换读到完整回执
    first_seen = []

    def failover_peaks(req, command, timeout_s=30):
        if "peaks" in command and not first_seen:
            first_seen.append(req.name)
            raise RuntimeError("card 1 timeout")
        return orig_run(req, command, timeout_s)

    samp.run = failover_peaks  # type: ignore[method-assign]
    clk.advance(16)
    ctrl.tick()
    assert ctrl.peaks is not None and ctrl.peaks.readable is True

    # 3) 竞跑模式终端视图紧凑：在 175 列宽度下总行数 <= 42 行（适配常见 44 行桌面终端一屏展示），且底部“最近事件”完整可见
    view = render_text(ctrl.snapshot(), width=175)
    lines = [ln for ln in view.splitlines() if ln.strip()]
    assert len(lines) <= 42, f"视图过长（{len(lines)} 行）会导致小屏幕截断：\n{view}"
    assert "最近事件" in view
    assert "单卡焦点盯守" in view


def test_mogb_race_card_a_only_flexible_shield_isolated_from_b(tmp_path):
    """验收 7：MOGB 竞跑中仅对 A 卡显式开启 allow_in_mogb_race 柔性护航（训练期 0 显存观察、空闲时锁显存、达标立刻释放，B 卡严禁护航）。"""
    from agw.config import load as load_cfg

    # 验证本机线上 config.yaml 严格只锁 A 卡、B 卡保持关闭，且保留 2 GiB 缓冲与 1.5 GiB 自动退让
    prod_cfg = load_cfg(str(Path(__file__).resolve().parents[1] / "config.yaml"))
    sc_a = prod_cfg.shield.for_target(shard_id="A", gpu_uuid=UUID_A, instance_name=INST_A)
    sc_b = prod_cfg.shield.for_target(shard_id="B", gpu_uuid=UUID_B, instance_name=INST_B)
    assert sc_a.enabled is True and sc_a.allow_in_mogb_race is True
    assert sc_a.handoff_observer is True and sc_a.headroom_mib == 2048 and sc_a.min_headroom_mib == 1536
    assert sc_b.enabled is False and sc_b.allow_in_mogb_race is False

    clk = FakeClock(datetime(2026, 12, 3, 15, 50, 0, tzinfo=timezone.utc).timestamp())
    ctrl, plat, samp, cfg = _setup_race_controller(tmp_path, clk, free_a=50342, free_b=39996)
    cfg.shield.enabled = False
    cfg.shield.shard_overrides = {
        "A": {
            "enabled": True,
            "allow_in_mogb_race": True,
            "handoff_observer": True,
            "headroom_mib": 2048,
            "min_headroom_mib": 1536,
            "chunk_mib": 1024,
            "max_hold_s": 18000,
        }
    }
    # A 正在跑 P3w1-oos-75-40-MOGB，B 卡有残留护航（必须被立刻清掉且永不触碰）
    samp.running_queues[INST_A] = (
        "python3 .../revision-4-empty-child/race.py A\n"
        "python3 /tmp/ndos/scripts/wave1_train.py --run-id P3w1-oos-75-40-MOGB --method MOGB"
    )
    plat.cards[UUID_A].free_mib = 5452
    plat.cards[UUID_A].ours_used_mib = 31834
    samp.active_shields[INST_B] = 8192
    samp.mogb_race_doc["statuses"]["A"].update({
        "state": "training",
        "run_id": "P3w1-oos-75-40-MOGB",
        "free_mib": 5452,
        "budget_bytes": 37286 * 1024 * 1024,
        "estimate_bytes": 59712503808,
        "updated_at": _iso_utc(clk()),
    })
    shield_cmds: list[tuple[str, str]] = []
    orig_run = samp.run

    def spy_run(req, command, timeout_s=30):
        if "shield_touch" in command or "shield_stop" in command:
            shield_cmds.append((req.name, command))
        return orig_run(req, command, timeout_s)

    samp.run = spy_run  # type: ignore[method-assign]
    ctrl.tick()

    # B 卡残留护航必须被立刻停掉，且绝不能对 B 卡发 shield_touch
    assert samp.active_shields.get(INST_B, 0) == 0
    assert not any(nm == INST_B and "shield_touch" in cmd for nm, cmd in shield_cmds)
    # A 卡收到 shield_touch（启动 0 显存观察进程，observe_only=false 以便退出 0.5s 立即接续锁卡）
    a_touches = [cmd for nm, cmd in shield_cmds if nm == INST_A and "shield_touch" in cmd]
    assert len(a_touches) == 1
    assert '"observe_only":false' in a_touches[0]

    # 模拟 A 卡退出训练且持有 30,000 MiB 护航，随后空闲涨到 35,000（总预计 65,000 >= 61,042）-> 控制器也立即触发释放占位
    clk.advance(30)
    samp.running_queues[INST_A] = "python3 .../revision-4-empty-child/race.py A"
    plat.cards[UUID_A].ours_used_mib = 0
    plat.cards[UUID_A].free_mib = 65000
    samp.active_shields[INST_A] = 30000
    samp.mogb_race_doc["statuses"]["A"].update({
        "state": "waiting_for_vram",
        "run_id": "P3w1-oos-75-41-MOGB",
        "free_mib": 35000,
        "budget_bytes": 35000 * 1024 * 1024,
        "estimate_bytes": 59712503808,
        "updated_at": _iso_utc(clk()),
    })
    ctrl.next_sample[INST_A] = 0
    ctrl.next_race_poll = 0
    ctrl.tick()
    assert samp.active_shields.get(INST_A, 0) == 0


