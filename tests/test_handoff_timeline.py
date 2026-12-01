"""方案 B 专项验收测试（分片 A MOGB 0 显存交接观察 + 连续时间线 + 三类根因诊断）。"""
from __future__ import annotations

import json
from pathlib import Path

from agw import handoff as handoff_mod
from agw import shield as sh
from agw.config import Config, load as load_cfg
from agw.controller import Controller
from agw.models import RequestInfo, ReqState
from agw.peaks import load_manifest
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.state import StateStore
from agw.ui import render_text

from tests.test_dual_shard_v2 import (
    FakeClock,
    INST_A,
    INST_B,
    REAL_CONTRACT_PATH,
    REAL_MANIFEST_PATH,
    UUID_A,
    UUID_B,
    _build_real_shard_raw,
    _make_fake_repo,
    _snapshot_322_completed_jobs,
)


def test_v3_observer_zero_cuda_and_shard_a_config():
    """1) 观察进程源码严格零 CUDA 调用（运行期 0 MiB 占用），且与占位子进程均可编译；
    2) config.yaml 仅分片 A 启用 handoff_observer=True (0.5s)，分片 B 保持默认 False。
    """
    compile(sh.DAEMON_SOURCE, "<agw_shield_daemon_v3>", "exec")
    compile(sh.HOLDER_SOURCE, "<agw_shield_holder_v3>", "exec")
    # 观察进程本身严禁直接加载 CUDA 或 torch，保证训练期绝对 0 MiB 显存占用
    for forbidden in ("cudaMalloc", "cudaSetDevice", "libcudart", "import torch"):
        assert forbidden not in sh.DAEMON_SOURCE, f"观察进程不得包含 {forbidden}"
    assert "cudaMalloc" in sh.HOLDER_SOURCE

    prod_cfg = load_cfg(str(Path(__file__).resolve().parents[1] / "config.yaml"))
    sc_a = prod_cfg.shield.for_target(shard_id="A", gpu_uuid=UUID_A, instance_name=INST_A)
    sc_b = prod_cfg.shield.for_target(shard_id="B", gpu_uuid=UUID_B, instance_name=INST_B)
    assert sc_a.handoff_observer is True
    assert sc_a.watch_interval_s == 0.5
    assert sc_a.max_hold_s == 18000
    assert sc_b.handoff_observer is False

    cmd = sh.start_or_touch_command({"need_mib": 44342, "next_need_mib": 44342, "max_hold_s": 18000, "handoff_observer": True})
    assert f'"ver":[ ]*{sh.DAEMON_VER}' in cmd
    assert sh.HOLDER_PATH in cmd
    rel_cmd = sh.release_holder_command()
    assert "gw_shield_holder" in rel_cmd
    assert "gw_shield_daemon" not in rel_cmd


def test_handoff_diagnosis_distinguishes_all_three_root_causes_and_smooth(tmp_path):
    """验证同一条时间线能够准确区分：
    1) 释放后本来就不够（insufficient_after_exit）
    2) 曾经够但派发慢了（sufficient_then_missed_dispatch）
    3) 启动后才被挤占（crowded_after_spawn）
    4) 顺畅接续（smooth_handoff）
    并生成可汇报的 Markdown 与汇总 JSON。
    """
    t0 = 1796094000.0
    ep1_insufficient = {
        "episode_id": "ep-1-insufficient",
        "shard": "A",
        "gpu_uuid": UUID_A,
        "prev_run_id": "P3w1-banking-25-40-MOGB",
        "prev_exit_at": t0,
        "free_before_exit_mib": 6500,
        "free_after_exit_mib": 35381,  # < 44342: 释放后本来就不够
        "need_mib": 44342,
        "shield_peak_mib": 33280,
        "shield_released_mib": 33280,
        "post_release_free_mib": 45120,
        "first_reached_need_at": t0 + 900.0,
        "dropped_below_need_before_spawn_at": None,
        "next_run_id": "P3w1-banking-25-41-MOGB",
        "next_pid": 6101,
        "next_spawn_at": t0 + 902.0,
        "free_at_next_spawn_mib": 45100,
        "next_first_gpu_at": t0 + 920.0,
        "next_first_gpu_mib": 1480,
        "oom_detected": False,
    }
    ep2_missed_dispatch = {
        "episode_id": "ep-2-missed",
        "shard": "A",
        "gpu_uuid": UUID_A,
        "prev_run_id": "P3w1-banking-25-41-MOGB",
        "prev_exit_at": t0 + 2000.0,
        "free_before_exit_mib": 11000,
        "free_after_exit_mib": 45500,  # >= 44342: 退出时本来够！
        "need_mib": 44342,
        "shield_peak_mib": 36864,
        "shield_released_mib": 0,
        "post_release_free_mib": None,
        "first_reached_need_at": t0 + 2000.0,
        "dropped_below_need_before_spawn_at": t0 + 2003.5,  # 派发前 3.5 秒被人抢走跌破 44342！
        "next_run_id": None,
        "next_spawn_at": None,
        "oom_detected": False,
    }
    ep3_crowded_after_spawn = {
        "episode_id": "ep-3-crowded",
        "shard": "A",
        "gpu_uuid": UUID_A,
        "prev_run_id": "P3w1-banking-25-42-MOGB",
        "prev_exit_at": t0 + 4000.0,
        "free_before_exit_mib": 11500,
        "free_after_exit_mib": 45800,
        "need_mib": 44342,
        "first_reached_need_at": t0 + 4000.0,
        "next_run_id": "P3w1-banking-25-43-MOGB",
        "next_pid": 6305,
        "next_spawn_at": t0 + 4001.5,
        "free_at_next_spawn_mib": 45700,
        "min_free_during_cold_start_mib": 29000,
        "cold_start_ext_jump_mib": 16000,
        "next_first_gpu_at": t0 + 4023.0,
        "next_first_gpu_mib": 1200,
        "oom_detected": True,
        "oom_detail": "torch.OutOfMemoryError: CUDA out of memory",
    }
    ep4_smooth = {
        "episode_id": "ep-4-smooth",
        "shard": "A",
        "gpu_uuid": UUID_A,
        "prev_run_id": "P3w1-banking-25-43-MOGB",
        "prev_exit_at": t0 + 6000.0,
        "free_before_exit_mib": 12000,
        "free_after_exit_mib": 46200,
        "need_mib": 44342,
        "first_reached_need_at": t0 + 6000.0,
        "next_run_id": "P3w1-banking-25-44-MOGB",
        "next_pid": 6410,
        "next_spawn_at": t0 + 6001.5,
        "free_at_next_spawn_mib": 46100,
        "next_first_gpu_at": t0 + 6019.5,
        "next_first_gpu_mib": 1520,
        "oom_detected": False,
    }

    merged = handoff_mod.merge_episodes([], [ep1_insufficient, ep2_missed_dispatch, ep3_crowded_after_spawn, ep4_smooth])
    assert [e["diagnosis"] for e in merged] == [
        "insufficient_after_exit",
        "sufficient_then_missed_dispatch",
        "crowded_after_spawn",
        "smooth_handoff",
    ]
    assert [e["diagnosis_zh"] for e in merged] == [
        "释放后本来就不够",
        "曾经够但派发慢了",
        "启动后才被挤占",
        "顺畅接续",
    ]
    assert merged[3]["exit_to_spawn_s"] == 1.5
    assert merged[3]["cold_start_s"] == 18.0

    summary = handoff_mod.summarize_timeline(merged)
    assert summary["total_episodes"] == 4
    assert summary["counts"]["insufficient_after_exit"] == 1
    assert summary["counts"]["sufficient_then_missed_dispatch"] == 1
    assert summary["counts"]["crowded_after_spawn"] == 1
    assert summary["counts"]["smooth_handoff"] == 1
    assert "启动后才被挤占" in summary["conclusion"]

    out_path = tmp_path / "ops" / "handoff_timeline.json"
    handoff_mod.write_handoff_timeline(out_path, merged)
    reloaded = handoff_mod.load_handoff_timeline(out_path)
    assert len(reloaded) == 4
    md = handoff_mod.format_timeline_markdown(reloaded)
    assert "释放后本来就不够" in md
    assert "曾经够但派发慢了" in md
    assert "启动后才被挤占" in md
    assert "顺畅接续" in md


def test_controller_shard_a_observer_lifecycle_no_grab_when_fit_and_timeline_export(tmp_path):
    """端到端控制器验收（分片 A MOGB 方案 B）：
    1) 训练运行期间：分片 A 保持 0 显存观察进程续租（observe_only=true），不占显存；
    2) 上场退出且已满足准入（45,000 >= 44,342 MiB）：发送 observe_only=true，护航不抢占，让 worker 优先派发；
    3) 上场退出且尚未满足（35,381 < 44,342 MiB）：发送 observe_only=false 与 next_need_mib=44342 启用现有护航；
    4) 护航达到门槛释放时，仅调用 release_holder_command（保留 0 显存观察进程）并立即重读 nvidia-smi 复核；
    5) 容器采集的时间线同步落盘到 ops/handoff_timeline.json、ops/status.json 并在终端 UI 中渲染。
    """
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = json.loads(REAL_CONTRACT_PATH.read_text(encoding="utf-8"))
    shard_raw = _build_real_shard_raw(manifest)
    completed = _snapshot_322_completed_jobs(manifest)
    completed["P3w1-banking-75-40-MOGB"]["peak"] = 36696000000  # -> 估值 40246 MiB, 需 44342 MiB
    a_ids = set(shard_raw["shards"]["A"]["run_ids"])
    for j in manifest:
        if j.id in a_ids and j.method != "MOGB":
            completed[j.id] = {"stage": "P3w1", "dataset": j.case[0], "ratio": j.case[1], "seed": j.case[2], "method": j.method}

    repo = _make_fake_repo(tmp_path, real_v2)
    clk = FakeClock(1796094000.0)
    cfg = Config(task="optb", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = False
    cfg.shield.enabled = True
    cfg.shield.trigger_free_mib = 16384
    cfg.shield.max_ext_procs = 20
    cfg.shield.shard_overrides = {
        "A": {
            "enabled": True,
            "max_hold_s": 18000,
            "cooldown_s": 60,
            "trigger_free_mib": 16384,
            "headroom_mib": 2048,
            "min_headroom_mib": 1536,
            "chunk_mib": 1024,
            "max_hold_mib": 65536,
            "abort_below_mib": 8192,
            "handoff_observer": True,
            "watch_interval_s": 0.5,
            "worker_priority_grace_s": 10.0,
        }
    }

    card_a = SimCard(UUID_A, free_mib=10500, ours_used_mib=34000, procs=[(11, 10000), (12, 10000)])
    card_b = SimCard(UUID_B, free_mib=15535, procs=[(21, 10000), (22, 10000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.requests.append(RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"))
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed)
    samp.shards_raw = shard_raw
    samp.running_queues[INST_A] = (
        "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A + "\n"
        "4500 python -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-banking-25-40-MOGB --method MOGB"
    )
    samp.running_queues[INST_B] = "5100 python /tmp/ndos-p2-newcard/scripts/wave1_shard.py --worker B"

    calls: list[tuple[str, str, str]] = []
    orig_run = samp.run

    def spy_run(p, cmd, timeout_s=20):
        if "shield_touch" in cmd:
            calls.append((p.name, "touch", cmd))
            if '"observe_only":false' in cmd and p.name == INST_A:
                samp.active_shields[INST_A] = 31000
            return 0, "__SHIELD_STARTED__"
        if "shield_stop" in cmd:
            calls.append((p.name, "stop", cmd))
            samp.active_shields.pop(p.name, None)
            return 0, "__SHIELD_STOPPED__"
        return orig_run(p, cmd, timeout_s)

    samp.run = spy_run  # type: ignore[method-assign]

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()

    # 阶段 1：MOGB 运行中 -> 只启动 0 显存观察进程（observe_only=true），不占显存！
    ctrl.tick()
    a_t1 = [c for nm, act, c in calls if nm == INST_A and act == "touch"]
    assert len(a_t1) == 1
    assert '"observe_only":true' in a_t1[0]
    assert '"handoff_observer":true' in a_t1[0]
    assert '"next_need_mib":44342' in a_t1[0]
    assert samp.active_shields.get(INST_A, 0) == 0

    # 阶段 2：MOGB 退出且实测空闲已达 45,000 >= 44,342 -> 护航不抢占（observe_only=true），让 worker 优先派发！
    samp.running_queues[INST_A] = "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A
    card_a.ours_used_mib = 0
    card_a.free_mib = 45000
    clk.advance(30)
    ctrl.tick()
    a_t2 = [c for nm, act, c in calls if nm == INST_A and act == "touch"]
    assert len(a_t2) == 2
    assert '"observe_only":true' in a_t2[-1]
    assert samp.active_shields.get(INST_A, 0) == 0

    # 阶段 3：显存跌落至 35,381 < 44,342 -> 允许护航介入（observe_only=false）
    card_a.free_mib = 35381
    clk.advance(30)
    ctrl.tick()
    a_t3 = [c for nm, act, c in calls if nm == INST_A and act == "touch"]
    assert len(a_t3) == 3
    assert '"observe_only":false' in a_t3[-1]
    assert samp.active_shields.get(INST_A) == 31000

    # 阶段 4：随后总可用回升至 45,500 >= 44,342 -> 仅释放 CUDA 占位子进程（保留观察进程！）并复核 nvidia-smi
    card_a.free_mib = 45500
    samp.handoff_episodes[INST_A] = [
        {
            "episode_id": "ep-live-1",
            "shard": "A",
            "gpu_uuid": UUID_A,
            "prev_run_id": "P3w1-banking-25-40-MOGB",
            "prev_exit_at": clk() - 60,
            "free_before_exit_mib": 10500,
            "free_after_exit_mib": 45000,
            "need_mib": 44342,
            "shield_peak_mib": 31000,
            "shield_released_mib": 31000,
            "post_release_free_mib": 45500,
            "first_reached_need_at": clk() - 60,
            "dropped_below_need_before_spawn_at": clk() - 30,
            "next_run_id": None,
            "next_spawn_at": None,
            "oom_detected": False,
        }
    ]
    clk.advance(10)
    ctrl.next_ops_status = 0
    ctrl.tick()

    a_stops = [c for nm, act, c in calls if nm == INST_A and act == "stop"]
    assert len(a_stops) == 1
    assert "gw_shield_holder" in a_stops[0] and "gw_shield_daemon" not in a_stops[0]
    assert samp.active_shields.get(INST_A, 0) == 0

    # 校验交接时间线落盘（ops/handoff_timeline.json + ops/status.json + Rich UI）
    tl_file = tmp_path / "ops" / "handoff_timeline.json"
    assert tl_file.is_file()
    tl_doc = json.loads(tl_file.read_text(encoding="utf-8"))
    assert tl_doc["summary"]["total_episodes"] == 1
    assert tl_doc["episodes"][0]["diagnosis"] == "sufficient_then_missed_dispatch"
    assert tl_doc["episodes"][0]["diagnosis_zh"] == "曾经够但派发慢了"

    st_doc = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st_doc["handoff_timeline"]["summary"]["total_episodes"] == 1
    assert st_doc["handoff_timeline"]["episodes"][0]["diagnosis_zh"] == "曾经够但派发慢了"

    ui_txt = render_text(ctrl.snapshot(), width=320)
    assert "MOGB 交接时间线" in ui_txt
    assert "曾经够但派发慢了" in ui_txt
    ctrl.shutdown()
