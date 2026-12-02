"""MOGB 双卡竞跑（monitor_contract v4）验收测试：
1. 契约 v4 校验、零写死 44342 MiB、只读采集脚本安全性与 race.py worker 识别；
2. 完全以 status-{A,B}.json 为准（按设置估算显存、双卡并行、claimed_rechecking_vram 绝不显示正在训练、HALTED.json）；
3. 竞跑期间两卡禁用显存护航并主动释放残留护航；
4. legacy_launchers_enabled=false 禁用旧入口/自动释放（含 B 跑完 ADB 不释放）/换卡/新申请，双卡回执按 run_id 去重并记录实际执行 GPU UUID；
5. 状态过期显示上次更新时间与核实 PID 提示，严禁自动清锁；
6. 未知 schema_version（v5+）进入只读显示并告警，但不停止本机取件；
7. 本机取件串行执行、断线自动切卡重试、预览包与不足 45 场不触发上传、手工 inbox 兼容，以及 UI / ops/status.json 分开展示「训练完成 / 已取回 / 远端已确认」。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from agw import mogb_race as race_mod
from agw import smi
from agw.config import Config
from agw.controller import Controller
from agw.models import GIB_MIB, MIB, RequestInfo, ReqState
from agw.peaks import load_manifest
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.scenarios import FakeClock
from agw.state import StateStore
from agw.sync import SUPPORTED_CONTRACT_SCHEMA, validate_contract
from agw.ui import render_text

from tests.test_dual_shard_v2 import (
    INST_A,
    INST_B,
    REAL_CONTRACT_PATH,
    REAL_MANIFEST_PATH,
    REAL_QUEUE_PATH,
    UUID_A,
    UUID_B,
    _build_real_shard_raw,
)

AGW_ROOT = Path(r"D:\ai-oov-support\aistation-gpu-watch")
NDOS_ROOT = Path(r"D:\ai-oov实验\ndos-revision")
GIB = 1024 ** 3


def _shard_raw() -> dict:
    return _build_real_shard_raw(load_manifest(str(REAL_MANIFEST_PATH)))


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_v4_repo(tmp_path: Path, contract_obj: dict) -> Path:
    repo = tmp_path / "ndos_repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(REAL_QUEUE_PATH, repo / "scripts" / "wave1_queue.py")
    (repo / "scripts" / "wave1_train.py").write_text("# train stub\n", encoding="utf-8")
    (repo / "monitor_contract.json").write_text(json.dumps(contract_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return repo


def _real_v4_contract() -> dict:
    return json.loads(REAL_CONTRACT_PATH.read_text(encoding="utf-8"))


def _render_text(ctrl: Controller, _now: float = 0.0) -> str:
    return render_text(ctrl.snapshot())


_SYNTH_FROZEN_BYTES = json.dumps({"encoder_sha256": "bert_sha_test_123456"}).encode("utf-8")
_SYNTH_CONFIG_SHA = hashlib.sha256(_SYNTH_FROZEN_BYTES).hexdigest()
_SYNTH_FROZEN_COMMIT = "8ad8f8c0672484b942f31d3261a99e558b1d4b74"


def _build_valid_receipt_zip(zip_path: Path, run_ids: list[str], gpu_uuid: str = UUID_A) -> str:
    """构造满足 ops.mogb.publish_local.validate 格式的 MOGB 回执压缩包。"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rid in run_ids:
            m = re.match(r"^P3w1-([^-]+)-(\d+)-(\d+)-MOGB$", rid)
            dataset = m.group(1) if m else "banking"
            ratio = int(m.group(2)) if m else 25
            seed = int(m.group(3)) if m else 40
            rec = {
                "run_id": rid,
                "stage": "P3w1",
                "dataset": dataset,
                "ratio": ratio,
                "seed": seed,
                "method": "MOGB",
                "status": "completed",
                "git_commit": _SYNTH_FROZEN_COMMIT,
                "config_sha256": _SYNTH_CONFIG_SHA,
                "pretrained_sha256": "bert_sha_test_123456",
                "container_id": "test-host-01",
                "gpu_uuid": gpu_uuid,
                "gpu": {"peak_reserved_bytes": int(14.5 * GIB)},
                "peak_vram_bytes": int(14.5 * GIB),
                "metrics": {"acc": 0.88, "f1": 0.87},
            }
            zf.writestr(f"results/{rid}/result.json", json.dumps(rec, ensure_ascii=False))
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


def test_v4_contract_no_hardcoded_44342_and_race_script_readonly():
    """验收 1：真实 v5 契约通过校验；agw/*.py 零写死 44342；只读采集脚本无破坏性操作；识别 race.py。"""
    assert SUPPORTED_CONTRACT_SCHEMA == 5
    doc = _real_v4_contract()
    ver, err = validate_contract(doc)
    assert ver == 5 and err is None
    assert doc["runtime"]["mogb_race"]["enabled"] is True
    assert doc["runtime"]["mogb_race"]["legacy_launchers_enabled"] is False

    # 检查 agw/ 目录无任何写死的 44342 / 44,342
    for pyf in (AGW_ROOT / "agw").rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8")
        assert "44342" not in txt and "44,342" not in txt, f"发现写死的 44342: {pyf}"

    # 校验 _RACE_READ_PY 语法正确且绝不含删除/写文件操作
    compile(race_mod._RACE_READ_PY, "<_RACE_READ_PY>", "exec")
    for forbidden in ("unlink", "rmdir", "rmtree", "os.remove", "shutil", '"w"', "'w'"):
        assert forbidden not in race_mod._RACE_READ_PY

    # 校验 smi.py 识别 race.py A / B
    raw_smi = (
        f"{smi.BEGIN}\n"
        f"0, {UUID_A}, NVIDIA A800-SXM4-80GB, 81920, 4000, 77920\n"
        f"{smi.APPS}\n"
        f"{smi.WORK}\n"
        "101 python3 /stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1/revision-4/race.py B\n"
        f"{smi.SHIELD}\n"
        f"{smi.META}\n"
        '{"host":"h1","own_pids":[],"disk_failed":[],"worker_kind":"mogb_race","worker_id":"B","worker_pids":[101],'
        '"worker_cmds":["python3 /stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1/revision-4/race.py B"]}\n'
    )
    sample = smi.parse(raw_smi, sampled_at=1000.0)
    assert sample.ok is True
    assert sample.worker_kind == "mogb_race"
    assert sample.worker_id == "B"
    assert sample.worker_alive is True


def test_worker_driven_status_per_setting_estimates_and_never_training_on_claim(tmp_path):
    """验收 2：直接显示 status-{A,B}.json 状态/需求/原因；按设置估算双卡并行；claimed_rechecking_vram 绝不显示训练运行中；HALTED.json 告警。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    cfg = Config(task="race_v4", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    card_a = SimCard(UUID_A, free_mib=32000, procs=[(11, 20000)])
    card_b = SimCard(UUID_B, free_mib=18000, procs=[(12, 30000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.running_queues[INST_A] = "python3 /stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1/revision-3/race.py A"
    samp.running_queues[INST_B] = "python3 /stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1/revision-3/race.py B"

    # 场景 1：A 处于 claimed_rechecking_vram（14 GiB 小设置），B 处于 waiting_for_owner
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {
                "role": "A",
                "gpu_uuid": UUID_A,
                "host": "host-a",
                "pid": 5001,
                "updated_at": _iso_utc(clk()),
                "state": "claimed_rechecking_vram",
                "run_id": "P3w1-banking-25-41-MOGB",
                "completed": 1,
                "free_mib": 32000,
                "budget_bytes": 32000 * MIB,
                "estimate_bytes": 14 * GIB,
            },
            "B": {
                "role": "B",
                "gpu_uuid": UUID_B,
                "host": "host-b",
                "pid": 6001,
                "updated_at": _iso_utc(clk()),
                "state": "waiting_for_owner",
                "run_id": "P3w1-banking-25-41-MOGB",
                "completed": 1,
                "free_mib": 18000,
                "budget_bytes": 18000 * MIB,
                "estimate_bytes": 14 * GIB,
            },
        },
        "claims": {
            "P3w1-banking-25-41-MOGB": {
                "role": "A",
                "gpu_uuid": UUID_A,
                "pid": 5001,
                "host": "host-a",
                "at": _iso_utc(clk()),
                "estimate_bytes": 14 * GIB,
            }
        },
        "backoffs": {},
        "halted": None,
        "failed_runs": [],
    }

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st1 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st1["mode"] == "mogb_race"
    # A 绝不能显示“训练运行中”！
    assert st1["cards"]["A"]["container_state"] == "已认领，二次显存复核中"
    assert "训练运行中" not in st1["cards"]["A"]["container_state"]
    assert "尚未开始训练" in st1["cards"]["A"]["wait_reason"]
    assert st1["cards"]["A"]["job_need_mib"] == 14 * GIB_MIB + 4 * GIB_MIB  # 14 GiB + 4 GiB margin
    # B 显示另一卡已认领
    assert "另一卡已认领" in st1["cards"]["B"]["container_state"]

    # 场景 2：双卡并行跑不同设置（A 跑 14 GiB banking，B 跑 38 GiB oos-75）
    samp.running_queues[INST_A] = (
        "python3 .../revision-4/race.py A\n"
        "python -c x /tmp/ndos/scripts/wave1_train.py --run-id P3w1-banking-25-41-MOGB --method MOGB"
    )
    samp.running_queues[INST_B] = (
        "python3 .../revision-4/race.py B\n"
        "python -c x /tmp/ndos/scripts/wave1_train.py --run-id P3w1-oos-75-40-MOGB --method MOGB"
    )
    clk.advance(10)
    samp.mogb_race_doc["statuses"]["A"].update({
        "state": "training",
        "run_id": "P3w1-banking-25-41-MOGB",
        "updated_at": _iso_utc(clk()),
        "estimate_bytes": 14 * GIB,
    })
    samp.mogb_race_doc["statuses"]["B"].update({
        "state": "training",
        "run_id": "P3w1-oos-75-40-MOGB",
        "updated_at": _iso_utc(clk()),
        "estimate_bytes": 38 * GIB,
    })
    ctrl.next_race_refresh = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st2 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st2["cards"]["A"]["container_state"].startswith("训练运行中")
    assert "P3w1-banking-25-41-MOGB" in st2["cards"]["A"]["container_state"]
    assert st2["cards"]["B"]["container_state"].startswith("训练运行中")
    assert "P3w1-oos-75-40-MOGB" in st2["cards"]["B"]["container_state"]
    assert UUID_A in st2["cards"]["A"]["wait_reason"]
    assert UUID_B in st2["cards"]["B"]["wait_reason"]
    assert st2["cards"]["A"]["job_need_mib"] == 14 * GIB_MIB + 4 * GIB_MIB
    assert st2["cards"]["B"]["job_need_mib"] == 38 * GIB_MIB + 4 * GIB_MIB

    # 场景 3：worker 上报 waiting_for_vram + 自定义 need_mib/reason（未来 Codex 改调度直接透传）
    clk.advance(10)
    samp.running_queues[INST_B] = "python3 .../revision-4/race.py B"
    samp.mogb_race_doc["statuses"]["B"].update({
        "state": "waiting_for_vram",
        "run_id": "P3w1-stackoverflow-75-42-MOGB",
        "updated_at": _iso_utc(clk()),
        "need_mib": 33792,
        "reason": "setting_estimate=29GiB+4GiB",
    })
    ctrl.next_race_refresh = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st3 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert "等待显存" in st3["cards"]["B"]["wait_reason"]
    assert "33,792 MiB" in st3["cards"]["B"]["wait_reason"]
    assert "setting_estimate=29GiB+4GiB" in st3["cards"]["B"]["wait_reason"]

    # 场景 4：HALTED.json 出现 -> 展示共享队列已暂停且禁止自动清锁
    clk.advance(10)
    samp.mogb_race_doc["halted"] = {"run_id": "P3w1-oos-75-40-MOGB", "reason": "non_oom_exit_1"}
    ctrl.next_race_refresh = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st4 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert "共享队列已暂停" in st4["cards"]["A"]["container_state"]
    assert "禁止自动清锁" in st4["cards"]["A"]["wait_reason"]
    ctrl.shutdown()


def test_mogb_race_forbids_vram_shield_on_both_cards_and_stops_existing_shield(tmp_path):
    """验收 3：MOGB 竞跑期间 A/B 两卡均严禁显存护航占位，并立即释放已存在的护航。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    cfg = Config(task="race_noshield", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.shield.enabled = True
    cfg.shield.shard_a_mogb_lock_only = True

    card_a = SimCard(UUID_A, free_mib=30000, procs=[(11, 20000)])
    card_b = SimCard(UUID_B, free_mib=30000, procs=[(12, 20000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.running_queues[INST_A] = "python3 .../revision-3/race.py A"
    samp.running_queues[INST_B] = "python3 .../revision-3/race.py B"
    # 预先模拟两卡上已有残留护航占用
    samp.active_shields[INST_A] = 20480
    samp.active_shields[INST_B] = 10240
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {"role": "A", "gpu_uuid": UUID_A, "pid": 1, "updated_at": _iso_utc(clk()), "state": "waiting_for_vram", "run_id": "P3w1-banking-25-41-MOGB", "estimate_bytes": 16 * GIB},
            "B": {"role": "B", "gpu_uuid": UUID_B, "pid": 2, "updated_at": _iso_utc(clk()), "state": "waiting_for_vram", "run_id": "P3w1-banking-25-42-MOGB", "estimate_bytes": 16 * GIB},
        },
        "claims": {},
        "backoffs": {},
        "halted": None,
        "failed_runs": [],
    }

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    # 两卡残留护航均被立即释放，且绝不再次启动护航
    assert samp.active_shields.get(INST_A, 0) == 0
    assert samp.active_shields.get(INST_B, 0) == 0

    ui_txt = _render_text(ctrl, clk())
    assert "竞跑禁护航" in ui_txt
    ctrl.shutdown()


def test_legacy_launchers_disabled_preserves_b_and_deduplicates_dual_card_receipts(tmp_path):
    """验收 4：legacy_launchers_enabled=false 禁用旧入口/自动释放（B 跑完 ADB 不释放）/换卡/新申请；双卡回执按 run_id 去重并记录执行 GPU UUID。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    manifest_jobs = load_manifest(str(REAL_MANIFEST_PATH))
    cfg = Config(task="race_nolegacy", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = True

    # B 卡空闲且全部 ADB 已完成（正常情况下会触发空闲释放），但在 MOGB 竞跑下绝不能释放 B！
    card_a = SimCard(UUID_A, free_mib=5000, procs=[(11, 50000)])
    card_b = SimCard(UUID_B, free_mib=70000, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    req_a = RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a")
    req_b = RequestInfo("agw_b", INST_B, "RUNNING", ReqState.ALLOCATED, "agw_b")
    plat.requests.extend([req_a, req_b])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B

    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    # 全部 45 场 ADB 已完成 + 2 场 MOGB 分别在 A/B 卡完成（检验去重与 executor_gpu_uuid）
    completed = {}
    for j in manifest_jobs:
        if j.method == "ADB":
            ds, ratio, seed, meth = j.case
            completed[j.id] = {
                "stage": "P3w1", "dataset": ds, "ratio": ratio, "seed": seed, "method": meth,
                "peak": int(1.9 * GIB), "gpu_uuid": UUID_B, "mtime": clk() - 200,
            }
    completed["P3w1-banking-25-40-MOGB"] = {
        "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40, "method": "MOGB",
        "peak": int(14 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 100,
    }
    completed["P3w1-banking-25-41-MOGB"] = {
        "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 41, "method": "MOGB",
        "peak": int(14 * GIB), "gpu_uuid": UUID_B, "mtime": clk() - 20,
    }
    samp.completed_jobs = completed
    # 即使两张卡上暂时未启动旧队列，也不得自动触发 legacy shard/full launcher
    samp.running_queues[INST_A] = "python3 .../revision-3/race.py A"
    samp.running_queues[INST_B] = "python3 .../revision-3/race.py B"
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {"role": "A", "gpu_uuid": UUID_A, "pid": 10, "updated_at": _iso_utc(clk()), "state": "waiting_for_vram", "run_id": "P3w1-banking-25-42-MOGB", "completed": 2, "estimate_bytes": 14 * GIB},
            "B": {"role": "B", "gpu_uuid": UUID_B, "pid": 20, "updated_at": _iso_utc(clk()), "state": "scanning", "run_id": "P3w1-banking-25-42-MOGB", "completed": 2, "estimate_bytes": 14 * GIB},
        },
        "claims": {},
        "backoffs": {},
        "halted": None,
        "failed_runs": [],
    }

    from agw.state import TrackedRequest

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    tr_b = TrackedRequest(
        name=INST_B, window_id="w1", request_id="agw_b", instance_id="agw_b",
        state="已分配", created_by_tool=True, submitted_at=clk() - 3600, card_uuid=UUID_B,
    )
    ctrl.st.requests.append(tr_b)  # 即便是托管实例也不得因 ADB 完成而释放 B
    ctrl.startup()
    for _ in range(3):
        ctrl.tick()
        clk.advance(400)
        samp.mogb_race_doc["statuses"]["A"]["updated_at"] = _iso_utc(clk())
        samp.mogb_race_doc["statuses"]["B"]["updated_at"] = _iso_utc(clk())
        ctrl.next_race_refresh = 0
    assert ctrl._maybe_idle_release(req_b, tr_b, clk(), has_running=False) is False

    assert plat.release_count == 0
    assert plat.submit_count == 0
    assert len(samp.launch_calls) == 0

    # 校验双卡去重统计与执行卡 GPU UUID
    assert ctrl.peaks is not None
    assert ctrl.peaks.mogb_completed_count() == 2
    assert len(ctrl.peaks.wave_completed_ids) == 47  # 45 ADB + 2 MOGB
    last_mogb = ctrl.peaks.last_completed_run(executor_gpu_uuid=UUID_B)
    assert last_mogb is not None
    assert last_mogb["id"] == "P3w1-banking-25-41-MOGB"
    assert last_mogb["gpu_uuid"] == UUID_B
    # A 分片仍保留 P3w1-oos-50-43-DA-ADB 隔离名单
    assert "P3w1-oos-50-43-DA-ADB" in (ctrl.repo_sync.state.shard_launchers().get("A", {}).get("held_run_ids") or [])
    ctrl.shutdown()


def test_stale_status_shows_last_update_pid_hint_and_never_clears_claims(tmp_path):
    """验收 5：status-{ROLE}.json 过期时显示上次更新时间与核实 PID/子进程提示，严禁自动清锁。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    cfg = Config(task="race_stale", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    card_a = SimCard(UUID_A, free_mib=40000, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.instance_card[INST_A] = UUID_A
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()

    # 记录所有发往容器的命令，确认绝无任何删锁命令
    cmds_sent: list[str] = []
    orig_run = samp.run

    def spy_run(req, command, timeout_s=30):
        cmds_sent.append(command)
        return orig_run(req, command, timeout_s=timeout_s)

    samp.run = spy_run  # type: ignore[method-assign]

    old_ts = _iso_utc(clk() - 360)  # 6 分钟前更新 -> 过期
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {
                "role": "A",
                "gpu_uuid": UUID_A,
                "pid": 9988,
                "updated_at": old_ts,
                "state": "training",
                "run_id": "P3w1-banking-25-41-MOGB",
                "estimate_bytes": 14 * GIB,
            }
        },
        "claims": {
            "P3w1-banking-25-41-MOGB": {"role": "A", "gpu_uuid": UUID_A, "pid": 9988, "at": old_ts}
        },
        "backoffs": {},
        "halted": None,
        "failed_runs": [],
    }

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st["cards"]["A"]["review_required"] is True
    assert old_ts in st["cards"]["A"]["wait_reason"]
    assert "PID=9988" in st["cards"]["A"]["wait_reason"]
    assert "禁止自动清锁" in st["cards"]["A"]["wait_reason"]
    assert st["cards"]["A"]["mogb_race"]["worker_stale"] is True
    # 确认没有发出任何 rm/rmdir/unlink 清锁指令
    for cmd in cmds_sent:
        assert "claims" not in cmd or "rm " not in cmd
        assert "unlink" not in cmd
    ctrl.shutdown()


def test_unknown_schema_version_readonly_alert_does_not_stop_local_receiving(tmp_path):
    """验收 6：遇到未知 schema_version（v5）进入只读显示并告警，禁止护航/发射/释放，但绝不停止本机取件！"""
    clk = FakeClock()
    unknown_v6 = _real_v4_contract()
    unknown_v6["schema_version"] = 6
    repo = _make_v4_repo(tmp_path, unknown_v6)

    cfg = Config(task="race_v5_unknown", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.shield.enabled = True
    cfg.resume.enabled = True

    card_a = SimCard(UUID_A, free_mib=40000, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.instance_card[INST_A] = UUID_A
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    receive_calls: list[tuple[str, bool]] = []

    def fake_receive(_sampler, req, preview=False):
        receive_calls.append((req.name, preview))
        return "pending"

    ctrl.mogb_receiver._receive_fn = fake_receive
    ctrl.startup()
    ctrl.tick()

    assert "contract_drift" in ctrl.active_alerts
    assert ctrl.repo_sync.state.is_unknown_schema_version() is True
    assert ctrl.st.dispatch_halted is True
    # 护航和旧发射均被阻止
    assert samp.active_shields.get(INST_A, 0) == 0
    assert len(samp.launch_calls) == 0
    # 但本机取件依然正常执行！
    assert len(receive_calls) == 1
    assert receive_calls[0] == (INST_A, False)

    # 60 秒后继续轮询取件
    clk.advance(65)
    ctrl.tick()
    assert len(receive_calls) == 2
    ctrl.shutdown()


def test_local_receiver_serial_failover_preview_and_three_stage_publication(tmp_path, monkeypatch):
    """验收 7：本机取件串行执行、断线自动切卡、预览包（含真实 publish_local.validate）不触发上传、手工 inbox 兼容、三态分开展示。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    inbox = repo / "artifacts" / "mogb-publication" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)

    # 1) 测试串行护栏（同一时间只运行一个取件）
    rec = race_mod.MogbLocalReceiver(str(repo), interval_s=60.0)
    req_a = RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a")
    req_b = RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b")
    rec._busy = True
    busy_res = rec.run_once(None, [req_a, req_b], preview=False, now=clk())
    assert busy_res["status"] == "busy"
    rec._busy = False

    # 2) 测试 A 卡断线自动切到 B 卡重试，并验证预览包（3 场 < 45 场）通过 Codex 的 publish_local.validate(..., partial=True)
    preview_ids = [
        "P3w1-banking-25-40-MOGB",
        "P3w1-banking-25-41-MOGB",
        "P3w1-banking-25-42-MOGB",
    ]
    preview_zip = inbox / "mogb-preview.zip"
    expected_sha = _build_valid_receipt_zip(preview_zip, preview_ids, gpu_uuid=UUID_B)

    # 校验 Codex 真实 publish_local.validate 兼容预览包且拒绝将 3 场包当完整包上传
    if str(NDOS_ROOT) not in sys.path:
        sys.path.insert(0, str(NDOS_ROOT))
    import ops.mogb.publish_local as pub_mod  # type: ignore[import-not-found]

    monkeypatch.setattr(pub_mod.subprocess, "check_output", lambda *a, **kw: _SYNTH_FROZEN_BYTES)
    upstream_validate = pub_mod.validate

    upstream_validate(preview_zip, partial=True)
    try:
        upstream_validate(preview_zip, partial=False)
        raise AssertionError("不足 45 场的包不应通过完整包校验")
    except ValueError:
        pass

    attempts: list[str] = []

    def failover_receive(_sampler, req, preview=False):
        attempts.append(req.name)
        if req.name == INST_A:
            raise RuntimeError("Jupyter 终端 WebSocket 连接断开")
        assert preview is True
        return str(preview_zip)

    rec._receive_fn = failover_receive
    ev = rec.run_once(None, [req_a, req_b], preview=True, now=clk())
    assert attempts == [INST_A, INST_B]
    assert ev["status"] == "received"
    assert ev["via"] == INST_B
    assert ev["count"] == 3
    assert ev["sha256"] == expected_sha
    assert ev["path"] == str(preview_zip)
    # 预览包绝不产生 mogb-45-receipts.zip 或 PUBLISHED
    assert not (inbox / "mogb-45-receipts.zip").exists()
    assert not (repo / "artifacts" / "mogb-publication" / "PUBLISHED").exists()

    # 3) 三态分开展示：阶段 A（仅预览包，未满 45，未发布）
    pub_preview = race_mod.inspect_publication_state(repo, mogb_trained_completed=3, mogb_total=45, last_receive_event=ev)
    assert pub_preview["trained_status"] == "3/45"
    assert "预览包" in pub_preview["received_status"]
    assert pub_preview["received_full_ready"] is False
    assert pub_preview["remote_confirmed"] is False

    # 4) 阶段 B（满 45 场完整包已取回，但远端尚未确认）
    manifest_jobs = load_manifest(str(REAL_MANIFEST_PATH))
    mogb_by_id = {j.id: j for j in manifest_jobs if j.method == "MOGB"}
    all_45_mogb = sorted(mogb_by_id.keys())
    assert len(all_45_mogb) == 45
    full_zip = inbox / "mogb-45-receipts.zip"
    full_sha = _build_valid_receipt_zip(full_zip, all_45_mogb, gpu_uuid=UUID_A)
    upstream_validate(full_zip, partial=False)

    pub_full = race_mod.inspect_publication_state(repo, mogb_trained_completed=45, mogb_total=45)
    assert pub_full["trained_status"] == "45/45"
    assert pub_full["received_full_ready"] is True
    assert full_sha[:12] in pub_full["received_status"]
    assert pub_full["remote_confirmed"] is False

    # 5) 阶段 C（本机发布器推送并写入 PUBLISHED -> 远端已确认，并在 UI 和 ops/status.json 分开展示）
    commit_sha = "a" * 40
    (repo / "artifacts" / "mogb-publication" / "PUBLISHED").write_text(commit_sha + "\n", encoding="ascii")

    cfg = Config(task="race_pub_ui", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    card_a = SimCard(UUID_A, free_mib=60000, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a])
    plat.requests.append(req_a)
    plat.instance_card[INST_A] = UUID_A
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.completed_jobs = {
        rid: {
            "stage": "P3w1", "dataset": mogb_by_id[rid].case[0],
            "ratio": mogb_by_id[rid].case[1], "seed": mogb_by_id[rid].case[2], "method": "MOGB",
            "peak": int(14 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 10,
        }
        for rid in all_45_mogb
    }
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {"role": "A", "gpu_uuid": UUID_A, "pid": 1, "updated_at": _iso_utc(clk()), "state": "complete", "completed": 45}
        },
        "claims": {},
        "backoffs": {},
        "halted": None,
        "failed_runs": [],
    }
    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.mogb_receiver._receive_fn = lambda _s, _r, preview=False: str(full_zip)
    ctrl.startup()
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    pub = st["mogb_publication"]
    assert pub["trained_status"] == "45/45"
    assert pub["received_full_ready"] is True
    assert pub["remote_confirmed"] is True
    assert pub["published_commit"] == commit_sha

    ui_txt = _render_text(ctrl, clk())
    assert "MOGB 交付三态" in ui_txt
    assert "训练完成 45/45" in ui_txt
    assert "已取回完整包" in ui_txt
    assert f"远端已确认 ({commit_sha[:12]})" in ui_txt
    ctrl.shutdown()


def test_amend3_single_card_small_measured_task_below_26gib_and_unmeasured_so25(tmp_path):
    """修订 3 验收（仅一张能放下的小任务 + 26 GiB 仅限未测设置首场 + 不把 SO 25% 当已测 + resource_rules 同源公式）。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    # 复制真实 ops/mogb/resource_rules.py 到临时仓库以检验完全同源公式
    (repo / "ops" / "mogb").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(NDOS_ROOT / "ops" / "mogb" / "resource_rules.py", repo / "ops" / "mogb" / "resource_rules.py")

    cfg = Config(task="amend3_small", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    # A 卡仅 20 GiB 空闲（< 26 GiB 且远小于旧 44,342 MiB），B 卡仅 10 GiB 空闲
    card_a = SimCard(UUID_A, free_mib=20 * GIB_MIB, procs=[(11, 40000)])
    card_b = SimCard(UUID_B, free_mib=10 * GIB_MIB, procs=[(12, 50000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()

    # 共享盘仅有两场 BANKING 测峰回执（25% 12.861 GiB，75% 34.176 GiB）；SO 25% 尚无任何回执！
    b25_peak = int(12.861 * GIB)
    b75_peak = int(34.176 * GIB)
    samp.completed_jobs = {
        "P3w1-banking-25-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40, "method": "MOGB",
            "peak": b25_peak, "gpu_uuid": UUID_A, "mtime": clk() - 300,
        },
        "P3w1-banking-75-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": "MOGB",
            "peak": b75_peak, "gpu_uuid": UUID_A, "mtime": clk() - 200,
        },
    }
    b25_est = (115 * b25_peak + 99) // 100  # ~14.79 GiB -> +4 GiB = ~18.79 GiB <= 20 GiB
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            # A 卡候选为已测设置 BANKING 25%（20 GiB 空闲应放得下，不受 26 GiB 下限和旧 44,342 阻挡！）
            "A": {
                "role": "A", "gpu_uuid": UUID_A, "pid": 101, "updated_at": _iso_utc(clk()),
                "state": "scanning", "run_id": "P3w1-banking-25-41-MOGB", "completed": 2,
                "free_mib": 20 * GIB_MIB, "budget_bytes": 20 * GIB, "estimate_bytes": b25_est,
            },
            # B 卡仅 10 GiB 空闲，同样候选 BANKING 25% -> 放不下
            "B": {
                "role": "B", "gpu_uuid": UUID_B, "pid": 202, "updated_at": _iso_utc(clk()),
                "state": "waiting_for_vram", "run_id": "P3w1-banking-25-41-MOGB", "completed": 2,
                "free_mib": 10 * GIB_MIB, "budget_bytes": 10 * GIB, "estimate_bytes": b25_est,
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
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    meta_a = st["cards"]["A"]["mogb_race"]
    meta_b = st["cards"]["B"]["mogb_race"]
    assert meta_a["resource_rules_loaded"] is True
    assert meta_a["measured_setting"] is True
    assert meta_a["budget_floor_mib"] is None  # 已测设置不适用 26 GiB 预算下限！
    assert meta_a["same_source_fits"] is True   # 20 GiB (<26 GiB!) 能放下已测的 BANKING 25%
    assert meta_b["measured_setting"] is True
    assert meta_b["same_source_fits"] is False  # B 卡 10 GiB 放不下
    assert "无 26 GiB 预算下限" in st["cards"]["B"]["wait_reason"]

    # 切换 A 卡候选为未测的 SO 25%（P3w1-stackoverflow-25-40-MOGB）-> 绝不能当作已测！且 20 GiB < 26 GiB 必放不下！
    clk.advance(10)
    samp.mogb_race_doc["statuses"]["A"].update({
        "state": "waiting_for_vram",
        "run_id": "P3w1-stackoverflow-25-40-MOGB",
        "updated_at": _iso_utc(clk()),
        "free_mib": 20 * GIB_MIB,
        "budget_bytes": 20 * GIB,
        "estimate_bytes": int(16 * GIB),
    })
    ctrl.next_race_refresh = 0
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st_so = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    meta_so = st_so["cards"]["A"]["mogb_race"]
    assert meta_so["measured_setting"] is False  # 绝不把 SO 25% 当作已测！
    assert meta_so["budget_floor_mib"] == 26 * GIB_MIB  # 必须满足 26 GiB 首场预算下限
    assert meta_so["same_source_fits"] is False  # 20 GiB < 26 GiB -> 放不下
    assert "未测设置首场须预算 ≥26,624 MiB" in st_so["cards"]["A"]["wait_reason"]
    ctrl.shutdown()


def test_amend3_external_oom_shared_600s_backoff_and_conservative_unmeasured_setting(tmp_path):
    """修订 3 验收（外部 OOM 共享 600 秒退避 + 未知设置保守估值/setting_fallback）。"""
    clk = FakeClock()
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    (repo / "ops" / "mogb").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(NDOS_ROOT / "ops" / "mogb" / "resource_rules.py", repo / "ops" / "mogb" / "resource_rules.py")

    cfg = Config(task="amend3_backoff", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    card_a = SimCard(UUID_A, free_mib=30 * GIB_MIB, procs=[(11, 20000)])
    card_b = SimCard(UUID_B, free_mib=30 * GIB_MIB, procs=[(12, 20000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.completed_jobs = {
        "P3w1-banking-25-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40, "method": "MOGB",
            "peak": int(12.861 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 300,
        },
        "P3w1-banking-75-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": "MOGB",
            "peak": int(34.176 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 200,
        },
    }
    retry_at = clk() + 600
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {
                "role": "A", "gpu_uuid": UUID_A, "pid": 101, "updated_at": _iso_utc(clk()),
                "state": "waiting_for_owner_or_backoff", "run_id": None, "completed": 2,
                "free_mib": 30 * GIB_MIB, "budget_bytes": 30 * GIB, "estimate_bytes": None,
            },
            "B": {
                "role": "B", "gpu_uuid": UUID_B, "pid": 202, "updated_at": _iso_utc(clk()),
                "state": "waiting_for_vram", "run_id": "P3w1-oos-50-40-MOGB", "completed": 2,
                "free_mib": 30 * GIB_MIB, "budget_bytes": 30 * GIB, "estimate_bytes": int(48 * GIB),
            },
        },
        "claims": {},
        "backoffs": {
            "P3w1-banking-25-42-MOGB": {
                "retry_after": retry_at,
                "external_evidence": {"external_growth_bytes": 12 * GIB},
                "counted_retry": False,
                "reason": "CUDA out of memory (external PID growth)",
            }
        },
        "fallbacks": {
            "stackoverflow-25": {"dataset": "stackoverflow", "ratio": 25, "action": "setting_fallback"}
        },
        "halted": None,
        "failed_runs": [],
    }

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    # 共享 600 秒外部 OOM 退避展示且不触发队列暂停
    assert st["dispatch_halted"] is False
    bo_a = st["cards"]["A"]["mogb_race"]["active_backoffs"]["P3w1-banking-25-42-MOGB"]
    assert bo_a["external_evidence"] is True
    assert bo_a["counted_retry"] is False
    assert 590 <= bo_a["remaining_s"] <= 600
    assert "外部 OOM 退避" in st["cards"]["A"]["wait_reason"]
    # 未知大设置 OOS 50% 保守估值 + fallback 文件均透传
    assert st["cards"]["B"]["mogb_race"]["measured_setting"] is False
    assert st["cards"]["B"]["mogb_race"]["is_large_setting"] is True
    assert st["cards"]["B"]["mogb_race"]["same_source_fits"] is False
    assert "stackoverflow-25" in st["mogb_race"]["fallbacks"]
    # 验证 compute_setting_estimates_bytes 对未测设置给出保守估值（>= BANKING 75% 实测峰值，绝不为 0 或写死 44342）
    ests = race_mod.compute_setting_estimates_bytes(ctrl.peaks, _real_v4_contract()["runtime"]["mogb_race"], ctrl.race_snap, repo)
    so25_est, so25_meas = ests["P3w1-stackoverflow-25-40-MOGB"]
    assert so25_meas is False
    assert so25_est >= int(34.176 * GIB)
    ctrl.shutdown()


def test_amend3_low_peak_large_card_hunt_dedup_quota_and_codex_handoff_report(tmp_path):
    """修订 3 验收（低峰时段整卡申请去重、配额不足等待不中断 A/B、分配后按 UUID/空闲/预算/环境/最新估值+4GiB 核验并上报交训练端登记）。"""
    # 2026-12-02 14:00:00 +08:00（非低峰）
    ts_daytime = datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc).timestamp() - 8 * 3600
    clk = FakeClock(ts_daytime)
    repo = _make_v4_repo(tmp_path, _real_v4_contract())
    (repo / "ops" / "mogb").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(NDOS_ROOT / "ops" / "mogb" / "resource_rules.py", repo / "ops" / "mogb" / "resource_rules.py")

    cfg = Config(task="amend3_large", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.mogb_large_hunt.enabled = True
    cfg.mogb_large_hunt.low_peak_start = "00:00"
    cfg.mogb_large_hunt.low_peak_end = "08:00"

    uuid_c = "GPU-99999999-aaaa-bbbb-cccc-dddddddddddd"
    card_a = SimCard(UUID_A, free_mib=18 * GIB_MIB, procs=[(11, 40000)])
    card_b = SimCard(UUID_B, free_mib=16 * GIB_MIB, procs=[(12, 42000)])
    card_c = SimCard(uuid_c, free_mib=74 * GIB_MIB, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b, card_c], quotas={"CPU": (2.0, 2.0), "GPU": (2.0, 2.0)})
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B

    samp = SimSampler(plat, clk)
    samp.shards_raw = _shard_raw()
    samp.completed_jobs = {
        "P3w1-banking-25-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40, "method": "MOGB",
            "peak": int(12.861 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 300,
        },
        "P3w1-banking-75-40-MOGB": {
            "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": "MOGB",
            "peak": int(34.176 * GIB), "gpu_uuid": UUID_A, "mtime": clk() - 200,
        },
    }
    samp.running_queues[INST_A] = (
        "python3 .../revision-4/race.py A\n"
        "python -c x /tmp/ndos/scripts/wave1_train.py --run-id P3w1-banking-25-41-MOGB --method MOGB"
    )
    samp.running_queues[INST_B] = "python3 .../revision-4/race.py B"
    samp.mogb_race_doc = {
        "readable": True,
        "root": "/stu26-1085/ndos-p3-fast-resume/wave1-109/mogb-race-v1",
        "enabled_file": True,
        "statuses": {
            "A": {"role": "A", "gpu_uuid": UUID_A, "pid": 1, "updated_at": _iso_utc(clk()), "state": "training", "run_id": "P3w1-banking-25-41-MOGB", "completed": 2, "estimate_bytes": int(15 * GIB)},
            "B": {"role": "B", "gpu_uuid": UUID_B, "pid": 2, "updated_at": _iso_utc(clk()), "state": "waiting_for_vram", "run_id": "P3w1-oos-50-40-MOGB", "completed": 2, "estimate_bytes": int(48 * GIB)},
        },
        "claims": {"P3w1-banking-25-41-MOGB": {"role": "A", "gpu_uuid": UUID_A, "pid": 1, "at": _iso_utc(clk())}},
        "backoffs": {},
        "fallbacks": {},
        "halted": None,
        "failed_runs": [],
    }

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()

    # 阶段 A：14:00 非低峰时段 -> 不申请，不打扰 A/B
    ctrl.tick()
    assert plat.submit_count == 0
    assert plat.release_count == 0
    assert ctrl.large_card_hunt_state["status"] == "outside_low_peak"

    # 阶段 B：推进 12 小时到次日 02:00（低峰窗内），但 CPU 配额满（2/2）-> 展示配额不足原因并等待，绝不中断/释放 A/B！
    clk.advance(12 * 3600)
    samp.mogb_race_doc["statuses"]["A"]["updated_at"] = _iso_utc(clk())
    samp.mogb_race_doc["statuses"]["B"]["updated_at"] = _iso_utc(clk())
    ctrl.next_platform = 0
    ctrl.next_race_refresh = 0
    ctrl.tick()
    assert plat.submit_count == 0
    assert plat.release_count == 0
    assert ctrl.large_card_hunt_state["status"] == "quota_blocked"
    assert "配额不足" in ctrl.large_card_hunt_state["reason"]

    # 阶段 C：配额放开（CPU 2/3, GPU 2/3）-> 仅提交 1 份大设置整卡申请；连续多轮去重绝不重复提交！
    plat.quotas = {"CPU": (2.0, 3.0), "GPU": (2.0, 3.0)}
    ctrl.next_platform = 0
    ctrl.tick()
    assert plat.submit_count == 1
    cand_name = ctrl._active_large_card_requests()[0].name
    assert cand_name.startswith("agw_mogb_large_")

    # 连续多轮 tick（排队中）-> 严格去重，submit_count 保持 1！
    for _ in range(3):
        clk.advance(20)
        samp.mogb_race_doc["statuses"]["A"]["updated_at"] = _iso_utc(clk())
        samp.mogb_race_doc["statuses"]["B"]["updated_at"] = _iso_utc(clk())
        ctrl.next_platform = 0
        ctrl.tick()
    assert plat.submit_count == 1
    assert ctrl.large_card_hunt_state["status"] == "dedup_active"

    # 阶段 D：平台将该申请分配到近乎空闲的新卡 UUID_C（74 GiB 空闲）-> 自动只读核验并上报交训练端登记及部署！
    plat.allocate(cand_name, uuid_c)
    clk.advance(10)
    samp.mogb_race_doc["statuses"]["A"]["updated_at"] = _iso_utc(clk())
    samp.mogb_race_doc["statuses"]["B"]["updated_at"] = _iso_utc(clk())
    ctrl.next_platform = 0
    ctrl.next_ops_status = 0
    ctrl.tick()
    ctrl._refresh_ops(clk())

    # 绝不重复申请、绝不释放 A/B、绝不自动启动训练
    assert plat.submit_count == 1
    assert plat.release_count == 0
    assert len(samp.launch_calls) == 0

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    lc_out = st["mogb_large_card"]
    rep = lc_out["candidate_report"]
    assert rep is not None
    assert rep["instance_name"] == cand_name
    assert rep["gpu_uuid"] == uuid_c
    assert rep["free_mib"] == 74 * GIB_MIB
    assert rep["budget_mib"] == 74 * GIB_MIB
    assert rep["env_ok"] is True
    assert rep["env_check"]["torch"] == "2.7.1+cu126"
    assert rep["verified_at"] is not None
    assert rep["planning_range_gib"] == [47, 67]
    assert rep["large_remaining_total"] == 15
    assert rep["fits_large_count"] == 15
    assert len(rep["fits_large_run_ids"]) == 15
    assert "P3w1-oos-50-40-MOGB" in rep["fits_large_run_ids"]
    assert len(rep["runnable_run_ids"]) >= 15
    assert rep["ready_for_codex_registration"] is True
    assert "待训练端登记及部署" in rep["handoff_status"]

    ui_txt = _render_text(ctrl)
    assert "大设置低峰整卡" in ui_txt
    assert uuid_c in ui_txt
    assert "待训练端登记及部署" in ui_txt
    ctrl.shutdown()
