"""NDOS 双卡分片（契约 v2 + queue_shards.json）回归验收测试。

覆盖：
1. 契约 v1 兼容、真实 v2 校验、未知版本（v3）保护，以及解除 contract_drift 时保留其他严重告警；
   区分状态文件自身的 status_schema_version 与训练端 contract.contract_schema_version。
2. queue_shards.json 按 GPU UUID 匹配分片，校验 run_id 与 case 的完整覆盖（199 + 45 = 244）与唯一性。
3. 20:14:55 快照回归（322 历史回执 -> 126/244 本波进度，E5: ADB 1 / DA-ADB 15 / MOGB 1，动态递增至 127/244）：
   - 交换两张卡枚举顺序，B（20261130193419 / GPU-548931f5-...）始终映射到 ADB；
   - B 无本队列占用且空闲 17,363 MiB 时显示等待；
   - B 空闲和预算均为 30,032 MiB 时，一场 ADB 满足显存准入；
   - B 已有 wave1_shard.py --worker B 时，两种显存下均不重复启动，显示排队/等待显存及日志 /tmp/ndos-shard-b-adb.log；
   - A（20261130002351 / GPU-3259566f-...）非 OOM 失败后继续收尾，分别展示建议项、在途运行方法与队列暂停派发原因，
     且监控端申请状态与容器端训练状态分开呈现。
4. 分片启动器与安全边界：分片存在时禁止全量入口 run-training-adaptive.sh；B 仅在工作目录已正确恢复且空闲时使用 --existing；
   --check 成功仅证明备份可访问；缺失 launcher（分片 A）与未映射分片仅继续监测不启动。
5. 重复备份去重（相同内容只计一次）与冲突回执单列 critical 告警并排除出有效计数。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from agw.config import Config, TOOL_ROOT
from agw.controller import Controller
from agw.models import ActiveAttempt, GIB, ReqState, RequestInfo
from agw.peaks import load_manifest, scan_local, to_status
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.scenarios import FakeClock
from agw.shards import parse_and_validate_shards
from agw.state import StateStore
from agw.sync import SUPPORTED_CONTRACT_SCHEMA, validate_contract
from agw.ui import render_text

UUID_A = "GPU-3259566f-b826-3027-b886-c37ffc6f6702"
UUID_B = "GPU-548931f5-05d0-d7c8-b652-0f1823907758"
INST_A = "20261130002351"
INST_B = "20261130193419"

REAL_CONTRACT_PATH = Path(r"D:\ai-oov实验\ndos-revision\monitor_contract.json")
REAL_QUEUE_PATH = Path(r"D:\ai-oov实验\ndos-revision\scripts\wave1_queue.py")
REAL_MANIFEST_PATH = TOOL_ROOT / "state" / "wave1_manifest.json"
SNAPSHOT_STATUS_PATH = TOOL_ROOT / "ops" / "status.json"


def _build_real_shard_raw(manifest_jobs) -> dict:
    a_ids = [j.id for j in manifest_jobs if j.method != "ADB"]
    b_ids = [j.id for j in manifest_jobs if j.method == "ADB"]
    assert len(a_ids) == 199 and len(b_ids) == 45
    return {
        "schema_version": 1,
        "shards": {
            "A": {
                "gpu_uuid": UUID_A,
                "instance": INST_A,
                "run_ids": a_ids,
                "cases": [list(j.case) for j in manifest_jobs if j.method != "ADB"],
            },
            "B": {
                "gpu_uuid": UUID_B,
                "instance": INST_B,
                "methods": ["ADB"],
                "run_ids": b_ids,
                "cases": [list(j.case) for j in manifest_jobs if j.method == "ADB"],
            },
        },
    }


def _snapshot_322_completed_jobs(manifest_jobs) -> dict[str, dict]:
    """用 20:14:55 快照的 322 个历史完成 ID（其中 126 个属于本波 244 场）构造模拟回执字典。"""
    # 若 ops/status.json 已被后续运行覆盖，则回退到精确的 126 本波 + 196 历史键构造
    raw_ids = []
    if SNAPSHOT_STATUS_PATH.is_file():
        snap = json.loads(SNAPSHOT_STATUS_PATH.read_text(encoding="utf-8"))
        if snap.get("completed_total") == 322 and len(snap.get("completed_run_keys") or []) == 322:
            raw_ids = list(snap["completed_run_keys"])
    by_id = {j.id: j for j in manifest_jobs}
    if not raw_ids:
        # 精确重建 126 本波键（109 非E5 + ADB 1 + DA-ADB 15 + MOGB 1）+ 196 历史键
        non_e5 = [j.id for j in manifest_jobs if j.method not in ("ADB", "DA-ADB", "MOGB")]
        da_15 = [j.id for j in manifest_jobs if j.method == "DA-ADB"][:15]
        raw_ids = non_e5 + ["P3w1-banking-75-40-ADB", "P3w1-banking-75-40-MOGB"] + da_15 + [f"P2-hist-{i}" for i in range(196)]

    # 真实测峰峰值：ADB ~2.0 GiB (2060 MiB 估值), DA-ADB ~1.67 GiB (~1967 MiB 估值), MOGB ~24 GiB (~28 GiB 估值)
    pilot_peaks = {
        "ADB": int(2.0 * GIB),
        "DA-ADB": int(1.67 * GIB),
        "MOGB": int(24.0 * GIB),
    }
    out: dict[str, dict] = {}
    for jid in raw_ids:
        mj = by_id.get(jid)
        if mj is not None:
            ds, ratio, seed, method = mj.case
            stage = "P3w1" if jid.startswith("P3w1-") else ("P2-fix" if jid.startswith("P2-fix-") else "P2-regen")
            rec = {"stage": stage, "dataset": ds, "ratio": ratio, "seed": seed, "method": method}
            if mj.pilot and method in pilot_peaks:
                rec["peak"] = pilot_peaks[method]
            out[jid] = rec
        else:
            out[jid] = {"stage": "P2", "dataset": "oos", "ratio": 25, "seed": 40, "method": "NDOS", "peak": int(1.5 * GIB)}
    return out


def _make_fake_repo(tmp_path: Path, contract_obj: dict) -> Path:
    repo = tmp_path / "ndos_repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(REAL_QUEUE_PATH, repo / "scripts" / "wave1_queue.py")
    (repo / "scripts" / "wave1_train.py").write_text("# train stub\n", encoding="utf-8")
    (repo / "monitor_contract.json").write_text(json.dumps(contract_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return repo


def _v2_contract_fixture() -> dict:
    """稳定的 v2 双卡分片契约测试固件（基于真实 monitor_contract.json 去掉 mogb_race 并回退 schema_version=2）。"""
    doc = json.loads(REAL_CONTRACT_PATH.read_text(encoding="utf-8"))
    doc["schema_version"] = 2
    if isinstance(doc.get("runtime"), dict):
        doc["runtime"].pop("mogb_race", None)
    return doc


def test_contract_v1_v2_unknown_and_selective_alert_clear(tmp_path):
    """验收 1：真实 v5 与 v2 契约校验、v1 兼容、v6 未知版本保护，以及解除契约告警时保留其他严重告警。"""
    assert SUPPORTED_CONTRACT_SCHEMA == 5
    real_v2 = _v2_contract_fixture()
    ver, err = validate_contract(real_v2)
    assert ver == 2 and err is None

    # 真实仓库契约（当前已升至 v5 MOGB 竞跑 revision-4）
    if REAL_CONTRACT_PATH.is_file():
        real_disk = json.loads(REAL_CONTRACT_PATH.read_text(encoding="utf-8"))
        d_ver, d_err = validate_contract(real_disk)
        assert d_ver == 5 and d_err is None

    # v1 兼容
    v1_ver, v1_err = validate_contract({"schema_version": 1, "runtime": {"backup_marker": "READY"}})
    assert v1_ver == 1 and v1_err is None

    # 未知版本 v6 保护
    v6_ver, v6_err = validate_contract({"schema_version": 6, "runtime": {}})
    assert v6_ver == 6 and v6_err is not None and "v6" in v6_err

    # 控制器级验证：同时存在 v6 contract_drift 与 code_drift 时，切回有效 v2 仅解除 contract_drift，保留 code_drift 与 dispatch_halted=True
    repo = _make_fake_repo(tmp_path, {"schema_version": 6, "runtime": {}})
    clk = FakeClock()
    cfg = Config(task="c_sel", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.check_interval_s = 10
    cfg.sync.auto_export_manifest = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)

    card = SimCard(UUID_B, free_mib=30032, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card])
    plat.requests.append(RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"))
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.code_hashes[INST_B] = {"wave1_queue.py": "00000000stale", "wave1_train.py": "11111111stale"}

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    assert "contract_drift" in ctrl.active_alerts
    assert "code_drift" in ctrl.active_alerts
    assert ctrl.st.dispatch_halted is True

    # 升级为合法 v2 契约 -> 仅解除 contract_drift，保留 code_drift 与 dispatch_halted=True！
    (repo / "monitor_contract.json").write_text(json.dumps(real_v2, ensure_ascii=False, indent=2), encoding="utf-8")
    clk.advance(15)
    ctrl.tick()
    assert "contract_drift" not in ctrl.active_alerts
    assert "contract" not in ctrl.blockers
    assert "code_drift" in ctrl.active_alerts
    assert ctrl.st.dispatch_halted is True

    # 同步容器代码哈希解除 code_drift -> dispatch_halted 恢复 False
    samp.code_hashes[INST_B] = dict(ctrl.repo_sync.state.local_hashes())
    clk.advance(15)
    ctrl.tick()
    assert "code_drift" not in ctrl.active_alerts
    assert ctrl.st.dispatch_halted is False

    # 验证 ops/status.json 明确区分状态文件格式版本与训练端接口契约版本
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())
    st_json = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st_json["status_schema_version"] == 2
    assert st_json["contract"]["contract_schema_version"] == 2
    assert st_json["contract"]["supported_contract_schema"] == 5
    ctrl.shutdown()


def test_shard_manifest_validation_coverage_uniqueness_and_methods():
    """验收 1 续：按 GPU UUID 匹配分片，校验 run_id 与 case 的完整覆盖（199 + 45 = 244）与唯一性。"""
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    assert manifest is not None and len(manifest) == 244
    real_v2 = _v2_contract_fixture()
    launchers = real_v2["runtime"]["shard_launchers"]

    raw_ok = _build_real_shard_raw(manifest)
    plan = parse_and_validate_shards(raw_ok, manifest, launchers)
    assert plan.valid is True, plan.errors
    assert len(plan.shards["A"].run_ids) == 199
    assert len(plan.shards["B"].run_ids) == 45
    assert plan.shards["B"].methods == ("ADB",)
    assert plan.match_gpu(UUID_A).shard_id == "A"
    assert plan.match_gpu(UUID_B).shard_id == "B"

    # 缺失 1 个键 -> 覆盖校验失败
    raw_missing = json.loads(json.dumps(raw_ok))
    raw_missing["shards"]["A"]["run_ids"].pop()
    raw_missing["shards"]["A"]["cases"].pop()
    assert parse_and_validate_shards(raw_missing, manifest, launchers).valid is False

    # 跨分片重复 run_id -> 唯一性校验失败
    raw_dup = json.loads(json.dumps(raw_ok))
    raw_dup["shards"]["A"]["run_ids"].append(raw_dup["shards"]["B"]["run_ids"][0])
    assert parse_and_validate_shards(raw_dup, manifest, launchers).valid is False

    # GPU UUID 冲突 -> 校验失败
    raw_same_gpu = json.loads(json.dumps(raw_ok))
    raw_same_gpu["shards"]["B"]["gpu_uuid"] = UUID_A
    assert parse_and_validate_shards(raw_same_gpu, manifest, launchers).valid is False

    # B 分片塞入非 ADB 任务（违背 launcher.methods=["ADB"]）-> 校验失败
    raw_bad_m = json.loads(json.dumps(raw_ok))
    non_adb_id = raw_bad_m["shards"]["A"]["run_ids"].pop()
    non_adb_case = raw_bad_m["shards"]["A"]["cases"].pop()
    raw_bad_m["shards"]["B"]["run_ids"].append(non_adb_id)
    raw_bad_m["shards"]["B"]["cases"].append(non_adb_case)
    raw_bad_m["shards"]["B"].pop("methods", None)  # 测试契约 shard_launchers["B"]["methods"] 约束
    p_bm = parse_and_validate_shards(raw_bad_m, manifest, launchers)
    assert p_bm.valid is False and any("launcher" in e for e in p_bm.errors)


def test_snapshot_201455_card_order_swap_b_thresholds_no_dup_launch_and_a_draining(tmp_path):
    """验收 2/3/4/5：20:14:55 快照回归（126/244 -> 127/244）、交换卡顺序 B 仍映射 ADB、
    B 17,363 MiB 等待 vs 30,032 MiB 达标、已有 worker 不重复启动、A 非 OOM 失败后收尾分开呈现。
    """
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    shard_raw = _build_real_shard_raw(manifest)
    completed_322 = _snapshot_322_completed_jobs(manifest)

    for order_name, swap_order in (("A_then_B", False), ("B_then_A", True)):
        sub = tmp_path / order_name
        repo = _make_fake_repo(sub, real_v2)
        clk = FakeClock()
        cfg = Config(task=f"snap_{order_name}", state_dir=str(sub / "state"), log_dir=str(sub / "logs"))
        cfg.sync.enabled = True
        cfg.sync.repo_dir = str(repo)
        cfg.sync.auto_export_manifest = False
        cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
        cfg.peaks.precompleted_non_e5 = False
        cfg.resume.enabled = True
        cfg.apply.enabled = True

        card_a = SimCard(
            UUID_A, free_mib=9882, procs=[(100 + i, 2000) for i in range(26)],
            ours_used_mib=1800,
            active_jobs=[ActiveAttempt("P3w1-banking-75-41-DA-ADB", "DA-ADB", False, int(1.92 * GIB))],
        )
        # 情况 1：B 无本队列占用且空闲 17,363 MiB
        card_b = SimCard(UUID_B, free_mib=17363, procs=[(200 + i, 3000) for i in range(17)], ours_used_mib=0)
        cards_list = [card_b, card_a] if swap_order else [card_a, card_b]

        plat = SimPlatform(clk, precheck_level="quota_only", cards=cards_list)
        req_a = RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a")
        req_b = RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b")
        plat.requests.extend([req_b, req_a] if swap_order else [req_a, req_b])
        plat.instance_card[INST_A] = UUID_A
        plat.instance_card[INST_B] = UUID_B

        samp = SimSampler(plat, clk)
        samp.completed_jobs = dict(completed_322)
        samp.shards_raw = shard_raw
        # 模拟 A 正在跑 DA-ADB 且此前发生过非 OOM 失败正在收尾；B 运行 wave1_shard.py --worker B 无训练子进程
        samp.running_queues[INST_A] = "python scripts/wave1_queue.py\npython scripts/wave1_train.py --run-id P3w1-banking-75-41-DA-ADB --method DA-ADB"
        samp.queue_halt_reasons[INST_A] = "非 OOM 失败：P3w1-banking-75-41-MOGB (Process exit 1)，停止新派发等待在途收尾"
        samp.running_queues[INST_B] = "python scripts/wave1_shard.py --worker B"
        samp.worker_logs[INST_B] = "/tmp/ndos-shard-b-adb.log"

        ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
        ctrl.startup()
        samp.code_hashes[INST_A] = dict(ctrl.repo_sync.state.local_hashes())
        samp.code_hashes[INST_B] = dict(ctrl.repo_sync.state.local_hashes())

        ctrl.tick()
        assert ctrl.st.dispatch_halted is False
        assert ctrl.shard_plan is not None and ctrl.shard_plan.valid is True

        # 无论枚举顺序如何，B 均映射到分片 B，只显示 ADB，且 17,363 MiB 显示等待、不重复启动
        v_b = ctrl.cards[UUID_B].verdict
        assert v_b.shard_id == "B"
        assert v_b.method == "ADB"
        assert v_b.ok is False and v_b.budget_mib == 17363
        assert len(samp.launch_calls) == 0

        # 检查 ops/status.json：mode=sharded, 126/244, 剩 118, E5(1,15,1), 历史 322, A/B 分开呈现
        st1 = json.loads((sub / "ops" / "status.json").read_text(encoding="utf-8"))
        assert st1["mode"] == "sharded"
        assert st1["status_schema_version"] == 2
        assert st1["contract"]["contract_schema_version"] == 2
        assert st1["wave_total"] == 244 and st1["wave_completed"] == 126 and st1["wave_remaining"] == 118
        assert st1["wave_progress"] == "126/244"
        assert st1["scanned_receipts_total"] == 322
        assert st1["e5_summary"] == {"ADB": 1, "DA-ADB": 15, "MOGB": 1}
        assert st1["cards"]["B"]["gpu_uuid"] == UUID_B
        assert st1["cards"]["B"]["suggested_method"] == "ADB"
        assert st1["cards"]["B"]["verdict_ok"] is False
        assert st1["cards"]["B"]["container_state"] == "队列存活，当前无训练，等显存"
        assert st1["cards"]["B"]["worker_log"] == "/tmp/ndos-shard-b-adb.log"
        assert st1["cards"]["A"]["gpu_uuid"] == UUID_A
        assert st1["cards"]["A"]["running_methods"] == ["DA-ADB"]
        assert st1["cards"]["A"]["queue_dispatching"] is False
        assert "非 OOM 失败" in (st1["cards"]["A"]["queue_halt_reason"] or "")
        assert "monitor_apply" in st1 and st1["monitor_apply"]["dispatch_halted"] is False

        # 检查 UI 渲染同样展示 126/244、ADB、A 收尾原因、日志路径及监控端/容器端分离
        view_txt = render_text(ctrl.snapshot(), width=260)
        assert "126/244" in view_txt
        assert "ADB" in view_txt
        assert "/tmp/ndos-shard-b-adb.log" in view_txt
        assert "队列存活，当前无训练，等显存" in view_txt
        assert "收尾中" in view_txt and "暂停新派发" in view_txt and "DA-ADB" in view_txt
        assert st1["cards"]["A"]["container_state"] == "收尾中，暂停新派发"
        assert st1["cards"]["A"]["in_flight_jobs"][0]["shard"] == "A"
        assert st1["cards"]["A"]["in_flight_jobs"][0]["in_shard"] is True

        # 情况 2：B 空闲和预算均为 30,032 MiB（无本队列占用）-> 一场 ADB 满足显存准入，且因已有 worker 绝不重复启动！
        card_b.free_mib = 30032
        clk.advance(10)
        ctrl.tick()
        v_b2 = ctrl.cards[UUID_B].verdict
        assert v_b2.shard_id == "B" and v_b2.method == "ADB"
        assert v_b2.ok is True and v_b2.budget_mib == 30032
        assert len(samp.launch_calls) == 0  # 已有 worker，绝不重复启动！

        # 动态更新：新增 1 份本波 ADB 完成回执 -> 进度自动从 126/244 更新为 127/244（剩 117，ADB=2）
        samp.completed_jobs["P3w1-banking-25-40-ADB"] = {
            "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40, "method": "ADB", "peak": int(2.0 * GIB),
        }
        ctrl.next_peaks = 0
        ctrl.next_ops_status = 0
        clk.advance(10)
        ctrl.tick()
        st2 = json.loads((sub / "ops" / "status.json").read_text(encoding="utf-8"))
        assert st2["wave_completed"] == 127 and st2["wave_remaining"] == 117 and st2["wave_progress"] == "127/244"
        assert st2["e5_summary"]["ADB"] == 2
        ctrl.shutdown()


def test_shard_launcher_existing_flag_missing_launcher_and_full_entry_blocked(tmp_path):
    """验收 3/5：分片存在时关闭全量入口；仅已恢复且空闲工作目录允许 --existing；缺失 launcher 与未映射分片仅监测不启动。"""
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    # 显式构造仅声明 B launcher（不含 A launcher）的契约副本，验证缺失 A launcher 时仅监测不启动
    v2_b_only = json.loads(json.dumps(real_v2))
    v2_b_only["runtime"]["shard_launchers"].pop("A", None)
    shard_raw = _build_real_shard_raw(manifest)
    completed_322 = _snapshot_322_completed_jobs(manifest)

    repo = _make_fake_repo(tmp_path, v2_b_only)
    clk = FakeClock()
    cfg = Config(task="shard_launch", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = True

    uuid_unmapped = "GPU-99999999-9999-9999-9999-999999999999"
    card_a = SimCard(UUID_A, free_mib=40000, procs=[])
    card_b = SimCard(UUID_B, free_mib=30032, procs=[])
    card_u = SimCard(uuid_unmapped, free_mib=50000, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b, card_u])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
        RequestInfo("wp-u", "inst-unmapped", "RUNNING", ReqState.ALLOCATED, "wp-u"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    plat.instance_card["inst-unmapped"] = uuid_unmapped

    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed_322)
    samp.shards_raw = shard_raw
    # 1) 先模拟 B 的 /tmp/ndos-p2-newcard 未正确恢复/非空闲 -> --check 虽通过（仅证明备份可访问），但拒绝使用 --existing 启动
    samp.checkout_status[INST_B] = (True, False, False)

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    for inst in (INST_A, INST_B, "inst-unmapped"):
        samp.code_hashes[inst] = dict(ctrl.repo_sync.state.local_hashes())

    ctrl.tick()
    # A 缺失 launcher、unmapped 未映射分片、B 工作目录未恢复 -> 全部不启动，且绝不调用全量 run-training-adaptive.sh！
    assert len(samp.launch_calls) == 0
    assert "未声明分片 A 启动入口" in ctrl.instance_resume[INST_A]["detail"]
    assert "拒绝使用 --existing" in ctrl.instance_resume[INST_B]["detail"]
    assert ctrl.cards[uuid_unmapped].verdict.ok is None

    # 2) 将 B 的 /tmp/ndos-p2-newcard 设为“已正确恢复且空闲” -> 应调用 run-training-shard-b.sh --existing（且绝不调用全量入口）
    samp.checkout_status[INST_B] = (True, True, True)
    ctrl.instance_resume[INST_B].clear()
    clk.advance(10)
    ctrl.tick()
    assert len(samp.launch_calls) == 1
    assert samp.launch_calls[0][0] == INST_B
    cmd_used = samp.launch_commands[0][1]
    assert "run-training-shard-b.sh" in cmd_used and "--existing" in cmd_used
    assert "run-training-adaptive.sh" not in cmd_used
    # A 依旧因契约未声明 A 启动入口而不启动
    assert all(inst != INST_A for inst, _ in samp.launch_calls)
    ctrl.shutdown()


def test_duplicate_identical_vs_conflicting_receipts(tmp_path):
    """验收 4/5：相同内容的重复回执只计一次；有冲突的回执单列 receipt_conflict 告警并排除出有效计数。"""
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    shared = tmp_path / "shared"
    local_wk = tmp_path / "local_wk"

    # 1) 同一 run_id 的两份内容完全一致的备份 -> 只计一次，无冲突
    adb_rec = {
        "run_id": "P3w1-banking-75-40-ADB",
        "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": "ADB",
        "gpu": {"peak_reserved_bytes": int(2.0 * GIB)},
    }
    for base in (shared / "results", shared / "managed-jobs" / "job1" / "results", local_wk / "results"):
        d = base / "P3w1-banking-75-40-ADB"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(adb_rec), encoding="utf-8")

    # 2) 同一 run_id 的两份内容冲突的回执 -> 单列冲突并排除出有效完成数
    mogb_a = {
        "run_id": "P3w1-banking-75-40-MOGB",
        "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40, "method": "MOGB",
        "gpu": {"peak_reserved_bytes": int(24.0 * GIB)}, "acc": 0.81,
    }
    mogb_b = dict(mogb_a, acc=0.79)
    for base, rec in ((shared / "results", mogb_a), (local_wk / "results", mogb_b)):
        d = base / "P3w1-banking-75-40-MOGB"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(rec), encoding="utf-8")

    scan = scan_local(str(shared), extra_roots=[str(local_wk)], shard_manifest=None)
    assert scan["readable"] is True
    assert scan["duplicate_count"] == 2  # ADB 重复出现 2 次相同备份
    assert len(scan["conflicts"]) == 1 and scan["conflicts"][0]["run_id"] == "P3w1-banking-75-40-MOGB"
    assert "P3w1-banking-75-40-ADB" in scan["jobs"]
    assert "P3w1-banking-75-40-MOGB" not in scan["jobs"]

    ps = to_status(scan, "local", manifest=manifest, precompleted_non_e5=False)
    assert ps.wave_completed_ids == {"P3w1-banking-75-40-ADB"}
    assert len(ps.receipt_conflicts) == 1

    # 控制器侧验证：冲突回执触发 receipt_conflict critical 告警与 dispatch_halted=True
    clk = FakeClock()
    cfg = Config(task="rcpt_conf", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.peaks.source = "container"
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    card = SimCard(UUID_B, free_mib=30032, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card])
    plat.requests.append(RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"))
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(scan["jobs"])
    samp.receipt_conflicts = list(scan["conflicts"])

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    assert "receipt_conflict" in ctrl.active_alerts
    assert ctrl.active_alerts["receipt_conflict"].severity == "critical"
    assert ctrl.st.dispatch_halted is True
    ctrl.shutdown()


def test_meta_py_syntax_python_c_run_id_host_pid_vram_and_draining_budget(tmp_path):
    """验收：
    1) _META_PY 无语法错误（可直接编译）且 SMI_COMMAND 用单引号安全传递；
    2) 按 `python -c ... /实际路径/scripts/wave1_train.py ... --run-id <ID>` 参数提取 run ID 并与分片清单匹配；
    3) 容器内 PID namespace 下通过宿主机 PID 归属本队列实占显存：空闲 24,371 MiB (~23.8 GiB) + 自身占用 20,173 MiB (~19.7 GiB) = 预算 44,544 MiB (~43.5 GiB)；
    4) A 卡旧队列日志 /tmp/ndos-da-adb-resume.log 非 OOM 失败后仍有子进程 -> UI 与 ops/status.json 同步显示“收尾中，暂停新派发”。
    """
    from agw import smi

    # 1) 验证 _META_PY 经 zlib+base64 解压后无语法错误，且长度受控
    import base64
    import zlib

    decoded_meta = zlib.decompress(base64.b64decode(smi._META_Z)).decode("utf-8")
    compile(decoded_meta, "<agw_meta_py>", "exec")
    assert "zlib.decompress" in smi.SMI_COMMAND
    assert len(base64.b64encode(smi.SMI_COMMAND.encode("utf-8"))) < 8000

    # 2) 用真实的 python -c ... /实际路径/scripts/wave1_train.py ... --run-id <ID> 命令行与宿主机 PID 渲染采样输出
    entry_snippet = (
        "import runpy,sys; from pathlib import Path; import torch; "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    train_cmdline = (
        f"2456 /opt/conda/bin/python -c {entry_snippet!r} "
        "/tmp/ndos-p2-newcard/scripts/wave1_train.py --stage variant --dataset banking --ratio 75 --seed 41 "
        "--method DA-ADB --run-id P3w1-banking-75-41-DA-ADB"
    )
    queue_cmdline = "1102 /opt/conda/bin/python /tmp/ndos-p2-newcard/scripts/wave1_queue.py --gpu " + UUID_A
    # 模拟 nvidia-smi 返回宿主机 PID（host_pid=184532 占 20173 MiB），own_pids 同时含容器 PID 2456 与宿主机 PID 184532
    raw = smi.render(
        [{"index": 0, "uuid": UUID_A, "model": "NVIDIA A800-SXM4-80GB", "total": 81920, "free": 24371, "used": 57549}],
        apps=[
            (UUID_A, 184532, 20173),  # 自身训练进程（宿主机 PID）
            (UUID_A, 900001, 18000),  # 外部用户进程 1
            (UUID_A, 900002, 19376),  # 外部用户进程 2
        ],
        work_lines=[queue_cmdline, train_cmdline],
        meta_info={
            "budget_limit_gib": None,
            "own_pids": [2456, 184532],
            "active": [{"id": "P3w1-banking-75-41-DA-ADB", "method": "DA-ADB", "est": 0, "gpu": UUID_A}],
            "hashes": {},
            "worker_kind": "queue",
            "worker_id": None,
            "worker_pids": [1102],
            "worker_cmdline": queue_cmdline,
            "worker_log": "/tmp/ndos-da-adb-resume.log",
            "train_pids": [2456],
            "queue_halt_reason": "非 OOM 失败：P3w1-banking-25-40-MOGB (Process exit 1)",
        },
    )
    sample = smi.parse(raw, sampled_at=1000.0)
    assert sample.ok is True
    assert sample.gpus[0].free_mib == 24371
    assert sample.gpus[0].ours_used_mib == 20173   # 正确归属宿主机 PID 显存！
    assert sample.gpus[0].procs == 2              # 不再把自身训练进程误算成外部进程！
    assert sample.worker_log == "/tmp/ndos-da-adb-resume.log"
    assert sample.queue_dispatching is False
    assert sample.in_flight_jobs[0]["id"] == "P3w1-banking-75-41-DA-ADB"

    # 3) 放入控制器对照分片清单、ops/status.json 与 UI 渲染
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    shard_raw = _build_real_shard_raw(manifest)
    completed_322 = _snapshot_322_completed_jobs(manifest)
    repo = _make_fake_repo(tmp_path, real_v2)

    clk = FakeClock()
    cfg = Config(task="vram_own", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = False

    card_a = SimCard(
        UUID_A, free_mib=24371, ours_used_mib=20173,
        procs=[(900001, 18000), (900002, 19376)],
    )
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.instance_card[INST_A] = UUID_A
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed_322)
    samp.shards_raw = shard_raw
    samp.running_queues[INST_A] = f"{queue_cmdline}\n{train_cmdline}"
    samp.worker_logs[INST_A] = "/tmp/ndos-da-adb-resume.log"
    samp.queue_halt_reasons[INST_A] = "非 OOM 失败：P3w1-banking-25-40-MOGB (Process exit 1)"

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    ca = st["cards"]["A"]
    assert ca["free_mib"] == 24371
    assert ca["ours_used_mib"] == 20173
    assert ca["budget_mib"] == 24371 + 20173  # 44,544 MiB = 43.5 GiB！
    assert ca["container_state"] == "收尾中，暂停新派发"
    assert ca["queue_dispatching"] is False
    assert ca["worker_log"] == "/tmp/ndos-da-adb-resume.log"
    assert ca["running_methods"] == ["DA-ADB"]
    assert ca["in_flight_jobs"][0]["id"] == "P3w1-banking-75-41-DA-ADB"
    assert ca["in_flight_jobs"][0]["shard"] == "A"
    assert ca["in_flight_jobs"][0]["in_shard"] is True
    assert ca["in_flight_jobs"][0]["estimate_bytes"] > 0  # 从本波清单自动补齐估值

    ui_txt = render_text(ctrl.snapshot(), width=260)
    assert "44544 MiB (43.5 GiB)" in ui_txt
    assert "20173 MiB" in ui_txt
    assert "收尾中，暂停新派发" in ui_txt
    assert "P3w1-banking-75-41-DA-ADB" in ui_txt
    assert "/tmp/ndos-da-adb-resume.log" in ui_txt
    ctrl.shutdown()


def test_cross_shard_failure_does_not_bleed_to_b_and_held_run_ids_respected(tmp_path):
    """验收：A 卡的历史失败（且在契约 held_run_ids 中隔离）绝不串染 B 卡，也不把新切换的 A 分片 worker 误判为停派发。"""
    from agw import smi

    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    shard_raw = _build_real_shard_raw(manifest)
    completed_322 = _snapshot_322_completed_jobs(manifest)
    repo = _make_fake_repo(tmp_path, real_v2)

    clk = FakeClock()
    cfg = Config(task="no_bleed", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = False

    card_a = SimCard(UUID_A, free_mib=20908, ours_used_mib=17948, procs=[(1, 20000)])
    card_b = SimCard(UUID_B, free_mib=19889, ours_used_mib=2218, procs=[(2, 30000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.extend([
        RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"),
        RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"),
    ])
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed_322)
    samp.shards_raw = shard_raw
    samp.running_queues[INST_A] = "python scripts/wave1_shard_a.py\npython -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-oos-50-40-DA-ADB --method DA-ADB"
    samp.running_queues[INST_B] = "python scripts/wave1_shard.py --worker B\npython -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-banking-75-42-ADB --method ADB"
    samp.worker_logs[INST_A] = "/tmp/ndos-shard-a-handoff.log"
    samp.worker_logs[INST_B] = "/tmp/ndos-shard-b-adb.log"

    # 模拟两张卡磁盘上都存在 A 分片的旧 failure.json（P3w1-oos-50-43-DA-ADB），但两个新 worker 日志均无失败
    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    for iname in (INST_A, INST_B):
        ctrl.samples[iname].disk_failed_non_oom = [
            {"id": "P3w1-oos-50-43-DA-ADB", "reason": "Process exit 1 (see console.log)", "mtime": clk() - 600}
        ]
    ctrl._evaluate(clk())
    ctrl.next_ops_status = 0
    ctrl._refresh_ops(clk())

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st["cards"]["A"]["queue_dispatching"] is True
    assert st["cards"]["A"]["queue_halt_reason"] is None
    assert st["cards"]["A"]["container_state"] == "训练运行中"
    assert st["cards"]["A"]["held_run_ids"] == ["P3w1-oos-50-43-DA-ADB"]
    assert st["cards"]["B"]["queue_dispatching"] is True
    assert st["cards"]["B"]["queue_halt_reason"] is None
    assert st["cards"]["B"]["container_state"] == "训练运行中"
    ctrl.shutdown()


def test_shard_a_handoff_waiting_for_lock_then_switches_when_new_worker_starts(tmp_path):
    """验收：读取 monitor_contract.json 的 runtime.shard_launchers.A：
    1) 旧队列 wave1_queue.py 仍在收尾且 run-training-shard-a.sh 等待释放锁、wave1_shard_a.py 尚未启动 ->
       UI 与 ops/status.json 均显示“等待交接”，日志为 /tmp/ndos-shard-a-handoff.log，绝不重复启动；
    2) 旧队列退出并看到新 worker（wave1_shard_a.py）启动后 -> 立即切换出“等待交接”，转为正常“排队/等待显存”或“训练运行中”。
    """
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    assert real_v2["runtime"]["shard_launchers"]["A"]["worker_script_name"] == "wave1_shard_a.py"
    assert real_v2["runtime"]["shard_launchers"]["A"]["log_path"] == "/tmp/ndos-shard-a-handoff.log"
    shard_raw = _build_real_shard_raw(manifest)
    completed_322 = _snapshot_322_completed_jobs(manifest)
    repo = _make_fake_repo(tmp_path, real_v2)

    clk = FakeClock()
    cfg = Config(task="handoff_a", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = True

    card_a = SimCard(UUID_A, free_mib=26000, ours_used_mib=18000, procs=[(1, 20000)])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.instance_card[INST_A] = UUID_A
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed_322)
    samp.shards_raw = shard_raw

    # 阶段 1：旧队列 wave1_queue.py 仍在收尾 + run-training-shard-a.sh 等锁，wave1_shard_a.py 尚未启动
    samp.running_queues[INST_A] = (
        "1102 python scripts/wave1_queue.py\n"
        "2456 python -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-oos-50-40-DA-ADB --method DA-ADB\n"
        "3900 bash /stu26-1085/ndos-p3-fast-resume/wave1-109/run-training-shard-a.sh --existing"
    )
    samp.worker_logs[INST_A] = "/tmp/ndos-shard-a-handoff.log"

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()
    assert len(samp.launch_calls) == 0  # 训练端已安排接续，绝不重复启动

    st1 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    ca1 = st1["cards"]["A"]
    assert ca1["container_state"] == "等待交接"
    assert ca1["handoff_waiting"] is True
    assert ca1["new_worker_alive"] is False
    assert ca1["worker_log"] == "/tmp/ndos-shard-a-handoff.log"
    assert ca1["queue_dispatching"] is False
    assert ca1["in_flight_jobs"][0]["id"] == "P3w1-oos-50-40-DA-ADB"
    ui1 = render_text(ctrl.snapshot(), width=260)
    assert "等待交接" in ui1
    assert "/tmp/ndos-shard-a-handoff.log" in ui1
    assert "wave1_shard_a.py" in ui1

    # 阶段 2：旧队列释放锁退出，新 worker wave1_shard_a.py 启动（暂无子进程 -> 排队/等待显存）
    samp.running_queues[INST_A] = "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A
    clk.advance(10)
    ctrl.next_ops_status = 0
    ctrl.tick()
    st2 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    ca2 = st2["cards"]["A"]
    assert ca2["handoff_waiting"] is False
    assert ca2["new_worker_alive"] is True
    assert ca2["container_state"] in ("队列存活，当前无训练，待派发", "队列存活，当前无训练，等显存")
    assert ca2["queue_dispatching"] is True
    assert ca2["worker_log"] == "/tmp/ndos-shard-a-handoff.log"

    # 阶段 3：新 worker 派发训练子进程 -> 切换为“训练运行中”
    samp.running_queues[INST_A] = (
        "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A + "\n"
        "4205 python -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-oos-50-41-DA-ADB --method DA-ADB"
    )
    clk.advance(10)
    ctrl.next_ops_status = 0
    ctrl.tick()
    st3 = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    ca3 = st3["cards"]["A"]
    assert ca3["handoff_waiting"] is False
    assert ca3["new_worker_alive"] is True
    assert ca3["container_state"] == "训练运行中"
    assert ca3["queue_dispatching"] is True
    assert len(samp.launch_calls) == 0
    ctrl.shutdown()


def test_shard_a_5h_mogb_shield_isolated_from_b_and_releases_when_fit(tmp_path):
    """MOGB 所在分片 A 专属 5 小时护航：
    1) ShieldCfg.for_target 对分片 A 应用 5h(18000s) / 2G 缓冲 / 1G 分块，分片 B 保持默认 30m；
    2) shield.py v2 守护脚本语法有效、支持 host_pid 与热更新配置；
    3) 双卡分片模式下，B 卡达标(winner)或运行 ADB 训练(standing_running)绝不误停 A 卡护航；
    4) 当 A 卡预计可用显存达到 MOGB 门槛(≥ 44342 MiB)时，自动释放 A 卡护航并复核放行。
    """
    from agw import shield as sh
    from agw.config import load as load_cfg

    # 1) 验证线上 config.yaml 可正常解析，且 ShieldCfg.for_target 支持分片 A 专属覆写（不强依赖线上开关状态）
    prod_cfg = load_cfg(str(Path(__file__).resolve().parents[1] / "config.yaml"))
    assert prod_cfg.mogb_large_hunt.low_peak_start == "00:00"
    from agw.config import ShieldCfg
    test_shield = ShieldCfg(
        enabled=True,
        max_hold_s=1800,
        headroom_mib=4096,
        shard_overrides={"A": {"enabled": True, "max_hold_s": 18000, "headroom_mib": 2048, "chunk_mib": 1024}},
    )
    sc_a = test_shield.for_target(shard_id="A", gpu_uuid=UUID_A, instance_name=INST_A)
    sc_b = test_shield.for_target(shard_id="B", gpu_uuid=UUID_B, instance_name=INST_B)
    assert sc_a.enabled is True and sc_a.max_hold_s == 18000
    assert sc_a.headroom_mib == 2048 and sc_a.chunk_mib == 1024
    assert sc_b.max_hold_s == 1800 and sc_b.headroom_mib == 4096

    # 2) 验证 shield.py v2 守护进程源码可编译且命令包含热配置写入与 v2 自升级检查
    compile(sh.DAEMON_SOURCE, "<agw_shield_daemon>", "exec")
    cmd_txt = sh.start_or_touch_command({"need_mib": 44342, "max_hold_s": 18000})
    assert "/tmp/agw-shield.cfg" in cmd_txt
    assert '"max_hold_s":18000' in cmd_txt
    assert f'"ver":[ ]*{sh.DAEMON_VER}' in cmd_txt

    # 3) 双卡实景：A 卡仅剩 MOGB 待跑(需 44342 MiB)，当前预计可用 35381 MiB，先锁住；
    #    同时 B 卡先后处于「达标待跑 ADB(winner)」与「正在运行 ADB(standing_running)」两种状态，A 卡护航不得被误停！
    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    shard_raw = _build_real_shard_raw(manifest)
    completed = _snapshot_322_completed_jobs(manifest)
    # 把分片 A 除 MOGB 外的其他任务标为已完成，确保队首与唯一待跑为 MOGB（估值约 40246 MiB + 4 GiB = 44342 MiB）
    a_ids = set(shard_raw["shards"]["A"]["run_ids"])
    # 真实测峰：MOGB 首场峰值 34.18 GiB -> 普通场估值 ~40246 MiB，启动需 ~44342 MiB
    completed["P3w1-banking-75-40-MOGB"]["peak"] = int(34.18 * GIB)
    for j in manifest:
        if j.id in a_ids and j.method != "MOGB":
            completed[j.id] = {
                "stage": "P3w1", "dataset": "banking", "ratio": 75, "seed": 40,
                "method": j.method, "peak": int(1.67 * GIB),
            }
    repo = _make_fake_repo(tmp_path, real_v2)

    clk = FakeClock()
    cfg = Config(task="mogb_5h_shield", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = True
    cfg.shield.enabled = True
    cfg.shield.trigger_free_mib = 16384
    cfg.shield.max_ext_procs = 20
    cfg.shield.max_hold_s = 1800
    cfg.shield.headroom_mib = 4096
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
        }
    }

    card_a = SimCard(UUID_A, free_mib=35381, procs=[(11, 10000), (12, 10000), (13, 10000), (14, 16539)])
    card_b = SimCard(UUID_B, free_mib=30032, procs=[(21, 10000), (22, 10000)])  # B 卡达标 (winner!)
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card_a, card_b])
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.requests.append(RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"))
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed)
    samp.shards_raw = shard_raw
    samp.running_queues[INST_A] = "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A
    samp.running_queues[INST_B] = "5100 python /tmp/ndos-p2-newcard/scripts/wave1_shard.py --worker B"

    # 拦截 shield_touch 与 shield_stop，精确记录命令参数与调用目标
    shield_events: list[tuple[str, str, str]] = []
    orig_run = samp.run

    def spy_run(p, cmd, timeout_s=20):
        if "shield_touch" in cmd:
            shield_events.append((p.name, "touch", cmd))
            if p.name == INST_A:
                samp.active_shields[INST_A] = 31134
            return 0, "__SHIELD_STARTED__"
        if "shield_stop" in cmd:
            shield_events.append((p.name, "stop", cmd))
            samp.active_shields.pop(p.name, None)
            return 0, "__SHIELD_STOPPED__"
        return orig_run(p, cmd, timeout_s)

    samp.run = spy_run  # type: ignore[method-assign]

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()

    # B 卡作为 winner 达标时，绝不能触发 INST_A 的 shield_stop，且 INST_A 收到 5h(18000s) 护航续租
    a_touches = [c for nm, act, c in shield_events if nm == INST_A and act == "touch"]
    a_stops = [c for nm, act, c in shield_events if nm == INST_A and act == "stop"]
    assert len(a_touches) == 1
    assert '"max_hold_s":18000' in a_touches[0]
    assert '"headroom_mib":2048' in a_touches[0]
    assert '"chunk_mib":1024' in a_touches[0]
    assert len(a_stops) == 0, f"B 卡达标不应停掉 A 卡护航，实际 stop={a_stops}"
    assert samp.active_shields.get(INST_A) == 31134

    # B 卡开跑 ADB（standing_running = [INST_B]），再次 tick 30s 后，A 卡护航仍继续保持不被停掉！
    samp.running_queues[INST_B] = (
        "5100 python /tmp/ndos-p2-newcard/scripts/wave1_shard.py --worker B\n"
        "5201 python -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-banking-75-42-ADB --method ADB"
    )
    card_b.free_mib = 19889
    clk.advance(30)
    ctrl.tick()
    a_touches2 = [c for nm, act, c in shield_events if nm == INST_A and act == "touch"]
    a_stops2 = [c for nm, act, c in shield_events if nm == INST_A and act == "stop"]
    assert len(a_touches2) == 2
    assert len(a_stops2) == 0, "B 卡运行 ADB 不应误停 A 卡护航"
    assert samp.active_shields.get(INST_A) == 31134

    # 4) 当 A 卡外部任务退出、总可用显存凑够 MOGB 门槛（45000 >= 44342 MiB），
    #    控制器立刻释放 A 卡护航并复核 nvidia-smi，放行 MOGB！
    card_a.free_mib = 45000
    clk.advance(10)
    ctrl.tick()
    a_stops3 = [c for nm, act, c in shield_events if nm == INST_A and act == "stop"]
    assert len(a_stops3) == 1, "A 卡凑够 MOGB 显存后必须自动释放护航交棒给训练"
    assert samp.active_shields.get(INST_A, 0) == 0
    ctrl.shutdown()


def test_display_and_status_export_four_requirements(tmp_path):
    """验收监控展示与状态导出全部 4 项要求（保留原准入与申请策略）：
    1) 每卡同显「最近完成的 run」「当前训练 run 和 PID」「下一候选 run」「等待原因」；
       A 卡已完成 P3w1-banking-25-40-MOGB，下一候选 P3w1-banking-25-41-MOGB，UI 与 status.json 一眼可见；
    2) 分开展示 worker 存活 / 训练子进程活跃 / 暂停派发；worker 存活无训练且等显存显示「队列存活，当前无训练，等显存」；
       平台 CPU 配额满（2/2）单列为「新申请受限」；
    3) 等待原因齐显预算下限、候选任务所需空闲、实测空闲与预算：
       A 卡 MOGB 显示「实测空闲 249 MiB，本场需 44,342 MiB」；
       B 卡 ADB 显示「本场需 6,058 MiB，另需满足预算 ≥26,624 MiB」；
    4) 分列实测空闲、护航实占、释放后预计可用与三类时间（显存/进程/回执）；
       护航释放并重采后才显示「可启动」；采样过期或证据不一致显示「待复核」。
    """
    from agw.models import GpuReading
    from agw.rules import NdosProfile

    manifest = load_manifest(str(REAL_MANIFEST_PATH))
    real_v2 = _v2_contract_fixture()
    shard_raw = _build_real_shard_raw(manifest)
    completed = _snapshot_322_completed_jobs(manifest)

    # 设定精确峰值与完成顺序：
    # - MOGB 首场 peak 使普通场估值 = 40246 MiB（need = 44342 MiB）
    # - ADB 首场 peak 使普通场估值 = 1962 MiB（need = 6058 MiB）
    # - 分片 A 中除 MOGB 外均已完成，且 P3w1-banking-25-40-MOGB 为最新完成的去重回执 -> 下一候选必为 P3w1-banking-25-41-MOGB！
    mogb_peak = 36696000000  # ceil(1.15 * peak) / 1 MiB = 40246 MiB -> +4096 = 44342 MiB
    adb_peak = 1788500000    # ceil(1.15 * peak) / 1 MiB = 1962 MiB  -> +4096 = 6058 MiB
    completed["P3w1-banking-75-40-MOGB"]["peak"] = mogb_peak
    completed["P3w1-banking-75-40-MOGB"]["completed_at"] = 1796000000.0
    completed["P3w1-banking-75-40-ADB"]["peak"] = adb_peak
    completed["P3w1-banking-75-40-ADB"]["completed_at"] = 1796001000.0

    a_ids = set(shard_raw["shards"]["A"]["run_ids"])
    # 将分片 A 非 MOGB 任务及 banking-25-40-MOGB 之外更早的 MOGB 标为已完成（使 P3w1-banking-25-40-MOGB 最新完成，P3w1-banking-25-41-MOGB 排第一）
    for j in manifest:
        if j.id in a_ids:
            if j.method != "MOGB":
                completed[j.id] = {
                    "stage": "P3w1", "dataset": j.case[0], "ratio": j.case[1], "seed": j.case[2],
                    "method": j.method, "completed_at": 1796000500.0,
                }
            elif j.id == "P3w1-banking-25-40-MOGB":
                completed[j.id] = {
                    "stage": "P3w1", "dataset": "banking", "ratio": 25, "seed": 40,
                    "method": "MOGB", "completed_at": 1796090000.0,  # 最新完成的回执！
                }
            elif j.id != "P3w1-banking-25-41-MOGB" and j.case < ("banking", 25, 41, "MOGB"):
                completed[j.id] = {
                    "stage": "P3w1", "dataset": j.case[0], "ratio": j.case[1], "seed": j.case[2],
                    "method": "MOGB", "completed_at": 1796000800.0,
                }

    repo = _make_fake_repo(tmp_path, real_v2)
    clk = FakeClock(1796093800.0)
    cfg = Config(task="disp4", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.sync.enabled = True
    cfg.sync.repo_dir = str(repo)
    cfg.sync.auto_export_manifest = False
    cfg.sync.check_container_drift = False
    cfg.peaks.manifest = str(REAL_MANIFEST_PATH)
    cfg.resume.enabled = False
    cfg.shield.enabled = False

    # A 卡：总可用 35381 = 实测空闲 249 + 护航实占 35132；B 卡：实测空闲 15535（无护航）
    # 平台 CPU 配额满（2/2）
    card_a = SimCard(UUID_A, free_mib=35381, procs=[(11, 10000), (12, 10000), (13, 10000), (14, 16539)])
    card_b = SimCard(UUID_B, free_mib=15535, procs=[(21 + i, 8000) for i in range(8)])
    plat = SimPlatform(
        clk,
        precheck_level="quota_only",
        cards=[card_a, card_b],
        quotas={"CPU": (2.0, 2.0), "GPU": (0.06, 2.0)},
    )
    plat.requests.append(RequestInfo("wp-a", INST_A, "RUNNING", ReqState.ALLOCATED, "wp-a"))
    plat.requests.append(RequestInfo("wp-b", INST_B, "RUNNING", ReqState.ALLOCATED, "wp-b"))
    plat.instance_card[INST_A] = UUID_A
    plat.instance_card[INST_B] = UUID_B
    samp = SimSampler(plat, clk)
    samp.completed_jobs = dict(completed)
    samp.shards_raw = shard_raw
    samp.active_shields[INST_A] = 35132  # raw_free = 35381 - 35132 = 249 MiB!
    samp.running_queues[INST_A] = "4100 python /tmp/ndos-p2-newcard/scripts/wave1_shard_a.py --gpu " + UUID_A
    samp.running_queues[INST_B] = "5100 python /tmp/ndos-p2-newcard/scripts/wave1_shard.py --worker B"
    samp.worker_logs[INST_A] = "/tmp/ndos-shard-a-handoff.log"
    samp.worker_logs[INST_B] = "/tmp/ndos-shard-b-adb.log"

    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk)
    ctrl.startup()
    ctrl.tick()

    st = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    ca = st["cards"]["A"]
    cb = st["cards"]["B"]

    # 验收 1：最近完成 vs 下一候选一眼可见
    assert ca["last_completed_run_id"] == "P3w1-banking-25-40-MOGB"
    assert ca["next_candidate_run_id"] == "P3w1-banking-25-41-MOGB"
    assert cb["last_completed_run_id"] == "P3w1-banking-75-40-ADB"
    assert cb["next_candidate_run_id"] is not None and cb["next_candidate_run_id"].endswith("-ADB")

    # 验收 2：worker 存活 / 训练子进程活跃 / 暂停派发分开展示；无训练等显存明确显示「队列存活，当前无训练，等显存」；CPU 满单列「新申请受限」
    assert ca["worker_alive"] is True and ca["train_active"] is False and ca["dispatch_paused"] is False
    assert ca["container_state"] == "队列存活，当前无训练，等显存"
    assert cb["container_state"] == "队列存活，当前无训练，等显存"
    assert st["monitor_apply"]["new_apply_restricted"] is True
    assert "新申请受限" in st["monitor_apply"]["new_apply_status"]

    # 验收 3：等待原因齐显四数并命中精确验收句式
    assert ca["raw_free_mib"] == 249
    assert ca["shield_mib"] == 35132
    assert ca["projected_free_mib"] == 35381
    assert ca["job_need_mib"] == 44342
    assert ca["budget_floor_mib"] == 26624
    assert "实测空闲 249 MiB，本场需 44,342 MiB" in ca["wait_reason"]
    assert "≥26,624 MiB" in ca["wait_reason"]
    assert "预算 B = 35381 MiB" in ca["wait_reason"]

    assert cb["raw_free_mib"] == 15535
    assert cb["job_need_mib"] == 6058
    assert "本场需 6,058 MiB，另需满足预算 ≥26,624 MiB" in cb["wait_reason"]
    assert "实测空闲 15,535 MiB" in cb["wait_reason"]
    assert "预算 B = 15535 MiB" in cb["wait_reason"]

    # 验收 4a：三类时间戳独立导出
    assert ca["vram_sampled_at"] is not None
    assert ca["proc_sampled_at"] is not None
    assert ca["receipt_read_at"] is not None
    assert st["receipt_read_at"] is not None

    # 校验终端 UI 文本同屏呈现上述全部关键信息
    ui_txt = render_text(ctrl.snapshot(), width=420)
    assert "P3w1-banking-25-40-MOGB" in ui_txt
    assert "P3w1-banking-25-41-MOGB" in ui_txt
    assert "实测空闲 249 MiB，本场需 44,342 MiB" in ui_txt
    assert "本场需 6,058 MiB，另需满足预算 ≥26,624 MiB" in ui_txt
    assert "队列存活，当前无训练，等显存" in ui_txt
    assert "新申请受限" in ui_txt
    assert "护航实占: 35132 MiB" in ui_txt
    assert "释放后预计 35381 MiB" in ui_txt
    assert "显存:" in ui_txt and "进程:" in ui_txt and "回执:" in ui_txt

    # 验收 1b：有训练子进程时，当前训练 run 与 PID 同显
    samp.running_queues[INST_B] = (
        "5100 python /tmp/ndos-p2-newcard/scripts/wave1_shard.py --worker B\n"
        "7321 python -c x /tmp/ndos-p2-newcard/scripts/wave1_train.py --run-id P3w1-banking-75-41-ADB --method ADB"
    )
    clk.advance(10)
    ctrl.next_ops_status = 0
    ctrl.tick()
    st_pid = json.loads((tmp_path / "ops" / "status.json").read_text(encoding="utf-8"))
    assert st_pid["cards"]["B"]["train_active"] is True
    assert 7321 in st_pid["cards"]["B"]["train_pids"]
    assert st_pid["cards"]["B"]["current_training_runs"][0]["id"] == "P3w1-banking-75-41-ADB"
    assert st_pid["cards"]["B"]["current_training_runs"][0]["pid"] == 7321
    ui_pid = render_text(ctrl.snapshot(), width=320)
    assert "P3w1-banking-75-41-ADB" in ui_pid and "PID=7321" in ui_pid

    # 验收 4b：护航尚未释放前（即使预计可用 >= 44342），绝不显示“可启动”；释放并重新采样后才显示“可启动”
    prof = NdosProfile()
    r_pre_rel = GpuReading(
        "容器 nvidia-smi", clk(), uuid=UUID_A, model="A800", total_mib=81920,
        free_mib=4000, used_mib=77920, shield_mib=41000, procs=2, procs_used_mib=77920, procs_trusted=True,
    )
    v_pre_rel = prof.evaluate(r_pre_rel, ctrl.peaks, max_age_s=60, now=clk(), include_shield=True, allowed_ids=a_ids, shard_id="A")
    assert v_pre_rel.ok is True and v_pre_rel.shield_pending_release is True
    # 注入到快照中确认 UI 与 status 不显示“可启动”，而显示“待释放护航并复核”
    ctrl.cards[UUID_A].reading = r_pre_rel
    ctrl.cards[UUID_A].verdict = v_pre_rel
    ui_pre = render_text(ctrl.snapshot(), width=320)
    assert "待释放护航并复核" in ui_pre
    assert "可启动（显存达标）" not in ui_pre

    # 释放护航并重新采样（shield_mib == 0，实测空闲 45000）-> 此时才显示“可启动”
    r_post_rel = GpuReading(
        "容器 nvidia-smi", clk(), uuid=UUID_A, model="A800", total_mib=81920,
        free_mib=45000, used_mib=36920, shield_mib=0, procs=2, procs_used_mib=36920, procs_trusted=True,
    )
    v_post_rel = prof.evaluate(r_post_rel, ctrl.peaks, max_age_s=60, now=clk(), include_shield=False, allowed_ids=a_ids, shard_id="A")
    assert v_post_rel.ok is True and v_post_rel.shield_pending_release is False
    ctrl.cards[UUID_A].reading = r_post_rel
    ctrl.cards[UUID_A].verdict = v_post_rel
    ui_post = render_text(ctrl.snapshot(), width=320)
    assert "可启动" in ui_post

    # 验收 4c：进程采样过期或证据不一致 -> 显示「待复核」
    r_stale_proc = GpuReading(
        "容器 nvidia-smi", clk(), uuid=UUID_A, model="A800", total_mib=81920,
        free_mib=45000, used_mib=36920, procs=2, procs_used_mib=36920, procs_trusted=True,
        vram_sampled_at=clk(), proc_sampled_at=clk() - 300,
    )
    v_stale_proc = prof.evaluate(r_stale_proc, ctrl.peaks, max_age_s=60, now=clk(), allowed_ids=a_ids, shard_id="A")
    assert v_stale_proc.ok is None and v_stale_proc.review_required is True and "待复核" in v_stale_proc.reason

    r_incons = GpuReading(
        "容器 nvidia-smi", clk(), uuid=UUID_A, model="A800", total_mib=81920,
        free_mib=50000, used_mib=50000, procs=2, procs_used_mib=50000, procs_trusted=True,
    )
    v_incons = prof.evaluate(r_incons, ctrl.peaks, max_age_s=60, now=clk(), allowed_ids=a_ids, shard_id="A")
    assert v_incons.ok is None and v_incons.review_required is True and "待复核" in v_incons.reason

    r_shield_incons = GpuReading(
        "容器 nvidia-smi", clk(), uuid=UUID_A, model="A800", total_mib=81920,
        free_mib=60000, used_mib=10000, shield_mib=30000, procs=1, procs_used_mib=10000, procs_trusted=True,
    )
    v_sh_incons = prof.evaluate(r_shield_incons, ctrl.peaks, max_age_s=60, now=clk(), allowed_ids=a_ids, shard_id="A")
    assert v_sh_incons.ok is None and v_sh_incons.review_required is True and "待复核" in v_sh_incons.reason
    ctrl.shutdown()




