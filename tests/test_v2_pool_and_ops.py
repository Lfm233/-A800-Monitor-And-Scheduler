"""AGW v2 改进方案 8 项必测模拟验收用例。

覆盖：
1. 四条派发规则（A 优先、A 放不下给 B、两卡都能放给 A、两卡都放不下小任务补位或等待）
2. 两个 worker 同时原子认领同一任务（O_EXCL），严格仅 1 个成功
3. 卡 A 心跳过期（>60s）时，卡 B 按“A 放不下”接管未认领任务，且不重复认领 A 已认领的任务
4. Worker 被 kill 后超过 10 分钟自动回收归档 runs/failed/、retry_count + 1；超 2 次（含 OOM）停派发并报 critical
5. 两实例分到同一物理卡 GPU UUID 时视为单卡，仅卡 A 派发
6. 换卡与释放限频：30 分钟无卡可放才换卡、每小时最多 3 次、每天最多 20 次、45 分钟空闲释放、训练中绝不释放
7. 启动前校验（manifest/worker/BERT SHA、冻结 commit、镜像名）与 done/ 一致性校验失败 -> 拒启动、停派发、critical 告警；info 告警不停派发
8. ops/status.json 完成数与 done/ 逐项一致、ETA 正确；ops-status 分支推送拦截 main/master 并成功推至独立 ops-status 分支
"""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest

from agw.config import Config
from agw.controller import Controller
from agw.models import GIB, ReqState, RequestInfo
from agw.ops_sync import OpsBranchPublisher, build_ops_status, write_ops_status
from agw.peaks import to_status
from agw.platform.sim import SimCard, SimPlatform, SimSampler
from agw.scenarios import FakeClock
from agw.pool import (
    CardHeartbeat,
    ClaimRecord,
    PoolAlert,
    PreflightActual,
    PreflightExpected,
    SharedTaskPool,
    make_run_key,
    verify_worker_preflight,
)
from agw.state import StateStore


def _write_manifest(pool: SharedTaskPool, jobs: list[dict], git_commit: str = "c47c3d7", config_sha: str = "cfg-aaa") -> str:
    payload = {
        "schema_version": 2,
        "frozen_tag": "ndos-v2-frozen",
        "git_commit": git_commit,
        "config_sha256": config_sha,
        "jobs": jobs,
    }
    pool.manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return pool.manifest_sha256() or ""


def test_v2_1_dispatch_four_rules(tmp_path):
    """验收 1：A 能放下 -> A；A 放不下 B 能放下 -> B；两张都能放下 -> A；都放不下 -> 小任务补位或等待。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    _write_manifest(pool, [
        # 优先级 1：大任务 30 GiB（需要预算 >= 34 GiB 且空闲 >= 34 GiB）
        {"id": "j-big", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 1, "estimate_bytes": 30 * GIB},
        # 优先级 2：中任务 22 GiB（需要预算 >= 26 GiB 且空闲 >= 26 GiB）
        {"id": "j-mid", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 2, "estimate_bytes": 22 * GIB},
        # 优先级 3：小任务 12 GiB（预算 >= 26 GiB，空闲 >= 16 GiB）
        {"id": "j-small", "method": "SLMM", "dataset": "banking", "ratio": 25, "seed": 40, "priority": 3, "estimate_bytes": 12 * GIB},
    ])

    # 场景 1.1：两张卡都能放下 j-big -> B 必须让给 A，由 A 认领
    hb_a = CardHeartbeat("A", "cid-a", "GPU-AAAA", budget_bytes=48 * GIB, free_bytes=48 * GIB, timestamp=clk())
    hb_b = CardHeartbeat("B", "cid-b", "GPU-BBBB", budget_bytes=48 * GIB, free_bytes=48 * GIB, timestamp=clk())
    pool.write_heartbeat(hb_a)
    pool.write_heartbeat(hb_b)
    # B 扫描时 A 能放下所有任务 -> B 全部让给 A
    assert pool.select_and_claim("B", hb_b, pid=2001) is None
    res_a = pool.select_and_claim("A", hb_a, pid=1001)
    assert res_a is not None and res_a[0].job_id == "j-big" and res_a[1].card == "A"

    # 场景 1.2：A 正在跑 j-big（已占 30 GiB，剩余 18 GiB 放不下 j-mid 22 GiB），B 有 48 GiB 能放下 j-mid -> 由 B 认领
    hb_a.running = [{"run_key": res_a[0].run_key, "job_id": "j-big", "pilot": False, "estimate_bytes": 30 * GIB}]
    hb_a.free_bytes = 18 * GIB
    hb_a.timestamp = clk()
    pool.write_heartbeat(hb_a)
    res_b = pool.select_and_claim("B", hb_b, pid=2002)
    assert res_b is not None and res_b[0].job_id == "j-mid" and res_b[1].card == "B"

    # 场景 1.3：新增超大任务 j-huge (60 GiB, priority=1) 两张卡都放不下 -> 跳过并由 A/B 用小任务 j-small 补位
    _write_manifest(pool, [
        {"id": "j-big", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 1, "estimate_bytes": 30 * GIB},
        {"id": "j-mid", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 2, "estimate_bytes": 22 * GIB},
        {"id": "j-huge", "method": "MOGB", "dataset": "clinc", "ratio": 75, "seed": 40, "priority": 1, "estimate_bytes": 60 * GIB},
        {"id": "j-small", "method": "SLMM", "dataset": "banking", "ratio": 25, "seed": 40, "priority": 3, "estimate_bytes": 12 * GIB},
    ])
    res_backfill = pool.select_and_claim("A", hb_a, pid=1003)
    assert res_backfill is not None and res_backfill[0].job_id == "j-small"

    # 场景 1.4：仅剩 j-huge 两张卡都放不下 -> 返回 None，且 any_card_can_fit_any_pending == (False, 剩余数)
    assert pool.select_and_claim("A", hb_a, pid=1004) is None
    assert pool.select_and_claim("B", hb_b, pid=2004) is None
    can_fit, rem = pool.any_card_can_fit_any_pending([hb_a, hb_b])
    assert can_fit is False and rem == 4  # 3 running claims + 1 unclaimed huge, none done yet


def test_v2_2_concurrent_atomic_claim_only_one_wins(tmp_path):
    """验收 2：两个（多个）worker 同时用 O_EXCL 原子认领同一任务 -> 只有一个成功。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    rk = make_run_key("MOGB", "banking", 75, 40)
    barrier = threading.Barrier(6)
    winners: list[str] = []
    lock = threading.Lock()

    def _worker(idx: int):
        cl = ClaimRecord(
            run_key=rk, job_id="j-race", card="A" if idx % 2 == 0 else "B",
            container_id=f"cid-{idx}", gpu_uuid=f"GPU-{idx}", pid=3000 + idx,
            estimate_bytes=22 * GIB, started_at=clk(), heartbeat_at=clk(),
        )
        barrier.wait()
        if pool.try_claim_atomic(cl):
            with lock:
                winners.append(f"cid-{idx}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(winners) == 1
    claims = pool.list_claims()
    assert len(claims) == 1 and claims[0].container_id == winners[0]


def test_v2_3_stale_a_heartbeat_b_takes_over_without_duplicate_claim(tmp_path):
    """验收 3：卡 A 心跳过期（>60s）-> 卡 B 按‘A 放不下’接管未认领任务，且不重复认领 A 已认领任务。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    _write_manifest(pool, [
        {"id": "j-1", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 1, "estimate_bytes": 20 * GIB},
        {"id": "j-2", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 2, "estimate_bytes": 20 * GIB},
    ])
    hb_a = CardHeartbeat("A", "cid-a", "GPU-AAAA", budget_bytes=60 * GIB, free_bytes=60 * GIB, timestamp=clk())
    hb_b = CardHeartbeat("B", "cid-b", "GPU-BBBB", budget_bytes=60 * GIB, free_bytes=60 * GIB, timestamp=clk())
    pool.write_heartbeat(hb_a)
    pool.write_heartbeat(hb_b)

    # A 认领 j-1
    r1 = pool.select_and_claim("A", hb_a, pid=1111)
    assert r1 is not None and r1[0].job_id == "j-1"

    # A 心跳仍新鲜（30s 内）时，B 看到 A 也能放下 j-2 -> B 让给 A
    clk.advance(30)
    hb_b.timestamp = clk()
    pool.write_heartbeat(hb_b)
    assert pool.select_and_claim("B", hb_b, pid=2222) is None

    # A 心跳超过 60s 未更新（总计 65s）-> B 按“A 放不下”认领 j-2，且绝不重复认领 j-1
    clk.advance(35)
    hb_b.timestamp = clk()
    pool.write_heartbeat(hb_b)
    r2 = pool.select_and_claim("B", hb_b, pid=2222)
    assert r2 is not None and r2[0].job_id == "j-2" and r2[1].card == "B"
    assert {c.job_id for c in pool.list_claims()} == {"j-1", "j-2"}


def test_v2_4_killed_worker_reaped_after_10m_and_halts_after_2_retries(tmp_path):
    """验收 4：worker 被 kill 超过 10 分钟自动回收至 runs/failed/、retry_count + 1；超 2 次（含 OOM）停派发并报 critical。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    _write_manifest(pool, [
        {"id": "j-fragile", "method": "DA-ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 1, "estimate_bytes": 20 * GIB},
    ])
    hb_a = CardHeartbeat("A", "cid-a", "GPU-AAAA", budget_bytes=48 * GIB, free_bytes=48 * GIB, timestamp=clk())
    pool.write_heartbeat(hb_a)

    # 第 1 次尝试：worker 被 kill，先验证 9 分钟时不误回收，过 10 分钟且进程已死后自动回收
    res1 = pool.select_and_claim("A", hb_a, pid=4001)
    assert res1 is not None
    rk = res1[0].run_key
    att1 = tmp_path / "attempt_1"
    att1.mkdir()
    (att1 / "train.log").write_text("killed mid-epoch\n", encoding="utf-8")
    cl_file = pool.claims_dir / f"{rk}.json"
    d = json.loads(cl_file.read_text(encoding="utf-8"))
    d["attempt_dir"] = str(att1)
    cl_file.write_text(json.dumps(d), encoding="utf-8")

    clk.advance(540)  # 9 分钟 < 600s
    reclaimed, alerts = pool.reap_stale_claims(lambda cid, pid: False)
    assert reclaimed == [] and alerts == []

    clk.advance(70)   # 累计 610s > 600s
    # 若进程仍存活也不误回收
    reclaimed_alive, _ = pool.reap_stale_claims(lambda cid, pid: True)
    assert reclaimed_alive == []

    # 进程已死 -> 归档 runs/failed/，删 claim，retry_count = 1
    reclaimed, alerts = pool.reap_stale_claims(lambda cid, pid: False)
    assert reclaimed == [rk] and alerts == []
    assert pool.get_retry_count(rk) == 1
    assert (pool.failed_dir / f"{rk}-try1" / "attempt" / "train.log").is_file()
    assert not cl_file.exists()

    # 模拟第 2 次失败来自 OOM（与失联共用同一个 2 次上限） -> retry_count = 2（还允许最后 1 次重跑）
    assert pool.increment_retry(rk, "CUDA OOM", kind="oom") == 2
    res2 = pool.select_and_claim("A", hb_a, pid=4002)
    assert res2 is not None

    # 第 3 次又失联超 10 分钟 -> retry_count = 3 > 2 -> 触发 critical 告警并停止派发该任务
    clk.advance(620)
    reclaimed2, alerts2 = pool.reap_stale_claims(lambda cid, pid: False)
    assert reclaimed2 == []
    assert len(alerts2) == 1 and alerts2[0].severity == "critical" and alerts2[0].code == "retry_exhausted"
    assert pool.select_and_claim("A", hb_a, pid=4003) is None


def test_v2_5_duplicate_gpu_uuid_treated_as_single_card(tmp_path):
    """验收 5：两个实例分到同一张物理卡（GPU UUID 相同）时视为单卡：只保留卡 A 派发，卡 B 返回 None。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    _write_manifest(pool, [
        {"id": "j-1", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 1, "estimate_bytes": 20 * GIB},
        {"id": "j-2", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 2, "estimate_bytes": 20 * GIB},
    ])
    same_uuid = "GPU-548931f5-05d0-d7c8-b652-0f1823907758"
    hb_a = CardHeartbeat("A", "cid-a", same_uuid, budget_bytes=20 * GIB, free_bytes=20 * GIB, timestamp=clk())
    hb_b = CardHeartbeat("B", "cid-b", same_uuid, budget_bytes=60 * GIB, free_bytes=60 * GIB, timestamp=clk())
    pool.write_heartbeat(hb_a)
    pool.write_heartbeat(hb_b)

    # 即使卡 A 读数低、卡 B 读数高，因物理卡 UUID 相同视为单卡，卡 B 不得派发
    assert pool.select_and_claim("B", hb_b, pid=5002) is None
    hb_a.budget_bytes = 60 * GIB
    hb_a.free_bytes = 60 * GIB
    pool.write_heartbeat(hb_a)
    res_a = pool.select_and_claim("A", hb_a, pid=5001)
    assert res_a is not None and res_a[1].card == "A"


def test_v2_6_swap_rate_limits_no_fit_wait_and_idle_release(tmp_path):
    """验收 6：30 分钟无卡可放才换卡、每小时最多 3 次、每天最多 20 次、45 分钟空闲释放、训练中绝不释放。"""
    clk = FakeClock()
    cfg = Config(task="v2rate", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.apply.enabled = True
    cfg.apply.max_active_slots = 1
    cfg.apply.on_bad_card = "swap"
    cfg.apply.max_swaps_per_window = 100
    cfg.apply.max_swaps_per_hour = 3
    cfg.apply.max_swaps_per_day = 20
    cfg.apply.no_fit_wait_s = 1800      # 30 分钟
    cfg.apply.idle_release_s = 2700     # 45 分钟
    cfg.apply.swap_cooldown_s = 60
    cfg.apply.swap_grace_s = 10
    cfg.apply.sticky_backoff = False
    cfg.apply.hold_distinct_bad_card = False
    cfg.shield.enabled = False
    cfg.resume.enabled = False

    cards = [SimCard(f"GPU-busy-{i:04d}-1111-1111-1111-111111111111", free_mib=10 * 1024, procs=[(1, 60000)]) for i in range(30)]
    plat = SimPlatform(clk, precheck_level="quota_only", cards=cards, auto_allocate_on_submit=True)
    samp = SimSampler(plat, clk)
    store = StateStore(cfg.state_dir, cfg.task)
    ctrl = Controller(cfg, plat, samp, store, clock=clk)
    ctrl.startup()

    # 1) 初始无实例 -> 立即创建第 1 个实例并采样
    ctrl.tick()
    assert plat.submit_count == 1
    clk.advance(5)
    ctrl.tick()
    assert ctrl.st.no_fit_since is not None

    # 2) 前 29 分钟均放不下 -> 不得换卡！
    clk.advance(1700)
    ctrl.tick()
    assert plat.release_count == 0

    # 3) 满 30 分钟（累计 > 1800s）-> 允许换卡；连续换 3 次后触发每小时 3 次上限，第 4 次被挡住
    clk.advance(120)
    ctrl.tick()
    assert plat.release_count == 1  # 第 1 次换卡

    for expected_rel in (2, 3):
        clk.advance(70)
        ctrl.tick()   # 提交新卡
        clk.advance(15)
        ctrl.tick()   # 采样并确认不达标
        clk.advance(70)
        ctrl.tick()   # 换卡
        assert plat.release_count == expected_rel

    # 再提交第 4 个实例，过冷却后应被每小时 3 次上限拦截（swap_rate 阻塞）
    clk.advance(70)
    ctrl.tick()
    clk.advance(15)
    ctrl.tick()
    clk.advance(120)
    ctrl.tick()
    assert plat.release_count == 3
    assert "swap_rate" in ctrl.blockers

    # 4) 验证每日 20 次上限：向 swap_timestamps 灌入过去 2..20 小时内的 20 条记录
    now = clk()
    ctrl.st.swap_timestamps = [now - 4000 - i * 3000 for i in range(20)]
    clk.advance(5)
    ctrl.tick()
    assert "swap_rate" in ctrl.blockers and "每日" in ctrl.blockers["swap_rate"]

    # 5) 验证 45 分钟空闲释放（2700s）：即使换卡配额已满，连续 45 分钟无运行任务且无可放下任务仍会释放归还平台
    cur_active = ctrl.st.active_requests()[0]
    clk.advance(2700)
    ctrl.tick()
    assert cur_active.closed is True and "空闲" in cur_active.close_reason

    # 6) 验证“正在跑训练的实例任何情况下都不自动释放”：
    ctrl.st.swap_timestamps = []
    ctrl.st.no_fit_since = None
    ctrl.st.last_swap_ts = None
    clk.advance(70)
    ctrl.tick()  # 刷新平台配额并创建新实例
    train_req = ctrl.st.active_requests()[0]
    samp.running_queues[train_req.name] = "python scripts/wave1_train.py --dataset banking"
    clk.advance(10)
    ctrl.tick()
    clk.advance(3600)  # 过 60 分钟 > 45 分钟
    ctrl.tick()
    assert train_req.closed is False
    ctrl.shutdown()


def test_v2_7_preflight_and_done_consistency_halt_dispatch(tmp_path):
    """验收 7：启动前校验（manifest/worker/BERT SHA、冻结 commit、镜像名）与 done/ 一致性失败 -> 拒启动、停派发、critical；info 不停派发。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    m_sha = _write_manifest(pool, [
        {"id": "j-1", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 40, "priority": 2, "pilot": True},
    ])

    exp = PreflightExpected(
        frozen_commit="c47c3d7",
        manifest_sha256=m_sha,
        bert_sha256="bert-sha-ok",
        expected_image="torch2.7.1_cuda12.6-t3055:v7",
        worker_sha256="worker-sha-ok",
    )
    ok_actual = PreflightActual("c47c3d7", m_sha, "bert-sha-ok", "torch2.7.1_cuda12.6-t3055:v7", "worker-sha-ok")
    assert verify_worker_preflight(exp, ok_actual) == []

    # manifest SHA 篡改 -> 拒绝启动 + critical 告警
    bad_manifest = PreflightActual("c47c3d7", "deadbeef", "bert-sha-ok", "torch2.7.1_cuda12.6-t3055:v7", "worker-sha-ok")
    a_m = verify_worker_preflight(exp, bad_manifest)
    assert len(a_m) == 1 and a_m[0].severity == "critical" and a_m[0].code == "manifest_sha_mismatch"

    # worker SHA / commit / BERT / image 漂移均拦截
    bad_all = PreflightActual("wrong", m_sha, "bad-bert", "wrong-img", "bad-worker")
    a_all = verify_worker_preflight(exp, bad_all)
    assert {a.code for a in a_all} == {"frozen_commit_mismatch", "bert_sha_mismatch", "image_mismatch", "worker_sha_mismatch"}
    assert all(a.severity == "critical" for a in a_all)

    # done/ 合并一致性：重复 run_key 与 git_commit 不一致 -> critical 告警
    rk = make_run_key("ADB", "banking", 75, 40)
    (pool.done_dir / f"{rk}.json").write_text(json.dumps({"run_key": rk, "git_commit": "c47c3d7", "config_sha256": "cfg1"}), encoding="utf-8")
    (pool.done_dir / f"{rk}_dup.json").write_text(json.dumps({"run_key": rk, "git_commit": "other999", "config_sha256": "cfg2"}), encoding="utf-8")
    c_alerts = pool.check_done_consistency(expected_git_commit="c47c3d7", expected_config_sha="cfg1")
    assert {a.code for a in c_alerts} == {"duplicate_done", "git_commit_drift", "config_sha_drift"}

    # 控制器告警分级验证：info 告警不停止派发；critical 告警设置 dispatch_halted 并阻止续跑启动
    cfg = Config(task="v2alert", state_dir=str(tmp_path / "state"), log_dir=str(tmp_path / "logs"))
    cfg.resume.enabled = True
    card = SimCard("GPU-dddd1111-1111-1111-1111-111111111111", free_mib=40 * 1024, procs=[])
    plat = SimPlatform(clk, precheck_level="quota_only", cards=[card])
    plat.requests.append(RequestInfo("wp-1", "dev-1", "RUNNING", ReqState.ALLOCATED, "wp-1"))
    plat.instance_card["dev-1"] = card.uuid
    samp = SimSampler(plat, clk)
    notes = []
    ctrl = Controller(cfg, plat, samp, StateStore(cfg.state_dir, cfg.task), clock=clk, notifier=lambda t, b: notes.append((t, b)))
    ctrl.startup()
    ctrl.raise_alert("info", "sample_stale", "采样短暂超时")
    assert ctrl.st.dispatch_halted is False
    ctrl.raise_alert("critical", "hash_drift", "worker SHA 漂移")
    assert ctrl.st.dispatch_halted is True
    ctrl.tick()
    assert len(samp.launch_calls) == 0  # 严重告警已停止派发，绝不启动续跑
    ctrl.shutdown()


def test_v2_8_ops_status_matches_done_and_pushes_only_to_ops_status_branch(tmp_path):
    """验收 8：ops/status.json 与 done/ 逐项一致、ETA 计算正确；严禁推送到 main，成功推送到独立 ops-status 分支。"""
    clk = FakeClock()
    pool = SharedTaskPool(tmp_path / "ndos-queue", clock=clk)
    jobs = [
        {"id": "j-adb-1", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 40, "priority": 2, "estimate_bytes": 22 * GIB},
        {"id": "j-adb-2", "method": "ADB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 5, "estimate_bytes": 22 * GIB},
        {"id": "j-mogb-1", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 40, "priority": 2, "estimate_bytes": 24 * GIB},
        {"id": "j-mogb-2", "method": "MOGB", "dataset": "banking", "ratio": 75, "seed": 41, "priority": 4, "estimate_bytes": 24 * GIB},
    ]
    _write_manifest(pool, jobs)

    rk1 = make_run_key("ADB", "banking", 75, 40)
    rk2 = make_run_key("MOGB", "banking", 75, 40)
    pool.mark_done(rk1, {"method": "ADB", "duration_s": 1200.0, "finished_at": clk() - 600, "git_commit": "c47c3d7"})
    pool.mark_done(rk2, {"method": "MOGB", "duration_s": 1800.0, "finished_at": clk() - 300, "git_commit": "c47c3d7"})

    hb_a = CardHeartbeat("A", "cid-a", "GPU-AAAA", budget_bytes=48 * GIB, free_bytes=48 * GIB, timestamp=clk())
    pool.write_heartbeat(hb_a)

    status = build_ops_status(
        pool,
        alerts=[PoolAlert("info", "sample_stale", "轻微波动", clk())],
        dispatch_halted=False,
        contract_info={"schema_version": 1},
        now=clk(),
    )
    done_keys = sorted(pool.list_done().keys())
    assert status["completed_total"] == len(done_keys) == 2
    assert status["completed_run_keys"] == done_keys
    assert status["remaining_total"] == 2
    assert status["by_method"]["ADB"] == {"completed": 1, "remaining": 1, "avg_duration_s": 1200.0}
    assert status["by_method"]["MOGB"] == {"completed": 1, "remaining": 1, "avg_duration_s": 1800.0}
    assert status["effective_concurrency_6h"] > 0
    assert status["eta_s"] is not None and status["eta_s"] > 0

    status_path = write_ops_status(tmp_path / "ops" / "status.json", status)
    assert json.loads(status_path.read_text(encoding="utf-8"))["completed_total"] == 2

    # 严禁推送到 main 或 master
    with pytest.raises(ValueError):
        OpsBranchPublisher(tmp_path / "bad_pub", remote_url="https://example.invalid/repo.git", branch="main")
    with pytest.raises(ValueError):
        OpsBranchPublisher(tmp_path / "bad_pub2", remote_url="https://example.invalid/repo.git", branch="master")

    # 本地 bare Git 仓库验证真实推送仅落到 ops-status 分支
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "--template=", str(bare)], check=True, capture_output=True)
    res_file = tmp_path / "results" / "P3w1-banking-75-40-ADB" / "result.json"
    res_file.parent.mkdir(parents=True)
    res_file.write_text(json.dumps({"stage": "P3w1", "method": "ADB", "acc": 0.91}), encoding="utf-8")

    pub = OpsBranchPublisher(tmp_path / "pub_work", remote_url=str(bare), branch="ops-status")
    ok, msg = pub.push(status_path, result_files=[res_file])
    assert ok is True, msg

    refs = subprocess.run(["git", "--git-dir", str(bare), "for-each-ref", "--format=%(refname:short)"], check=True, capture_output=True, text=True).stdout.splitlines()
    assert refs == ["ops-status"]
    assert "main" not in refs and "master" not in refs
