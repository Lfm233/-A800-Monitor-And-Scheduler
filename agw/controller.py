"""控制器：轮询平台、采样已分配卡、判断达标、按窗口申请、对账与续跑衔接。

安全原则：
- 窗口只限制“新申请”；窗口结束、停止或重启都不会终止已有实例或训练。
- 同一任务任意时刻最多一份活动申请；提交前先持久化意图，响应丢失时只对账不重提。
- 只释放本工具在本窗口新建、确认无训练、共享盘可核实的实例。
"""
from __future__ import annotations

import collections
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import handoff as handoff_mod
from . import mogb_race as race_mod
from . import ops_sync as ops_mod
from . import peaks as peaks_mod
from . import pool as pool_mod
from . import resume as rs
from . import shards as shards_mod
from . import shield as sh
from . import sync as sync_mod
from .config import Config, load
from .models import (ACTIVE_REQ_STATES, ActiveAttempt, ContainerSample, GpuReading, Precheck, ReqState, RequestInfo,
                     Verdict, gib_str)
from .platform.base import Platform, PlatformError, Sampler, SubmitUncertain
from .redact import scrub_text
from .rules import GenericProfile, NdosProfile, PeakStatus
from .schedule import current_or_next, fmt, tz_of
from .state import StateStore, TaskState, TrackedRequest

RUNNING_STATES = {ReqState.ALLOCATED.value, ReqState.RUNNABLE.value, "可运行"}
QUEUED_STATES = {ReqState.ACCEPTED.value, ReqState.QUEUED.value}


@dataclass
class CardRow:
    reading: GpuReading
    sources: set = field(default_factory=set)
    instances: set = field(default_factory=set)
    verdict: Optional[Verdict] = None
    shard_id: Optional[str] = None
    sample: Optional[ContainerSample] = None
    race_meta: Optional[dict] = None


class Controller:
    def __init__(self, cfg: Config, platform: Platform, sampler: Sampler, store: StateStore,
                 clock=time.time, notifier=None, logfile=None, config_path: Optional[str] = None,
                 force_apply: Optional[bool] = None):
        self.cfg, self.platform, self.sampler, self.store = cfg, platform, sampler, store
        self.clock = clock
        self.notifier = notifier
        self.logfile = logfile
        self.config_path = config_path
        self.force_apply = force_apply
        self._config_mtime = os.path.getmtime(config_path) if (config_path and os.path.isfile(config_path)) else None
        self.st: TaskState = store.load()
        self.events = collections.deque(maxlen=200)
        self.repo_sync = sync_mod.QueueRepoSync(cfg.sync, cfg.peaks.manifest, logger=self.log)
        self._rebuild_derived(cfg)
        self.pre: Optional[Precheck] = None
        self.plat_reqs: list[RequestInfo] = []
        self.samples: dict[str, ContainerSample] = {}       # 实例名 -> 最近一次成功采样
        self.sample_err: dict[str, str] = {}
        self.next_sample: dict[str, float] = {}
        self.next_shield_touch: dict[str, float] = {}
        self.last_shield_need: dict[str, int] = {}
        self.bad_since: dict[str, float] = {}
        self.idle_since: dict[str, float] = {}
        self.active_alerts: dict[str, pool_mod.PoolAlert] = {}
        self.next_ops_status: float = 0.0
        self.next_ops_push: float = 0.0
        self.last_ops_status_ts: Optional[float] = None
        self.handoff_timeline: list[dict] = handoff_mod.load_handoff_timeline(self._handoff_timeline_path())
        self.mogb_handoff_tracker = handoff_mod.MogbHandoffTracker()
        self.mogb_focus_watch: Optional[dict] = None
        self._last_handoff_digest: str = ""
        self.settle_until: float = 0.0
        self.last_release_ts: float = 0.0
        self.next_platform = 0.0
        self.platform_backoff = 0
        self.peaks: Optional[PeakStatus] = None
        self.shard_plan: Optional[shards_mod.ShardPlan] = None
        self.race_snap: Optional[race_mod.MogbRaceSnapshot] = None
        self.next_race_poll: float = 0.0
        self.mogb_receiver = race_mod.MogbLocalReceiver(cfg.sync.repo_dir, interval_s=60.0, logger=self.log)
        self.large_card_env: dict[str, dict] = {}            # 候选整卡实例名 -> 只读环境核验结果
        self.large_card_report: Optional[dict] = None        # 最近一次大设置候选卡核验上报（交 Codex 登记部署）
        self.large_card_hunt_state: dict = {}                # 低峰整卡申请状态（去重/配额/低峰/核验）
        self.last_large_submit_ts: float = 0.0
        self.instance_resume: dict[str, dict] = {}
        self.next_peaks = 0.0
        self.next_progress = 0.0
        self.cards: dict[str, CardRow] = {}
        self.blockers: dict[str, str] = {}
        self.phase = "启动中"
        self.window = None
        self.in_window = False
        self.stopping = False

    def _rebuild_derived(self, cfg: Config):
        self.tz = tz_of(cfg.window)
        if hasattr(self, "repo_sync"):
            self.repo_sync.cfg = cfg.sync
            self.repo_sync.manifest_path = cfg.peaks.manifest
        live_eng = self.repo_sync.engine if (hasattr(self, "repo_sync") and cfg.sync.enabled and cfg.sync.use_live_engine) else None
        if cfg.profile.kind == "generic":
            self.profile = GenericProfile(cfg.profile.min_free_gib, cfg.profile.require_no_procs)
        else:
            self.profile = NdosProfile(cfg.profile.when_peaks_unknown, cfg.profile.accept_any_pending, live_engine=live_eng)
        self.manifest = (
            peaks_mod.load_manifest(cfg.peaks.manifest, e5_only=False)
            if cfg.peaks.manifest else None
        )

    def _sync_repo(self, now: float):
        if not self.cfg.sync.enabled or not self.cfg.sync.repo_dir:
            return
        ch = self.repo_sync.poll(now)
        st = self.repo_sync.state
        if isinstance(self.profile, NdosProfile):
            self.profile.live_engine = self.repo_sync.engine if self.cfg.sync.use_live_engine else None
        if ch.get("manifest_exported") and self.cfg.peaks.manifest:
            self.manifest = peaks_mod.load_manifest(self.cfg.peaks.manifest, e5_only=False)
            self.next_peaks = min(self.next_peaks, now)
        if st.engine_error:
            self.block("sync_engine", f"本机实验脚本同步异常：{st.engine_error}（暂沿用内置准入规则）")
        else:
            self.unblock("sync_engine")
        if st.contract_error:
            if st.is_unknown_schema_version():
                self.block("contract", f"未知契约版本（只读显示，继续取件）：{st.contract_error}")
                self.raise_alert("critical", "contract_drift", st.contract_error, now, notify_title="未知契约版本（只读模式）", notify_key=f"contract-err:{st.contract_sha}")
            else:
                self.block("contract", f"实验接口契约需要同步升级：{st.contract_error}，请让监控端按新契约对齐")
                self.raise_alert("critical", "contract_drift", st.contract_error, now, notify_title="实验接口契约已升级", notify_key=f"contract-err:{st.contract_sha}")
        else:
            self.unblock("contract")
            self.clear_alert("contract_drift")
            c = st.contract or {}
            if ch.get("contract_changed") and c:
                rt = c.get("runtime") if isinstance(c.get("runtime"), dict) else c
                if rt.get("backup_marker"):
                    self.cfg.resume.backup_marker = str(rt["backup_marker"])
                if rt.get("forbid_existing_path"):
                    self.cfg.resume.forbid_existing_path = str(rt["forbid_existing_path"])
                if rt.get("local_work_dir"):
                    self.cfg.peaks.local_work_dir = str(rt["local_work_dir"])
                self.next_peaks = min(self.next_peaks, now)

    def _check_code_drift(self):
        if not (self.cfg.sync.enabled and self.cfg.sync.repo_dir and self.cfg.sync.check_container_drift):
            self.unblock("code_drift")
            self.clear_alert("code_drift")
            return
        # MOGB 竞跑且禁用旧启动入口时，旧 /tmp/ndos-p2-newcard/wave1_queue.py 不再参与派发，不因旧目录残留漂移锁死 dispatch_halted
        if self._mogb_race_active() and self._legacy_actions_disabled():
            self.unblock("code_drift")
            self.clear_alert("code_drift")
            return
        local_h = self.repo_sync.state.local_hashes()
        if not local_h:
            return
        drifts = []
        for inst_name, s in self.samples.items():
            if not s.code_hashes:
                continue
            for fn, rsha in s.code_hashes.items():
                lsha = local_h.get(fn)
                if lsha and rsha and lsha != rsha:
                    drifts.append(f"{inst_name}/{fn}（本机 {lsha[:8]} ≠ 容器 {rsha[:8]}）")
        if drifts:
            msg = "本机代码与容器版本不一致：" + "；".join(drifts) + "（若 Codex 刚修了代码，请同步更新集群备份/容器工作区）"
            self.block("code_drift", msg)
            self.raise_alert("critical", "code_drift", msg, self.clock(), notify_title="哈希漂移（已暂停派发）")
        else:
            self.unblock("code_drift")
            self.clear_alert("code_drift")

    def _maybe_reload_config(self):
        if not self.config_path or not os.path.isfile(self.config_path):
            return
        try:
            mt = os.path.getmtime(self.config_path)
            if self._config_mtime is not None and mt <= self._config_mtime:
                return
            self._config_mtime = mt
            new_cfg = load(self.config_path)
            if self.force_apply is not None:
                new_cfg.apply.enabled = self.force_apply
            self.cfg = new_cfg
            self.platform.cfg = new_cfg
            self._rebuild_derived(new_cfg)
            self.next_shield_touch.clear()
            self.log(f"已热重载配置文件 {os.path.basename(self.config_path)}（无需重启浏览器）")
        except Exception as e:  # noqa: BLE001
            self.log(f"热重载配置失败，沿用旧配置：{e}")

    # ------------------------------------------------------------------ 工具函数
    def now_dt(self, ts=None) -> datetime:
        return datetime.fromtimestamp(self.clock() if ts is None else ts, self.tz)

    def log(self, text: str):
        text = scrub_text(text)
        ts = self.clock()
        self.events.append((ts, text))
        if self.logfile:
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write(f"{self.now_dt(ts).isoformat(timespec='seconds')} {text}\n")

    def notify(self, key: str, title: str, body: str):
        if key in self.st.notified:
            return
        self.st.notified.append(key)
        self.st.notified = self.st.notified[-200:]
        self.log(f"[通知] {title}：{body}")
        if self.notifier:
            try:
                self.notifier(title, scrub_text(body))
            except Exception as e:  # noqa: BLE001
                self.log(f"本地通知失败：{type(e).__name__}")

    def block(self, key: str, text: str):
        if self.blockers.get(key) != text:
            self.log(f"[阻塞] {text}")
        self.blockers[key] = text

    def unblock(self, key: str):
        if self.blockers.pop(key, None):
            self.log(f"[恢复] {key}")

    def raise_alert(self, severity: str, code: str, message: str, now: Optional[float] = None,
                    notify_title: Optional[str] = None, notify_key: Optional[str] = None):
        """第 5.5 节分级告警：
        - critical（重试耗尽、哈希漂移、重复完成、契约漂移）-> 停止派发新任务 + Windows 通知 + 写入 ops/status.json；
        - info（登录失效、采样过期）-> 仅通知并写入状态，不停止派发。
        """
        ts = self.clock() if now is None else now
        self.active_alerts[code] = pool_mod.PoolAlert(severity=severity, code=code, message=message, at=ts)
        if severity == "critical":
            self.st.dispatch_halted = True
            self.notify(notify_key or f"critical:{code}:{message[:60]}", notify_title or f"严重告警：{code}", message)
        else:
            self.notify(notify_key or f"info:{code}:{int(ts // 1800)}", notify_title or f"监控提醒：{code}", message)

    def clear_alert(self, code: str):
        self.active_alerts.pop(code, None)
        self.st.dispatch_halted = any(a.severity == "critical" for a in self.active_alerts.values())

    def _swap_counts(self, now: float) -> tuple[int, int]:
        """返回（近 1 小时换卡次数, 近 24 小时换卡次数）并自动清理超 24 小时记录。"""
        kept = [float(ts) for ts in (self.st.swap_timestamps or []) if now - float(ts) < 86400.0]
        self.st.swap_timestamps = kept
        swaps_1h = sum(1 for ts in kept if now - ts < 3600.0)
        return swaps_1h, len(kept)

    def _has_pending_tasks(self) -> bool:
        if self.peaks and self.peaks.readable and self.peaks.pending is not None:
            return any(j.id not in self.peaks.completed_ids for j in self.peaks.pending)
        return True

    def _update_no_fit_gate(self, now: float) -> tuple[bool, int]:
        """第 4.1 节：只有‘任务池仍有任务，且现有卡连续 no_fit_wait_s(30分钟) 均无法放下任何任务’时，才允许申请或换卡。
        返回 (是否允许申请/换卡, 剩余等待秒数)。
        """
        wait_s = int(getattr(self.cfg.apply, "no_fit_wait_s", 0) or 0)
        if wait_s <= 0:
            self.st.no_fit_since = None
            return True, 0
        if not self._has_pending_tasks():
            self.st.no_fit_since = None
            return False, wait_s
        tgs = self.targets()
        if not tgs:
            return True, 0
        any_fit = False
        any_sampled = False
        for p, _ in tgs:
            s = self.samples.get(p.name)
            if s and s.work_state == "训练运行中":
                any_fit = True
                break
            r, v = self.target_verdict(p.name, now)
            if r is not None:
                any_sampled = True
            if v.ok is True:
                any_fit = True
                break
        if any_fit:
            self.st.no_fit_since = None
            return False, wait_s
        if not any_sampled:
            return False, wait_s
        if self.st.no_fit_since is None:
            self.st.no_fit_since = now
        elapsed = now - float(self.st.no_fit_since)
        if elapsed < wait_s:
            return False, int(wait_s - elapsed)
        return True, 0

    def last_ok_txt(self, key: str) -> str:
        ts = self.st.last_ok.get(key)
        return f"最近一次成功：{fmt(self.now_dt(ts))}" if ts else "尚无成功记录"

    def save(self):
        self.st.blockers = list(self.blockers.values())
        self.st.phase = self.phase
        self.store.save(self.st)

    def real_submit_allowed(self) -> bool:
        return (not self.platform.caps.real) or self.cfg.platform.submit_enabled

    # ------------------------------------------------------------------ 生命周期
    def startup(self):
        self.store.lock.acquire()
        for r in self.st.requests:
            if not r.closed and "-" in r.name and r.state == ReqState.UNCERTAIN.value:
                r.closed, r.close_reason = True, "旧中划线名称被平台命名规则拒绝，已清理"
        if self.st.anchor_ts is None or (self.cfg.window.mode == "now" and not self.st.active_requests()):
            self.st.anchor_ts = self.clock()
        if self.st.resume.get("phase") in (rs.CARD_OK, rs.BLOCKED, rs.QUEUE_EXITED):
            self.st.resume.clear()
        if self.st.done_window and self.st.resume.get("phase") in (None, rs.OFF, rs.WAITING_VRAM, rs.BLOCKED, rs.QUEUE_EXITED):
            if not any(t.state == ReqState.RUNNABLE.value for t in self.st.active_requests()):
                self.st.done_window = None
        self.log(f"控制器启动：任务 {self.cfg.task}，模式 {'定时申请' if self.cfg.apply.enabled else '只看卡'}")
        if self.st.active_requests():
            self.log(f"恢复 {len(self.st.active_requests())} 份未结束的申请，先与平台对账")
        self.save()

    def shutdown(self):
        self.save()
        self.store.lock.release()
        for o in (self.platform, self.sampler):
            try:
                o.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ 主循环
    def tick(self):
        self._maybe_reload_config()
        now = self.clock()
        self._sync_repo(now)
        if self.store.stop_flag().exists():
            self.stopping = True
            self.phase = "已停止等待（不影响已有实例和训练）"
            self.log("收到停止指令：停止新申请并退出；已有实例和训练保持不变")
            self.save()
            return "stop"
        self.window = current_or_next(self.cfg.window, self.now_dt(now),
                                      self.now_dt(self.st.anchor_ts) if self.st.anchor_ts else None)
        self.in_window = bool(self.window and self.window.contains(self.now_dt(now)))
        wid = self.window.wid if self.window else None
        if self.in_window and self.st.window_id != wid:
            self.st.window_id = wid
            self.log(f"进入申请窗口 {fmt(self.window.start)} – {fmt(self.window.end)}")

        self._refresh_platform(now)
        if "login" not in self.blockers:
            self._refresh_targets(now)
            self._refresh_peaks(now)
            self._refresh_mogb_race(now)
        self._check_code_drift()
        self._evaluate(now)
        if "login" not in self.blockers:
            self._handle_targets(now, wid)
            self._evaluate_large_card_candidates(now)
            self._handle_expiry(now, wid)
            self._maybe_submit(now, wid)
            self._resume_progress(now)
            self._poll_mogb_receive(now)
        self._refresh_ops(now)
        self.save()
        return "ok"

    # ------------------------------------------------------------------ 平台
    def _refresh_platform(self, now):
        if now < self.next_platform:
            return
        interval = self.cfg.platform.poll_s
        try:
            if not self.platform.check_login():
                if self.st.last_ok.get("platform"):
                    raise PlatformError("login", "登录失效，请在工具打开的 Edge 浏览器窗口中重新登录")
                raise PlatformError("waiting_login", "请在弹出的 Edge 浏览器窗口中登录 AIStation（登录成功后最小化该窗口即可）")
            self.pre = self.platform.precheck()
            self.plat_reqs = self.platform.list_requests()
            self.st.last_ok["platform"] = now
            for k in ("platform", "login"):
                was_blocked = k in self.blockers
                self.unblock(k)
                if k == "login" and was_blocked:
                    self.next_ops_status = min(self.next_ops_status, now)
                    self.next_ops_push = min(self.next_ops_push, now)
            self.clear_alert("login_expired")
            self.platform_backoff = 0
            self._reconcile(now)
        except PlatformError as e:
            if e.kind == "waiting_login":
                self.phase = "等待登录"
                self.block("login", str(e))
                interval = 2
            elif e.kind == "login":
                self.phase = "登录已失效，等待重新登录"
                self.block("login", f"{e}（{self.last_ok_txt('platform')}）")
                self.raise_alert("info", "login_expired", f"{e}（{self.last_ok_txt('platform')}）", now, notify_title="登录已失效")
                interval = 2
            else:
                self.block("platform", f"{e}（{self.last_ok_txt('platform')}）")
                if e.kind in ("ratelimit", "network", "other"):
                    self.platform_backoff = min(self.cfg.platform.max_backoff_s,
                                                max(interval, self.platform_backoff * 2 or interval * 2))
                    interval = self.platform_backoff
        self.next_platform = now + interval

    def name_prefix_full(self) -> str:
        p = re.sub(r"[^A-Za-z0-9_]", "_", self.cfg.platform.name_prefix).lstrip("_") or "agw"
        t = re.sub(r"[^A-Za-z0-9_]", "_", self.cfg.task)
        return f"{p}_{t}_"

    def _reconcile(self, now):
        by_id = {r.request_id: r for r in self.plat_reqs if r.request_id}
        by_name = {r.name: r for r in self.plat_reqs}
        prefix = self.name_prefix_full()
        tracked_names = {t.name for t in self.st.requests}
        for t in self.st.active_requests():
            p = by_id.get(t.request_id) if t.request_id else None
            p = p or by_name.get(t.name)
            if p is None:
                if t.state == ReqState.UNCERTAIN.value or t.state == ReqState.SUBMITTING.value:
                    t.reconcile_tries += 1
                    if t.reconcile_tries >= 3:
                        t.state = ReqState.UNCERTAIN.value
                        self.block(f"uncertain:{t.name}",
                                   f"提交结果无法确定：平台上找不到名为 {t.name} 的申请。请到平台核查；"
                                   f"确认不存在后运行 `agw forget {t.name}` 再继续")
                elif t.request_id or t.instance_id:
                    t.closed, t.close_reason = True, "平台上已不存在"
                    t.state = ReqState.GONE.value
                    self.log(f"申请 {t.name} 在平台上已不存在")
                continue
            if t.state in (ReqState.UNCERTAIN.value, ReqState.SUBMITTING.value):
                self.log(f"对账成功：{t.name} 已在平台上（{p.platform_status}），继续跟踪原请求")
                self.unblock(f"uncertain:{t.name}")
            t.request_id = p.request_id or t.request_id
            t.instance_id = p.instance_id or t.instance_id
            t.entry_url = p.entry_url or t.entry_url
            new_state = p.state.value
            if new_state == ReqState.ALLOCATED.value and t.state == ReqState.RUNNABLE.value:
                new_state = t.state  # 达标状态由采样维护
            if new_state != t.state:
                self.log(f"{t.name}：{t.state} → {new_state}（平台：{p.platform_status}）")
            t.state = new_state
            if p.state in (ReqState.FAILED, ReqState.WITHDRAWN, ReqState.RELEASED, ReqState.GONE):
                t.closed, t.close_reason = True, p.platform_status
        # 状态文件丢失 / 双开后重启：领养平台上带本工具前缀、仍活动的申请
        for p in self.plat_reqs:
            if p.name.startswith(prefix) and p.name not in tracked_names and p.state in ACTIVE_REQ_STATES:
                wid = p.name[len(prefix):].split("_")[0]
                self.st.requests.append(TrackedRequest(p.name, wid, p.request_id, p.instance_id, p.state.value,
                                                       True, p.created_at, entry_url=p.entry_url))
                self.log(f"发现平台上已有本工具申请 {p.name}（{p.platform_status}），接着跟踪，不重复提交")

    def _platform_req(self, name) -> Optional[RequestInfo]:
        return next((r for r in self.plat_reqs if r.name == name), None)

    # ------------------------------------------------------------------ 已分配实例采样
    def targets(self) -> list[tuple[RequestInfo, Optional[TrackedRequest]]]:
        out = []
        for t in self.st.active_requests():
            if t.state == "可运行":
                t.state = ReqState.RUNNABLE.value
            if t.state in RUNNING_STATES:
                p = self._platform_req(t.name) or RequestInfo(t.request_id, t.name, t.state, ReqState(t.state),
                                                              t.instance_id, True, t.entry_url)
                out.append((p, t))
        for name in self.cfg.apply.reuse_instances:
            p = self._platform_req(name)
            if p and p.state in (ReqState.ALLOCATED, ReqState.RUNNABLE):
                out.append((p, None))
        if not self.cfg.apply.reuse_instances:
            # 只看卡时也采样本账号其他运行中的实例（只读）
            for p in self.plat_reqs:
                if p.state in (ReqState.ALLOCATED, ReqState.RUNNABLE) and not any(p.name == x.name for x, _ in out):
                    out.append((p, None))
        return out

    def _sample_interval_for_instance(self, inst_name: str, samp: Optional[ContainerSample]) -> float:
        """按单卡焦点策略动态计算采样间隔：
        - 焦点卡进入门槛下方 4 GiB 内（或达标/认领复核等待接续）：加密至 2s；
        - 焦点卡离门槛较远或正在实际训练：保持配置默认间隔（通常 5s）；
        - 非焦点空闲卡：降频至 15s 慢速巡检，集中带宽与终端吞吐盯住单张焦点卡。
        """
        base = float(self.cfg.sampler.interval_s)
        if not self._mogb_race_active() or not isinstance(self.mogb_focus_watch, dict):
            return base
        f_inst = self.mogb_focus_watch.get("focus_instance")
        if not f_inst:
            return base
        if inst_name == f_inst:
            return float(self.mogb_focus_watch.get("sample_interval_s") or base)
        if samp is not None and race_mod.has_live_train_subprocess(samp):
            return base
        return float(self.mogb_focus_watch.get("non_focus_sample_interval_s") or max(base, 15.0))

    def _refresh_targets(self, now):
        for p, t in self.targets():
            if now < self.next_sample.get(p.name, 0):
                continue
            try:
                s = self.sampler.sample(p)
            except Exception as e:  # noqa: BLE001
                s = ContainerSample(False, now, error=f"{type(e).__name__}: {e}")
            if s.ok:
                prev = self.samples.get(p.name)
                if prev and prev.visible_uuids and s.visible_uuids and prev.visible_uuids != s.visible_uuids:
                    self.log(f"{p.name}：分配卡已变（{prev.visible_uuids} → {s.visible_uuids}），重新判断")
                self.samples[p.name] = s
                self.st.last_ok[f"sample:{p.name}"] = now
                self.unblock(f"sample:{p.name}")
                self.sample_err.pop(p.name, None)
                self.next_sample[p.name] = now + self._sample_interval_for_instance(p.name, s)
                if t and s.visible_uuids:
                    new_u = s.visible_uuids[0]
                    if t.card_uuid is None:
                        if new_u == self.st.sticky_uuid:
                            self.st.sticky_streak += 1
                            self.log(f"注意：连续第 {self.st.sticky_streak} 次分到同一张物理卡 {new_u}")
                        else:
                            self.st.sticky_uuid = new_u
                            self.st.sticky_streak = 1
                    t.card_uuid = new_u
            else:
                self.sample_err[p.name] = s.error or "采样失败"
                self.block(f"sample:{p.name}", f"{p.name} 采样失败：{s.error}（{self.last_ok_txt('sample:' + p.name)}），显示为待复核")
                self.next_sample[p.name] = now + max(self.cfg.sampler.interval_s * 3, 15)

    # ------------------------------------------------------------------ 测峰与分片清单
    def _is_sharded_active(self) -> bool:
        return bool(self.shard_plan is not None and self.shard_plan.shards)

    def _refresh_shards_from_peaks(self, now: float):
        ps = self.peaks
        if ps is None or not ps.readable:
            return
        if ps.shards_error:
            self.shard_plan = shards_mod.ShardPlan(False, source=ps.shards_path or "queue_shards.json", errors=[ps.shards_error])
            self.block("shard_invalid", f"分片清单异常：{ps.shards_error}")
            self.raise_alert("critical", "shard_invalid", ps.shards_error, now, notify_title="分片清单校验失败")
            return
        if ps.shards_raw is None:
            self.shard_plan = None
            self.unblock("shard_invalid")
            self.clear_alert("shard_invalid")
            return
        plan = shards_mod.parse_and_validate_shards(
            ps.shards_raw,
            manifest=self.manifest,
            shard_launchers=self.repo_sync.state.shard_launchers(),
            source=ps.shards_path or "queue_shards.json",
        )
        self.shard_plan = plan
        if not plan.valid:
            msg = "分片清单校验失败：" + "；".join(plan.errors[:4])
            self.block("shard_invalid", msg)
            self.raise_alert("critical", "shard_invalid", msg, now, notify_title="分片清单校验失败")
        else:
            self.unblock("shard_invalid")
            self.clear_alert("shard_invalid")

    def _refresh_peaks(self, now):
        if self.cfg.profile.kind != "ndos_e5" or now < self.next_peaks:
            return
        pc = self.cfg.peaks
        precomp = getattr(pc, "precompleted_non_e5", False)
        shard_name = self.repo_sync.state.shard_manifest_name() or "queue_shards.json"
        if pc.source == "none":
            self.peaks = PeakStatus(False, error="未配置结果目录", read_at=now)
        elif pc.source == "local":
            self.peaks = peaks_mod.to_status(
                peaks_mod.scan_local(pc.root, pc.globs, shard_manifest=shard_name),
                "本机", self.manifest, now, precomp,
            )
        else:
            tg = [p for p, _ in self.targets() if p.name in self.samples]
            tg.sort(key=lambda x: 0 if self.samples[x.name].work_state in ("训练运行中", "队列等待中") else 1)
            if not tg:
                if self.peaks is None:
                    self.peaks = PeakStatus(False, error="暂无运行中的实例可读取共享盘", read_at=None, source="共享盘")
                self.next_peaks = now + 30
                return
            cmd = peaks_mod.remote_command(
                pc.root, pc.globs,
                getattr(pc, "local_work_dir", "/tmp/ndos-p2-newcard"),
                shard_manifest=shard_name,
            )
            scan = None
            used_name = tg[0].name
            last_err = "读取失败"
            for cand_p in tg:
                used_name = cand_p.name
                try:
                    rc, out = self.sampler.run(cand_p, rs.tagged(cmd, "peaks"), 60)
                    cand_scan = peaks_mod.parse_remote(out)
                    if cand_scan.get("readable"):
                        scan = cand_scan
                        break
                    last_err = str(cand_scan.get("error") or f"退出码 {rc}")
                except Exception as e:  # noqa: BLE001
                    last_err = f"读取失败：{type(e).__name__}"
            if scan is None:
                scan = {"readable": False, "error": last_err}
            new_peaks = peaks_mod.to_status(scan, f"共享盘（经 {used_name}）", self.manifest, now, precomp)
            # 若本次临时采样失败但此前已成功读到回执，保留上次有效回执快照不回零，并 15s 快速重试
            if (not new_peaks.readable) and self.peaks is not None and self.peaks.readable:
                self.block("peaks", f"测峰刷新失败（沿用上次成功快照）：{new_peaks.error}（{self.last_ok_txt('peaks')}）")
                self.next_peaks = now + 15
                return
            self.peaks = new_peaks
        if self.peaks.readable:
            was_first_peaks = "peaks" not in self.st.last_ok or self.last_ops_status_ts is None
            self.st.last_ok["peaks"] = now
            self.unblock("peaks")
            if self.peaks.receipt_conflicts:
                c_ids = [str(c.get("run_id")) for c in self.peaks.receipt_conflicts]
                msg = f"检测到 {len(c_ids)} 个冲突完成回执（已排除出有效进度）：{', '.join(c_ids[:5])}"
                self.block("receipt_conflict", msg)
                self.raise_alert("critical", "receipt_conflict", msg, now, notify_title="完成回执存在冲突")
            else:
                self.unblock("receipt_conflict")
                self.clear_alert("receipt_conflict")
            self._refresh_shards_from_peaks(now)
            if was_first_peaks:
                self.next_ops_status = min(self.next_ops_status, now)
                self.next_ops_push = min(self.next_ops_push, now)
            self.next_peaks = now + pc.refresh_s
        else:
            self.block("peaks", f"测峰状态未知：{self.peaks.error}（{self.last_ok_txt('peaks')}）")
            self.next_peaks = now + min(15, pc.refresh_s)

    # ------------------------------------------------------------------ 卡况合并与判断
    def _mogb_race_active(self) -> bool:
        return self.repo_sync.state.mogb_race_enabled()

    def _legacy_actions_disabled(self) -> bool:
        return not self.repo_sync.state.legacy_launchers_enabled()

    def _refresh_mogb_race(self, now: float):
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        if not race_cfg or not race_cfg.get("enabled"):
            return
        if now < self.next_race_poll and self.race_snap is not None and self.race_snap.readable:
            return
        tg = [p for p, _ in self.targets()]
        if not tg:
            return
        cmd = race_mod.race_state_command(race_cfg)
        last_err = None
        for p in tg:
            try:
                rc, out = self.sampler.run(p, rs.tagged(cmd, "mogb_race"), 25)
                if rc == 0 and race_mod.RACE_MARKER in out:
                    snap = race_mod.parse_race_state(out, read_at=now)
                    snap.source = f"共享盘竞跑（经 {p.name}）"
                    prev_readable = bool(self.race_snap and self.race_snap.readable)
                    prev_halted = bool(self.race_snap and self.race_snap.halted)
                    self.race_snap = snap
                    fast_focus = bool(
                        isinstance(self.mogb_focus_watch, dict)
                        and self.mogb_focus_watch.get("sampling_mode") in ("fast_near_threshold", "handoff_verify")
                    )
                    self.next_race_poll = now + (3.0 if fast_focus else 10.0)
                    if (not prev_readable and snap.readable) or (prev_halted != bool(snap.halted)):
                        self.next_ops_status = min(self.next_ops_status, now)
                        self.next_ops_push = min(self.next_ops_push, now)
                    if snap.halted:
                        self.block("mogb_halted", f"MOGB 共享队列已暂停（HALTED.json）：{snap.halted.get('reason', '')[:120]}")
                    else:
                        self.unblock("mogb_halted")
                    return
                last_err = f"{p.name}: 退出码 {rc}"
            except Exception as e:  # noqa: BLE001
                last_err = f"{p.name}: {type(e).__name__}: {e}"
        self.next_race_poll = now + 15
        if self.race_snap is None:
            self.race_snap = race_mod.MogbRaceSnapshot(False, read_at=now, error=last_err or "读取竞跑状态失败")

    def _poll_mogb_receive(self, now: float):
        """在拥有 sampler 的线程上每 60 秒串行取件；即使遇到未知 schema_version 也绝不停止取件。"""
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        if not (race_cfg.get("enabled") or self.repo_sync.state.is_unknown_schema_version()):
            return
        if not self.cfg.sync.repo_dir:
            return
        self.mogb_receiver.repo_dir = self.cfg.sync.repo_dir
        tg = [p for p, _ in self.targets()]
        if not tg:
            return
        ev = self.mogb_receiver.poll_if_due(self.sampler, tg, now)
        if ev and ev.get("status") == "received":
            self.next_ops_status = min(self.next_ops_status, now)

    def _publication_state(self) -> Optional[dict]:
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        if not (race_cfg.get("enabled") or self.repo_sync.state.is_unknown_schema_version()):
            return None
        if self.peaks and self.peaks.readable:
            mogb_done = self.peaks.mogb_completed_count()
        elif self.race_snap and self.race_snap.readable and self.race_snap.statuses:
            mogb_done = max(
                (int(st.get("completed") or 0) for st in self.race_snap.statuses.values() if isinstance(st, dict)),
                default=0,
            )
        else:
            mogb_done = 0
        mogb_total = int(race_cfg.get("unique_runs") or 45)
        return race_mod.inspect_publication_state(
            self.cfg.sync.repo_dir,
            mogb_trained_completed=mogb_done,
            mogb_total=mogb_total,
            last_receive_event=self.mogb_receiver.last_event,
        )

    def _verdict(self, r: GpuReading, now, include_shield: bool = True) -> Verdict:
        if r.source == "容器 nvidia-smi" or r.source == "模拟容器":
            max_age = max(self.cfg.sampler.interval_s * 4, 30)
        else:
            max_age = self.cfg.platform.poll_s * 3
        if isinstance(self.profile, GenericProfile):
            return self.profile.evaluate(r, max_age, now, include_shield=include_shield)
        allowed_ids = None
        shard_id = None
        if self.shard_plan is not None:
            if not self.shard_plan.valid:
                return Verdict(None, f"待复核：分片清单校验未通过（{'; '.join(self.shard_plan.errors[:2])}）", "分片校验失败", "")
            spec = self.shard_plan.match_gpu(r.uuid)
            if spec is None:
                from .rules import compute_budget_bytes
                from .models import MIB

                bb = compute_budget_bytes(r, include_shield=include_shield)
                return Verdict(
                    None,
                    f"未映射到分片清单中的任何分片（GPU {r.uuid or '未知'}），仅继续监测",
                    "未映射分片（仅监测）",
                    "",
                    budget_mib=(bb // MIB) if bb is not None else None,
                    shard_id=None,
                )
            held_ids = set()
            l_cfg = self.repo_sync.state.shard_launchers().get(spec.shard_id) or {}
            if isinstance(l_cfg.get("held_run_ids"), list):
                held_ids = {str(x) for x in l_cfg["held_run_ids"] if x}
            allowed_ids = spec.run_ids - held_ids
            shard_id = spec.shard_id
        return self.profile.evaluate(
            r, self.peaks, max_age, now,
            include_shield=include_shield,
            allowed_ids=allowed_ids,
            shard_id=shard_id,
        )

    def _enrich_sample_in_flight(self, s: ContainerSample):
        """将在途训练进程提取到的 --run-id 与本波清单及分片清单匹配，补全方法、估值与归属分片；
        并按本分片范围与契约 held_run_ids 精准判定本卡队列是否因非 OOM 失败而暂停新派发（杜绝跨分片/历史失败串染）。
        """
        manifest_by_id = {j.id: j for j in (self.manifest or [])}
        shard_by_run_id: dict[str, str] = {}
        if self.shard_plan is not None and self.shard_plan.shards:
            for sid, sp in self.shard_plan.shards.items():
                for rid in sp.run_ids:
                    shard_by_run_id[rid] = sid

        primary_uuid = s.visible_uuids[0] if s.visible_uuids else None
        card_shard = self.shard_plan.shard_id_for_gpu(primary_uuid) if (self.shard_plan and self.shard_plan.valid) else None
        card_spec = self.shard_plan.shards.get(card_shard) if (card_shard and self.shard_plan) else None
        launchers = self.repo_sync.state.shard_launchers()
        l_cfg = launchers.get(card_shard) if card_shard else None
        held_ids = {str(x) for x in (l_cfg.get("held_run_ids") or [])} if isinstance(l_cfg, dict) else set()

        # 0) 分片交接状态识别（如 A 卡 runtime.shard_launchers.A 声明了 run-training-shard-a.sh / wave1_shard_a.py / /tmp/ndos-shard-a-handoff.log）：
        #    等待旧队列释放锁且新 worker 尚未启动时 -> handoff_waiting=True（显示“等待交接”）；
        #    看到新 worker（如 wave1_shard_a.py）进程启动后 -> handoff_waiting=False、new_worker_alive=True，切换为新分片运行/排队状态。
        s.handoff_waiting = False
        s.new_worker_alive = False
        if isinstance(l_cfg, dict) and l_cfg.get("worker_script_name"):
            all_cmds = list(s.worker_cmdlines or ([s.worker_cmdline] if s.worker_cmdline else []))
            w_script = str(l_cfg["worker_script_name"])
            e_script = str(l_cfg.get("entry_script_name") or "")
            c_log = str(l_cfg.get("log_path") or "") or None
            new_w_alive = any(w_script in c for c in all_cmds)
            entry_alive = bool(e_script) and any(e_script in c for c in all_cmds)
            old_q_alive = any(("wave1_queue.py" in c or "run-training-adaptive" in c) for c in all_cmds)
            has_hlog = (c_log is not None and s.worker_log == c_log) or bool(s.handoff_log_exists)
            if new_w_alive:
                s.new_worker_alive = True
                s.handoff_waiting = False
                s.worker_kind = "shard"
                s.worker_id = card_shard
                if c_log:
                    s.worker_log = c_log
            elif entry_alive or (old_q_alive and has_hlog):
                s.new_worker_alive = False
                s.handoff_waiting = True
                s.worker_kind = "shard"
                s.worker_id = card_shard
                if c_log:
                    s.worker_log = c_log
                s.queue_dispatching = False
                s.queue_halt_reason = None

        # 1) 精准判定本卡非 OOM 暂停派发原因：
        #    - 若处于“等待交接”，以等待交接为主状态，不再用旧队列历史失败覆盖；
        #    - 若已读到本 worker 自身日志中的非 OOM 失败（且非契约隔离 held_run_ids），直接使用；
        #    - 仅当未找到本 worker 日志且无显式 halt_reason 时，才回退看磁盘 runs/failed/ 中属于本分片、非隔离、且发生在当前 worker 启动后的失败！
        if not s.handoff_waiting:
            if s.log_halt_reason:
                if s.log_halt_run_id and s.log_halt_run_id in held_ids:
                    s.queue_halt_reason = None
                else:
                    s.queue_halt_reason = s.log_halt_reason
            elif not s.queue_halt_reason and not s.worker_log and s.disk_failed_non_oom:
                for df in s.disk_failed_non_oom:
                    fjid = str(df.get("id") or "")
                    if not fjid or fjid in held_ids:
                        continue
                    if card_spec is not None and fjid not in card_spec.run_ids:
                        continue
                    f_mt = df.get("mtime")
                    if s.worker_started_at and isinstance(f_mt, (int, float)) and f_mt + 5 < float(s.worker_started_at):
                        continue
                    s.queue_halt_reason = f"非 OOM 失败：{fjid} ({df.get('reason', 'unknown')})"
                    break
            if s.worker_alive:
                s.queue_dispatching = False if s.queue_halt_reason else True

        if not s.in_flight_jobs:
            return

        from .rules import job_estimate_bytes

        gpu_by_uuid = {g.uuid: g for g in s.gpus if g.uuid}
        for g in s.gpus:
            g.active_jobs.clear()

        running_methods: list[str] = []
        enriched_list: list[dict] = []
        for item in s.in_flight_jobs:
            jid = str(item.get("id") or "")
            mj = manifest_by_id.get(jid)
            m_name = item.get("method") or (mj.method if mj else "")
            if mj is not None:
                m_name = mj.method
            is_pilot = bool(mj.pilot) if mj is not None else bool(item.get("pilot", False))
            est_b = int(item.get("estimate_bytes") or 0)
            if est_b <= 0 and mj is not None:
                calc_est = job_estimate_bytes(mj, self.peaks)
                if calc_est is not None:
                    est_b = int(calc_est)
            g_uuid = item.get("gpu_uuid") or primary_uuid
            gpu_shard = self.shard_plan.shard_id_for_gpu(g_uuid) if (self.shard_plan and self.shard_plan.valid) else None
            job_shard = shard_by_run_id.get(jid)
            enr = {
                "id": jid,
                "method": m_name,
                "pid": item.get("pid"),
                "pilot": is_pilot,
                "estimate_bytes": est_b,
                "gpu_uuid": g_uuid,
                "shard": job_shard,
                "in_shard": (job_shard == gpu_shard) if (job_shard and gpu_shard) else None,
            }
            if mj is not None and mj.case:
                enr["case"] = list(mj.case)
            enriched_list.append(enr)
            if m_name and m_name not in running_methods:
                running_methods.append(m_name)
            target_g = gpu_by_uuid.get(g_uuid) or (s.gpus[0] if s.gpus else None)
            if target_g is not None:
                target_g.active_jobs.append(ActiveAttempt(jid, m_name, is_pilot, est_b, pid=item.get("pid")))
        s.in_flight_jobs = enriched_list
        s.running_methods = running_methods

    def _evaluate(self, now):
        cards: dict[str, CardRow] = {}

        def add(r: GpuReading, inst: Optional[str], samp: Optional[ContainerSample] = None):
            k = r.key()
            row = cards.get(k)
            if row is None:
                row = cards[k] = CardRow(r)
            elif (r.source.startswith("容器") or r.source == "模拟容器") or (r.sampled_at or 0) > (row.reading.sampled_at or 0):
                # 容器内读数优先（更直接）；同源取更新的
                if not (row.reading.source.startswith("容器") and not r.source.startswith("容器")):
                    row.reading = r
            row.sources.add(r.source)
            if inst:
                row.instances.add(inst)
            if samp is not None:
                row.sample = samp

        if self.pre:
            for r in self.pre.cards:
                add(r, None, None)
        for name, s in self.samples.items():
            self._enrich_sample_in_flight(s)
            for r in s.gpus:
                add(r, name, s)
        race_active = self._mogb_race_active()
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        ad_cfg = self.repo_sync.state.admission_cfg()
        for row in cards.values():
            row.shard_id = self.shard_plan.shard_id_for_gpu(row.reading.uuid) if (self.shard_plan and self.shard_plan.valid) else None
            row.race_meta = None
            if race_active:
                role = row.shard_id or (getattr(row.sample, "worker_id", None) if row.sample else None)
                if role is None and self.race_snap and self.race_snap.readable:
                    for r_k, st_v in self.race_snap.statuses.items():
                        if isinstance(st_v, dict) and st_v.get("gpu_uuid") == row.reading.uuid:
                            role = r_k
                            break
                v, r_meta = race_mod.build_race_verdict(
                    role,
                    row.reading,
                    self.race_snap,
                    race_cfg,
                    admission_cfg=ad_cfg,
                    samp=row.sample,
                    now=now,
                    peaks=self.peaks,
                    repo_dir=self.cfg.sync.repo_dir,
                    archived_info=self.mogb_handoff_tracker.recent_archived_for(role, now),
                )
                row.race_meta = r_meta
                if isinstance(row.race_meta, dict):
                    _sid_e = role or row.shard_id
                    _inst_e = sorted(row.instances)[0] if row.instances else None
                    _sc_e = self.cfg.shield.for_target(shard_id=_sid_e, gpu_uuid=row.reading.uuid, instance_name=_inst_e)
                    row.race_meta["shield_allowed"] = self._shield_allowed_now(_sc_e)
            else:
                v = self._verdict(row.reading, now)
            inst_errs = [self.sample_err[nm] for nm in sorted(row.instances) if nm in self.sample_err]
            if inst_errs:
                v = Verdict(
                    None,
                    f"待复核：{inst_errs[0]}（显示的是旧快照）",
                    v.gate,
                    v.method,
                    v.need_mib,
                    v.exclusive_required,
                    v.exclusive_status,
                    budget_mib=v.budget_mib,
                    estimate_mib=v.estimate_mib,
                    projected_free_mib=v.projected_free_mib,
                    job_id=v.job_id,
                    shard_id=row.shard_id or v.shard_id,
                    job_need_mib=v.job_need_mib,
                    budget_floor_mib=v.budget_floor_mib,
                    raw_free_mib=row.reading.free_mib,
                    review_required=True,
                )
            row.verdict = v
        had_cards = bool(self.cards)
        self.cards = cards
        if (not had_cards) and self.cards:
            self.next_ops_status = min(self.next_ops_status, now)
        if race_active:
            obs = self.mogb_handoff_tracker.observe(now, self.cards, peaks=self.peaks, race_snap=self.race_snap)
            if obs.get("need_refresh_receipts"):
                self.next_peaks = min(self.next_peaks, now)
                self.next_race_poll = min(self.next_race_poll, now)
            # 若刚检测到归档，立刻刷新该卡的 race_meta 以便同拍即显示“已归档”及下一候选重评
            if obs.get("archived_roles"):
                for row in self.cards.values():
                    rm = getattr(row, "race_meta", None)
                    r_role = rm.get("role") if isinstance(rm, dict) else None
                    if r_role in obs["archived_roles"]:
                        v2, rm2 = race_mod.build_race_verdict(
                            r_role,
                            row.reading,
                            self.race_snap,
                            race_cfg,
                            admission_cfg=ad_cfg,
                            samp=row.sample,
                            now=now,
                            peaks=self.peaks,
                            repo_dir=self.cfg.sync.repo_dir,
                            archived_info=self.mogb_handoff_tracker.recent_archived_for(r_role, now),
                        )
                        row.race_meta = rm2
                        row.verdict = v2
            # 同一时刻只盯一张在线、空闲、无本项目训练进程的卡（带 512 MiB 防抖滞回与门槛下 4 GiB 加密采样）
            focus_inputs: dict[str, dict] = {}
            for row in self.cards.values():
                rm = getattr(row, "race_meta", None)
                if not (isinstance(rm, dict) and rm.get("mode") == "mogb_race"):
                    continue
                r_role = rm.get("role") or getattr(row, "shard_id", None)
                if not r_role:
                    continue
                insts = sorted(row.instances)
                focus_inputs[r_role] = {
                    "instance": insts[0] if insts else None,
                    "gpu_uuid": row.reading.uuid,
                    "raw_free_mib": row.reading.free_mib,
                    "budget_mib": row.verdict.budget_mib if (row.verdict and row.verdict.budget_mib is not None) else rm.get("worker_budget_mib"),
                    "train_active": bool(rm.get("live_train_subprocess")),
                    "halted": bool(rm.get("halted")),
                    "worker_online": bool(getattr(row.sample, "worker_alive", False)) if row.sample else bool(rm.get("worker_pid")),
                    "worker_stale": bool(rm.get("worker_stale")),
                    "stage": rm.get("stage"),
                    "candidate_run_id": rm.get("worker_run_id"),
                    "candidate_estimate_mib": rm.get("worker_estimate_mib"),
                    "candidate_need_mib": rm.get("worker_need_mib"),
                    "effective_threshold_mib": rm.get("effective_threshold_mib"),
                }
            prev_f = self.mogb_focus_watch.get("focus_role") if isinstance(self.mogb_focus_watch, dict) else None
            self.mogb_focus_watch = race_mod.select_focus_card(
                focus_inputs,
                prev_focus_role=prev_f,
                normal_interval_s=float(self.cfg.sampler.interval_s),
                fast_interval_s=min(2.0, float(self.cfg.sampler.interval_s)),
                non_focus_interval_s=max(15.0, float(self.cfg.sampler.interval_s) * 3.0),
            )
            # 若新焦点进入门槛下方 4 GiB 加密区，立即收紧其下次采样与竞跑状态轮询时间
            f_inst = self.mogb_focus_watch.get("focus_instance")
            if f_inst and self.mogb_focus_watch.get("sampling_mode") in ("fast_near_threshold", "handoff_verify"):
                fast_s = float(self.mogb_focus_watch.get("sample_interval_s") or 2.0)
                if f_inst in self.next_sample:
                    self.next_sample[f_inst] = min(self.next_sample[f_inst], now + fast_s)
                self.next_race_poll = min(self.next_race_poll, now + 3.0)
        else:
            self.mogb_focus_watch = None
        self._sync_handoff_timeline(now)

    def target_verdict(self, name: str, now) -> tuple[Optional[GpuReading], Verdict]:
        s = self.samples.get(name)
        if s is None or not s.gpus:
            err = self.sample_err.get(name, "尚未采样")
            return None, Verdict(None, f"待复核：{err}", "—")
        r = s.gpus[0]
        row = self.cards.get(r.key())
        if self._mogb_race_active() and row is not None and row.verdict is not None:
            v = row.verdict
        else:
            v = self._verdict(r, now)
        if name in self.sample_err:
            v = Verdict(None, f"待复核：{self.sample_err[name]}（显示的是旧快照）", v.gate, v.method, v.need_mib)
        return r, v

    # ------------------------------------------------------------------ 已分配实例处理
    def _standing_training_instances(self) -> list[str]:
        out = []
        for p, t in self.targets():
            if t is None:
                s = self.samples.get(p.name)
                if s and s.work_state == "训练运行中":
                    out.append(p.name)
        return out

    def _effective_cooldown_s(self) -> tuple[int, str]:
        a = self.cfg.apply
        base = a.swap_cooldown_s
        if not a.sticky_backoff or self.st.sticky_streak < 2:
            return base, ""
        cur_v = self.pre.cluster_vgpu_used if self.pre else None
        if cur_v is not None and self.st.vgpu_at_swap is not None and cur_v != self.st.vgpu_at_swap:
            return base, f"集群共享槽位变化({self.st.vgpu_at_swap}→{cur_v})，提前解除退避"
        wait = min(a.max_sticky_cooldown_s, base * (2 ** (self.st.sticky_streak - 1)))
        return wait, f"连续{self.st.sticky_streak}次同卡，智能退避{wait // 60}m(槽位变化即提前)"

    def _select_anchor_name(self) -> Optional[str]:
        """双槽蛙跳模式下，选出条件最优的 1 个作为优胜驻守卡（不参与换卡），其余作为侦察卡轮换。"""
        active_reqs = self.st.active_requests()
        running_t = [t for t in active_reqs if t.state in RUNNING_STATES and t.card_uuid]
        max_slots = max(1, getattr(self.cfg.apply, "max_active_slots", 1))
        if len(running_t) == 1 and max_slots >= 2:
            # 当第 2 个机动槽尚未创建（且配额未满）或刚创建尚未完成首次采样时，保留当前唯一驻守卡不拆台
            has_pending_partner = len(active_reqs) >= 2 and any(
                x.state not in RUNNING_STATES or not x.card_uuid for x in active_reqs
            )
            can_open_partner = (len(active_reqs) < max_slots) and (self._quota_block() is None) and (not self.cfg.apply.reuse_instances)
            if has_pending_partner or can_open_partner:
                return running_t[0].name
        if len(running_t) < 2:
            return None
        standing_uuids = {
            self.samples[p.name].visible_uuids[0]
            for p, xt in self.targets()
            if xt is None and self.samples.get(p.name) and self.samples[p.name].visible_uuids
        }
        seen_tool_uuids: set[str] = set()
        scored = []
        for idx, t in enumerate(running_t):
            s = self.samples.get(t.name)
            r = s.gpus[0] if (s and s.gpus) else None
            dup = (t.card_uuid in standing_uuids) or (t.card_uuid in seen_tool_uuids)
            if t.card_uuid:
                seen_tool_uuids.add(t.card_uuid)
            shielding = 1 if (r and getattr(r, "shield_mib", 0) > 0) else 0
            procs = (r.procs if (r and r.procs is not None) else 99)
            low_proc = 1 if procs <= 4 else 0
            eff_mem = (r.projected_free_mib() or 0) if r else -999999
            score_mem = eff_mem - procs * 1536 if r else -999999
            scored.append(((0 if dup else 1, shielding, low_proc, score_mem, -idx), t.name))
        scored.sort(reverse=True)
        return scored[0][1]

    def _stop_shield_if_any(self, p: RequestInfo, r: Optional[GpuReading] = None, keep_observer: bool = False):
        if r is not None and getattr(r, "shield_mib", 0) == 0 and (keep_observer or p.name not in self.next_shield_touch):
            return
        try:
            cmd = sh.release_holder_command() if keep_observer else sh.stop_command()
            self.sampler.run(p, rs.tagged(cmd, "shield_stop"), 15)
            if not keep_observer:
                self.next_shield_touch.pop(p.name, None)
            if r is not None and getattr(r, "shield_mib", 0) > 0:
                tail = "（保留 0 显存交接观察进程）" if keep_observer else ""
                self.log(f"[护航] 已释放 {p.name} 上的护航显存（{r.shield_mib} MiB），准备交接{tail}")
        except Exception:  # noqa: BLE001
            pass

    def _shield_cfg_for(self, p: RequestInfo, r: Optional[GpuReading], v: Optional[Verdict]):
        card_shard = (
            (v.shard_id if v else None)
            or (self.shard_plan.shard_id_for_gpu(r.uuid) if (r and self.shard_plan and self.shard_plan.valid) else None)
        )
        return card_shard, self.cfg.shield.for_target(shard_id=card_shard, gpu_uuid=(r.uuid if r else None), instance_name=p.name)

    def _shield_allowed_now(self, sc) -> bool:
        if self.repo_sync.state.is_unknown_schema_version():
            return False
        if self._mogb_race_active():
            return bool(sc.enabled and getattr(sc, "allow_in_mogb_race", False))
        return bool(sc.enabled)

    def _manage_shield(self, p: RequestInfo, r: Optional[GpuReading], v: Verdict, is_dup: bool, now: float,
                       force_observe_only: bool = False):
        if r is None:
            return
        card_shard, sc = self._shield_cfg_for(p, r, v)
        # 未知契约只读模式下或 MOGB 竞跑未显式开启 allow_in_mogb_race 的卡：严格禁止护航并释放残留占位！
        if not self._shield_allowed_now(sc) or is_dup:
            if getattr(r, "shield_mib", 0) > 0 or p.name in self.next_shield_touch:
                self._stop_shield_if_any(p, r, keep_observer=False)
            return
        cur_s = self.samples.get(p.name)
        is_training_here = bool(cur_s and race_mod.has_live_train_subprocess(cur_s))
        if is_training_here and not sc.handoff_observer:
            if getattr(r, "shield_mib", 0) > 0:
                self._stop_shield_if_any(p, r, keep_observer=False)
            return
        # 开启 handoff_observer 时，shield.py 自身在检测到训练进程时保证 0 MiB 占卡，无需设 observe_only=True，
        # 这样当前场次一退出即可在 0.5s 内立刻锁住释放出来的显存，不必等 25s 下次续租！
        need_mib = int(v.need_mib or 26624)
        next_need_mib = int(max(26624, getattr(v, "job_need_mib", None) or need_mib))
        eff_free = r.projected_free_mib() or 0
        # 若在竞跑模式下预计可用已达本场门槛，强制仅观察不占位，把显存让给 race.py 派发！
        if self._mogb_race_active() and eff_free >= next_need_mib:
            force_observe_only = True
            if getattr(r, "shield_mib", 0) > 0:
                self._stop_shield_if_any(p, r, keep_observer=bool(sc.handoff_observer))
        observe_only = bool(force_observe_only) if sc.handoff_observer else bool(is_training_here or force_observe_only)
        if is_training_here and getattr(r, "shield_mib", 0) > 0:
            self._stop_shield_if_any(p, r, keep_observer=True)

        # 0 显存观察模式（如分片 A MOGB）在训练运行期与等待期持续续租观察进程；普通模式仅在预计可用达触发水位时启动护航
        ext_procs = r.procs if (r.procs is not None and r.procs_trusted is not False) else 999
        should_touch = bool(sc.handoff_observer) or (eff_free >= sc.trigger_free_mib and ext_procs <= sc.max_ext_procs)
        if should_touch:
            need_changed = self.last_shield_need.get(p.name) != next_need_mib
            if (not need_changed) and now < self.next_shield_touch.get(p.name, 0):
                return
            self.last_shield_need[p.name] = next_need_mib
            params = {
                "need_mib": need_mib,
                "next_need_mib": next_need_mib,
                "trigger_free_mib": sc.trigger_free_mib,
                "headroom_mib": sc.headroom_mib,
                "min_headroom_mib": sc.min_headroom_mib,
                "chunk_mib": sc.chunk_mib,
                "max_hold_mib": sc.max_hold_mib,
                "max_hold_s": sc.max_hold_s,
                "lease_ttl_s": sc.lease_ttl_s,
                "cooldown_s": sc.cooldown_s,
                "max_ext_procs": sc.max_ext_procs,
                "abort_below_mib": sc.abort_below_mib,
                "handoff_observer": bool(sc.handoff_observer),
                "observe_only": observe_only,
                "watch_interval_s": float(sc.watch_interval_s),
                "worker_priority_grace_s": float(sc.worker_priority_grace_s),
                "next_candidate_run_id": v.job_id or "",
                "shard": card_shard or "",
            }
            try:
                rc, out = self.sampler.run(p, rs.tagged(sh.start_or_touch_command(params), "shield_touch"), 20)
                self.next_shield_touch[p.name] = now + 25
                dur_txt = f"{sc.max_hold_s / 3600:.1f}h" if sc.max_hold_s >= 3600 else f"{sc.max_hold_s // 60}m"
                shard_txt = f"[分片{card_shard}] " if card_shard else ""
                if rc == 0 and "__SHIELD_STARTED__" in out:
                    if observe_only:
                        self.log(
                            f"[观察] {shard_txt}{p.name} 已启动 0 显存交接观察进程（0.5s 监测退出与交接时间线，下场门槛 {next_need_mib} MiB，训练期不占显存）"
                        )
                    else:
                        self.log(
                            f"[护航] {shard_txt}{p.name} 预计可用达 {eff_free} MiB（外部 {ext_procs} 进程），"
                            f"已开启柔性显存护航（目标 ≥ {next_need_mib} MiB，缓冲 {sc.headroom_mib} MiB，最长 {dur_txt}）"
                        )
                elif "__SHIELD_FAILED__" in out:
                    tail = (out.split("__SHIELD_FAILED__")[-1].strip().splitlines() or ["未知原因"])[-1][:120]
                    self.log(f"[护航] {shard_txt}{p.name} 护航/观察进程未能驻留：{tail}")
            except Exception:  # noqa: BLE001
                self.next_shield_touch[p.name] = now + 30

    def _handle_targets(self, now, wid):
        standing_running = self._standing_training_instances()
        if standing_running and self.cfg.apply.stop_when_any_training:
            names = ", ".join(standing_running)
            self.notify(f"standing-train:{wid}:{names}", "常驻实例已开始训练", f"检测到常驻实例 {names} 内训练已启动，自动暂停机动换卡")

        anchor_name = self._select_anchor_name()
        seen_running_uuids: dict[str, str] = {}
        for p0, xt0 in self.targets():
            if xt0 is None and self.samples.get(p0.name) and self.samples[p0.name].visible_uuids:
                seen_running_uuids[self.samples[p0.name].visible_uuids[0]] = p0.name

        winner_name: Optional[str] = None
        for p, t in self.targets():
            r, v = self.target_verdict(p.name, now)
            race_shield_released = False
            if (self._mogb_race_active() or self.repo_sync.state.is_unknown_schema_version()) and r is not None:
                _sid_m, sc_m = self._shield_cfg_for(p, r, v)
                if not self._shield_allowed_now(sc_m):
                    if getattr(r, "shield_mib", 0) > 0 or p.name in self.next_shield_touch:
                        self._stop_shield_if_any(p, r, keep_observer=False)
                elif getattr(r, "shield_mib", 0) > 0:
                    # 竞跑单卡护航双保险：预计可用已达当前候选门槛时，控制器也立即释放占位子进程（保留 0 显存观察器）
                    target_need = int(getattr(v, "job_need_mib", None) or v.need_mib or 26624)
                    if (r.projected_free_mib() or 0) >= target_need:
                        self._stop_shield_if_any(p, r, keep_observer=bool(sc_m.handoff_observer))
                        race_shield_released = True
            is_dup = False
            if t is not None and r is not None and self.cfg.apply.avoid_duplicate_uuid:
                prev_holder = seen_running_uuids.get(r.uuid)
                if prev_holder and prev_holder != p.name:
                    is_dup = True
                    v = Verdict(
                        False,
                        f"与实例 {prev_holder} 分到同一物理卡 {r.uuid}；{v.reason}",
                        v.gate,
                        v.method,
                        v.need_mib,
                        v.exclusive_required,
                        v.exclusive_status,
                        v.budget_mib,
                        v.estimate_mib,
                        v.projected_free_mib,
                    )
                elif r.uuid:
                    seen_running_uuids[r.uuid] = p.name
            if t is not None:
                if v.ok:
                    if t.state != ReqState.RUNNABLE.value:
                        self.log(f"{t.name}：{t.state} → {ReqState.RUNNABLE.value}（{v.reason}）")
                    t.state = ReqState.RUNNABLE.value
                    self.bad_since.pop(p.name, None)
                    self.st.sticky_streak = 0
                else:
                    if t.state == ReqState.RUNNABLE.value:
                        self.log(f"{t.name}：{ReqState.RUNNABLE.value} → 已分配，等待显存（{v.reason}）")
                    t.state = ReqState.ALLOCATED.value
                    if v.ok is False:
                        self.bad_since.setdefault(p.name, now)
            if v.ok and r is not None:
                c_sid_ok = v.shard_id or (self.shard_plan.shard_id_for_gpu(r.uuid) if (self.shard_plan and self.shard_plan.valid) else None)
                sc_ok = self.cfg.shield.for_target(shard_id=c_sid_ok, gpu_uuid=r.uuid, instance_name=p.name)
                keep_obs = bool(sc_ok.enabled and sc_ok.handoff_observer and t is None)
                # 交接规则：若该卡上有显存护航占用，先释放护航显存，再用 nvidia-smi 复核真实空闲量！
                if getattr(r, "shield_mib", 0) > 0:
                    self._stop_shield_if_any(p, r, keep_observer=keep_obs)
                    try:
                        s_re = self.sampler.sample(p)
                    except Exception as e:  # noqa: BLE001
                        s_re = ContainerSample(False, now, error=f"{type(e).__name__}: {e}")
                    if not s_re.ok or not s_re.gpus:
                        self.sample_err[p.name] = s_re.error or "护航释放后复核失败"
                        if t is not None:
                            t.state = ReqState.ALLOCATED.value
                        self._evaluate(now)
                        self.log(f"[护航复核] {p.name} 释放护航后 nvidia-smi 复核失败（{s_re.error}），显示待复核")
                        continue
                    self.samples[p.name] = s_re
                    r = s_re.gpus[0]
                    v = self._verdict(r, now, include_shield=False)
                    self._evaluate(now)
                    if not v.ok:
                        if t is not None:
                            t.state = ReqState.ALLOCATED.value
                            if v.ok is False:
                                self.bad_since.setdefault(p.name, now)
                        self.log(f"[护航复核] {p.name} 释放护航后实测空闲 {r.free_mib} MiB 暂未达标（{v.reason}），继续等待显存")
                        continue
                else:
                    if keep_obs:
                        # 满足准入时让现有 worker 优先派发，护航不抢占，但保持 0 显存观察进程续租以记录下场启动与首次 GPU 占用
                        self._manage_shield(p, r, v, is_dup=is_dup, now=now, force_observe_only=True)
                    else:
                        self._stop_shield_if_any(p, r)
                winner_name = winner_name or p.name
                win_key = t.window_id if t else (wid or "reuse")
                waiting_queues = [x.name for x, xt in self.targets() if xt is None and x.name != p.name
                                  and (self.samples.get(x.name) and self.samples[x.name].work_state == "队列等待中")]
                body = (f"实例 {p.name}；入口 {p.entry_url or '见平台开发环境页'}；物理卡 {r.uuid}；"
                        f"实测空闲 {r.free_mib} MiB / {r.total_mib} MiB；预算 B = {v.budget_mib} MiB；依据：{v.gate}；{v.reason}")
                if waiting_queues and not (self.cfg.resume.enabled and self.cfg.resume.handoff_idle_queue):
                    body += f"。注意：常驻实例 {', '.join(waiting_queues)} 正在等卡，启动新卡前请先停掉旧队列防冲突！"
                if not self.cfg.resume.enabled and self.cfg.profile.kind == "ndos_e5":
                    body += f"。手动启动：{rs.manual_command(self.cfg.resume)}"
                self.notify(f"runnable:{win_key}:{p.name}:{r.uuid}", "显存达标", body)
                self._maybe_resume(p, t, now)
                if self.cfg.apply.finish_at == "runnable" and t is not None:
                    if (not self.cfg.resume.enabled) or self.st.resume.get("phase") in (rs.QUEUE_STARTED, rs.TRAINING, rs.RUN_COMPLETED):
                        self.st.done_window = t.window_id
            elif v.ok is False:
                if self.st.resume.get("instance") == p.name and self.st.resume.get("phase") == rs.CARD_OK:
                    self.st.resume.clear()
                sharded_mode = bool(self.shard_plan and self.shard_plan.valid)
                standing_running_uuids = {
                    self.samples[nm].visible_uuids[0]
                    for nm in standing_running
                    if self.samples.get(nm) and self.samples[nm].visible_uuids
                }
                # 双卡分片模式下，另一张物理卡开跑（如 B 卡跑 ADB）绝不误停本卡（如 A 卡等 MOGB）的显存护航！
                stop_by_standing = (
                    (bool(r and r.uuid and r.uuid in standing_running_uuids))
                    if sharded_mode else bool(standing_running)
                )
                if stop_by_standing:
                    c_sid_st = v.shard_id or (self.shard_plan.shard_id_for_gpu(r.uuid) if (r and self.shard_plan and self.shard_plan.valid) else None)
                    sc_st = self.cfg.shield.for_target(shard_id=c_sid_st, gpu_uuid=(r.uuid if r else None), instance_name=p.name)
                    if sc_st.enabled and sc_st.handoff_observer and t is None:
                        self._manage_shield(
                            p, r, v, is_dup=is_dup, now=now,
                            force_observe_only=not bool(getattr(sc_st, "allow_in_mogb_race", False)),
                        )
                    else:
                        self._stop_shield_if_any(p, r)
                elif not race_shield_released:
                    self._manage_shield(p, r, v, is_dup=is_dup, now=now)

            if t is not None and v.ok is False and not self._legacy_actions_disabled():
                cur_s_idle = self.samples.get(p.name)
                has_running_here = bool(cur_s_idle and cur_s_idle.work_state == "训练运行中") or (
                    self.st.resume.get("instance") == p.name
                    and self.st.resume.get("phase") in (rs.TRAINING, rs.QUEUE_STARTED)
                )
                if has_running_here:
                    self.idle_since.pop(p.name, None)
                else:
                    self.idle_since.setdefault(p.name, now)
                if (standing_running and self.cfg.apply.stop_when_any_training) or (winner_name and winner_name != p.name):
                    # 常驻实例已开跑或另一槽位已胜出达标：释放多余的临时抽卡实例归还配额
                    self._stop_shield_if_any(p, r)
                    if self._release_unsafe_reason(p, t) is None:
                        try:
                            self.platform.release(t.instance_id or p.instance_id)
                            self.sampler.close_instance(p.name)
                            self.samples.pop(p.name, None)
                            self.bad_since.pop(p.name, None)
                            self.idle_since.pop(p.name, None)
                            self.unblock(f"sample:{p.name}")
                            why_rel = "另一实例已达标开跑" if winner_name else "常驻实例已开始训练"
                            t.closed, t.state, t.close_reason = True, ReqState.RELEASED.value, f"{why_rel}，释放多余抽卡槽"
                            self.log(f"{why_rel}，已自动释放多余临时实例 {p.name}")
                        except PlatformError:
                            pass
                elif self._maybe_idle_release(p, t, now, has_running_here):
                    continue
                elif anchor_name and p.name == anchor_name:
                    # 优胜驻守卡保留监控（若有护航则持续护航），由另一侦察槽负责轮换摸排新卡
                    if getattr(r, "shield_mib", 0) > 0:
                        self.phase = f"双槽蛙跳 + 柔性护航驻守：{p.name}（预计可用 {r.projected_free_mib()} MiB，锁住 {r.shield_mib} MiB）"
                    continue
                else:
                    if getattr(r, "shield_mib", 0) > 0:
                        # 正在积极护航高水位卡时不中途换卡拆台
                        self.phase = f"柔性护航守卡中：{p.name}（实测空闲 {r.free_mib} MiB + 护航锁住 {r.shield_mib} MiB → 预计 {r.projected_free_mib()} MiB）"
                        continue
                    self._maybe_swap(p, t, v, now, wid, is_dup=is_dup)
            elif t is not None and v.ok is True:
                self.idle_since.pop(p.name, None)

        # 若当前尚无达标实例且未进入队列/训练阶段，将续跑五阶段显式置为“等待显存”
        if not winner_name and self.cfg.profile.kind == "ndos_e5":
            if standing_running:
                if self.st.resume.get("phase") not in (rs.TRAINING, rs.RUN_COMPLETED):
                    self.st.resume.update(phase=rs.TRAINING, instance=standing_running[0], detail="检测到常驻实例训练子进程正在运行")
            elif self.st.resume.get("phase") in (None, rs.OFF, rs.WAITING_VRAM):
                self.st.resume.update(phase=rs.WAITING_VRAM, detail="等待候选卡达到显存准入门槛（B ≥ 26 GiB）")

        # 若某张卡本轮刚胜出达标，顺手释放同物理卡或非分片模式下其他实例上的护航显存，并清理多余临时抽卡槽
        if winner_name:
            sharded_mode = bool(self.shard_plan and self.shard_plan.valid)
            win_s = self.samples.get(winner_name)
            win_uuid = win_s.visible_uuids[0] if (win_s and win_s.visible_uuids) else None
            for p2, t2 in self.targets():
                if p2.name != winner_name:
                    s2 = self.samples.get(p2.name)
                    u2 = s2.visible_uuids[0] if (s2 and s2.visible_uuids) else None
                    same_gpu_as_winner = bool(win_uuid and u2 and win_uuid == u2)
                    if (not sharded_mode) or same_gpu_as_winner or (t2 is not None):
                        self._stop_shield_if_any(p2)
                    if t2 is not None and t2.state != ReqState.RUNNABLE.value and self._release_unsafe_reason(p2, t2) is None:
                        try:
                            self.platform.release(t2.instance_id or p2.instance_id)
                            self.sampler.close_instance(p2.name)
                            self.samples.pop(p2.name, None)
                            self.bad_since.pop(p2.name, None)
                            t2.closed, t2.state, t2.close_reason = True, ReqState.RELEASED.value, "另一实例已达标，释放多余抽卡槽"
                            self.log(f"实例 {winner_name} 已达标，自动释放多余临时实例 {p2.name}")
                        except PlatformError:
                            pass

    def _maybe_idle_release(self, p: RequestInfo, t: TrackedRequest, now: float, has_running: bool) -> bool:
        """第 4.3/4.4 节：实例连续 idle_release_s（45 分钟）无运行中任务且无可放下任务 -> 释放归还平台。
        已在跑训练的实例或 legacy_launchers_enabled=false（MOGB 竞跑期）任何情况下都不自动释放。
        """
        if self._legacy_actions_disabled():
            return False
        idle_lim = int(getattr(self.cfg.apply, "idle_release_s", 0) or 0)
        if idle_lim <= 0 or has_running:
            return False
        since = self.idle_since.get(p.name)
        if since is None or (now - since) < idle_lim:
            return False
        reason = self._release_unsafe_reason(p, t)
        if reason is not None:
            return False
        self._stop_shield_if_any(p)
        try:
            self.platform.release(t.instance_id or p.instance_id)
        except PlatformError as e:
            self.block(f"keep:{p.name}", f"空闲释放 {p.name} 失败：{e}，保留实例")
            return False
        self.sampler.close_instance(p.name)
        self.samples.pop(p.name, None)
        self.bad_since.pop(p.name, None)
        self.idle_since.pop(p.name, None)
        self.unblock(f"sample:{p.name}")
        t.closed, t.state, t.close_reason = True, ReqState.RELEASED.value, f"连续空闲超 {idle_lim // 60} 分钟且无可放下任务，已释放归还平台"
        self.last_release_ts = now
        self.next_platform = now
        self.log(f"空闲释放：{p.name} 连续 {int(now - since)}s 无运行任务且无法放下任务，已释放归还平台")
        return True

    def _maybe_swap(self, p: RequestInfo, t: TrackedRequest, v: Verdict, now, wid, is_dup: bool = False):
        if self._legacy_actions_disabled():
            self.phase = "MOGB 竞跑只读监控（已禁用换卡与自动释放）"
            return
        a = self.cfg.apply
        if a.on_bad_card != "swap":
            self.phase = f"留在 {p.name} 上等待：{v.reason}"
            return
        if not self.in_window or t.window_id != wid:
            return
        can_act, no_fit_rem = self._update_no_fit_gate(now)
        if not can_act:
            if not self._has_pending_tasks():
                self.phase = "任务池已无待跑任务，暂停换卡"
            else:
                self.phase = f"等待连续无法放下满 {a.no_fit_wait_s // 60}m 再换卡（还需 {no_fit_rem}s）"
            return
        swaps_1h, swaps_24h = self._swap_counts(now)
        max_h = int(getattr(a, "max_swaps_per_hour", 0) or 0)
        max_d = int(getattr(a, "max_swaps_per_day", 0) or 0)
        if max_h > 0 and swaps_1h >= max_h:
            self.block("swap_rate", f"已达每小时换卡上限（{swaps_1h}/{max_h}），留在 {p.name} 上等待")
            self.phase = f"每小时换卡已达上限（{swaps_1h}/{max_h}）"
            return
        if max_d > 0 and swaps_24h >= max_d:
            self.block("swap_rate", f"已达每日换卡上限（{swaps_24h}/{max_d}），留在 {p.name} 上等待")
            self.phase = f"每日换卡已达上限（{swaps_24h}/{max_d}）"
            return
        self.unblock("swap_rate")
        used = self.st.swaps.get(t.window_id, 0)
        if used >= a.max_swaps_per_window:
            self.block("swap", f"本窗口换卡次数已用完（{used}/{a.max_swaps_per_window}），留在 {p.name} 上等待")
            return
        if now < self.settle_until or (self.last_release_ts and now - self.last_release_ts < a.swap_grace_s):
            self.phase = "等待平台释放配额刷新..."
            return
        eff_cd, cd_note = self._effective_cooldown_s()
        hold_mode = a.hold_distinct_bad_card and not is_dup
        need_hold = max(a.swap_grace_s, eff_cd) if hold_mode else a.swap_grace_s
        elapsed = now - self.bad_since.get(p.name, now)
        if elapsed < need_hold:
            rem = int(need_hold - elapsed)
            if hold_mode:
                self.phase = f"双卡监控中：{p.name} 暂未达标（{rem}s 后换卡重试{('；' + cd_note) if cd_note else ''}）"
            return
        if not hold_mode and self.st.last_swap_ts and now - self.st.last_swap_ts < eff_cd:
            return
        reason = self._release_unsafe_reason(p, t)
        if reason:
            self.block(f"keep:{p.name}", f"保留实例 {p.name}：{reason}")
            return
        self._stop_shield_if_any(p)
        try:
            self.platform.release(t.instance_id or p.instance_id)
        except PlatformError as e:
            self.block(f"keep:{p.name}", f"释放 {p.name} 失败：{e}，保留实例")
            return
        self.sampler.close_instance(p.name)
        self.samples.pop(p.name, None)
        self.bad_since.pop(p.name, None)
        self.idle_since.pop(p.name, None)
        t.closed, t.state, t.close_reason = True, ReqState.RELEASED.value, f"换卡：{v.reason}"
        self.st.swaps[t.window_id] = used + 1
        self.st.swap_timestamps.append(float(now))
        self.st.vgpu_at_swap = self.pre.cluster_vgpu_used if self.pre else None
        self.last_release_ts = now
        if hold_mode:
            # 持卡模式下已在释放前等足了冷却时长，仅留 3 秒让平台刷新配额即可重申
            self.st.last_swap_ts = None
            self.settle_until = now + 3
        else:
            self.st.last_swap_ts = now
        self.log(f"换卡：已释放本工具新建的 {p.name}（{v.reason}），本窗口第 {used + 1} 次{('；' + cd_note) if cd_note else ''}")
        self.next_platform = now  # 尽快同步后重新申请

    def _release_unsafe_reason(self, p: RequestInfo, t: TrackedRequest) -> Optional[str]:
        if not t.created_by_tool:
            return "不是本工具新建的实例"
        if t.window_id != self.st.window_id:
            return "不是本轮窗口新建的实例"
        if not self.platform.caps.release_supported:
            return "平台释放操作未实现/未验证"
        if not self.real_submit_allowed():
            return "真实平台操作未授权"
        if self.st.resume.get("instance") == p.name and self.st.resume.get("phase") not in (None, rs.OFF, rs.WAITING_VRAM, rs.CARD_OK, rs.BLOCKED):
            return "该实例上已启动续跑"
        try:
            rc, out = self.sampler.run(p, rs.tagged(
                f"pgrep -af '{rs.ALIVE_PROC_REGEX}' || true", "busy"), 30)
        except Exception:  # noqa: BLE001
            return "无法确认实例内是否有训练"
        if rc is None or out.strip():
            return "实例内有运行中的训练进程" if out.strip() else "无法确认实例内是否有训练"
        try:
            rc, out = self.sampler.run(p, rs.tagged(f"test -d '{self.cfg.resume.resume_dir}' && echo __OK__", "shared"), 30)
        except Exception:  # noqa: BLE001
            rc, out = None, ""
        if rc != 0 or "__OK__" not in out:
            return "共享盘不可核实，可能有待保存数据"
        return None

    # ------------------------------------------------------------------ 续跑（兼容单队列与双卡分片）
    def _maybe_resume(self, p: RequestInfo, t: Optional[TrackedRequest], now):
        rsd = self.st.resume
        if self.cfg.profile.kind != "ndos_e5":
            return
        cur_s = self.samples.get(p.name)
        gpu_uuid = (cur_s.visible_uuids[0] if (cur_s and cur_s.visible_uuids) else None)

        # MOGB 竞跑或 legacy_launchers_enabled=false：禁用旧启动入口，保留现有 race.py worker 不重复启动
        if self._legacy_actions_disabled():
            ir = self.instance_resume.setdefault(p.name, {})
            race_cfg = self.repo_sync.state.mogb_race_cfg()
            role = self.shard_plan.shard_id_for_gpu(gpu_uuid) if (self.shard_plan and self.shard_plan.valid and gpu_uuid) else (cur_s.worker_id if cur_s else None)
            if cur_s and (cur_s.worker_alive or cur_s.train_pids):
                ir.update(
                    phase="MOGB 竞跑监控中",
                    instance=p.name,
                    detail=f"race.py worker（角色 {role or '?'}）存活，继续监测不重复启动（旧启动入口已禁用）",
                    log=cur_s.worker_log,
                    at=now,
                )
            else:
                rec_cmd = f"bash {race_cfg.get('root', '')}/{race_cfg.get('launcher', 'run-mogb-race.sh')} {role or 'A'}" if race_cfg.get("root") else "请核查契约"
                ir.update(
                    phase="等待恢复（只读）",
                    instance=p.name,
                    detail=f"未检测到 race.py（legacy_launchers_enabled=false），恢复入口：{rec_cmd}",
                    at=now,
                )
            return

        # 分片模式：分片清单存在时关闭全量入口自动启动，仅按契约 shard_launchers 对映射分片启动
        sharded_mode = bool(self.shard_plan is not None)
        if sharded_mode:
            ir = self.instance_resume.setdefault(p.name, {})
            if cur_s and cur_s.handoff_waiting:
                ir.update(phase="等待交接", instance=p.name, detail="等待旧队列释放锁，待新分片 worker 启动（训练端已安排接续，不重复启动）", log=cur_s.worker_log, at=now)
                return
            if cur_s and (cur_s.worker_alive or cur_s.train_pids or cur_s.work_state in ("队列等待中", "训练运行中")):
                phase = rs.TRAINING if (cur_s.train_pids or cur_s.work_state == "训练运行中") else rs.QUEUE_STARTED
                detail = (
                    f"容器内已有 worker（{cur_s.worker_kind or 'queue'}{':' + cur_s.worker_id if cur_s.worker_id else ''}），继续监测不重复启动"
                )
                if cur_s.queue_halt_reason:
                    detail += f"；{cur_s.queue_halt_reason}"
                ir.update(phase=phase, instance=p.name, detail=detail, log=cur_s.worker_log, at=now)
                return
            if not self.shard_plan.valid:
                ir.update(phase=rs.BLOCKED, instance=p.name, detail="分片清单校验未通过，关闭全量与分片自动启动", at=now)
                return
            spec = self.shard_plan.match_gpu(gpu_uuid)
            if spec is None:
                ir.update(phase=rs.CARD_OK, instance=p.name, detail=f"未映射到分片（UUID={gpu_uuid or '未知'}），继续监测不启动", at=now)
                return
            launchers = self.repo_sync.state.shard_launchers()
            launcher = launchers.get(spec.shard_id)
            if not launcher:
                ir.update(phase=rs.CARD_OK, instance=p.name, detail=f"契约未声明分片 {spec.shard_id} 启动入口，继续监测不启动", at=now)
                return
            if self.st.dispatch_halted:
                ir.update(phase=rs.BLOCKED, instance=p.name, detail="监控端存在严重告警，已停止分片新启动", at=now)
                return
            if not self.cfg.resume.enabled:
                ir.update(phase=rs.CARD_OK, instance=p.name, detail=f"分片 {spec.shard_id} 显存达标（自动续跑关闭）", at=now)
                return
            if ir.get("phase") == rs.BLOCKED and now - ir.get("at", 0) < 600:
                return
            if ir.get("phase") in (rs.QUEUE_STARTED, rs.TRAINING, rs.CHECKING):
                return
            ir.update(phase=rs.CHECKING, instance=p.name, at=now)
            owner = {"instance": p.name, "shard": spec.shard_id, "uuid": gpu_uuid,
                     "at": self.now_dt(now).isoformat(timespec="seconds"), "tool": "agw"}
            res = rs.run_shard_checks(self.sampler, p, self.cfg.resume, self.cfg.peaks, spec.shard_id, launcher, self.cfg.template.kind, owner)
            ir.update(phase=res.phase, detail=res.detail, checks=res.checks, log=res.log_path, at=now)
            if res.phase == rs.BLOCKED:
                self.notify(f"shard-blocked:{p.name}:{spec.shard_id}:{res.detail}", f"分片 {spec.shard_id} 未启动", f"{p.name}：{res.detail}")
            else:
                self.notify(f"shard-started:{p.name}:{spec.shard_id}:{res.log_path}", f"分片 {spec.shard_id} 已启动",
                            f"{p.name}：{res.detail}，日志 {res.log_path}")
            return

        if self.st.dispatch_halted:
            rsd.update(phase=rs.BLOCKED, instance=p.name, detail="触发严重告警（哈希/契约漂移或重试耗尽），已停止派发新任务", at=now)
            return
        if not self.cfg.resume.enabled:
            if rsd.get("phase") in (None, rs.OFF, rs.WAITING_VRAM):
                rsd.update(phase=rs.CARD_OK, instance=p.name, detail="显存已达标（自动续跑关闭，已给出手动启动命令）")
            return
        if rsd.get("phase") in (rs.QUEUE_STARTED, rs.TRAINING, rs.RUN_COMPLETED, rs.CHECKING):
            return
        # 若达标的是常驻实例本身，且其内部原有队列已在等待/运行，直接交由原有队列放行，不重复启动
        if t is None and self.cfg.resume.handoff_idle_queue and cur_s and cur_s.work_state in ("队列等待中", "训练运行中"):
            phase = rs.TRAINING if cur_s.work_state == "训练运行中" else rs.QUEUE_STARTED
            rsd.update(phase=phase, instance=p.name, detail="常驻实例自身队列 PID 存活，等待自动放行训练", log=cur_s.worker_log, at=now)
            self.next_progress = now + 10
            if self.window:
                self.st.done_window = self.window.wid
            return
        if rsd.get("phase") == rs.BLOCKED and rsd.get("instance") == p.name and now - rsd.get("at", 0) < 600:
            return
        rsd.update(phase=rs.CHECKING, instance=p.name, at=now)
        others = [x for x, _ in self.targets() if x.name != p.name]
        owner = {"instance": p.name, "uuid": gpu_uuid,
                 "at": self.now_dt(now).isoformat(timespec="seconds"), "tool": "agw"}
        res = rs.run_checks(self.sampler, p, self.cfg.resume, self.cfg.peaks, others, self.cfg.template.kind, owner)
        rsd.update(phase=res.phase, detail=res.detail, checks=res.checks, log=res.log_path,
                   completed=res.completed, completed_runs=[], at=now)
        if res.phase == rs.BLOCKED:
            self.notify(f"resume-blocked:{p.name}:{res.detail}", "续跑未启动", f"{p.name}：{res.detail}")
        else:
            self.notify(f"resume-started:{p.name}:{res.log_path}", "队列已启动",
                        f"{p.name}：已调用入口一次（已完成 {res.completed} 份结果），日志 {res.log_path}")
            self.next_progress = now + 10

    def _resume_progress(self, now):
        rsd = self.st.resume
        if rsd.get("phase") not in (rs.QUEUE_STARTED, rs.TRAINING, rs.RUN_COMPLETED) or now < self.next_progress:
            return
        p = self._platform_req(rsd.get("instance")) or next((x for x, _ in self.targets() if x.name == rsd.get("instance")), None)
        self.next_progress = now + 30
        if p is None:
            return
        try:
            phase, detail, done_runs = rs.poll_progress(self.sampler, p, self.cfg.resume, rsd.get("log"))
        except Exception as e:  # noqa: BLE001
            self.block("resume", f"续跑进度查询失败：{type(e).__name__}，待复核")
            return
        self.unblock("resume")
        prev_done = set(rsd.get("completed_runs") or [])
        for jid in done_runs:
            if jid not in prev_done:
                self.notify(f"run-completed:{p.name}:{jid}", "单场已完成", f"{p.name}：已完成 {jid}")
                self.next_peaks = min(self.next_peaks, now)  # 立即刷新首场峰值与待跑列表
        if phase != rsd.get("phase"):
            self.log(f"续跑：{rsd.get('phase')} → {phase}（{detail}）")
            if phase == rs.TRAINING:
                self.notify(f"training:{p.name}:{rsd.get('log') or 'adopted'}", "训练已开始", f"{p.name}：{detail}")
            if phase == rs.QUEUE_EXITED:
                self.notify(f"exited:{p.name}:{rsd.get('log') or 'adopted'}", "队列已退出", detail)
                if not any(t.state == ReqState.RUNNABLE.value for t in self.st.active_requests()):
                    self.st.done_window = None
        rsd.update(phase=phase, detail=detail, completed_runs=done_runs)

    # ------------------------------------------------------------------ 窗口到期
    def _handle_expiry(self, now, wid):
        for t in self.st.active_requests():
            if t.window_id in ("reuse", "mogb_large"):
                continue
            expired = (not self.in_window) or (t.window_id != wid)
            if not expired:
                continue
            if t.state in QUEUED_STATES:
                if now - self.st.last_ok.get("platform", 0) > 10:
                    self.next_platform = min(self.next_platform, now)  # 先刷新状态再处理
                    continue
                if self.cfg.apply.on_expire != "withdraw_queued":
                    self.block(f"expire:{t.name}", f"窗口已截止，{t.name} 仍在排队（按配置保留）")
                    continue
                if not (self.platform.caps.withdraw_supported and self.real_submit_allowed()):
                    self.block(f"expire:{t.name}", f"窗口已截止，{t.name} 仍在排队：撤回未实现/未授权，请到平台手动撤回")
                    continue
                try:
                    self.platform.withdraw(t.request_id)
                    t.closed, t.state, t.close_reason = True, ReqState.WITHDRAWN.value, "窗口截止撤回"
                    self.log(f"窗口截止：已撤回仍在排队的 {t.name}")
                except PlatformError as e:
                    self.block(f"expire:{t.name}", f"撤回 {t.name} 失败：{e}")
                    self.next_platform = now
            elif t.state in RUNNING_STATES or t.state == ReqState.CREATING.value:
                self.notify(f"expire-keep:{t.name}", "窗口截止，保留已分配实例",
                            f"{t.name} 已分配（{t.state}），保留实例与训练，停止继续申请")
            elif t.state == ReqState.UNCERTAIN.value:
                self.block(f"expire:{t.name}", f"窗口已截止，{t.name} 提交结果仍不确定，请到平台核查")

    # ------------------------------------------------------------------ 申请
    def _quota_block(self) -> Optional[str]:
        if not self.pre:
            return None
        for name, (used, limit) in self.pre.quotas.items():
            if limit is not None and used is not None and used >= limit:
                return f"个人{name}配额已满（{used}/{limit}），等待配额变化或手动处理"
        return None

    def _maybe_submit(self, now, wid):
        a = self.cfg.apply
        if not a.enabled:
            self.phase = "只看卡"
            return
        if self.stopping:
            return
        if not self.in_window:
            self.phase = f"窗口外，下次窗口 {fmt(self.window.start)}" if self.window else "所有窗口已结束，不再新申请"
            return
        if self.st.done_window == wid:
            self.phase = "本窗口已拿到可运行的卡，停止新申请"
            return
        if self._legacy_actions_disabled():
            if self._mogb_race_active() and not self.repo_sync.state.is_unknown_schema_version():
                self._maybe_hunt_large_card(now, wid)
            else:
                self.phase = "MOGB 竞跑只读监控（已禁用旧启动/新申请/换卡/自动释放）"
            return
        if self.st.dispatch_halted:
            self.phase = "严重告警已停止派发，暂停新申请"
            return
        if a.stop_when_any_training:
            sr = self._standing_training_instances()
            if sr:
                self.phase = f"常驻实例 {', '.join(sr)} 已在运行训练，暂停新申请"
                return
        can_act, no_fit_rem = self._update_no_fit_gate(now)
        if not can_act:
            if not self._has_pending_tasks():
                self.phase = "任务池已无待跑任务，暂停新申请"
            else:
                self.phase = f"等待连续无法放下满 {a.no_fit_wait_s // 60}m 再申请（还需 {no_fit_rem}s）"
            return
        active = self.st.active_requests()
        max_slots = max(1, getattr(a, "max_active_slots", 1))
        # 若已有尚未完成分配/首次采样的请求，或已达槽位上限，先等稳定不并发抢提
        if len(active) >= max_slots or any(x.state not in RUNNING_STATES or not x.card_uuid for x in active):
            t = active[-1]
            if not (self.phase.startswith("双卡监控中：") or self.phase.startswith("柔性护航守卡中：") or self.phase.startswith("双槽蛙跳")):
                self.phase = f"已有申请 {t.name}：{t.state}（共 {len(active)} 个机动槽运行中）"
            return
        if now < self.settle_until:
            self.phase = "等待平台释放配额刷新..."
            return
        eff_cd, cd_note = self._effective_cooldown_s()
        if self.st.last_swap_ts and now - self.st.last_swap_ts < eff_cd:
            rem = int(eff_cd - (now - self.st.last_swap_ts))
            self.phase = f"换卡冷却中（{rem}s 后尝试下一次申请{('；' + cd_note) if cd_note else ''}）"
            return
        reuse = [p for p, x in self.targets() if x is None and p.name in a.reuse_instances]
        if reuse:
            self.phase = f"复用已有实例 {reuse[0].name}，监控中"
            return
        if "login" in self.blockers or "platform" in self.blockers:
            self.phase = "平台不可用，暂停新申请"
            return
        q = self._quota_block()
        if q:
            if active:
                # 已有至少 1 个机动槽 + 用户自身常驻实例占满配额属于正常满载，不报阻塞告警
                self.unblock("quota")
                return
            self.block("quota", q)
            self.phase = "配额受限"
            return
        self.unblock("quota")
        if self.pre is None:
            return
        target, card_type = None, a.card_types[0]
        if self.pre.level == "per_card":
            cands = [row for row in self.cards.values()
                     if row.verdict and row.verdict.ok and not row.instances
                     and any(ct.lower() in (row.reading.model or "").lower() for ct in a.card_types)]
            if not cands:
                self.phase = "等待合格读数（申请前逐卡可见）"
                return
            row = max(cands, key=lambda r: r.reading.free_mib or 0)
            card_type = next(ct for ct in a.card_types if ct.lower() in (row.reading.model or "").lower())
            if self.platform.caps.can_pin_card and row.reading.selectable:
                target = row.reading
            why = f"合格读数：{row.reading.uuid or row.reading.node} {row.verdict.reason}"
        else:
            if self.pre.level == "count_only" and self.pre.free_counts:
                avail = [ct for ct in a.card_types if self.pre.free_counts.get(ct, 0) > 0]
                card_type = avail[0] if avail else a.card_types[0]
            why = "申请前显存未知，到点提交一份，进入实例后再验卡"
        if not self.real_submit_allowed():
            self.phase = "需手动申请（真实提交未开启）"
            self.block("manual", "需手动申请：真实提交未授权（platform.submit_enabled=false）。" + why)
            self.notify(f"manual:{wid}", "现在可以申请", why)
            return
        if not self.platform.caps.submit_supported:
            self.phase = "需手动申请（自动提交未实现）"
            self.block("manual", "需手动申请：平台提交入口尚未实现/验证。" + why)
            self.notify(f"manual:{wid}", "现在可以申请", why)
            return
        self.unblock("manual")
        self.st.seq += 1
        name = f"{self.name_prefix_full()}{wid}_{self.st.seq}"[:32]
        t = TrackedRequest(name, wid, submitted_at=now, state=ReqState.SUBMITTING.value)
        self.st.requests.append(t)
        self.save()   # 先持久化意图，防止崩溃后重复提交
        self.log(f"提交申请 {name}（{card_type}{'，指定 ' + str(target.uuid or target.node) if target else ''}）：{why}")
        try:
            rid = self.platform.submit(name, self.cfg.template, card_type, target)
            t.request_id = rid
            t.state = ReqState.ACCEPTED.value
            self.log(f"平台已接单：{name}")
        except SubmitUncertain as e:
            t.state = ReqState.UNCERTAIN.value
            t.uncertain_since = now
            self.log(f"{name} 提交响应丢失（{e}），按名称对账，不重提")
        except PlatformError as e:
            t.closed, t.state, t.close_reason = True, ReqState.FAILED.value, str(e)
            self.block("submit", f"提交失败：{e}")
        self.next_platform = now + 3
        self.phase = f"已提交 {name}"

    # ------------------------------------------------------------------ MOGB 修订 3：低峰大设置整卡申请与核验上报
    def _in_low_peak_window(self, now: float) -> bool:
        lc = self.cfg.mogb_large_hunt
        dt = self.now_dt(now)
        cur_m = dt.hour * 60 + dt.minute
        try:
            sh, sm = (int(x) for x in str(lc.low_peak_start).split(":", 1))
            eh, em = (int(x) for x in str(lc.low_peak_end).split(":", 1))
        except Exception:  # noqa: BLE001
            return False
        s_m = sh * 60 + sm
        e_m = eh * 60 + em
        if s_m == e_m:
            return True
        if s_m < e_m:
            return s_m <= cur_m < e_m
        return cur_m >= s_m or cur_m < e_m

    def _active_large_card_requests(self) -> list[TrackedRequest]:
        pref = self.cfg.mogb_large_hunt.name_prefix
        return [
            t for t in self.st.active_requests()
            if t.window_id == "mogb_large" or t.name.startswith(pref)
        ]

    def _evaluate_large_card_candidates(self, now: float):
        """对已分配的 MOGB 大设置候选整卡做只读核验（UUID/空闲/预算/环境/最新估值+4GiB），交训练端登记及部署。"""
        if not self._mogb_race_active():
            return
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        lc = self.cfg.mogb_large_hunt
        cands = self._active_large_card_requests()
        if not cands:
            return
        for t in cands:
            p = self._platform_req(t.name)
            if p is None or p.state != ReqState.ALLOCATED:
                continue
            s = self.samples.get(p.name)
            if not (s and s.ok and s.gpus):
                continue
            r = s.gpus[0]
            if p.name not in self.large_card_env:
                try:
                    cmd = race_mod.env_verify_command(
                        self.cfg.resume.resume_dir,
                        self.cfg.resume.backup_marker or "READY",
                    )
                    rc, out = self.sampler.run(p, rs.tagged(cmd, "mogb_env"), 20)
                    env_info = race_mod.parse_env_verify(out) if rc == 0 else {"ok": False, "error": f"exit {rc}"}
                except Exception as e:  # noqa: BLE001
                    env_info = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                self.large_card_env[p.name] = env_info
            rep = race_mod.verify_large_card_candidate(
                instance_name=p.name,
                instance_id=p.instance_id or t.instance_id,
                r=r,
                env_info=self.large_card_env.get(p.name),
                peaks=self.peaks,
                race_cfg=race_cfg,
                race_snap=self.race_snap,
                repo_dir=self.cfg.sync.repo_dir,
                margin_gib=lc.margin_gib,
                planning_range_gib=(lc.planning_min_gib, lc.planning_max_gib),
                verified_at=now,
            )
            prev_ready = bool(self.large_card_report and self.large_card_report.get("ready_for_codex_registration"))
            self.large_card_report = rep
            if rep["ready_for_codex_registration"] and not prev_ready:
                self.log(
                    f"[MOGB大设置整卡就绪] 实例 {p.name} (UUID={rep['gpu_uuid']}，空闲 {rep['free_mib']} MiB，"
                    f"预算 {rep['budget_mib']} MiB，可放 {rep['fits_large_count']}/{rep['large_remaining_total']} 场大设置，"
                    f"核验时间 {rep['verified_at']})，已上报待训练端登记及部署"
                )
                self.notify(
                    f"mogb-large-ready:{p.name}:{rep['gpu_uuid']}",
                    "MOGB 大设置候选整卡已核验",
                    f"实例 {p.name} / UUID {rep['gpu_uuid']} / 空闲 {rep['free_mib']} MiB / {rep['handoff_status']}",
                )
                self.next_ops_status = min(self.next_ops_status, now)
                self.next_ops_push = min(self.next_ops_push, now)

    def _maybe_hunt_large_card(self, now: float, wid: Optional[str]):
        """修订 3：在平台使用低峰时段，按现有授权/配额/频率为 OOS 50%、OOS 75%、StackOverflow 75% 申请 1 张近乎空闲的 A800 80GB。
        严禁中断已有训练、严禁重复申请、严禁误释放 A/B、严禁私自清锁；配额不足时清晰展示原因并等待。
        """
        lc = self.cfg.mogb_large_hunt
        race_cfg = self.repo_sync.state.mogb_race_cfg()
        large_rem = race_mod.remaining_large_runs(self.peaks, race_cfg)
        state_base = {
            "enabled": bool(lc.enabled and self.cfg.apply.enabled),
            "low_peak_window": f"{lc.low_peak_start}-{lc.low_peak_end}",
            "in_low_peak": self._in_low_peak_window(now),
            "planning_range_gib": [lc.planning_min_gib, lc.planning_max_gib],
            "margin_gib": lc.margin_gib,
            "large_remaining_total": len(large_rem),
            "active_candidates": [t.name for t in self._active_large_card_requests()],
            "status": "idle",
            "reason": "",
        }
        if not lc.enabled:
            state_base.update(status="disabled", reason="大设置低峰整卡申请未开启（mogb_large_hunt.enabled=false）")
            self.large_card_hunt_state = state_base
            self.phase = "MOGB 竞跑只读监控（已禁用旧启动/换卡/自动释放）"
            return
        if self.st.dispatch_halted:
            state_base.update(status="halted", reason="存在严重告警，暂停大设置整卡申请")
            self.large_card_hunt_state = state_base
            self.phase = "严重告警已停止派发，暂停新申请"
            return
        if self.peaks is None or not self.peaks.readable:
            reason = "完成回执暂不可读，等待回执恢复后再核对大设置/75%剩余场次"
            state_base.update(status="peaks_unknown", large_remaining_total=None, reason=reason)
            self.large_card_hunt_state = state_base
            return
        if not large_rem:
            state_base.update(status="completed", reason="OOS 50%/75% 与 StackOverflow 75% 全部 15 场已完成，无需申请新整卡")
            self.large_card_hunt_state = state_base
            self.unblock("large_hunt_quota")
            self.phase = "MOGB 大设置 15 场已全部完成"
            return

        # 整卡申请去重：已有任一未关闭的大设置候选申请/实例 -> 绝不重复提交！
        active_cands = self._active_large_card_requests()
        if len(active_cands) >= max(1, int(lc.max_candidates)):
            t0 = active_cands[0]
            rep_note = (
                f"；{self.large_card_report['handoff_status']}"
                if (self.large_card_report and self.large_card_report.get("instance_name") == t0.name)
                else ""
            )
            reason = f"已有大设置候选实例/申请 {t0.name}（{t0.state}{rep_note}），去重不重复申请"
            state_base.update(status="dedup_active", reason=reason)
            self.large_card_hunt_state = state_base
            self.unblock("large_hunt_quota")
            self.phase = reason
            return

        # 若已核验出满足全部剩余大设置的候选卡，也绝不重复申请
        if self.large_card_report and self.large_card_report.get("ready_for_codex_registration"):
            reason = f"候选卡 {self.large_card_report.get('instance_name')} 已核验待训练端登记，不重复申请"
            state_base.update(status="verified_waiting_codex", reason=reason)
            self.large_card_hunt_state = state_base
            self.phase = reason
            return

        # 低峰时段校验
        if not state_base["in_low_peak"]:
            reason = f"非低峰时段（低峰窗 {lc.low_peak_start}–{lc.low_peak_end}），暂不申请大设置整卡（剩余 {len(large_rem)} 场）"
            state_base.update(status="outside_low_peak", reason=reason)
            self.large_card_hunt_state = state_base
            self.unblock("large_hunt_quota")
            self.phase = reason
            return

        # 平台可用性与配额校验（配额不足时清晰展示原因并等待，绝不中断/释放 A/B！）
        if "login" in self.blockers or "platform" in self.blockers or self.pre is None:
            reason = "平台不可用或尚未完成首次预检，暂不申请大设置整卡"
            state_base.update(status="platform_unavailable", reason=reason)
            self.large_card_hunt_state = state_base
            return
        q = self._quota_block()
        if q:
            reason = f"配额不足，保持现有 A/B 不中断并等待：{q}"
            state_base.update(status="quota_blocked", reason=reason)
            self.large_card_hunt_state = state_base
            self.block("large_hunt_quota", reason)
            self.phase = reason
            return
        self.unblock("large_hunt_quota")

        # 冷却频率控制
        if self.last_large_submit_ts and (now - self.last_large_submit_ts) < max(30, int(lc.submit_cooldown_s)):
            rem_cd = int(max(30, int(lc.submit_cooldown_s)) - (now - self.last_large_submit_ts))
            reason = f"大设置整卡申请频率冷却中（{rem_cd}s 后再试）"
            state_base.update(status="cooldown", reason=reason)
            self.large_card_hunt_state = state_base
            return

        # 授权校验
        if not self.real_submit_allowed() or not self.platform.caps.submit_supported:
            reason = "低峰大设置整卡需手动申请（真实提交未授权或平台提交入口未启用），保持 A/B 不变"
            state_base.update(status="manual_required", reason=reason)
            self.large_card_hunt_state = state_base
            self.block("manual", reason)
            self.phase = reason
            return
        self.unblock("manual")

        # 提交 1 张近乎空闲的 A800 80GB 申请（绝不自动启动训练，分配后核验并上报交 Codex 登记及部署）
        card_type = self.cfg.apply.card_types[0] if self.cfg.apply.card_types else "A800 80GB"
        self.st.seq += 1
        tag_ts = self.now_dt(now).strftime("%m%d%H%M")
        name = f"{lc.name_prefix}_{tag_ts}_{self.st.seq}"[:32]
        t = TrackedRequest(name, "mogb_large", submitted_at=now, state=ReqState.SUBMITTING.value)
        self.st.requests.append(t)
        self.last_large_submit_ts = now
        self.save()  # 先持久化防止崩溃后重复提交
        self.log(
            f"[MOGB低峰整卡] 为大设置（OOS 50%/75%、SO 75%，余 {len(large_rem)} 场，规划区间 {lc.planning_min_gib}–{lc.planning_max_gib} GiB）"
            f"提交申请 {name}（{card_type}）；分配后仅核验并上报交训练端登记，绝不中断现有 A/B"
        )
        try:
            rid = self.platform.submit(name, self.cfg.template, card_type, None)
            t.request_id = rid
            t.state = ReqState.ACCEPTED.value
            state_base.update(status="submitted", active_candidates=[name], reason=f"已提交大设置整卡申请 {name}，等待分配并核验")
            self.log(f"[MOGB低峰整卡] 平台已接单：{name}")
        except SubmitUncertain as e:
            t.state = ReqState.UNCERTAIN.value
            t.uncertain_since = now
            state_base.update(status="uncertain", active_candidates=[name], reason=f"{name} 提交响应丢失（{e}），按名称对账不重复提交")
            self.log(f"[MOGB低峰整卡] {name} 提交响应丢失（{e}），按名称对账，不重提")
        except PlatformError as e:
            t.closed, t.state, t.close_reason = True, ReqState.FAILED.value, str(e)
            state_base.update(status="submit_error", reason=f"提交失败：{e}")
            self.block("submit", f"提交失败：{e}")
        self.large_card_hunt_state = state_base
        self.next_platform = now + 3
        self.phase = state_base["reason"]

    def _large_card_summary(self) -> Optional[dict]:
        if not self._mogb_race_active():
            return None
        return {
            "hunt": dict(self.large_card_hunt_state) if self.large_card_hunt_state else None,
            "candidate_report": dict(self.large_card_report) if self.large_card_report else None,
        }

    # ------------------------------------------------------------------ 三方状态单一来源 ops/status.json 与分支推送
    def _handoff_timeline_path(self) -> Path:
        base = Path(self.cfg.state_dir).parent
        return base / "ops" / "handoff_timeline.json"

    def _sync_handoff_timeline(self, now: float):
        incoming: list[dict] = []
        for s in self.samples.values():
            eps = getattr(s, "handoff_episodes", None)
            if eps:
                incoming.extend(eps)
        if self._mogb_race_active():
            incoming.extend(self.mogb_handoff_tracker.episodes())
        if not incoming:
            return
        merged = handoff_mod.merge_episodes(self.handoff_timeline, incoming)
        digest = json.dumps(merged, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if digest != self._last_handoff_digest:
            self._last_handoff_digest = digest
            self.handoff_timeline = merged
            try:
                handoff_mod.write_handoff_timeline(self._handoff_timeline_path(), merged)
            except Exception as e:  # noqa: BLE001
                self.log(f"[观察] 写入 handoff_timeline.json 失败：{type(e).__name__}: {e}")
            self.next_ops_status = min(self.next_ops_status, now)

    def _ops_status_path(self) -> Path:
        raw = Path(self.cfg.ops.status_path)
        if raw.is_absolute():
            return raw
        base = Path(self.cfg.state_dir).parent
        return base / raw

    def _refresh_ops(self, now: float):
        oc = self.cfg.ops
        if now >= self.next_ops_status:
            self.next_ops_status = now + max(60, int(oc.status_interval_s))
            try:
                status_path = self._ops_status_path()
                contract_info = {
                    "contract_schema_version": self.repo_sync.state.contract_schema_version,
                    "supported_contract_schema": sync_mod.SUPPORTED_CONTRACT_SCHEMA,
                    "contract_sha": self.repo_sync.state.contract_sha,
                    "shard_manifest": self.repo_sync.state.shard_manifest_name(),
                    "full_queue_start_blocked_when_sharded": self.repo_sync.state.full_queue_start_blocked_when_sharded(),
                    "shard_launchers": sorted(self.repo_sync.state.shard_launchers().keys()),
                    "mogb_race_enabled": self._mogb_race_active(),
                    "legacy_launchers_enabled": self.repo_sync.state.legacy_launchers_enabled(),
                    "unknown_schema_readonly": self.repo_sync.state.is_unknown_schema_version(),
                    "local_hashes": self.repo_sync.state.local_hashes(),
                }
                quota_reason = self._quota_block()
                monitor_apply = {
                    "enabled": bool(self.cfg.apply.enabled),
                    "dispatch_halted": bool(self.st.dispatch_halted),
                    "phase": self.phase,
                    "new_apply_restricted": bool(quota_reason),
                    "new_apply_status": (
                        f"新申请受限（{quota_reason}）" if quota_reason
                        else ("监控申请已暂停（严重告警）" if self.st.dispatch_halted else ("可新申请" if self.cfg.apply.enabled else "只看卡"))
                    ),
                    "new_apply_reason": quota_reason,
                    "critical_alerts": [a.code for a in self.active_alerts.values() if a.severity == "critical"],
                }
                pool_root = Path(self.cfg.pool.root)
                if self.cfg.pool.enabled and (pool_root / "manifest.json").is_file():
                    p_obj = pool_mod.SharedTaskPool(pool_root, clock=self.clock)
                    payload = ops_mod.build_ops_status(
                        p_obj,
                        list(self.active_alerts.values()),
                        dispatch_halted=self.st.dispatch_halted,
                        contract_info=contract_info,
                        now=now,
                    )
                else:
                    s1h, s24h = self._swap_counts(now)
                    payload = ops_mod.build_controller_ops_status(
                        self.cards,
                        self.peaks,
                        self.st.resume,
                        list(self.active_alerts.values()),
                        dispatch_halted=self.st.dispatch_halted,
                        contract_info=contract_info,
                        swaps_1h=s1h,
                        swaps_24h=s24h,
                        now=now,
                        shard_plan=self.shard_plan,
                        samples=self.samples,
                        instance_resume=self.instance_resume,
                        monitor_apply=monitor_apply,
                        shard_launchers=self.repo_sync.state.shard_launchers(),
                        handoff_timeline=self.handoff_timeline,
                        race_snap=self.race_snap,
                        mogb_race_cfg=self.repo_sync.state.mogb_race_cfg(),
                        mogb_publication=self._publication_state(),
                        mogb_large_card=self._large_card_summary(),
                        mogb_focus_watch=self.mogb_focus_watch,
                    )
                ops_mod.write_ops_status(status_path, payload)
                self.last_ops_status_ts = now
            except Exception as e:  # noqa: BLE001
                self.log(f"[ops] 写入 status.json 失败：{type(e).__name__}: {e}")
        if oc.push_enabled and now >= self.next_ops_push:
            self.next_ops_push = now + max(300, int(oc.push_interval_s))
            try:
                pub = ops_mod.OpsBranchPublisher(
                    Path(self.cfg.state_dir) / "ops-status-repo",
                    remote_url=oc.git_remote,
                    branch=oc.branch,
                )
                ok, msg = pub.push(self._ops_status_path())
                self.log(f"[ops-push] {msg}" if ok else f"[ops-push 失败] {msg}")
            except Exception as e:  # noqa: BLE001
                self.log(f"[ops-push 异常] {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ 供界面使用
    def snapshot(self) -> dict:
        now = self.clock()
        s1h, s24h = self._swap_counts(now)
        return {
            "now": self.now_dt(now), "task": self.cfg.task, "phase": self.phase,
            "quota_restricted_reason": self._quota_block(),
            "handoff_timeline": list(self.handoff_timeline),
            "mogb_race_enabled": self._mogb_race_active(),
            "mogb_race_cfg": self.repo_sync.state.mogb_race_cfg(),
            "race_snap": self.race_snap,
            "mogb_publication": self._publication_state(),
            "mogb_large_card": self._large_card_summary(),
            "mogb_focus_watch": dict(self.mogb_focus_watch) if isinstance(self.mogb_focus_watch, dict) else None,
            "unknown_schema_readonly": self.repo_sync.state.is_unknown_schema_version(),
            "apply": self.cfg.apply.enabled, "window": self.window, "in_window": self.in_window,
            "pre": self.pre, "cards": self.cards, "requests": self.st.active_requests(),
            "plat_reqs": list(self.plat_reqs), "samples": dict(self.samples),
            "closed": [r for r in self.st.requests if r.closed][-3:],
            "next_platform": self.now_dt(self.next_platform) if self.next_platform else None,
            "blockers": dict(self.blockers), "events": list(self.events)[-8:], "peaks": self.peaks,
            "shard_plan": self.shard_plan,
            "shard_launchers": self.repo_sync.state.shard_launchers(),
            "instance_resume": dict(self.instance_resume),
            "resume": dict(self.st.resume), "resume_enabled": self.cfg.resume.enabled,
            "targets": [(p.name, *self.target_verdict(p.name, now)) for p, _ in self.targets()],
            "last_ok": dict(self.st.last_ok), "caps": self.platform.caps,
            "sample_s": self.cfg.sampler.interval_s, "poll_s": self.cfg.platform.poll_s,
            "swaps_used": self.st.swaps.get(self.window.wid, 0) if self.window else 0,
            "swaps_max": self.cfg.apply.max_swaps_per_window,
            "swaps_1h": s1h, "swaps_1h_max": self.cfg.apply.max_swaps_per_hour,
            "swaps_24h": s24h, "swaps_24h_max": self.cfg.apply.max_swaps_per_day,
            "dispatch_halted": self.st.dispatch_halted,
            "active_alerts": list(self.active_alerts.values()),
            "contract_schema_version": self.repo_sync.state.contract_schema_version,
            "status_schema_version": ops_mod.STATUS_SCHEMA_VERSION,
            "last_ops_status_ts": self.last_ops_status_ts,
            "sticky_uuid": self.st.sticky_uuid, "sticky_streak": self.st.sticky_streak,
            "on_bad_card": self.cfg.apply.on_bad_card,
            "sync_summary": self.repo_sync.state.summary() if self.cfg.sync.repo_dir else "",
        }
