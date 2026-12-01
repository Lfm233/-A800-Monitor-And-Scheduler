"""学校 AIStation 网页端适配器（默认使用本机 Microsoft Edge）。

关键设计：
1. 默认 `channel="msedge"`（使用 `.profile-edge/` 独立目录），不挂全局 `ctx.route` 拦截器，避免同步事件循环休眠时卡死浏览器请求。
2. `sleep()` 通过 `page.wait_for_timeout` 分片推进 Playwright 事件循环，保证用户登录、打开页面全程丝滑响应。
3. 登录后直接复用页面内已认证的 Vue `$axios` 实例静默执行只读 GET 查询（无需切页闪烁，也不提取/落地任何 Token）。
4. 通过平台原生接口 `GET /api/iresource/v1/work-platform/{wpId}/jupyter` 获取各开发环境的 Jupyter 入口地址。
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from ..config import Config, TOOL_ROOT
from ..models import Precheck, ReqState, RequestInfo
from .base import Capabilities, Platform, PlatformError, SubmitUncertain


def _map_status(raw: str) -> ReqState:
    u = (raw or "").upper()
    if any(k in u for k in ("RUNNING", "ACTIVE", "运行中")):
        return ReqState.ALLOCATED
    if any(k in u for k in ("QUEU", "WAIT", "PENDING", "排队", "等待")):
        return ReqState.QUEUED
    if any(k in u for k in ("CREAT", "PULL", "INIT", "START", "创建", "拉取", "启动")):
        return ReqState.CREATING
    if any(k in u for k in ("FAIL", "ERR", "ABNORMAL", "失败", "异常")):
        return ReqState.FAILED
    if any(k in u for k in ("STOP", "CANCEL", "DELETE", "TERMINAT", "PAUSE", "停止", "取消", "删除", "暂停")):
        return ReqState.WITHDRAWN
    return ReqState.ACCEPTED


_JS_SILENT_POLL = r"""
async () => {
  const h = (location.hash || '').toLowerCase();
  if (h.includes('login') || h.includes('timeout')) return {ok: false, reason: 'not_logged_in'};
  const rootEl = document.querySelector('#app') || [...document.querySelectorAll('*')].find(el => el.__vue__ && el.__vue__.$axios);
  const vm = rootEl && rootEl.__vue__;
  if (!vm || !vm.$axios) return {ok: false, reason: 'vue_not_ready'};
  const uinfo = (vm.$store && vm.$store.state && vm.$store.state.user && vm.$store.state.user.info) || {};
  const uid = uinfo.userId || '';
  const gid = uinfo.groupId || '';
  const safeGet = (url, params) => vm.$axios({url, method: 'get', params}).catch(() => null);
  const [uq, ng, wpBase, wpStat, wpList, tr] = await Promise.all([
    safeGet('/api/iresource/v1/user-quota', uid ? {userId: uid, projectId: gid} : {}),
    safeGet('/api/iresource/v1/node-group', {page: 1, pageSize: 50}),
    safeGet('/api/iresource/v1/work-platform/base', {page: 1, pageSize: 50}),
    safeGet('/api/iresource/v1/work-platform/status', {page: 1, pageSize: 50}),
    safeGet('/api/iresource/v1/work-platform', {page: 1, pageSize: 50}),
    safeGet('/api/iresource/v1/train', uid ? {page: 1, pageSize: 20, userId: uid} : {page: 1, pageSize: 20}),
  ]);
  return {ok: true, uq, ng, wpBase, wpStat, wpList, tr};
}
"""

_JS_GET_JUPYTER = r"""
async (wpId) => {
  const h = (location.hash || '').toLowerCase();
  if (h.includes('login') || h.includes('timeout')) return null;
  const rootEl = document.querySelector('#app') || [...document.querySelectorAll('*')].find(el => el.__vue__ && el.__vue__.$axios);
  const vm = rootEl && rootEl.__vue__;
  if (!vm || !vm.$axios) return null;
  const r = await vm.$axios({url: `/api/iresource/v1/work-platform/${wpId}/jupyter`, method: 'get'}).catch(() => null);
  if (!r || !Array.isArray(r.resData) || r.resData.length === 0) return null;
  return r.resData[0];
}
"""

_JS_CLONE_CREATE = r"""
async ({newName, cloneFromName, expectedImage, cpus, gpus}) => {
  const rootEl = document.querySelector('#app') || [...document.querySelectorAll('*')].find(el => el.__vue__ && el.__vue__.$axios);
  const vm = rootEl && rootEl.__vue__;
  if (!vm || !vm.$axios) return {ok: false, uncertain: false, msg: '页面 Vue 实例未就绪'};

  // 1. 优先从本账号当前运行实例或最近历史记录中找到同镜像的成熟模板
  let sourceWpId = null;
  const baseRes = await vm.$axios({url: '/api/iresource/v1/work-platform/base', method: 'get', params: {page: 1, pageSize: 50}}).catch(() => null);
  const curList = (baseRes && baseRes.resData && baseRes.resData.data) || [];
  if (cloneFromName) {
    const hit = curList.find(x => x.wpName === cloneFromName);
    if (hit) sourceWpId = hit.wpId;
  }
  if (!sourceWpId) {
    const hit = curList.find(x => !expectedImage || (x.image || '').includes(expectedImage));
    if (hit) sourceWpId = hit.wpId;
  }
  if (!sourceWpId) {
    const histRes = await vm.$axios({url: '/api/iresource/v1/work-platform/history', method: 'get', params: {page: 1, pageSize: 50}}).catch(() => null);
    const histList = (histRes && histRes.resData && histRes.resData.data) || [];
    const hit = histList.find(x => (!cloneFromName || x.wpName === cloneFromName) && (!expectedImage || (x.image || '').includes(expectedImage)));
    if (hit) sourceWpId = hit.wpId;
  }
  if (!sourceWpId) return {ok: false, uncertain: false, msg: '未找到可用于克隆模板的同镜像开发环境记录'};

  const reb = await vm.$axios({url: `/api/iresource/v1/work-platform/${sourceWpId}/rebuild`, method: 'get'}).catch(() => null);
  if (!reb || !reb.flag || !reb.resData) return {ok: false, uncertain: false, msg: '获取克隆模板详情失败'};

  // 完全沿用平台原生克隆字段（1核CPU + 1卡 + 原镜像与共享盘挂载），仅替换新环境名称
  const payload = Object.assign({}, reb.resData, {wpName: newName});
  if (cpus) payload.cpu = cpus;

  try {
    const created = await vm.$axios({url: '/api/iresource/v1/work-platform/', method: 'post', data: payload});
    if (created && created.flag) {
      const rid = (typeof created.resData === 'string' && created.resData) ? created.resData : null;
      return {ok: true, requestId: rid};
    }
    return {ok: false, uncertain: false, msg: (created && (created.errMessage || created.exceptionMsg || created.errCode)) || '平台拒绝了创建请求'};
  } catch (err) {
    const data = (err && err.response && err.response.data) ? err.response.data : err;
    if (data && typeof data === 'object' && ('flag' in data || 'errMessage' in data || 'errCode' in data || 'exceptionMsg' in data)) {
      const msg = data.errMessage || data.exceptionMsg || data.errCode || JSON.stringify(data);
      return {ok: false, uncertain: false, msg: String(msg)};
    }
    const rawMsg = (err && err.message) ? err.message : (typeof err === 'object' ? JSON.stringify(err) : String(err));
    return {ok: false, uncertain: true, msg: rawMsg};
  }
}
"""

_JS_SAFE_DELETE = r"""
async ({wpId, requiredPrefix}) => {
  const rootEl = document.querySelector('#app') || [...document.querySelectorAll('*')].find(el => el.__vue__ && el.__vue__.$axios);
  const vm = rootEl && rootEl.__vue__;
  if (!vm || !vm.$axios) return {ok: false, msg: '页面 Vue 实例未就绪'};

  const baseRes = await vm.$axios({url: '/api/iresource/v1/work-platform/base', method: 'get', params: {page: 1, pageSize: 50}}).catch(() => null);
  const curList = (baseRes && baseRes.resData && baseRes.resData.data) || [];
  const target = curList.find(x => x.wpId === wpId);
  if (!target) return {ok: true, msg: 'already_gone'};
  if (!target.wpName || !target.wpName.startsWith(requiredPrefix)) {
    return {ok: false, msg: `安全拦截：实例 ${target.wpName} 不带 ${requiredPrefix} 前缀，绝不允许自动删除`};
  }
  const del = await vm.$axios({url: `/api/iresource/v1/work-platform/${wpId}`, method: 'delete'}).catch(e => ({flag: false, errMessage: String(e)}));
  if (del && del.flag) {
    try { vm.$root.$children[0].aliveDestory('jupyter-' + wpId); } catch (e) {}
    return {ok: true};
  }
  return {ok: false, msg: (del && (del.errMessage || del.exceptionMsg)) || '删除请求未成功'};
}
"""


class AIStationWebPlatform(Platform):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.caps = Capabilities(
            per_card_visible=False,
            procs_visible=False,
            can_pin_card=False,
            native_queue=True,
            submit_supported=True,
            withdraw_supported=True,
            release_supported=True,
            real=True,
            notes=[
                "申请前仅可见配额与资源组卡数/共享槽位，逐卡空闲显存与进程未知",
                "提交表单仅支持选资源组/加速卡型号/CPU与卡数，不支持指定 GPU UUID",
                "真实提交/撤回/释放默认由 platform.submit_enabled=false 锁定",
            ],
        )
        self._pw = None
        self.ctx = None
        self.page = None
        self._host = urlsplit(cfg.platform.url).netloc
        self._base = f"{urlsplit(cfg.platform.url).scheme}://{self._host}"
        self._cache: dict[str, dict] = {}
        self._jupyter_urls: dict[str, str] = {}   # wpId -> full url (may contain token, never logged raw)

    def ensure_open(self):
        if self.ctx is not None:
            return
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        browser_kind = (self.cfg.platform.browser or "msedge").lower()
        channel = browser_kind if browser_kind in ("msedge", "chrome") else None
        prof_name = f".profile-{browser_kind}" if channel else ".profile"
        profile_dir = Path(TOOL_ROOT) / prof_name

        launch_kwargs = dict(
            headless=self.cfg.platform.headless,
            ignore_https_errors=True,
            viewport={"width": 1400, "height": 880},
            locale="zh-CN",
        )
        if channel:
            launch_kwargs["channel"] = channel

        self.ctx = self._pw.chromium.launch_persistent_context(str(profile_dir), **launch_kwargs)
        try:
            self.ctx.clear_cookies()
        except Exception:
            pass
        self.ctx.on("response", self._on_response)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.page.goto(f"{self._base}/index.html#/login", wait_until="domcontentloaded", timeout=20000)

    def sleep(self, seconds: float) -> None:
        """在等待期间推进 Playwright 事件循环，确保 Edge 窗口内的登录、跳转与 WebSocket 全程不卡顿。"""
        end = time.time() + seconds
        while time.time() < end:
            step_ms = int(min(0.25, max(0.02, end - time.time())) * 1000)
            if self.page is not None:
                try:
                    if not self.page.is_closed():
                        self.page.wait_for_timeout(step_ms)
                        continue
                except Exception:
                    pass
            time.sleep(step_ms / 1000.0)

    def _on_response(self, resp):
        try:
            if resp.request.resource_type not in ("xhr", "fetch") or resp.status != 200:
                return
            u = urlsplit(resp.url)
            if u.netloc != self._host or "json" not in resp.headers.get("content-type", ""):
                return
            path = u.path
            for key in (
                "/api/iresource/v1/user-quota",
                "/api/iresource/v1/node-group",
                "/api/iresource/v1/work-platform/base",
                "/api/iresource/v1/work-platform/status",
                "/api/iresource/v1/work-platform",
                "/api/iresource/v1/train",
            ):
                if path == key:
                    self._cache[key] = resp.json()
                    break
        except Exception:
            pass

    def check_login(self) -> bool:
        try:
            self.ensure_open()
            if self.page.is_closed():
                if not self.ctx.pages:
                    raise PlatformError("network", "浏览器窗口已被关闭（请保持工具打开的 Edge 窗口最小化不要关掉）")
                self.page = self.ctx.pages[0]
            # 若主页面停在空白页，重新打开首页
            if self.page.url in ("about:blank", ""):
                self.page.goto(f"{self._base}/index.html#/login", wait_until="domcontentloaded", timeout=15000)
            state = self.page.evaluate(
                """() => {
                  const h = (location.hash || '').toLowerCase();
                  const vis = el => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
                  const pw = [...document.querySelectorAll('input[type=password]')].filter(vis).length;
                  const menus = [...document.querySelectorAll('[role=menuitem], .el-menu-item, .el-submenu__title')].filter(vis).length;
                  return {h, pw, menus};
                }"""
            )
            if "timeout" in state["h"]:
                self.page.goto(f"{self._base}/index.html#/login", wait_until="domcontentloaded", timeout=15000)
                return False
            return ("login" not in state["h"]) and state["pw"] == 0 and state["menus"] >= 2
        except PlatformError:
            raise
        except Exception as e:  # noqa: BLE001
            raise PlatformError("network", f"访问平台页面异常：{type(e).__name__}")

    def _poll_data(self):
        res = self.page.evaluate(_JS_SILENT_POLL)
        if not res or not res.get("ok"):
            self.page.goto(f"{self._base}/index.html#/startpage", wait_until="domcontentloaded", timeout=15000)
            self.page.wait_for_timeout(1500)
            res = self.page.evaluate(_JS_SILENT_POLL)
        if res and res.get("ok"):
            mapping = {
                "uq": "/api/iresource/v1/user-quota",
                "ng": "/api/iresource/v1/node-group",
                "wpBase": "/api/iresource/v1/work-platform/base",
                "wpStat": "/api/iresource/v1/work-platform/status",
                "wpList": "/api/iresource/v1/work-platform",
                "tr": "/api/iresource/v1/train",
            }
            for k, path in mapping.items():
                if isinstance(res.get(k), dict) and res[k].get("flag"):
                    self._cache[path] = res[k]

    def precheck(self) -> Precheck:
        self._poll_data()
        now = time.time()
        quotas = {}
        uq = (self._cache.get("/api/iresource/v1/user-quota") or {}).get("resData") or {}
        rows = uq.get("data") if isinstance(uq, dict) else None
        q_item = rows[0] if (isinstance(rows, list) and rows) else (uq if isinstance(uq, dict) and "quota" in uq else None)
        if q_item:
            q_lim = (q_item.get("quota") or {}).get("resourceQuotas") or {}
            q_use = (q_item.get("quotaUsage") or {}).get("quotaUsages") or {}
            for k in ("CPU", "GPU"):
                if k in q_lim:
                    quotas[k] = (q_use.get(k, 0), q_lim.get(k))

        free_counts = {}
        total_v_used = 0
        has_vgpu = False
        ng = (self._cache.get("/api/iresource/v1/node-group") or {}).get("resData") or {}
        for g in (ng.get("data") if isinstance(ng, dict) else []) or []:
            mem = 0
            for cm in g.get("cardMap") or []:
                mem = max(mem, cm.get("cardMem") or 0)
            total_cards = g.get("acceleratorCardCount") or 0
            used_cards = g.get("usedAcceleratorCardCount") or 0
            v_total = g.get("vacceleratorCardCount") or 0
            v_used = g.get("usedvAcceleratorCardCount") or 0
            if total_cards == 0:
                continue
            if g.get("isGpuShare") and v_total:
                has_vgpu = True
                total_v_used += int(v_used)
            label = f"{mem}GB×{total_cards}卡组"
            if g.get("isGpuShare") and v_total:
                free_counts[label] = f"共享槽位余 {max(0, v_total - v_used)}/{v_total}（物理卡 {used_cards}/{total_cards} 共池）"
            else:
                free_counts[label] = max(0, total_cards - used_cards)

        return Precheck(
            level="count_only" if free_counts else "quota_only",
            cards=[],
            free_counts=free_counts,
            quotas=quotas,
            sampled_at=now,
            cluster_vgpu_used=(total_v_used if has_vgpu else None),
        )

    def _resolve_jupyter_url(self, wp_id: str) -> Optional[str]:
        if wp_id in self._jupyter_urls:
            return self._jupyter_urls[wp_id]
        info = self.page.evaluate(_JS_GET_JUPYTER, wp_id)
        if not info or not info.get("url"):
            return None
        raw_url = str(info["url"])
        if "/jupyter" in raw_url:
            sub = re.sub(r"^.*?/jupyter", "/jupyter", raw_url)
            full = f"{self._base}{sub}"
        else:
            full = raw_url
        self._jupyter_urls[wp_id] = full
        return full

    def _tool_prefix(self) -> str:
        p = re.sub(r"[^A-Za-z0-9_]", "_", self.cfg.platform.name_prefix).lstrip("_") or "agw"
        t = re.sub(r"[^A-Za-z0-9_]", "_", self.cfg.task)
        return f"{p}_{t}_"

    def list_requests(self) -> list[RequestInfo]:
        out: list[RequestInfo] = []
        prefix = self._tool_prefix()
        base_rows = ((self._cache.get("/api/iresource/v1/work-platform/base") or {}).get("resData") or {}).get("data")
        list_rows = ((self._cache.get("/api/iresource/v1/work-platform") or {}).get("resData") or {}).get("data") or []
        if not base_rows:
            base_rows = list_rows
        stat_rows = ((self._cache.get("/api/iresource/v1/work-platform/status") or {}).get("resData") or {}).get("data") or []
        stat_by_id = {r.get("wpId"): r for r in stat_rows if r.get("wpId")}
        list_by_id = {r.get("wpId"): r for r in list_rows if r.get("wpId")}

        for r in base_rows or []:
            wid = r.get("wpId")
            name = r.get("wpName") or str(wid)
            st_obj = stat_by_id.get(wid) or list_by_id.get(wid) or r
            raw_st = st_obj.get("wpStatus") or ""
            pods = st_obj.get("workPlatformPodSummaryList") or r.get("workPlatformPodSummaryList") or []
            if not raw_st and pods:
                raw_st = pods[0].get("podStatus") or ""
            state = _map_status(raw_st)
            display_url = None
            if wid and state == ReqState.ALLOCATED:
                full_jup = self._resolve_jupyter_url(wid)
                if full_jup:
                    display_url = full_jup.split("?")[0]
            out.append(
                RequestInfo(
                    request_id=wid,
                    name=name,
                    platform_status=raw_st or "UNKNOWN",
                    state=state,
                    instance_id=wid,
                    created_by_tool=name.startswith(prefix),
                    entry_url=display_url,
                    card_type=r.get("acceleratorCardTypeAndNum") or r.get("acceleratorCardType"),
                    remain_time=str(st_obj.get("remainTime") or "") or None,
                )
            )

        train_rows = ((self._cache.get("/api/iresource/v1/train") or {}).get("resData") or {}).get("data") or []
        for r in train_rows:
            jid = r.get("jobId") or r.get("id")
            name = r.get("jobName") or r.get("taskName") or str(jid)
            raw_st = r.get("jobStatus") or r.get("status") or ""
            out.append(
                RequestInfo(
                    request_id=jid,
                    name=name,
                    platform_status=raw_st or "UNKNOWN",
                    state=_map_status(raw_st),
                    instance_id=jid if _map_status(raw_st) == ReqState.ALLOCATED else None,
                    created_by_tool=name.startswith(prefix),
                )
            )
        return out

    def open_jupyter_tab(self, req: RequestInfo):
        """使用 `/api/iresource/v1/work-platform/{wpId}/jupyter` 返回的真实地址在同会话打开后台标签页。"""
        self.ensure_open()
        wid = req.instance_id or req.request_id
        if not wid:
            raise PlatformError("other", f"实例 {req.name} 缺少实例 ID")
        full_url = self._resolve_jupyter_url(wid)
        if not full_url:
            raise PlatformError("other", f"实例 {req.name} 暂未获取到可用 Jupyter 服务地址")
        req.entry_url = full_url.split("?")[0]
        tab = self.ctx.new_page()
        tab.goto(full_url, wait_until="domcontentloaded", timeout=25000)
        tab.wait_for_timeout(1500)
        return tab

    def submit(self, name: str, template, card_type: str, target=None) -> Optional[str]:
        if not self.cfg.platform.submit_enabled:
            raise PlatformError("unsupported", "真实提交未开启（platform.submit_enabled=false）")
        try:
            res = self.page.evaluate(
                _JS_CLONE_CREATE,
                {
                    "newName": name,
                    "cloneFromName": getattr(template, "clone_from", None),
                    "expectedImage": template.image,
                    "cpus": template.cpus or 1,
                    "gpus": template.gpus or 1,
                },
            )
        except Exception as e:  # noqa: BLE001
            raise SubmitUncertain(f"提交调用超时或异常：{type(e).__name__}")
        if res and res.get("ok"):
            return res.get("requestId")
        if res and res.get("uncertain"):
            raise SubmitUncertain(res.get("msg") or "提交响应不确定")
        raise PlatformError("other", (res or {}).get("msg") or "创建开发环境失败")

    def withdraw(self, request_id: str) -> None:
        if not self.cfg.platform.submit_enabled:
            raise PlatformError("unsupported", "真实撤回未开启（platform.submit_enabled=false）")
        if not request_id:
            raise PlatformError("other", "缺少待撤回实例 ID")
        self.release(request_id)

    def release(self, instance_id: str) -> None:
        if not self.cfg.platform.submit_enabled:
            raise PlatformError("unsupported", "真实释放未开启（platform.submit_enabled=false）")
        if not instance_id:
            raise PlatformError("other", "缺少待释放实例 ID")
        prefix = self._tool_prefix()
        self._jupyter_urls.pop(instance_id, None)
        res = self.page.evaluate(_JS_SAFE_DELETE, {"wpId": instance_id, "requiredPrefix": prefix})
        if not res or not res.get("ok"):
            raise PlatformError("other", (res or {}).get("msg") or "释放实例失败")

    def close(self):
        if self.ctx:
            try:
                self.ctx.close()
            except Exception:
                pass
            self.ctx = None
        if self._pw:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None
