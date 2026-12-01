"""只读平台摸底：打开有界面的浏览器，用户手动登录，然后记录菜单、表头、表单标签和
接口返回的 *结构*（字段名、类型、白名单状态枚举），绝不记录 Cookie / 令牌 / 个人信息。

安全措施：
- 浏览器会话仅保存在本机 .profile/（已在 .gitignore 排除，勿外传）。
- 登录阶段不记录任何请求体/响应体。
- 登录后全程拦截 DELETE 及一切创建/提交/删除/释放/停止/撤回请求（即使误触按钮也会被拦截）。
- 输出写入 probe_out/，所有字符串均经严格脱敏。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .redact import schema_of, scrub_ui_label, scrub_url

DANGEROUS = re.compile(
    r"(create|submit|add|insert|delete|remove|release|stop|cancel|withdraw|kill|terminate|destroy|restart|apply|reserve|rebuild|scale)",
    re.I,
)
SKIP_RECORD = re.compile(
    r"(login|logout|auth|captcha|token|sso|cas|passwd|password|secret|apikey|api_key|cookie|session)",
    re.I,
)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agw probe")
    ap.add_argument("--url", default="https://10.130.71.2:32206/index.html")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--login-timeout", type=int, default=900)
    ap.add_argument(
        "--manual-seconds",
        type=int,
        default=600,
        help="自动巡视后，留给用户手动点开“新建开发环境/训练任务”表单查看字段（不要点提交）的时间；直接关闭浏览器即可提前结束",
    )
    args = ap.parse_args(argv)

    from playwright.sync_api import sync_playwright

    root = Path(args.root)
    out = root / "probe_out"
    out.mkdir(exist_ok=True)
    host = urlsplit(args.url).netloc
    endpoints: dict[str, dict] = {}
    pages: list[dict] = []
    blocked: list[str] = []
    state = {"logged_in": False}

    def on_route(route):
        req = route.request
        u = urlsplit(req.url)
        if u.netloc != host:
            return route.continue_()
        # 登录完成前放行登录相关请求
        if not state["logged_in"]:
            return route.continue_()
        m = req.method.upper()
        path = u.path
        if m == "DELETE":
            blocked.append(f"{m} {scrub_url(path)}")
            return route.abort()
        if m in ("POST", "PUT", "PATCH") and DANGEROUS.search(path):
            blocked.append(f"{m} {scrub_url(path)}")
            return route.abort()
        return route.continue_()

    def on_response(resp):
        if not state["logged_in"]:
            return
        try:
            req = resp.request
            if req.resource_type not in ("xhr", "fetch"):
                return
            u = urlsplit(resp.url)
            if u.netloc != host:
                return
            clean_path = scrub_url(u.path)
            if SKIP_RECORD.search(u.path):
                return
            key = f"{req.method} {clean_path}"
            ctype = resp.headers.get("content-type", "")
            entry = endpoints.setdefault(key, {"count": 0, "status": set(), "query_keys": set()})
            entry["count"] += 1
            entry["status"].add(resp.status)
            entry["query_keys"].update(k.split("=")[0] for k in u.query.split("&") if k)
            if "json" in ctype and "schema" not in entry and resp.status == 200:
                body = resp.json()
                entry["schema"] = schema_of(body)
            if req.method == "POST" and "body_keys" not in entry:
                try:
                    pd = req.post_data_json
                    if isinstance(pd, dict):
                        entry["body_keys"] = sorted(pd.keys())[:50]
                except Exception:
                    pass
        except Exception:
            pass

    def page_summary(page, label):
        raw = page.evaluate(
            """() => {
              const vis = el => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
              const inHeader = el => !!el.closest('header, .header, .navbar, .nav-header, .top-bar, .user-info, .avatar');
              const txt = el => (el.innerText || '').trim().replace(/\\s+/g,' ').slice(0,60);
              const uniq = a => [...new Set(a.filter(Boolean))];
              return {
                route: (location.hash || location.pathname).split('?')[0],
                menus: uniq([...document.querySelectorAll('[role=menuitem], .el-menu-item, .el-submenu__title, .ant-menu-item, .ant-menu-submenu-title')]
                            .filter(el => vis(el) && !inHeader(el)).map(txt)),
                table_headers: uniq([...document.querySelectorAll('th, .el-table__header .cell, .ant-table-thead th, [role=columnheader]')]
                            .filter(vis).map(txt)),
                form_labels: uniq([...document.querySelectorAll('label, .el-form-item__label, .ant-form-item-label')]
                            .filter(vis).map(txt)),
                tabs: uniq([...document.querySelectorAll('[role=tab], .el-tabs__item, .ant-tabs-tab')]
                            .filter(el => vis(el) && !inHeader(el)).map(txt)),
                buttons: uniq([...document.querySelectorAll('button, .el-button, .ant-btn')]
                            .filter(el => vis(el) && !inHeader(el)).map(txt)).slice(0,50),
                placeholders: uniq([...document.querySelectorAll('input[placeholder], textarea[placeholder]')]
                            .filter(vis).map(el => el.getAttribute('placeholder') || '')).slice(0,40),
                dialogs: uniq([...document.querySelectorAll('.el-dialog__title, .el-drawer__header, .ant-modal-title, .ant-drawer-title')]
                            .filter(vis).map(txt)),
              };
            }"""
        )
        cleaned = {
            "label": scrub_ui_label(label),
            "at": datetime.now().isoformat(timespec="seconds"),
            "route": scrub_url(raw.get("route", "")),
        }
        for k in ("menus", "table_headers", "form_labels", "tabs", "buttons", "placeholders", "dialogs"):
            cleaned[k] = [scrub_ui_label(x) for x in raw.get(k, []) if x]
        # 相邻重复的 manual 快照不重复追加
        if pages and label == "manual":
            prev = pages[-1]
            same_keys = ("route", "table_headers", "form_labels", "tabs", "dialogs")
            if all(prev.get(k) == cleaned.get(k) for k in same_keys):
                return cleaned
        pages.append(cleaned)
        return cleaned

    def dump():
        ser = {
            k: {**v, "status": sorted(v["status"]), "query_keys": sorted(v["query_keys"])}
            for k, v in endpoints.items()
        }
        (out / "endpoints.json").write_text(json.dumps(ser, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "pages.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "blocked.json").write_text(json.dumps(sorted(set(blocked)), ensure_ascii=False, indent=2), encoding="utf-8")

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            str(root / ".profile-msedge"),
            channel="msedge",
            headless=False,
            ignore_https_errors=True,
            viewport={"width": 1440, "height": 900},
            locale="zh-CN",
        )
        ctx.route("**/*", on_route)
        ctx.on("response", on_response)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(args.url, wait_until="domcontentloaded")
        print("[probe] 浏览器已打开。请在弹出的窗口中手动登录 AIStation。", flush=True)

        deadline = time.time() + args.login_timeout
        while time.time() < deadline:
            try:
                if page.is_closed():
                    print("[probe] 浏览器窗口已关闭。", flush=True)
                    return 1
                cur_hash = page.evaluate("() => location.hash || ''")
                pw = page.locator("input[type=password]").count()
                menus = page.locator("[role=menuitem], .el-menu-item, .ant-menu-item, .el-submenu__title").count()
                if ("login" not in cur_hash.lower()) and pw == 0 and menus >= 2:
                    state["logged_in"] = True
                    break
            except Exception:
                pass
            time.sleep(1.5)

        if not state["logged_in"]:
            print("[probe] 等待登录超时，结束。", flush=True)
            ctx.close()
            return 2

        print("[probe] 已检测到登录成功！正在自动只读巡视左侧菜单（约 20–40 秒，请稍候）...", flush=True)
        time.sleep(3)
        page_summary(page, "home")
        dump()

        for sel in [".el-submenu__title", ".ant-menu-submenu-title"]:
            for el in page.locator(sel).all():
                try:
                    el.click(timeout=1500)
                    time.sleep(0.4)
                except Exception:
                    pass

        visited = set()
        menu_sel = "aside [role=menuitem], .el-aside .el-menu-item, .el-menu .el-menu-item, .ant-menu-item"
        count = page.locator(menu_sel).count()
        for idx in range(min(count, 30)):
            try:
                el = page.locator(menu_sel).nth(idx)
                text = (el.inner_text(timeout=1000) or "").strip()
                if not text or text in visited:
                    continue
                visited.add(text)
                el.click(timeout=2500)
                try:
                    page.wait_for_load_state("networkidle", timeout=5000)
                except Exception:
                    pass
                time.sleep(1.8)
                page_summary(page, f"menu:{text}")
                dump()
            except Exception:
                pass

        print(
            "\n============================================================\n"
            "[probe] 自动巡视已完成！接下来请你顺手点一下这几处（只看字段，不要点提交）：\n"
            "  1) 资源组 / 节点 / 监控页（如果有）\n"
            "  2) 开发环境页 -> 点开“新建/创建”表单看一眼可选项，然后点“取消”\n"
            "  3) 训练任务页 -> 点开“新建/创建”表单看一眼可选项，然后点“取消”\n"
            "  4) 右上角个人设置 / 帮助文档（看是否有 API Key / Token / CLI 说明）\n"
            "看完后直接【关闭这个浏览器窗口】，脚本就会自动保存脱敏结构并退出。\n"
            "============================================================\n",
            flush=True,
        )

        end = time.time() + args.manual_seconds
        while time.time() < end:
            try:
                if not ctx.pages or all(pg.is_closed() for pg in ctx.pages):
                    break
                active_page = ctx.pages[-1]
                page_summary(active_page, "manual")
                dump()
            except Exception:
                break
            time.sleep(2.5)

        dump()
        try:
            ctx.close()
        except Exception:
            pass
    print(f"[probe] 摸底完成！脱敏结构已写入：{out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
