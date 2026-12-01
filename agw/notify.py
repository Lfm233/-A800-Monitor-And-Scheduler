"""Windows 本地通知（Toast）。无图形环境或模块异常时降级为终端响铃与日志，不中断主流程。"""
from __future__ import annotations

from .redact import scrub_text


def make_notifier(enabled: bool = True, app_name: str = "AIStation GPU Watch"):
    if not enabled:
        return lambda title, body: None

    def _send(title: str, body: str):
        title = scrub_text(title)
        body = scrub_text(body)
        try:
            from windows_toasts import Toast, WindowsToaster

            toaster = WindowsToaster(app_name)
            toast = Toast()
            toast.text_fields = [title, body[:240]]
            toaster.show_toast(toast)
        except Exception:
            # 降级为控制台响铃
            print("\a", end="", flush=True)

    return _send
