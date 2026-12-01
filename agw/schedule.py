"""定时窗口：now / range / daily，默认 Asia/Taipei（UTC+8）。窗口只限制“新申请”，不影响已有训练。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, time as dtime
from typing import Optional
from zoneinfo import ZoneInfo

from .config import WindowCfg


@dataclass
class Window:
    start: datetime
    end: Optional[datetime]   # None = 无截止

    @property
    def wid(self) -> str:
        return self.start.strftime("%Y%m%d%H%M")

    def contains(self, t: datetime) -> bool:
        return self.start <= t and (self.end is None or t < self.end)


def _parse_hm(s: str) -> dtime:
    h, m = s.strip().split(":")[:2]
    return dtime(int(h), int(m))


def tz_of(cfg: WindowCfg) -> ZoneInfo:
    return ZoneInfo(cfg.tz)


def current_or_next(cfg: WindowCfg, now: datetime, anchor: Optional[datetime] = None) -> Optional[Window]:
    """返回包含 now 的窗口；若不在窗口内，返回下一个窗口；没有了返回 None。
    anchor：mode=now 时工具首次启动的时刻（持久化在状态文件，重启不重置）。"""
    tz = tz_of(cfg)
    now = now.astimezone(tz)
    if cfg.mode == "now":
        start = (anchor or now).astimezone(tz)
        end = start + timedelta(minutes=cfg.deadline_minutes) if cfg.deadline_minutes else None
        if cfg.end:
            end = datetime.strptime(cfg.end, "%Y-%m-%d %H:%M").replace(tzinfo=tz)
        w = Window(start, end)
        return w if (end is None or now < end) else None
    if cfg.mode == "range":
        start = datetime.strptime(cfg.start, "%Y-%m-%d %H:%M").replace(tzinfo=tz)
        end = datetime.strptime(cfg.end, "%Y-%m-%d %H:%M").replace(tzinfo=tz) if cfg.end else None
        if end is not None and now >= end:
            return None
        return Window(start, end)
    if cfg.mode == "daily":
        s, e = _parse_hm(cfg.start), _parse_hm(cfg.end)
        for day_offset in (-1, 0, 1):
            d = (now + timedelta(days=day_offset)).date()
            start = datetime.combine(d, s, tz)
            end = datetime.combine(d, e, tz)
            if end <= start:
                end += timedelta(days=1)
            if now < end:
                if day_offset == -1 and not (start <= now):
                    continue
                return Window(start, end)
        return None
    raise ValueError(f"未知窗口模式 {cfg.mode}")


def fmt(t: Optional[datetime]) -> str:
    if t is None:
        return "—"
    return t.strftime("%m-%d %H:%M:%S") + " (UTC+8)"
