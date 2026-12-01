"""平台与容器采样的抽象接口。真实实现见 aistation_web.py / jupyter.py，模拟实现见 sim.py。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..models import ContainerSample, Precheck, RequestInfo


class PlatformError(Exception):
    """kind: login 登录失效 / network 网络 / ratelimit 限流 / quota 配额 / unsupported 不支持 / other"""

    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind


class SubmitUncertain(PlatformError):
    """提交后响应丢失或超时：不知道平台是否已接单。"""

    def __init__(self, msg: str = "提交响应超时"):
        super().__init__("uncertain", msg)


@dataclass
class Capabilities:
    per_card_visible: bool = False      # 申请前能看到逐卡空闲显存
    procs_visible: bool = False         # 申请前能看到逐卡计算进程
    can_pin_card: bool = False          # 申请时能指定物理卡
    native_queue: bool = False          # 平台原生排队
    submit_supported: bool = False      # 本工具已实现并验证提交
    withdraw_supported: bool = False
    release_supported: bool = False
    real: bool = True                   # 真实平台（受 submit_enabled 总开关约束）
    notes: list = field(default_factory=list)


class Platform:
    caps: Capabilities

    def check_login(self) -> bool:
        raise NotImplementedError

    def precheck(self) -> Precheck:
        raise NotImplementedError

    def list_requests(self) -> list[RequestInfo]:
        raise NotImplementedError

    def submit(self, name: str, template, card_type: str, target=None) -> Optional[str]:
        raise NotImplementedError

    def withdraw(self, request_id: str) -> None:
        raise NotImplementedError

    def release(self, instance_id: str) -> None:
        raise NotImplementedError

    def sleep(self, seconds: float) -> None:
        import time

        time.sleep(seconds)

    def close(self):
        pass


class Sampler:
    def sample(self, req: RequestInfo) -> ContainerSample:
        raise NotImplementedError

    def run(self, req: RequestInfo, command: str, timeout_s: int = 30) -> tuple[int, str]:
        """在实例内执行一条 shell 命令，返回 (退出码, 输出)。"""
        raise NotImplementedError

    def close_instance(self, name: str) -> None:
        pass

    def close(self):
        pass
