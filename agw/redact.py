"""日志与摸底输出脱敏。原则：宁可多遮，绝不保存密码、Cookie、令牌、姓名、学号、学校名、路径、邮箱、手机号。"""
from __future__ import annotations

import re

SECRET_KEYS = re.compile(
    r"(pass(word)?|pwd|secret|token|cookie|session|auth|credential|apikey|api_key|accesskey|signature|ticket|jwt|bearer|xsrf|csrf)",
    re.I,
)
PERSONAL_KEYS = re.compile(
    r"(name|user|owner|creator|account|email|mail|phone|mobile|tel|idcard|student|realname|nick|ip|host|address|path|dir|mount|url|uri|desc|remark|comment|org|school|college|dept|team|group|project|tenant|namespace)",
    re.I,
)
SAFE_STATUS_KEYS = {
    "status", "state", "phase", "gpumodel", "gputype", "cardtype", "model",
    "resourcetype", "tasktype", "queuestatus", "instancestatus", "jobstatus", "unit",
}
KNOWN_SAFE_TOKENS = re.compile(
    r"^(A800|A100|H800|H100|V100|P100|T4|L40|L40S|L20|RTX\s?\d{4}|GTX\s?\d{4}|"
    r"RUNNING|PENDING|QUEUED|WAITING|SUCCEEDED|FAILED|STOPPED|CREATING|STARTING|DELETING|UNKNOWN|"
    r"运行中|排队中|等待中|创建中|启动中|已停止|已完成|失败|异常|空闲|繁忙|独占|共享|正常|离线|在线|"
    r"MiB|GiB|MB|GB|TB|GPU|CPU|DCU|NPU)$",
    re.I,
)

_PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[a-z0-9._\-]+"), r"\1<redacted>"),
    (re.compile(r"(?i)\b(token|access_token|refresh_token|jwt|session(id)?|cookie|password|passwd|pwd|_xsrf|xsrf|apikey|api_key)\s*[=:]\s*[^\s&;,'\"]+"), r"\1=<redacted>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "<phone>"),
    (re.compile(r"eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}"), "<jwt>"),
    (re.compile(r"(?<![A-Za-z0-9])/stu[\w\-./]*"), "/<mount>"),
    (re.compile(r"\b\d{6,}\b"), "<id>"),
]

_SAFE_UI_WORD = re.compile(
    r"^(GPU|CPU|RAM|SSH|VNC|API|CLI|SDK|URL|UUID|ID|IP|Pod|Worker|Node|Jupyter|JupyterLab|Terminal|TensorBoard|"
    r"PyTorch|CUDA|AIStation|Docker|A800|A100|V100|H800|L40S?|T4|RTX|MiB|GiB|MB|GB|TB)$",
    re.I,
)


def scrub_text(s: str) -> str:
    # 先临时保护标准 GPU UUID（硬件标识，需求明确要求显示）
    uuids: list[str] = []

    def _stash(m: re.Match) -> str:
        uuids.append(m.group(0))
        return f"__GPU_UUID_{len(uuids) - 1}__"

    s = re.sub(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", _stash, s)
    for pat, rep in _PATTERNS:
        s = pat.sub(rep, s)
    for idx, val in enumerate(uuids):
        s = s.replace(f"__GPU_UUID_{idx}__", val)
    return s


def scrub_ui_label(s: str) -> str:
    """清洗界面表头/表单标签/按钮文字，遮盖可能的账号、学号、挂载名。"""
    s = scrub_text((s or "").strip())
    s = re.sub(r"\s+", " ", s)[:60]
    # 遮盖非白名单的英文/数字混合标识符（例如账号 stu26_1085、节点主机名等）
    def _mask_tok(m: re.Match) -> str:
        tok = m.group(0)
        if _SAFE_UI_WORD.match(tok) or tok.isdigit() and len(tok) <= 4:
            return tok
        return "<id>"

    return re.sub(r"[A-Za-z0-9_.\-]{2,}", _mask_tok, s)


def scrub_url(path: str) -> str:
    """把路径里的数字/哈希/UUID/用户名段折叠。"""
    segs = []
    for seg in path.split("/"):
        if not seg:
            segs.append(seg)
        elif re.fullmatch(r"\d{2,}", seg):
            segs.append("{num}")
        elif re.fullmatch(r"[0-9a-fA-F-]{12,}", seg):
            segs.append("{id}")
        elif len(seg) > 32 or re.search(r"\d{3,}", seg):
            segs.append("{id}")
        else:
            segs.append(seg)
    return "/".join(segs)


def schema_of(value, key: str = "", depth: int = 0):
    """返回 JSON 的结构描述；数值仅在非个人字段保留，字符串仅保留已知安全状态枚举。"""
    if depth > 8:
        return "..."
    if isinstance(value, dict):
        out = {}
        for k, v in list(value.items())[:80]:
            if SECRET_KEYS.search(k):
                out[k] = "<secret>"
            else:
                out[k] = schema_of(v, k, depth + 1)
        return out
    if isinstance(value, list):
        if not value:
            return []
        # 若列表中有多项，合并前3项的字段结构但只展示1项模板
        sample = schema_of(value[0], key, depth + 1)
        return [f"<list:{len(value)}>", sample]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if PERSONAL_KEYS.search(key):
            return "<num>"
        return value
    if isinstance(value, str):
        if key.lower() in SAFE_STATUS_KEYS and KNOWN_SAFE_TOKENS.match(value.strip()):
            return value.strip()
        if re.match(r"^GPU-[0-9a-fA-F-]{36}$", value.strip()):
            return "<gpu-uuid>"
        return f"<str:{len(value)}>"
    return f"<{type(value).__name__}>"
