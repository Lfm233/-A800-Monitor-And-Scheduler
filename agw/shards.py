"""NDOS 双卡分片清单（queue_shards.json）解析、按 GPU UUID 匹配与覆盖/唯一性校验。

本模块仅只读消费训练端（Codex）在共享盘生成的 `queue_shards.json`，绝不修改分片内容或实验代码。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .rules import PendingJob


@dataclass(frozen=True)
class ShardSpec:
    shard_id: str
    gpu_uuid: str
    run_ids: frozenset[str]
    cases: dict[str, tuple] = field(default_factory=dict)   # run_id -> (dataset, ratio, seed, method)
    methods: tuple[str, ...] = ()
    instance: Optional[str] = None
    launcher: Optional[dict] = None
    raw: dict = field(default_factory=dict)


@dataclass
class ShardPlan:
    valid: bool
    source: str = "queue_shards.json"
    shards: dict[str, ShardSpec] = field(default_factory=dict)
    uuid_to_shard: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total_keys: int = 0

    def match_gpu(self, gpu_uuid: Optional[str]) -> Optional[ShardSpec]:
        if not self.valid or not gpu_uuid:
            return None
        sid = self.uuid_to_shard.get(gpu_uuid.strip())
        return self.shards.get(sid) if sid else None

    def shard_id_for_gpu(self, gpu_uuid: Optional[str]) -> Optional[str]:
        spec = self.match_gpu(gpu_uuid)
        return spec.shard_id if spec else None

    def summary(self) -> str:
        if not self.shards:
            return "无分片"
        parts = [f"{sid}:{len(sp.run_ids)}({','.join(sp.methods) or '混合'})" for sid, sp in sorted(self.shards.items())]
        prefix = "有效" if self.valid else "校验失败"
        return f"分片[{prefix}] " + " / ".join(parts)


def _norm_case(raw_case: Any) -> Optional[tuple]:
    if isinstance(raw_case, (list, tuple)) and len(raw_case) == 4:
        try:
            return (str(raw_case[0]), int(raw_case[1]), int(raw_case[2]), str(raw_case[3]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw_case, dict):
        if all(k in raw_case for k in ("dataset", "ratio", "seed", "method")):
            try:
                return (str(raw_case["dataset"]), int(raw_case["ratio"]), int(raw_case["seed"]), str(raw_case["method"]))
            except (TypeError, ValueError):
                return None
    return None


def _extract_gpu_uuid(obj: dict) -> str:
    for key in ("gpu_uuid", "gpu", "uuid"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    v_list = obj.get("gpu_uuids") or obj.get("gpus")
    if isinstance(v_list, list) and len(v_list) == 1 and isinstance(v_list[0], str) and v_list[0].strip():
        return v_list[0].strip()
    return ""


def _extract_raw_shards(raw: dict) -> tuple[dict[str, dict], list[str]]:
    """兼容多种清晰结构的 queue_shards.json（shards/workers dict 或 list，或顶层 A/B 键）。"""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return {}, ["queue_shards.json 根节点必须为 JSON 对象"]

    container = None
    for k in ("shards", "workers"):
        if k in raw:
            container = raw[k]
            break

    out: dict[str, dict] = {}
    if isinstance(container, dict):
        for sid, val in container.items():
            if not isinstance(val, dict):
                errors.append(f"分片 {sid} 必须为对象")
                continue
            out[str(sid)] = dict(val)
    elif isinstance(container, list):
        for idx, val in enumerate(container):
            if not isinstance(val, dict):
                errors.append(f"分片列表第 {idx} 项必须为对象")
                continue
            sid = str(val.get("shard") or val.get("worker") or val.get("id") or val.get("name") or "").strip()
            if not sid:
                errors.append(f"分片列表第 {idx} 项缺少分片名称")
                continue
            if sid in out:
                errors.append(f"分片名称重复：{sid}")
                continue
            out[sid] = dict(val)
    else:
        # 兼容顶层直接以分片名（如 A / B）为键的结构
        for sid, val in raw.items():
            if isinstance(val, dict) and any(
                k in val for k in ("gpu_uuid", "gpu", "uuid", "run_ids", "job_ids", "jobs", "keys", "runs")
            ):
                out[str(sid)] = dict(val)

    # 兼容顶层单独给出 assignments / run_to_shard 映射
    assignments = raw.get("assignments") or raw.get("run_to_shard")
    if isinstance(assignments, dict):
        for rid, sid in assignments.items():
            sid_s = str(sid)
            if sid_s in out:
                out[sid_s].setdefault("_extra_items", []).append(str(rid))
            else:
                errors.append(f"assignments 引用了未定义分片 {sid_s}（run_id={rid}）")
    elif isinstance(assignments, list):
        for item in assignments:
            if not isinstance(item, dict):
                continue
            sid_s = str(item.get("shard") or item.get("worker") or "").strip()
            if sid_s in out:
                out[sid_s].setdefault("_extra_items", []).append(item)
            else:
                errors.append(f"assignments 引用了未定义分片 {sid_s}")

    if not out:
        errors.append("queue_shards.json 中未找到任何有效分片定义")
    return out, errors


def _extract_entries(shard_dict: dict) -> list[tuple[Optional[str], Optional[tuple]]]:
    """从单个分片对象提取 [(run_id_or_None, explicit_case_or_None), ...]。"""
    items: list[Any] = []
    for k in ("run_ids", "job_ids", "jobs", "keys", "runs", "ids"):
        v = shard_dict.get(k)
        if isinstance(v, list):
            items.extend(v)
            break
    if "_extra_items" in shard_dict:
        items.extend(shard_dict["_extra_items"])

    explicit_cases = shard_dict.get("cases")
    parsed: list[tuple[Optional[str], Optional[tuple]]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            rid = item.strip()
            c_val = None
            if isinstance(explicit_cases, list) and idx < len(explicit_cases):
                c_val = _norm_case(explicit_cases[idx])
            elif isinstance(explicit_cases, dict) and rid in explicit_cases:
                c_val = _norm_case(explicit_cases[rid])
            parsed.append((rid or None, c_val))
        elif isinstance(item, dict):
            rid_raw = item.get("run_id") or item.get("id") or item.get("job_id") or item.get("key")
            rid = str(rid_raw).strip() if rid_raw else None
            c_val = _norm_case(item.get("case")) or _norm_case(item)
            parsed.append((rid, c_val))
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            parsed.append((None, _norm_case(item)))
        else:
            parsed.append((None, None))

    if not parsed and isinstance(explicit_cases, list):
        for c in explicit_cases:
            parsed.append((None, _norm_case(c)))
    return parsed


def parse_and_validate_shards(
    raw: dict,
    manifest: Optional[list[PendingJob]] = None,
    shard_launchers: Optional[dict[str, dict]] = None,
    source: str = "queue_shards.json",
) -> ShardPlan:
    """解析并严格校验 `queue_shards.json`：
    1. 每个分片具有唯一 GPU UUID；
    2. run_id 与 case 在分片内和分片间均唯一（无重复分配）；
    3. 当提供本波清单 manifest（244 场）时，校验 run_id 与 case 的完整覆盖（零遗漏、零未知键），
       并核对显式 case 与 manifest 一致；
    4. 若契约 shard_launchers 对某分片声明了 methods（如 B -> ["ADB"]），核对该分片所有任务的方法一致。
    """
    raw_shards, errors = _extract_raw_shards(raw)
    if errors and not raw_shards:
        return ShardPlan(False, source=source, errors=errors)

    manifest_by_id: dict[str, PendingJob] = {j.id: j for j in (manifest or [])}
    manifest_by_case: dict[tuple, PendingJob] = {j.case: j for j in (manifest or []) if j.case}
    launchers = shard_launchers or {}

    shards: dict[str, ShardSpec] = {}
    uuid_to_shard: dict[str, str] = {}
    seen_run_ids: dict[str, str] = {}
    seen_cases: dict[tuple, str] = {}
    warnings: list[str] = []

    for sid, sdict in sorted(raw_shards.items()):
        gpu_uuid = _extract_gpu_uuid(sdict)
        if not gpu_uuid:
            errors.append(f"分片 {sid} 缺少 GPU UUID")
        elif gpu_uuid in uuid_to_shard:
            errors.append(f"GPU UUID 冲突：{gpu_uuid} 同时映射到分片 {uuid_to_shard[gpu_uuid]} 与 {sid}")
        else:
            uuid_to_shard[gpu_uuid] = sid

        entries = _extract_entries(sdict)
        if not entries:
            errors.append(f"分片 {sid} 未分配任何任务键")

        local_ids: set[str] = set()
        local_cases: dict[str, tuple] = {}
        methods_set: set[str] = set()

        for rid, exp_case in entries:
            if rid is None and exp_case is not None and exp_case in manifest_by_case:
                rid = manifest_by_case[exp_case].id
            if not rid:
                errors.append(f"分片 {sid} 存在无法解析 run_id 的任务条目（case={exp_case}）")
                continue

            if rid in local_ids:
                errors.append(f"分片 {sid} 内 run_id 重复：{rid}")
                continue
            if rid in seen_run_ids:
                errors.append(f"run_id 跨分片重复：{rid}（同时出现在 {seen_run_ids[rid]} 与 {sid}）")
                continue
            seen_run_ids[rid] = sid
            local_ids.add(rid)

            m_job = manifest_by_id.get(rid)
            if manifest_by_id and m_job is None:
                errors.append(f"分片 {sid} 包含不在本波清单中的未知 run_id：{rid}")
                continue

            resolved_case = exp_case or (m_job.case if m_job else None)
            if m_job and exp_case and m_job.case and exp_case != m_job.case:
                errors.append(f"分片 {sid} 中 {rid} 的 case {exp_case} 与本波清单 {m_job.case} 不一致")
            if resolved_case:
                if resolved_case in seen_cases:
                    errors.append(f"case 重复：{resolved_case}（同时出现在分片 {seen_cases[resolved_case]} 与 {sid}）")
                else:
                    seen_cases[resolved_case] = sid
                    local_cases[rid] = resolved_case
                    methods_set.add(str(resolved_case[3]))
            elif m_job:
                methods_set.add(m_job.method)

        # 若声明了 methods，则核对一致性
        declared_methods = sdict.get("methods")
        if isinstance(declared_methods, list) and declared_methods:
            allowed_m = {str(x) for x in declared_methods}
            extra_m = methods_set - allowed_m
            if extra_m:
                errors.append(f"分片 {sid} 包含超出声明方法 {sorted(allowed_m)} 的任务：{sorted(extra_m)}")

        l_cfg = launchers.get(sid) if isinstance(launchers, dict) else None
        if isinstance(l_cfg, dict) and isinstance(l_cfg.get("methods"), list) and l_cfg["methods"]:
            allowed_lm = {str(x) for x in l_cfg["methods"]}
            extra_lm = methods_set - allowed_lm
            if extra_lm:
                errors.append(f"分片 {sid} 任务方法 {sorted(extra_lm)} 超出契约 launcher 允许范围 {sorted(allowed_lm)}")

        inst = sdict.get("instance") or sdict.get("container") or sdict.get("instance_name")
        shards[sid] = ShardSpec(
            shard_id=sid,
            gpu_uuid=gpu_uuid,
            run_ids=frozenset(local_ids),
            cases=local_cases,
            methods=tuple(sorted(methods_set)),
            instance=str(inst) if inst else None,
            launcher=dict(l_cfg) if isinstance(l_cfg, dict) else None,
            raw=sdict,
        )

    if manifest_by_id:
        missing_ids = sorted(set(manifest_by_id.keys()) - set(seen_run_ids.keys()))
        if missing_ids:
            errors.append(f"分片未覆盖全部本波任务：缺失 {len(missing_ids)} 个 run_id（示例：{', '.join(missing_ids[:3])}）")
        expected_cases = {j.case for j in manifest_by_id.values() if j.case}
        missing_cases = expected_cases - set(seen_cases.keys())
        if missing_cases:
            errors.append(f"分片未覆盖全部本波 case：缺失 {len(missing_cases)} 个 case")

    return ShardPlan(
        valid=not errors,
        source=source,
        shards=shards,
        uuid_to_shard=uuid_to_shard,
        errors=errors,
        warnings=warnings,
        total_keys=len(seen_run_ids),
    )
