# MOGB 容器内短时显存占位与训练端交接协议（预研与模拟验证规范）

> **当前生产状态**：现有 A/B 双卡队列**严禁开启显存占位**（`shield.enabled: false`）。大设置 / 75% 场次护航**优先使用平台支持的资源预留或独享/近空闲 A800 实例**。  
> 本文档仅在平台明确允许容器内短时占位、且与训练端（Codex）对齐并完成模拟验收后，方可作为生产启用前的接口契约。

---

## 一、设计目标与五项硬约束

1. **同一 GPU UUID 强绑定**：占位句柄写入实际物理卡 `gpu_uuid`，训练端仅当本卡 `gpu_uuid == grant.gpu_uuid` 时才允许消费。
2. **指定唯一 `run_id` 强绑定**：占位句柄只服务于单一候选 `run_id`（必须未完成、未被认领、未处于退避）；若该 `run_id` 已被另一卡认领或已归档，占位进程必须立刻撤回退出。
3. **确定性释放信号握手**：通过独立目录（如 `/tmp/agw-mogb-hold/`）原子 JSON 文件完成四步握手，占位必须由独立 CUDA 子进程承担，释放即彻底退出进程（保证 0 MiB CUDA 上下文残留）。
4. **释放后真实显存复核**：训练端确认 `holder_exited: true` 后，**必须重新查询 `nvidia-smi`** 获取真实空闲与预算，并用同源 `ops/mogb/resource_rules.py:fits()`（含 `4 GiB` 余量与未测设置首场 `26 GiB` 下限）二次复核；复核不通过则放弃启动、不硬启、不触发 OOM，并将事件记录为“达标后在交接时失去显存”。
5. **多重超时与故障自清理**：
   - **监控租约心跳超时**（`lease_ttl_s = 30s`）：监控端失联超过 30 秒，占位子进程自动退出；
   - **单次最长持有上限**（`max_hold_s = 300s`）：超时未交接自动退出并进入冷却，严禁长期占卡；
   - **释放后接续宽限**（`post_release_grace_s = 15s`）：释放后 15 秒内未检测到训练子进程即结案为 `HANDOFF_FAILED`，防止立刻重占形成死循环；
   - **外部压力退让**（`min_headroom_mib = 2048`）：同卡外部进程波峰使剩余空闲 `< 2 GiB` 时立即退让退出。

---

## 二、文件握手状态机

目录：容器本地 `/tmp/agw-mogb-hold/`（不污染共享盘 `claims/`，严禁触碰 `HALTED.json` 或自动清锁）。

| 步骤 | 文件 | 写入方 | 必含字段 | 状态流转 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `hold_grant.json` | 监控端占位器 | `grant_id`, `role`, `gpu_uuid`, `run_id`, `estimate_bytes`, `measured_setting`, `margin_gib: 4`, `held_mib`, `holder_pid`, `lease_expires_at`, `hard_expires_at`, `state` | `HOLDING` |
| 2 | `release_request.json` | 训练端 `race.py` | `grant_id`, `role`, `gpu_uuid`, `run_id`, `worker_pid`, `requested_at` | `HOLDING → RELEASE_REQUESTED` |
| 3 | `released.json` | 占位子进程退出前 | `grant_id`, `gpu_uuid`, `run_id`, `holder_pid`, `holder_exited: true`, `released_mib`, `released_at`, `reason` | `RELEASE_REQUESTED → RELEASED` |
| 4 | 真实 `nvidia-smi` 复核 | 训练端 `race.py` | `fits(estimate_bytes, measured, real_free_bytes, real_budget_bytes)` | 通过 → `HANDOFF_OK`（启动训练子进程）；不通过 → `HANDOFF_FAILED`（撤回认领并回退等待） |

---

## 三、模拟验收清单（已通过 `agw/hold_protocol.py` + `tests/test_mogb_focus_and_handoff.py`）

- [x] **场景 1（正常交接）**：同 UUID + 同 `run_id` 握手 → 占位子进程彻底释放 0 MiB → 释放后实测空闲满足 `estimate + 4 GiB` → 训练子进程启动（`HANDOFF_OK`）。
- [x] **场景 2（身份错配拒绝）**：GPU UUID 不匹配或 `run_id` 不匹配时，训练端拒绝消费、不触发误释放。
- [x] **场景 3（释放后被外部抢占）**：释放后外部进程瞬时抢占导致实测空闲低于 `estimate + 4 GiB` → 二次复核拒绝启动（`HANDOFF_FAILED`），避免硬启 OOM。
- [x] **场景 4（租约/持有超时与竞争撤回）**：`lease_ttl_s` 超时、`max_hold_s` 超时、外部波峰低于缓冲、或目标 `run_id` 已被另一卡认领 → 占位子进程自动退出归还 100% 显存。
- [x] **场景 5（生产隔离校验）**：`config.yaml` 与 `Controller` 在 `mogb_race` 模式下保持 `shield.enabled = false`、A/B 显存占位为 `0 MiB`。
