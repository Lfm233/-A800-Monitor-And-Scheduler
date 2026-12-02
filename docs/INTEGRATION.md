# Claude & Codex 接入指南（三方协作接口契约）

本文档说明 **Codex（训练端）** 与 **Claude（审查/规划端）** 如何与本仓库（**AGW 监控与调度观测端**）无缝对接。

---

## 一、给 Codex 的接入约定（AGW 对训练端只读）

AGW 不会修改训练仓库任何代码或配置，仅以**只读方式**消费以下 4 类接口：

### 1. `monitor_contract.json`（位于训练仓库根目录，当前支持 `schema_version: 1..5`）
- **唯一接口来源与版本保护**：AGW 原生支持 v1–v5（含 v3/v4/v5 的 `runtime.mogb_race`、`revision-3/4`、`concurrent_distinct_runs`、`backoff/`、`fallback/`）。若训练端升至未知版本（如 `v6+`），AGW 自动触发 `contract_drift` 告警并进入**只读显示**（禁用护航、旧发射、换卡、释放、新申请），但**不停止本机取件**。
- **MOGB 双卡竞跑约定（`runtime.mogb_race.enabled == true`）**：
  - 优先消费 `status-{A,B}.json`（`estimate_bytes`、`budget_bytes`、`free_mib`、`state`）与共享回执，按 `ops/mogb/resource_rules.py` 同源公式展示准入；**26 GiB 下限仅约束尚无同设置实测值的首场**（已测 BANKING 25% 无 26 GiB 下限，未测 SO 25% 不当作已测），无全局写死门槛；
  - 保留共享盘 600 秒外部 OOM 退避（`backoff/<run_id>.json`）、`fallback/<dataset>-<ratio>.json`、`HALTED.json` 与 stale owner 人工核查语义（严禁自动清锁）；
  - 低峰时段（`mogb_large_hunt`，默认 `00:00–08:00`）按授权/配额/频率为 OOS 50%/75%、StackOverflow 75% 去重申请 1 张近乎空闲的 A800 80GB（规划区间 47–67 GiB，核验按各 run 最新估值 `+ 4 GiB` 余量），并将实例、UUID、空闲、预算、环境与核验时间写入 `ops/status.json["mogb_large_card"]` 交训练端登记及部署；配额不足时展示原因并等待，绝不中断已有训练或误释放 A/B；
  - `claimed_rechecking_vram` 显示「已认领，二次显存复核中」（绝不显示为“训练运行中”）；状态过期时显示上次更新时间并提示核实 PID/子进程，**严禁自动清锁**；
  - 竞跑期间 **A/B 两卡均禁用显存护航**；`legacy_launchers_enabled: false` 时禁用旧入口、自动释放（B 跑完 ADB 绝不释放）、换卡与新申请；
  - 串行本机取件每 60 秒在任一在线卡调用 `ops.mogb.receive_local.receive(sampler, req, preview=False)`（单卡断线自动切另一卡重试），手工预览拉取使用 `python -m agw mogb-receive --preview -c config.yaml`；容器绝不接触 GitHub 凭据，预览包与不足 45 场绝不触发上传。

旧版 v2 分片契约示例（向下兼容）：
```json
{
  "schema_version": 2,
  "queue_script": "scripts/wave1_queue.py",
  "train_script": "scripts/wave1_train.py",
  "admission": {
    "min_budget_gib": 26,
    "margin_gib": 4,
    "pilot_shared_gpu_allowed": true,
    "budget_env": "NDOS_GPU_BUDGET_FILE"
  },
  "runtime": {
    "local_work_dir": "/tmp/ndos-p2-newcard",
    "forbid_existing_path": "/tmp/ndos-p2-newcard",
    "backup_marker": "READY",
    "entry_script_name": "run-training-adaptive.sh",
    "check_flag": "--check",
    "shard_manifest": "queue_shards.json",
    "full_queue_start_blocked_when_sharded": true,
    "shard_launchers": {
      "A": {
        "entry_script_name": "run-training-shard-a.sh",
        "existing_checkout_flag": "--existing",
        "worker_script_name": "wave1_shard_a.py",
        "log_path": "/tmp/ndos-shard-a-handoff.log",
        "held_run_ids": ["P3w1-oos-50-43-DA-ADB"],
        "methods": ["DA-ADB", "MOGB", "NDOS", "NDOS-random", "NDOS-farthest", "SLMM", "SLMM+nearest", "reference"]
      },
      "B": {
        "entry_script_name": "run-training-shard-b.sh",
        "existing_checkout_flag": "--existing",
        "methods": ["ADB"]
      }
    }
  }
}
```
- **版本治理**：若训练端破坏性变更了准入公式、入口参数或日志格式，请递增 `schema_version`；AGW 发现未知版本会触发 `contract_drift` 严重告警并暂停新申请，等待监控端对齐。
- **交接与隔离**：
  - 声明 `worker_script_name` + `log_path` 后，AGW 在等待旧队列释放锁期间自动显示 `等待交接` 且不重复启动，看到 `worker_script_name` 进程后才切换状态；
  - 声明 `held_run_ids` 后，AGW 不会把已隔离的历史失败误判为当前暂停原因。

### 2. 共享盘分片清单 `queue_shards.json`
- 放置于共享盘恢复目录（如 `/stu26-1085/ndos-p3-fast-resume/wave1-109/queue_shards.json`）。
- AGW 按各分片的 `gpu_uuid` 匹配物理卡（与容器/卡枚举顺序无关），并校验分片 `run_ids` 与 `cases` 的覆盖性和互斥性。

### 3. 训练进程命令行与完成回执
- **在途进程识别**：训练子进程命令行包含 `wave1_train.py`（或 `dasm_osr.py`）以及 `--run-id <ID>`（可选 `--method <M>`），AGW 自动提取在途 `run_id`、容器 PID、宿主机 PID 与真实显存占用 `ours_used_mib`。
- **完成回执去重**：AGW 递归扫描 `results/<run_id>/result.json`（跳过 `attempts/`、`failed/`、`active/`）。相同内容的重复备份只计一次；若同一 `run_id` 出现内容冲突的多份回执，自动排除出有效完成集合并触发 `receipt_conflict` 严重告警。

### 4. 若未来 Codex 引入「显存接力棒（VRAM Baton）」
- 建议先等分片 A 在方案 B 下采集 2–3 次真实交接记录（见下方 `ops/handoff_timeline.json`），依据客观根因结论再决定是否改造训练端。
- 若确定改造，Codex 仅需在 `monitor_contract.json` 中声明接力棒进程标识或状态文件，AGW 即可同步把接力棒 PID 计入本队列可用预算、避免与监控护航冲突。

---

## 二、给 Claude 的接入约定（只读 `ops-status` 分支）

AGW 每 **5 分钟**原子更新本地 `ops/status.json`，并在时间线变更时更新 `ops/handoff_timeline.json`；配置 `ops.push_enabled: true` 后，每 **30 分钟**自动推送到独立分支 **`ops-status`**（严禁推送到 `main`）。

Claude 直接读取以下两个文件即可掌握全部实况：

### 1. `ops/status.json`（`status_schema_version: 2`）
关键顶层字段：
- `status_schema_version`（状态文件格式版本）与 `contract.contract_schema_version`（训练端契约版本），两者独立区分；
- `mode`: `"mogb_race"`、`"sharded"` 或 `"single_queue"`；
- `mogb_race`: 竞跑模式共享盘只读快照（`resource_revision`、`concurrent_distinct_runs`、`statuses`、`claims`、`backoffs`、`fallbacks`、`halted`、`failed_runs`、`monitor_csv`）；
- `mogb_large_card`: 低峰大设置整卡申请状态（`hunt`：低峰窗/去重/配额原因）与候选卡核验上报（`candidate_report`：`instance_name`、`instance_id`、`gpu_uuid`、`free_mib`、`budget_mib`、`env_check`、`verified_at`、`fits_large_runs`、`ready_for_codex_registration`、`handoff_status`）；
- `mogb_publication`: 分开呈现 MOGB 交付三态：
  - **训练完成**：`trained_completed` / `trained_total` / `trained_status`
  - **已取回**：`received_full`、`received_preview`、`manual_zips`、`received_full_ready`、`received_status`、`inbox_dir`
  - **远端已确认**：`remote_confirmed`、`published_commit`（来自本机 `PUBLISHED` 文件）、`remote_status`
- `wave_progress` / `wave_completed` / `wave_total` / `wave_remaining` / `e5_summary` / `by_method` / `by_shard`；
- `scanned_receipts_total` / `duplicate_receipt_count` / `receipt_conflicts` / `receipt_read_at`；
- `monitor_apply`: 包含 `enabled`、`dispatch_halted`、`new_apply_restricted`、`new_apply_status`（如 `新申请受限（个人CPU配额已满...）`）、`critical_alerts`；
- `cards.<A|B>`: 每张物理卡独立包含：
  - **显存三列**：`raw_free_mib`、`shield_mib`、`projected_free_mib`、`total_mib`、`ours_used_mib`、`budget_mib`、`budget_floor_mib` (`26624`)、`job_need_mib`；
  - **四栏 run 状态**：`last_completed_run`、`current_training_runs`（含 `id`、`method`、`pid`、`shard`）、`next_candidate_run`、`wait_reason`；
  - **队列三态分离**：`worker_alive`、`train_active`、`train_pids`、`dispatch_paused`、`dispatch_pause_reason`、`container_state`（如 `队列存活，当前无训练，等显存` / `等待交接` / `训练运行中`）；
  - **可启动与复核门控**：`launchable`（仅护航释放且重采达标后为 `true`）、`shield_pending_release`、`review_required`、`display_status`（`可启动` / `待释放护航并复核` / `等待显存` / `待复核`）；
  - **三类时间戳**：`vram_sampled_at`、`proc_sampled_at`、`receipt_read_at`；
- `handoff_timeline`: `{ "summary": ..., "episodes": [...] }`；
- `alerts`: 分级告警列表（`critical` 停止新申请，`info` 仅通知）。

### 2. `ops/handoff_timeline.json`（分片 A MOGB 连续交接诊断）
每条 `episode` 记录同一条完整时间线：
- `prev_run_id` / `prev_exit_at` / `free_before_exit_mib` / `free_after_exit_mib` / `need_mib`；
- `shield_peak_mib` / `shield_released_mib` / `post_release_free_mib` / `shield_cycles`；
- `first_reached_need_at` / `dropped_below_need_before_spawn_at`；
- `next_run_id` / `next_pid` / `next_spawn_at` / `free_at_next_spawn_mib`；
- `next_first_gpu_at` / `next_first_gpu_mib` / `exit_to_spawn_s` / `cold_start_s`；
- `oom_detected` / `oom_detail`；
- `flags` 与 `diagnosis` / `diagnosis_zh`：
  - `insufficient_after_exit` → **释放后本来就不够**
  - `sufficient_then_missed_dispatch` → **曾经够但派发慢了**
  - `crowded_after_spawn` → **启动后才被挤占**
  - `smooth_handoff` → **顺畅接续**
  - `observing` → **观测中**

本地也可直接运行 `python -m agw.handoff` 输出 Markdown 格式的连续交接表格与汇总结论。
