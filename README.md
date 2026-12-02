# A800 Monitor & Scheduler (`aistation-gpu-watch` / AGW)

面向共享 GPU 集群（无硬件显存隔离的 AIStation A800 80 GiB 池）的**只读显存监控、双卡分片看板、限时柔性显存护航、交接时间线诊断与三方状态同步工具**。

本仓库是 **Antigravity (AGW)** 维护的监控与调度观测端，设计用于与 **Codex（训练端）** 和 **Claude（审查与方案规划端）** 协作运行，三方通过清晰的接口契约与独立分支解耦，互不修改对方代码。

---

## 一、三方职责边界（Claude / Codex / AGW 接入必读）

| 角色 | 维护范围 | 与本仓库的交互方式 |
| --- | --- | --- |
| **Codex（训练端）** | 实验代码、`wave1_queue.py`、`wave1_train.py`、分片入口 `run-training-shard-*.sh`、共享盘 `queue_shards.json`、完成回执 `results/*/result.json`、接口契约 `monitor_contract.json` | 本工具对实验仓库与共享盘**只读**；Codex 只需按契约维护 `monitor_contract.json`（v2）与 `queue_shards.json`，AGW 自动热加载并校验哈希漂移 |
| **AGW（本仓库）** | 平台配额/实例只读监测、容器内 `nvidia-smi` 与进程精确采样、双卡分片视图与状态导出、0 显存交接观察 + 独立 CUDA 占位护航、限频实例申请/释放、`ops/status.json` 与 `ops/handoff_timeline.json` 同步 | 绝不修改实验代码、冻结标签、准入算式或队列内容；绝不重启/释放任何在途训练实例 |
| **Claude（审查与方案端）** | 进度审查、瓶颈诊断、调度策略演进 | 从本仓库 **`ops-status` 分支**只读拉取 `ops/status.json` 与 `ops/handoff_timeline.json`（严禁将运行态 `ops/*` 推入 `main`） |
| **用户** | 审批策略变更、在本地 Windows 启动 `定时申请.bat` / `只看卡.bat` 并维持平台登录会话 | 本地维护未入库的 `config.yaml` 与浏览器登录态 |

> 详细字段协议与接入示例见 **[docs/INTEGRATION.md](docs/INTEGRATION.md)**。

---

## 二、本仓库已经完成的核心能力清单

### 1. 容器只读精确采样与显存归属（`agw/smi.py`）
- 经已登录会话的 JupyterLab Terminal WebSocket 执行无回显、Base64/zlib 封装的只读采样脚本，每 5 秒获取物理卡 `UUID`、实测空闲/总显存、`nvidia-smi --query-compute-apps` 进程表、worker 与训练子进程状态。
- **宿主机 PID 归属修正**：解析 `/proc/<pid>/sched` 映射容器 PID → 宿主机 PID，准确归属本队列进程显存（`ours_used_mib`），并从 `python -c ... wave1_train.py --run-id <ID>` 提取在途 run ID 与 PID。
- **独立三类时间戳**：显存采样（`vram_sampled_at`）、进程采样（`proc_sampled_at`）与共享盘完成回执（`receipt_read_at`）独立记录；任何采样过期或显存/护航证据不一致时统一标为 **`待复核`**。

### 2. 双卡分片与 MOGB 双卡竞跑适配（契约 v1–v5，`agw/mogb_race.py`、`agw/shards.py`、`agw/sync.py`、`agw/peaks.py`）
- **`monitor_contract.json` 为唯一接口来源**：现支持 **v1–v5**（含 `runtime.mogb_race` revision-3/4、按设置估算显存、双卡并行不同 run、`backoff/` 与 `fallback/`）；遇到未知 `schema_version`（v6+）自动切入**只读显示并告警**，且**不停止本机取件**。
- **完全以 worker 状态与 `ops/mogb/resource_rules.py` 同源公式为准（无写死门槛）**：MOGB 竞跑期间优先消费 `status-{A,B}.json`（`estimate_bytes`、`budget_bytes`、`free_mib`、`state`）与共享回执，使用 `ops/mogb/resource_rules.py` 同源公式展示准入；**26 GiB 预算下限仅约束尚无同设置实测值的首场**（已测的 BANKING 25% 不受 26 GiB 下限阻挡，未测的 SO 25% 绝不当作已测）；`claimed_rechecking_vram` 绝不显示为“训练运行中”；状态过期时展示上次更新时间并提示核实 PID/子进程，**严禁自动清锁**。
- **低峰期大设置整卡申请与核验上报（修订 3）**：在平台低峰时段（默认 `00:00–08:00` Asia/Taipei，支持 `mogb_large_hunt` 配置），按现有授权/配额/频率为 OOS 50%、OOS 75%、StackOverflow 75%（共 15 场，容量规划区间 `47–67 GiB`）申请 1 张近乎空闲的 A800 80GB（严格单实例去重）；配额不足时清晰展示原因并等待，**绝不中断已有训练或释放现有 A/B**；分配后只读核验实际 UUID、空闲、预算、环境及各待跑 run 最新估值 `+ 4 GiB` 余量，写入 `ops/status.json["mogb_large_card"]` 交训练端登记及部署。
- **竞跑期间双卡禁护航与旧入口封禁**：`mogb_race.enabled=true` 时 A/B 两卡均禁用显存护航并立即释放残留护航；`legacy_launchers_enabled=false` 时自动禁用旧启动器、自动释放实例（B 跑完 ADB 绝不释放）、换卡与新申请，识别并保留两卡 `race.py A/B`。
- **串行本机安全收件与三态交付展示**：通过 `agw/mogb_race.py` 在 `sampler` 所属线程串行调用 `ops.mogb.receive_local.receive`（每 60 秒轮询，单卡断线自动切另一卡重试；提供 `python -m agw mogb-receive --preview -c config.yaml` 手工预览拉取验证）；容器绝不接触 GitHub 凭据，预览包与不足 45 场绝不触发上传；UI 与 `ops/status.json` 分开呈现 **训练完成 / 已取回 / 远端已确认**，兼容手工下载到同一 `inbox` 目录。
- **去重完成回执与实际执行卡追踪**：递归去重 `managed-jobs/*/results/*/result.json`（按 `run_id` 唯一计数，MOGB 45 场 / 本波 244 场），记录实际执行 `gpu_uuid`，并保留分片 A 的 `held_run_ids`（`P3w1-oos-50-43-DA-ADB`）隔离。

### 3. 准入判定、四栏展示与状态导出（`agw/rules.py`、`agw/ops_sync.py`、`agw/ui.py`）
- **完全保留训练端双准入规则**：预算 `B = min(total, free + 本队列实占, NDOS_GPU_BUDGET_FILE) ≥ 26 GiB (26,624 MiB)`，同时满足 `活动估值之和 + 新任务估值 ≤ B - 4 GiB` 与 `实时空闲 ≥ 新任务估值 + 4 GiB`。
- **每卡四栏同屏**：同时展示「最近完成的 run（基于共享盘去重回执）」「当前训练 run 与 PID」「下一候选 run」「等待原因」。
- **等待原因四项齐显**：旧版分片/单队列兼容路径同时给出预算下限（`≥26,624 MiB`）、本场所需空闲（由测峰峰值动态计算，无全局写死常量）、实测空闲与当前预算 B；MOGB 竞跑模式按修订 3 同源公式区分已测/未测设置下限。
- **状态解耦呈现**：分别展示 `worker_alive`、`train_active`、`dispatch_paused`；worker 存活无训练且等显存时明确显示 **`队列存活，当前无训练，等显存`**；平台 CPU 配额满（如 `2/2`）单列为 **`新申请受限`**。
- **三类显存与护航释放复核门控**：分列实测空闲（`raw_free_mib`）、护航实占（`shield_mib`）、释放后预计可用（`projected_free_mib`）；护航未释放并重采 `nvidia-smi` 前绝不显示 **`可启动`**（显示 `待释放护航并复核`）。

### 4. 限时柔性显存护航 v3 + 0 显存交接观察与时间线诊断（`agw/shield.py`、`agw/handoff.py`）
- **观察与占位解耦（v3）**：
  - 观察进程 `/tmp/agw_shield_daemon.py` 仅使用 Python 标准库（**不加载 CUDA/torch，训练期间保证 0 MiB 显存占用**），在分片 A 以 **0.5 秒**频率巡检。
  - 检测到上一场退出后立即读取实测空闲：若已满足准入，护航**不抢占**，让现有 worker 优先派发；若尚未满足（仅限非 MOGB 竞跑模式），则按需拉起独立 CUDA 占位子进程 `/tmp/agw_shield_holder.py`。
  - 达到门槛释放时仅终止占位子进程（彻底释放 CUDA 上下文，0 MiB 残留，保留 0 显存观察进程），并立即重读 `nvidia-smi` 按真实空闲判断。
- **连续交接时间线与三类根因自动判定**：
  - 记录上场退出、退出前后实测空闲、护航峰值/释放/复核、首次达标、下场进程启动（run & PID）、首次 GPU 占用及 OOM，自动归类为：
    1. `insufficient_after_exit`（**释放后本来就不够**）
    2. `sufficient_then_missed_dispatch`（**曾经够但派发慢了**）
    3. `crowded_after_spawn`（**启动后才被挤占**）
    4. `smooth_handoff`（**顺畅接续**） / `observing`（**观测中**）
  - 持续落盘至 `ops/handoff_timeline.json` 与 `ops/status.json["handoff_timeline"]`，并在终端视图底部展示；可执行 `python -m agw.handoff` 一键导出 Markdown 诊断报告。

### 5. 双卡共享任务池与限频/安全治理（`agw/pool.py`、`agw/controller.py`、`agw/resume.py`）
- 支持双卡共享盘任务池（`O_EXCL` 原子认领、30s 心跳、A 优先 / B 补位四条规则、10 分钟失联回收与 2 次重试上限、同 UUID 单卡降级）。
- 申请与释放严格限频：连续 **30 分钟**无卡能放下任何任务才允许新申/换卡；换卡上限 **3 次/小时、20 次/天**；连续 **45 分钟**空闲且无可执行任务的工具实例自动释放；**在途训练实例与用户原有常驻实例任何情况下绝不自动释放**。
- 三方状态推送护栏：`OpsBranchPublisher` 强制禁止推送到 `main`/`master`，仅推送 `ops/status.json` 与 `ops/handoff_timeline.json` 到独立分支 **`ops-status`**。

---

## 三、仓库目录结构

```text
.
├── agw/
│   ├── cli.py           # 命令行入口（watch / apply / status / stop / sim / forget / mogb-receive）
│   ├── config.py        # YAML 配置模型（含 ShieldCfg.for_target 分片级覆写）
│   ├── controller.py    # 主控状态机（采样、双卡/竞跑评估、护航管理、续跑、60s 串行取件、ops 同步）
│   ├── handoff.py       # 分片 A 连续交接时间线合并、三类根因判定与 Markdown 报告 CLI
│   ├── models.py        # 核心数据结构（GpuReading / ContainerSample / Verdict / ActiveAttempt）
│   ├── mogb_race.py     # MOGB 双卡竞跑只读状态采集、worker 直出展示、串行本机收件与三态交付检测
│   ├── ops_sync.py      # ops/status.json 生成（schema v2）与 ops-status 独立分支推送器
│   ├── peaks.py         # 共享盘去重完成回执扫描、冲突检测与最近完成 run 计算
│   ├── pool.py          # 双卡共享盘任务池（O_EXCL 原子认领、心跳、失效回收）
│   ├── redact.py        # 日志与通知脱敏
│   ├── resume.py        # 续跑核验（READY、--check、--existing、分片 launcher 校验）
│   ├── rules.py         # 显存准入判定、四项齐显等待原因与过期/证据一致性检查
│   ├── schedule.py      # 工作窗口调度（now / range / daily 跨零点）
│   ├── shards.py        # queue_shards.json 校验与 GPU UUID 分片映射
│   ├── shield.py        # 显存护航 v3（0 显存观察进程 + 独立 CUDA 占位子进程）
│   ├── smi.py           # 容器只读采样脚本（宿主机 PID 归属、run_id/PID 提取、时间线回传）
│   ├── sync.py          # 三层同步（wave1_queue 直连热加载、哈希漂移、monitor_contract v2）
│   ├── ui.py            # Rich 单屏终端看板
│   └── platform/        # AIStation Web/Jupyter 适配与本地模拟平台（sim.py）
├── docs/
│   ├── INTEGRATION.md            # Claude & Codex 接入规范与字段说明
│   └── 平台能力核对与验收记录.md   # 平台只读能力核查与联调实测记录（脱敏版）
├── tests/
│   ├── test_acceptance.py        # 16 项核心准入、窗口、双槽蛙跳、护航复核与同步测试
│   ├── test_dual_shard_v2.py     # 10 项双卡分片 v2、契约、交接与四项监控显示验收测试
│   ├── test_handoff_timeline.py  # 3 项方案 B 0 显存观察与三类根因诊断测试
│   ├── test_mogb_race_v4.py      # 10 项 MOGB 双卡竞跑修订 3/4、resource_rules 同源公式、600s 退避、低峰整卡去重与三态交付验收测试
│   └── test_v2_pool_and_ops.py   # 8 项双卡任务池、限频治理与 ops-status 分支推送测试
├── tools/export_manifest.py      # 从 wave1_queue.py 导出 244 场清单
├── config.example.yaml           # NDOS E5 示例配置（复制为本地 config.yaml 使用）
├── config.generic.example.yaml   # 通用实验示例配置
├── requirements.txt              # Python 依赖清单
└── *.bat                         # Windows 一键启动脚本（只看卡 / 定时申请 / 停止等待 / 模拟演示）
```

---

## 四、快速上手与运行测试

### 1. 环境安装（Windows / Python 3.11+）
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item config.example.yaml config.yaml
```
编辑本地 `config.yaml`（已被 `.gitignore` 排除，不会入库），按需填写 `platform.url`、`sync.repo_dir`、`ops.git_remote` 与 `shield.shard_overrides`。

### 2. 日常启动
- **只看卡（绝不新申请）**：双击 `只看卡.bat` 或运行 `.\.venv\Scripts\python.exe -m agw watch -c config.yaml`
- **定时申请 + 双卡分片监控 + 护航**：双击 `定时申请.bat` 或运行 `.\.venv\Scripts\python.exe -m agw apply -c config.yaml`
- **查看分片 A 交接时间线诊断报告**：
  ```powershell
  .\.venv\Scripts\python.exe -m agw.handoff
  ```
- **停止等待（不影响已有容器与在途训练）**：双击 `停止等待.bat` 或按 `Ctrl+C`

### 3. 运行回归测试（共 37 项）
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- `tests/test_acceptance.py`（16 项）
- `tests/test_dual_shard_v2.py`（10 项）
- `tests/test_handoff_timeline.py`（3 项）
- `tests/test_v2_pool_and_ops.py`（8 项，含本地裸仓 `ops-status` 分支推送与 `main` 分支保护）

---

## 五、安全与隐私说明
- `.profile*`（浏览器会话）、`config.yaml`（本地集群地址与路径）、`state/`、`logs/`、`ops/`、`probe_out/` 均已通过 `.gitignore` 排除，不入库 `main` 分支。
- 运行态状态快照（`ops/status.json`、`ops/handoff_timeline.json`）只推送至独立分支 `ops-status` 供 Claude 读取，绝不污染 `main`。
