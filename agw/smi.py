"""容器内 nvidia-smi、分片/全量 worker 进程、训练子进程、日志与非 OOM 失败收尾状态联合采样解析（单次终端往返）。

关键实现：
- 通过 `shlex.quote` 单引号传递容器内探测脚本，避免 bash 双引号与 Python < 3.12 f-string 转义冲突；
- 按 `/proc/<pid>/cmdline` 原始 NUL 参数数组解析 `python -c ... /实际路径/scripts/wave1_train.py ... --run-id <ID>`；
- 严格对齐 `wave1_queue.py::active_pids`，同时收集容器 PID 与 `/proc/<pid>/sched` 中的宿主机 PID，
  确保 PID namespace 容器内 `nvidia-smi` 返回的宿主机 PID 能正确归属为本队列实占显存（`ours_used_mib`）；
- 自动经 `/proc/<worker_pid>/fd/*` 发现真实队列/分片日志路径（如 `/tmp/ndos-da-adb-resume.log`、`/tmp/ndos-shard-b-adb.log`），
  并在检测到未修复的非 OOM 失败且仍有训练子进程时标记“收尾中，暂停新派发”。
"""
from __future__ import annotations

import base64
import csv
import json
import re
import time
import zlib
from typing import Optional

from .models import ActiveAttempt, ContainerSample, GpuReading, Source

BEGIN, APPS, WORK, SHIELD, META, END = (
    "__AGW_BEGIN__", "__AGW_APPS__", "__AGW_WORK__", "__AGW_SHIELD__", "__AGW_META__", "__AGW_END__"
)

_META_PY = r"""
import glob,hashlib,json,math,os,re
def av(a,f):
 p=f+"="
 for i,x in enumerate(a):
  if x==f and i+1<len(a): return a[i+1]
  if x.startswith(p): return x[len(p):]
def hpid(p):
 try:
  m=re.search(r"\((\d+), #threads:",open(f"/proc/{p}/sched",errors="ignore").readline())
  return int(m.group(1)) if m else None
 except Exception: return None
def flg(pid):
 for fd in ("1","2"):
  try:
   lk=os.readlink(f"/proc/{pid}/fd/{fd}")
   if lk.startswith("/") and not lk.startswith(("/dev/","/proc/")): return lk.replace(" (deleted)","")
  except Exception: pass
 try:
  for fd in sorted(os.listdir(f"/proc/{pid}/fd")):
   try:
    lk=os.readlink(f"/proc/{pid}/fd/{fd}").replace(" (deleted)","")
    if lk.startswith("/") and lk.endswith(".log") and not lk.startswith("/dev/"): return lk
   except Exception: pass
 except Exception: pass
me=os.getpid();bf=os.environ.get("NDOS_GPU_BUDGET_FILE","")
tgs=set();tp=[];wp=[];wcmds=[];wk="";wi=None;wc="";wl=None;tj={};rr=[];rd=[]
oom=re.compile(r"out of memory|CUBLAS_STATUS_ALLOC_FAILED",re.I)
def add(l,v):
 if v and v not in l: l.append(v)
for p in os.listdir("/proc"):
 if not p.isdecimal() or int(p)==me: continue
 try:
  a=[x.decode("utf-8","ignore") for x in open(f"/proc/{p}/cmdline","rb").read().split(b"\x00") if x]
  if not a: continue
  cl=" ".join(a)
  mr=any((x.endswith(("/race.py","race.py")) or "run-mogb-race.sh" in x) for x in a)
  sh=(not mr) and any(("wave1_shard" in x or "run-training-shard-" in x) for x in a)
  qu=(not mr) and (not sh) and any(("wave1_queue" in x or "run-training-adaptive" in x) for x in a)
  ts=next((x for x in a if x.endswith(("/wave1_train.py","wave1_train.py","/dasm_osr.py","dasm_osr.py"))),None)
  if ts is None: ts=next((x for x in a if ("wave1_train.py" in x or "dasm_osr.py" in x) and "import runpy" not in x and "os.listdir" not in x),None)
  if mr:
   wp.append(int(p));wcmds.append(cl[:240]);wk="mogb_race"
   if not wc or "race.py" in cl: wc=cl[:240]
   for tok in reversed(a):
    if tok in ("A","B"): wi=tok;break
  elif sh:
   wp.append(int(p));wcmds.append(cl[:240]);wk="shard"
   if not wc or "wave1_shard" in cl: wc=cl[:240]
   v=av(a,"--worker")
   if v: wi=v
   elif not wi:
    ms=re.search(r"run-training-shard-([A-Za-z0-9_-]+)",cl)
    if ms: wi=ms.group(1).upper()
   add(rd,os.path.abspath(av(a,"--runs")) if av(a,"--runs") else None)
   for x in a:
    if x.endswith(("/scripts/wave1_shard.py","/scripts/wave1_shard_a.py","/scripts/wave1_queue.py")): add(rr,os.path.dirname(os.path.dirname(os.path.abspath(x))))
  elif qu:
   wp.append(int(p));wcmds.append(cl[:240])
   if not wk: wk="queue"
   if not wc or "wave1_queue" in cl: wc=cl[:240]
   add(rd,os.path.abspath(av(a,"--runs")) if av(a,"--runs") else None)
   for x in a:
    if x.endswith("/scripts/wave1_queue.py"): add(rr,os.path.dirname(os.path.dirname(os.path.abspath(x))))
  if (sh or qu) and not bf:
   bf=av(a,"--budget-file") or ""
   if not bf:
    m2=re.search(r"NDOS_GPU_BUDGET_FILE=([^\x00]+)",open(f"/proc/{p}/environ","rb").read().decode("utf-8","ignore"))
    if m2: bf=m2.group(1)
  if ts:
   pi=int(p);tp.append(pi)
   pg=int(open(f"/proc/{p}/stat",errors="ignore").read().rsplit(")",1)[1].split()[2]);tgs.add(pg)
   rid=av(a,"--run-id");me2=av(a,"--method");r2=av(a,"--runs-dir")
   if r2:
    ra=os.path.abspath(r2);add(rd,os.path.dirname(ra) if os.path.basename(ra)=="active" else ra)
   if ts.startswith("/"):
    ta=os.path.abspath(ts);dn=os.path.basename(os.path.dirname(ta))
    if dn=="scripts": add(rr,os.path.dirname(os.path.dirname(ta)))
    elif dn=="ndos": add(rr,os.path.dirname(os.path.dirname(os.path.dirname(ta))))
   if rid: tj[rid]={"id":rid,"method":me2,"pid":pi}
 except Exception: pass
add(rr,"/tmp/ndos-p2-newcard");add(rd,"/tmp/ndos-p2-newcard/runs")
for w in wp:
 wl=flg(w)
 if wl: break
if not wl and wk=="shard" and wi=="B" and os.path.isfile("/tmp/ndos-shard-b-adb.log"): wl="/tmp/ndos-shard-b-adb.log"
hlex=os.path.isfile("/tmp/ndos-shard-a-handoff.log")
if not wl and wk=="shard" and wi=="A" and hlex: wl="/tmp/ndos-shard-a-handoff.log"
if not wl and (wk=="queue" or (tp and wk!="shard")) and os.path.isfile("/tmp/ndos-da-adb-resume.log"): wl="/tmp/ndos-da-adb-resume.log"
oset=set()
for p in (os.listdir("/proc") if (tgs or tp) else ()):
 if not p.isdecimal(): continue
 try:
  pi=int(p);pg=int(open(f"/proc/{p}/stat",errors="ignore").read().rsplit(")",1)[1].split()[2])
  if pg in tgs or pi in tp:
   oset.add(pi);hp=hpid(p)
   if hp is not None: oset.add(hp)
 except Exception: pass
bl=None
if bf:
 try: v=float(open(bf).read().strip());bl=v if (math.isfinite(v) and v>=0) else -1.0
 except Exception: bl=-1.0
def exm(j):
 for d in rd:
  ex=sorted(glob.glob(os.path.join(d,"attempts",f"{j}-try*","execution.json")))
  if ex:
   try: x=json.load(open(ex[-1]));return int(x.get("admission_estimate_bytes") or 0),x.get("gpu_uuid")
   except Exception: pass
 return 0,None
aj=[];saj=set()
for j,t in sorted(tj.items()):
 eb,gu=exm(j);inf={"id":j,"est":eb,"gpu":gu,"pid":t.get("pid")}
 if t.get("method"): inf["method"]=t["method"]
 aj.append(inf);saj.add(j)
if tgs:
 for d in rd:
  ad=os.path.join(d,"active")
  if os.path.isdir(ad):
   for j in sorted(os.listdir(ad)):
    if j not in saj: eb,gu=exm(j);aj.append({"id":j,"est":eb,"gpu":gu});saj.add(j)
def hasr(j): return any(os.path.isfile(os.path.join(r,"results",j,"result.json")) for r in rr)
lhalt=None;lhid=None;dfail=[];rep={"recovery_checkout_mismatch","da_adb_uninitialized_head"}
wst=None
for w in wp:
 try: wst=os.stat(f"/proc/{w}").st_ctime;break
 except Exception: pass
if wl and os.path.isfile(wl):
 try:
  lns=open(wl,encoding="utf-8",errors="replace").read().splitlines()[-300:]
  dn={m.group(1) for ln in lns for m in [re.match(r"^complete\s+(\S+)",ln)] if m}
  for ln in reversed(lns):
   mf=re.match(r"^failed\s+(\S+)\s+try=\d+:\s*(.+)$",ln)
   if mf and mf.group(1) not in dn and not hasr(mf.group(1)) and not oom.search(mf.group(2)):
    lhid=mf.group(1);lhalt=f"非 OOM 失败：{lhid} ({mf.group(2).strip()[:100]})";break
 except Exception: pass
seen_df=set()
for d in rd:
 fd=os.path.join(d,"failed")
 if os.path.isdir(fd):
  for fp in sorted(glob.glob(os.path.join(fd,"*-try*","failure.json"))):
   try:
    fj=json.load(open(fp));fjid=os.path.basename(os.path.dirname(fp)).rsplit("-try",1)[0]
    if fjid in seen_df or hasr(fjid): continue
    rsn=str(fj.get("reason") or "unknown")
    if not fj.get("oom") and fj.get("kind") not in rep and not oom.search(rsn):
     seen_df.add(fjid);dfail.append({"id":fjid,"reason":rsn[:100],"mtime":os.path.getmtime(fp)})
   except Exception: pass
ck="/tmp/ndos-p2-newcard";cex=os.path.exists(ck)
cok=bool(cex and os.path.isfile(f"{ck}/scripts/wave1_queue.py") and (os.path.isdir(f"{ck}/.git") or os.path.isfile(f"{ck}/.git")))
cidle=bool(cok and not wp and not tp and not (os.listdir(f"{ck}/runs/active") if os.path.isdir(f"{ck}/runs/active") else []))
hs={}
for fn in ("wave1_queue.py","wave1_train.py"):
 for r in rr:
  fp=os.path.join(r,"scripts",fn)
  if os.path.isfile(fp):
   try: hs[fn]=hashlib.sha256(open(fp,"rb").read()).hexdigest();break
   except Exception: pass
heps=[]
if os.path.isfile("/tmp/agw-handoff-timeline.jsonl"):
 try:
  for ln in open("/tmp/agw-handoff-timeline.jsonl",encoding="utf-8",errors="replace").read().splitlines()[-12:]:
   if ln.strip(): heps.append(json.loads(ln))
 except Exception: pass
print(json.dumps({"budget_limit_gib":bl,"own_pids":sorted(oset),"active":aj,"hashes":hs,"worker_kind":wk,"worker_id":wi,"worker_pids":wp,"worker_cmdline":wc,"worker_cmdlines":wcmds,"worker_log":wl,"handoff_log_exists":hlex,"train_pids":tp,"log_halt_reason":lhalt,"log_halt_run_id":lhid,"disk_failed_non_oom":dfail,"worker_started_at":wst,"checkout_exists":cex,"checkout_restored":cok,"checkout_idle":cidle,"handoff_episodes":heps}))
""".strip()

_META_Z = base64.b64encode(zlib.compress(_META_PY.encode("utf-8"), 9)).decode("ascii")
_META_LOADER = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{_META_Z}')))"

SMI_COMMAND = (
    f"echo {BEGIN}; "
    "nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,memory.used --format=csv,noheader,nounits; "
    f"echo {APPS}; "
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits; "
    f"echo {WORK}; "
    "pgrep -af '[r]un-training-(adaptive|shard-[A-Za-z0-9_-]+)|[r]un-mogb-race|[w]ave1_queue|[w]ave1_shard|[w]ave1_train|[d]asm_osr|[r]ace\\.py' 2>/dev/null | head -12 || true; "
    f"echo {SHIELD}; "
    "if pgrep -f '[a]gw_shield_daemon\\.py' >/dev/null 2>&1 && test -f /tmp/agw-shield.json; then cat /tmp/agw-shield.json; fi; "
    f"echo ''; echo {META}; "
    f"_m=\"{_META_LOADER}\"; (command -v python3 >/dev/null 2>&1 && python3 -c \"$_m\" || python -c \"$_m\") 2>/dev/null || echo '{{}}'; "
    f"echo {END} $?"
)


def _int(s: str) -> Optional[int]:
    s = s.strip()
    return int(s) if s.isdecimal() else None


def _parse_work(work_part: str) -> str:
    if not work_part.strip():
        return "无队列"
    if re.search(r"wave1_train|dasm_osr", work_part):
        return "训练运行中"
    if re.search(r"wave1_shard|wave1_queue|run-training-(adaptive|shard-)|run-mogb-race|race\.py", work_part):
        return "队列等待中"
    return "无队列"


def _infer_worker_from_lines(work_part: str) -> tuple[str, Optional[str], str]:
    wkind, wid, wcmd = "", None, ""
    for line in work_part.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if re.search(r"(?:^|[\s/])race\.py(?:\s|$)|run-mogb-race\.sh", ln):
            wkind = "mogb_race"
            wcmd = ln[:240]
            mr = re.search(r"(?:race\.py|run-mogb-race\.sh)\s+([AB])\b", ln)
            if mr:
                wid = mr.group(1)
            break
        if "wave1_shard" in ln or "run-training-shard-" in ln:
            wkind = "shard"
            wcmd = ln[:240]
            mw = re.search(r"--worker(?:=|\s+)(\S+)", ln)
            if mw:
                wid = mw.group(1)
            else:
                ms = re.search(r"run-training-shard-([A-Za-z0-9_-]+)", ln)
                if ms:
                    wid = ms.group(1).upper()
            break
        if "wave1_queue" in ln or "run-training-adaptive" in ln:
            wkind = "queue"
            wcmd = ln[:240]
    return wkind, wid, wcmd


def _infer_train_jobs_from_lines(work_part: str) -> list[dict]:
    """当 _META_PY 不可用或模拟模式未填 active 时，从 `pgrep -af` 命令行兜底提取 PID、`--run-id <ID>` 与 `--method`。"""
    out: list[dict] = []
    seen: set[str] = set()
    for line in work_part.splitlines():
        if "wave1_train" not in line and "dasm_osr" not in line:
            continue
        mr = re.search(r"--run-id(?:=|\s+)(\S+)", line)
        if not mr:
            continue
        jid = mr.group(1).strip("'\"")
        if not jid or jid in seen:
            continue
        seen.add(jid)
        mm = re.search(r"--method(?:=|\s+)(\S+)", line)
        mp = re.match(r"^\s*(\d+)\s+", line)
        item: dict = {"id": jid, "est": 0, "gpu": None}
        if mp:
            item["pid"] = int(mp.group(1))
        if mm:
            item["method"] = mm.group(1).strip("'\"")
        out.append(item)
    return out


def _infer_job_meta(jid: str) -> tuple[str, bool]:
    method = jid.split("-")[-1]
    if jid.endswith("-DA-ADB"):
        method = "DA-ADB"
    elif "-plus-" in jid:
        method = jid.split("-", 4)[-1].replace("-plus-", "+")
    elif jid.endswith("-NDOS-farthest"):
        method = "NDOS-farthest"
    elif jid.endswith("-NDOS-random"):
        method = "NDOS-random"
    pilot = method in ("ADB", "DA-ADB", "MOGB") and "-banking-75-40-" in jid
    return method, pilot


def parse(output: str, sampled_at: Optional[float] = None, tolerance_mib: int = 1024,
          source: str = Source.CONTAINER.value,
          proc_sampled_at: Optional[float] = None) -> ContainerSample:
    sampled_at = time.time() if sampled_at is None else sampled_at
    if BEGIN not in output or APPS not in output:
        return ContainerSample(False, sampled_at, error="nvidia-smi 输出不完整")
    body = output.split(BEGIN, 1)[1]
    gpu_part, rest = body.split(APPS, 1)
    work_part = ""
    work_state = ""
    shield_info = None
    meta_info: dict = {}
    if WORK in rest:
        apps_part, rest2 = rest.split(WORK, 1)
        if SHIELD in rest2:
            work_part, rest3 = rest2.split(SHIELD, 1)
            if META in rest3:
                shield_raw, rest4 = rest3.split(META, 1)
                meta_raw = rest4.split(END, 1)[0].strip()
                if meta_raw:
                    try:
                        meta_info = json.loads(meta_raw.splitlines()[0])
                    except Exception:
                        meta_info = {}
            else:
                shield_raw = rest3.split(END, 1)[0]
            shield_raw = shield_raw.strip()
            if shield_raw:
                try:
                    shield_info = json.loads(shield_raw.splitlines()[0])
                except Exception:
                    shield_info = None
        else:
            work_part = rest2.split(END, 1)[0]
        work_state = _parse_work(work_part)
    else:
        apps_part = rest.split(END, 1)[0]

    gpus: dict[str, GpuReading] = {}
    for row in csv.reader([l for l in gpu_part.strip().splitlines() if l.strip()]):
        if len(row) < 6:
            continue
        idx, uuid, name, total, free, used = (c.strip() for c in row[:6])
        gpus[uuid] = GpuReading(source=source, sampled_at=sampled_at, uuid=uuid, model=name,
                                total_mib=_int(total), free_mib=_int(free), used_mib=_int(used),
                                index=_int(idx), procs=0, procs_used_mib=0)
    if not gpus:
        return ContainerSample(False, sampled_at, error="未发现 GPU（实例可能未分配卡）")

    own_pids = set(meta_info.get("own_pids") or [])
    budget_lim = meta_info.get("budget_limit_gib")
    raw_active = list(meta_info.get("active") or [])
    seen_raw_ids = {str(it.get("id") or "") for it in raw_active}
    for fb in _infer_train_jobs_from_lines(work_part):
        if fb["id"] not in seen_raw_ids:
            raw_active.append(fb)
            seen_raw_ids.add(fb["id"])

    apps_lines = [l for l in apps_part.strip().splitlines() if l.strip()]
    apps_ok = not any(("Not Supported" in l or "Failed" in l or ("N/A" in l and "," not in l)) for l in apps_lines)
    app_rows_by_gpu: dict[str, list[tuple[Optional[int], Optional[int]]]] = {u: [] for u in gpus}
    for row in csv.reader(apps_lines):
        if len(row) < 3:
            continue
        uuid, pid, used = (c.strip() for c in row[:3])
        g = gpus.get(uuid)
        if g is None:
            continue
        u = _int(used)
        p_int = _int(pid)
        app_rows_by_gpu[uuid].append((p_int, u))
        if p_int is not None and p_int in own_pids:
            if u is not None:
                g.ours_used_mib += u
                g.procs_used_mib += u
            else:
                g.procs_trusted = False
        else:
            g.procs += 1
            if u is None:
                g.procs_trusted = False
            else:
                g.procs_used_mib += u

    in_flight: list[dict] = []
    running_methods: list[str] = []
    eff_proc_ts = (proc_sampled_at if proc_sampled_at is not None else sampled_at) if apps_ok else None
    for uuid, g in gpus.items():
        g.vram_sampled_at = sampled_at
        g.proc_sampled_at = eff_proc_ts
        if budget_lim is not None:
            g.budget_limit_gib = float(budget_lim)
        for item in raw_active:
            if item.get("gpu") in (None, uuid):
                jid = str(item.get("id") or "")
                m_name, is_pilot = (
                    (item["method"], bool(item.get("pilot", False)))
                    if item.get("method") else _infer_job_meta(jid)
                )
                est_b = int(item.get("est") or 0)
                j_pid = item.get("pid")
                g.active_jobs.append(ActiveAttempt(jid, m_name, is_pilot, est_b, pid=j_pid))
                in_flight.append({"id": jid, "method": m_name, "pilot": is_pilot, "estimate_bytes": est_b, "gpu_uuid": uuid, "pid": j_pid})
                if m_name and m_name not in running_methods:
                    running_methods.append(m_name)

        if not apps_ok:
            g.procs, g.procs_trusted = None, False
            g.note = "进程查询不受支持"
            continue
        if g.procs_trusted is None:
            hidden = (g.used_mib or 0) - (g.procs_used_mib or 0)
            g.procs_trusted = hidden <= tolerance_mib
            if not g.procs_trusted:
                g.note = f"已用 {g.used_mib} MiB，可见进程仅 {g.procs_used_mib} MiB，可能有不可见进程"

        if shield_info and (shield_info.get("uuid") in (None, uuid)):
            s_pids = {p for p in (shield_info.get("pid"), shield_info.get("host_pid")) if p is not None}
            s_held = int(shield_info.get("held_mib") or 0)
            matched_u = None
            for p_int, u in app_rows_by_gpu[uuid]:
                if p_int is not None and p_int in s_pids and u is not None:
                    matched_u = u
                    break
            if matched_u is None and s_held > 0:
                for _p_int, u in app_rows_by_gpu[uuid]:
                    if u is not None and abs(u - s_held) <= 1024:
                        matched_u = u
                        break
            if matched_u is not None:
                g.shield_mib = matched_u
                if g.procs is not None and g.procs > 0:
                    g.procs -= 1
            elif s_held == 0:
                g.shield_mib = 0

    wkind = str(meta_info.get("worker_kind") or "")
    wid = meta_info.get("worker_id")
    wcmd = str(meta_info.get("worker_cmdline") or "")
    wcmds = [str(x) for x in (meta_info.get("worker_cmdlines") or []) if x]
    wpids = list(meta_info.get("worker_pids") or [])
    tpids = list(meta_info.get("train_pids") or [])
    if not tpids and in_flight:
        tpids = [int(it["pid"]) for it in in_flight if isinstance(it.get("pid"), int)]
    if not wcmds and work_part.strip():
        for ln in work_part.splitlines():
            s_ln = ln.strip()
            if s_ln and any(k in s_ln for k in ("wave1_shard", "wave1_queue", "run-training-", "run-mogb-race", "race.py")):
                wcmds.append(s_ln[:240])
    if not wkind:
        lwk, lwid, lwcmd = _infer_worker_from_lines(work_part)
        wkind = wkind or lwk
        wid = wid or lwid
        wcmd = wcmd or lwcmd

    worker_alive = bool(wpids) or (wkind != "") or (work_state in ("队列等待中", "训练运行中"))
    log_halt = meta_info.get("log_halt_reason")
    log_halt_rid = meta_info.get("log_halt_run_id")
    explicit_halt = meta_info.get("queue_halt_reason")
    halt_reason = explicit_halt or log_halt
    if "queue_dispatching" in meta_info and meta_info["queue_dispatching"] is not None:
        q_disp: Optional[bool] = bool(meta_info["queue_dispatching"])
    elif worker_alive:
        q_disp = False if halt_reason else True
    else:
        q_disp = False

    wlog = meta_info.get("worker_log")
    if not wlog and wkind == "shard" and wid == "B":
        wlog = "/tmp/ndos-shard-b-adb.log"

    if tpids and work_state != "训练运行中":
        work_state = "训练运行中"
    elif worker_alive and not tpids and work_state == "无队列":
        work_state = "队列等待中"

    return ContainerSample(
        True,
        sampled_at,
        gpus=list(gpus.values()),
        visible_uuids=list(gpus),
        work_state=work_state,
        code_hashes=dict(meta_info.get("hashes") or {}),
        worker_kind=wkind,
        worker_id=str(wid) if wid else None,
        worker_alive=worker_alive,
        worker_pids=wpids,
        worker_cmdline=wcmd,
        worker_cmdlines=wcmds,
        worker_log=str(wlog) if wlog else None,
        handoff_log_exists=bool(meta_info.get("handoff_log_exists", False)),
        train_pids=tpids,
        running_methods=running_methods,
        in_flight_jobs=in_flight,
        queue_dispatching=q_disp,
        queue_halt_reason=str(halt_reason) if halt_reason else None,
        log_halt_reason=str(log_halt) if log_halt else None,
        log_halt_run_id=str(log_halt_rid) if log_halt_rid else None,
        disk_failed_non_oom=list(meta_info.get("disk_failed_non_oom") or []),
        worker_started_at=meta_info.get("worker_started_at"),
        checkout_exists=meta_info.get("checkout_exists"),
        checkout_restored=meta_info.get("checkout_restored"),
        checkout_idle=meta_info.get("checkout_idle"),
        vram_sampled_at=sampled_at,
        proc_sampled_at=eff_proc_ts,
        handoff_episodes=list(meta_info.get("handoff_episodes") or []),
    )


def render(gpus: list[dict], apps: list[tuple], work_lines: list[str] | None = None,
           shield_info: dict | None = None, meta_info: dict | None = None) -> str:
    """模拟模式：根据卡与进程生成与真实 nvidia-smi 相同格式的输出。"""
    lines = [BEGIN]
    proc_sum: dict[str, int] = {}
    for uuid, _pid, used in apps:
        if isinstance(used, int):
            proc_sum[uuid] = proc_sum.get(uuid, 0) + used
    for g in gpus:
        if "used" in g and g["used"] is not None:
            used_mib = g["used"]
        else:
            p_sum = proc_sum.get(g["uuid"], 0)
            used_mib = min(max(0, g["total"] - g["free"]), p_sum) if (g.get("total") is not None and g.get("free") is not None) else p_sum
        lines.append(f"{g['index']}, {g['uuid']}, {g['model']}, {g['total']}, {g['free']}, {used_mib}")
    lines.append(APPS)
    for uuid, pid, used in apps:
        lines.append(f"{uuid}, {pid}, {used}")
    if work_lines is not None or shield_info is not None or meta_info is not None:
        lines.append(WORK)
        lines.extend(work_lines or [])
        lines.append(SHIELD)
        if shield_info is not None:
            lines.append(json.dumps(shield_info))
        if meta_info is not None:
            lines.append(META)
            lines.append(json.dumps(meta_info))
    lines.append(f"{END} 0")
    return "\n".join(lines)
