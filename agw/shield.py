"""限时柔性显存护航（Graduated VRAM Shield v3）+ 0 显存交接观察进程（Handoff Observer）。

架构（v3）：
1. 观察进程（`/tmp/agw_shield_daemon.py`，纯 Python 标准库，**完全不初始化 CUDA，训练期保证 0 MiB 显存占用**）：
   - 开启 `handoff_observer=True`（如分片 A MOGB）时以 0.5s 频率常驻观察 `/proc` 与 `nvidia-smi`：
     - 训练运行期间只观察、不占显存；
     - 检测到上一场 `wave1_train` 退出后，立即读取实测空闲与下一候选门槛（如 44,342 MiB）：
       * 若已满足准入（实测空闲 ≥ 门槛），护航**不抢占**，让现有训练 worker 优先派发；
       * 若尚未满足准入（或曾满足但在派发前跌破门槛），拉起独立 CUDA 占位子进程沿用现有护航策略；
     - 护航达到门槛释放后，占位子进程彻底退出（0 MiB CUDA 上下文残留），并立即重新读取 `nvidia-smi` 按真实空闲判断；
     - 持续将连续交接的同一条时间线原子写入 `/tmp/agw-handoff-timeline.jsonl`（上场退出、退出前后空闲、护航持有/释放/复核、
       首次达标、下场启动、首次 GPU 占用、是否 OOM）。
2. CUDA 占位子进程（`/tmp/agw_shield_holder.py`）：
   - 仅在确实需要锁显存时由观察进程按需拉起；
   - 优先通过 `ctypes` 调用 `libcudart.so`（`cudaMalloc` / `cudaFree`）按 `chunk_mib` 分块伸缩，保留 `headroom_mib` 缓冲、
     低于 `min_headroom_mib` 时主动退让；收到释放信号或观察进程退出时立刻退出归还全部显存。
"""
from __future__ import annotations

import base64
import json
import re
import shlex
import zlib

DAEMON_PATH = "/tmp/agw_shield_daemon.py"
HOLDER_PATH = "/tmp/agw_shield_holder.py"
STATE_PATH = "/tmp/agw-shield.json"
HOLDER_STATE_PATH = "/tmp/agw-shield-holder.json"
CFG_PATH = "/tmp/agw-shield.cfg"
LEASE_PATH = "/tmp/agw-shield.lease"
STOP_PATH = "/tmp/agw-shield.stop"
RELEASE_PATH = "/tmp/agw-shield.release"
COOLDOWN_PATH = "/tmp/agw-shield.cooldown"
TIMELINE_PATH = "/tmp/agw-handoff-timeline.jsonl"
DAEMON_VER = 3

HOLDER_SOURCE = r'''import csv, ctypes, ctypes.util, glob, json, os, re, signal, subprocess, sys, time

HSTATE,CFG,STOP,REL="/tmp/agw-shield-holder.json","/tmp/agw-shield.cfg","/tmp/agw-shield.stop","/tmp/agw-shield.release"
cfg=json.loads(sys.argv[1])
parent_pid=int(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2].isdecimal() else None

def load_cfg(cur):
    try:
        if os.path.isfile(CFG):
            nc=json.load(open(CFG))
            if isinstance(nc,dict): cur.update(nc)
    except Exception: pass
    return [int(cur[k]) for k in ("headroom_mib","min_headroom_mib","chunk_mib","max_hold_mib","max_ext_procs")]

stop_flag=False
def _on_term(sig,frm):
    global stop_flag
    stop_flag=True
signal.signal(signal.SIGTERM,_on_term)
signal.signal(signal.SIGINT,_on_term)

cudart=None
torch_mod=None
cands=[ctypes.util.find_library("cudart"),"libcudart.so","libcudart.so.12","libcudart.so.11.0"]
for pat in ("/usr/local/cuda*/lib64/libcudart.so*","/usr/lib/*/libcudart.so*","/opt/conda/**/libcudart.so*"):
    cands.extend(sorted(glob.glob(pat,recursive=True))[:3])
for libp in [x for x in cands if x]:
    try:
        lib=ctypes.CDLL(libp)
        lib.cudaMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]
        lib.cudaFree.argtypes=[ctypes.c_void_p]
        if lib.cudaSetDevice(0)==0:
            cudart=lib; break
    except Exception: continue
if cudart is None:
    import torch as torch_mod
    if not torch_mod.cuda.is_available(): sys.exit(1)

my_pid=os.getpid()
my_host_pid=None
try:
    mhp=re.search(r"\((\d+),\s*#threads:",open("/proc/self/sched",errors="ignore").readline())
    if mhp: my_host_pid=int(mhp.group(1))
except Exception: pass
my_pids={p for p in (my_pid,my_host_pid) if p is not None}
chunks=[]

def alloc_chunk(mib):
    if cudart is not None:
        ptr=ctypes.c_void_p()
        if cudart.cudaMalloc(ctypes.byref(ptr),ctypes.c_size_t(mib*1048576))!=0 or not ptr.value:
            raise RuntimeError("cudaMalloc")
        return ptr
    return torch_mod.empty((mib,1024,1024),dtype=torch_mod.uint8,device="cuda:0")

def free_chunk(item):
    if cudart is not None:
        try: cudart.cudaFree(item)
        except Exception: pass
    else:
        del item
        try: torch_mod.cuda.empty_cache()
        except Exception: pass

def smi_rows(*args):
    out=subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True,timeout=10)
    return [[c.strip() for c in r] for r in csv.reader(out.splitlines()) if r]

def write_hstate(uuid,held,gpu_u):
    tmp=HSTATE+".tmp"
    with open(tmp,"w") as f:
        json.dump({"pid":my_pid,"host_pid":my_host_pid,"uuid":uuid,"held_mib":held,"gpu_used_mib":gpu_u,"updated_at":time.time()},f)
    os.replace(tmp,HSTATE)

def cleanup():
    while chunks:
        ptr,_=chunks.pop()
        free_chunk(ptr)
    try: os.unlink(HSTATE)
    except OSError: pass

try:
    while not stop_flag:
        if os.path.exists(STOP) or os.path.exists(REL): break
        if parent_pid is not None and not os.path.exists(f"/proc/{parent_pid}"): break
        if subprocess.call(["pgrep","-f","[w]ave1_train|[d]asm_osr"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0: break
        headroom,min_headroom,chunk_mib,max_hold_mib,max_ext=load_cfg(cfg)
        g_rows=smi_rows("--query-gpu=index,uuid,memory.free")
        if not g_rows: break
        _,uuid,free_s=g_rows[0][:3]
        raw_free=int(free_s)
        a_rows=smi_rows("--query-compute-apps=gpu_uuid,pid,used_memory")
        our_used=0; ext_procs=0
        for r in a_rows:
            if len(r)<3 or r[0]!=uuid: continue
            p=int(r[1]); u=int(r[2]) if r[2].isdecimal() else 0
            if p in my_pids: our_used+=u
            else: ext_procs+=1
        while chunks and raw_free<min_headroom:
            ptr,cm=chunks.pop(); free_chunk(ptr); raw_free+=cm
        if ext_procs<=max_ext:
            while (raw_free-headroom>=chunk_mib) and (sum(m for _,m in chunks)+chunk_mib<=max_hold_mib):
                try:
                    chunks.append((alloc_chunk(chunk_mib),chunk_mib))
                    raw_free-=chunk_mib
                except Exception: break
        write_hstate(uuid,sum(m for _,m in chunks),our_used)
        time.sleep(0.8)
finally:
    cleanup()
'''

DAEMON_SOURCE = r'''import csv, fcntl, glob, json, os, re, signal, subprocess, sys, time

STATE,HSTATE,CFG,LEASE,STOP,REL,CD,LOCK,TL=(
    "/tmp/agw-shield.json","/tmp/agw-shield-holder.json","/tmp/agw-shield.cfg",
    "/tmp/agw-shield.lease","/tmp/agw-shield.stop","/tmp/agw-shield.release",
    "/tmp/agw-shield.cooldown","/tmp/agw-shield.lock","/tmp/agw-handoff-timeline.jsonl"
)
HOLDER="/tmp/agw_shield_holder.py"
VER=3
OOM_RE=re.compile(r"out of memory|cuda.*memory|cublas_status_alloc_failed|oom",re.I)
cfg=json.loads(sys.argv[1])

def load_cfg(cur):
    try:
        if os.path.isfile(CFG):
            nc=json.load(open(CFG))
            if isinstance(nc,dict): cur.update(nc)
    except Exception: pass
    need=int(cur.get("need_mib") or 26624)
    next_need=int(cur.get("next_need_mib") or need)
    return {
        "need_mib":need,"next_need_mib":next_need,
        "trigger_free_mib":int(cur.get("trigger_free_mib") or 16384),
        "headroom_mib":int(cur.get("headroom_mib") or 4096),
        "min_headroom_mib":int(cur.get("min_headroom_mib") or 3072),
        "chunk_mib":int(cur.get("chunk_mib") or 2048),
        "max_hold_mib":int(cur.get("max_hold_mib") or 65536),
        "max_hold_s":int(cur.get("max_hold_s") or 1800),
        "lease_ttl_s":int(cur.get("lease_ttl_s") or 180),
        "cooldown_s":int(cur.get("cooldown_s") or 900),
        "max_ext_procs":int(cur.get("max_ext_procs") or 20),
        "abort_below_mib":int(cur.get("abort_below_mib") or 12288),
        "handoff_observer":bool(cur.get("handoff_observer",False)),
        "observe_only":bool(cur.get("observe_only",False)),
        "watch_interval_s":max(0.25,float(cur.get("watch_interval_s") or (0.5 if cur.get("handoff_observer") else 2.0))),
        "worker_priority_grace_s":float(cur.get("worker_priority_grace_s") or 10.0),
        "next_candidate_run_id":str(cur.get("next_candidate_run_id") or ""),
        "shard":str(cur.get("shard") or ""),
    }

lf=open(LOCK,"w")
try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
except OSError: sys.exit(0)

c0=load_cfg(cfg)
if (not c0["handoff_observer"]) and os.path.exists(CD):
    try:
        if time.time()<float(open(CD).read().strip() or "0"): sys.exit(0)
    except Exception: pass

try: os.unlink(STOP)
except OSError: pass

my_pid=os.getpid()
stop_flag=False
def _on_term(sig,frm):
    global stop_flag
    stop_flag=True
signal.signal(signal.SIGTERM,_on_term)
signal.signal(signal.SIGINT,_on_term)

def hpid(p):
    try:
        m=re.search(r"\((\d+),\s*#threads:",open(f"/proc/{p}/sched",errors="ignore").readline())
        return int(m.group(1)) if m else None
    except Exception: return None

def av(a,k):
    for i,x in enumerate(a):
        if x==k and i+1<len(a): return a[i+1]
        if x.startswith(k+"="): return x.split("=",1)[1]
    return None

def scan_trains():
    out={}
    for p in os.listdir("/proc"):
        if not p.isdecimal(): continue
        try:
            a=[x.decode("utf-8","ignore") for x in open(f"/proc/{p}/cmdline","rb").read().split(b"\x00") if x]
            if not a: continue
            ts=next((x for x in a if x.endswith(("/wave1_train.py","wave1_train.py","/dasm_osr.py","dasm_osr.py"))),None)
            if ts is None:
                ts=next((x for x in a if ("wave1_train.py" in x or "dasm_osr.py" in x) and "import runpy" not in x and "os.listdir" not in x),None)
            if not ts: continue
            pi=int(p)
            rid=av(a,"--run-id") or f"pid-{pi}"
            pg=int(open(f"/proc/{p}/stat",errors="ignore").read().rsplit(")",1)[1].split()[2])
            out[rid]={"run_id":rid,"pid":pi,"host_pid":hpid(p),"pgid":pg}
        except Exception: continue
    return out

def pg_pids(pgids):
    if not pgids: return set()
    res=set()
    for p in os.listdir("/proc"):
        if not p.isdecimal(): continue
        try:
            pi=int(p)
            pg=int(open(f"/proc/{p}/stat",errors="ignore").read().rsplit(")",1)[1].split()[2])
            if pg in pgids:
                res.add(pi)
                hp=hpid(p)
                if hp is not None: res.add(hp)
        except Exception: continue
    return res

def smi_snap():
    g_out=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,memory.used","--format=csv,noheader,nounits"],text=True,timeout=10)
    g_rows=[[c.strip() for c in r] for r in csv.reader(g_out.splitlines()) if r]
    if not g_rows: return None,None,None,[]
    _,uuid,free_s,used_s=g_rows[0][:4]
    a_out=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True,timeout=10)
    a_rows=[]
    for r in csv.reader(a_out.splitlines()):
        if len(r)<3 or r[0].strip()!=uuid: continue
        try: a_rows.append((int(r[1].strip()),int(r[2].strip()) if r[2].strip().isdecimal() else 0))
        except Exception: pass
    return uuid,int(free_s),int(used_s),a_rows

def check_oom_for(rid):
    if not rid or rid.startswith("pid-"): return False,None
    for pat in (f"/tmp/ndos-p2-newcard/runs/failed/{rid}-try*/failure.json",):
        fps=sorted(glob.glob(pat))
        if fps:
            try:
                fj=json.load(open(fps[-1]))
                rsn=str(fj.get("reason") or "")
                if fj.get("oom") or OOM_RE.search(rsn): return True,rsn[:120]
            except Exception: pass
    for lg in ("/tmp/ndos-shard-a-handoff.log","/tmp/ndos-da-adb-resume.log"):
        if os.path.isfile(lg):
            try:
                for ln in reversed(open(lg,encoding="utf-8",errors="replace").read().splitlines()[-120:]):
                    if f"failed {rid}" in ln and OOM_RE.search(ln): return True,ln.strip()[:120]
            except Exception: pass
    return False,None

def load_episodes():
    eps=[]
    if os.path.isfile(TL):
        for ln in open(TL,encoding="utf-8",errors="replace").read().splitlines():
            if not ln.strip(): continue
            try:
                obj=json.loads(ln)
                if isinstance(obj,dict) and obj.get("episode_id"): eps.append(obj)
            except Exception: pass
    return eps[-25:]

def save_episodes(eps):
    tmp=TL+".tmp"
    with open(tmp,"w",encoding="utf-8") as f:
        for e in eps[-25:]:
            f.write(json.dumps(e,ensure_ascii=False,separators=(",",":"))+"\n")
    os.replace(tmp,TL)

def read_hstate():
    try:
        if os.path.isfile(HSTATE): return json.load(open(HSTATE))
    except Exception: pass
    return None

def write_state(uuid,h_info,c,observing):
    tmp=STATE+".tmp"
    payload={
        "ver":VER,"observer_pid":my_pid,
        "pid":h_info.get("pid") if h_info else None,
        "host_pid":h_info.get("host_pid") if h_info else None,
        "uuid":uuid,"held_mib":int(h_info.get("held_mib") or 0) if h_info else 0,
        "observing":bool(observing),"max_hold_s":c["max_hold_s"],"need_mib":c["next_need_mib"],
        "updated_at":time.time(),
    }
    with open(tmp,"w") as f: json.dump(payload,f)
    os.replace(tmp,STATE)

holder_proc=None
holder_started_at=0.0
holder_peak_mib=0

def holder_alive():
    return holder_proc is not None and holder_proc.poll() is None

def stop_holder(set_cd=False,cd_s=60):
    global holder_proc,holder_started_at,holder_peak_mib
    if holder_proc is not None:
        try:
            if holder_proc.poll() is None:
                holder_proc.terminate()
                try: holder_proc.wait(timeout=2.5)
                except Exception:
                    holder_proc.kill()
                    try: holder_proc.wait(timeout=1.0)
                    except Exception: pass
        except Exception: pass
    holder_proc=None; holder_started_at=0.0; holder_peak_mib=0
    try: os.unlink(HSTATE)
    except OSError: pass
    if set_cd:
        try: open(CD,"w").write(str(time.time()+cd_s))
        except Exception: pass

def start_holder(c):
    global holder_proc,holder_started_at,holder_peak_mib
    if holder_alive() or not os.path.isfile(HOLDER): return False
    try: os.unlink(REL)
    except OSError: pass
    hcfg=json.dumps({k:c[k] for k in ("headroom_mib","min_headroom_mib","chunk_mib","max_hold_mib","max_ext_procs")},separators=(",",":"))
    holder_proc=subprocess.Popen([sys.executable,HOLDER,hcfg,str(my_pid)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    holder_started_at=time.time(); holder_peak_mib=0
    return True

def in_cooldown():
    if os.path.exists(CD):
        try: return time.time()<float(open(CD).read().strip() or "0")
        except Exception: return False
    return False

episodes=load_episodes()
active_ep=episodes[-1] if (episodes and not episodes[-1].get("closed")) else None
prev_trains={}
last_free_while_train=None
last_ext_used_at_spawn=None
last_uuid=None
start_ts=time.time()

def push_ev(ep,etype,**kw):
    ev={"ts":round(time.time(),3),"type":etype}
    ev.update(kw)
    ep.setdefault("events",[]).append(ev)
    ep["events"]=ep["events"][-60:]

try:
    open(LEASE,"w").write(str(start_ts))
    while not stop_flag:
        c=load_cfg(cfg)
        now=time.time()
        if os.path.exists(STOP): break
        try: lease_age=now-os.path.getmtime(LEASE)
        except OSError: lease_age=999999
        if lease_age>c["lease_ttl_s"]: break

        trains=scan_trains()
        uuid,raw_free,raw_used,a_rows=smi_snap()
        if uuid is None:
            stop_holder(False)
            if not c["handoff_observer"]: break
            time.sleep(c["watch_interval_s"]); continue
        last_uuid=uuid

        h_info=read_hstate() if holder_alive() else None
        h_pids={p for p in ((h_info.get("pid") if h_info else None),(h_info.get("host_pid") if h_info else None)) if p is not None}
        t_pgs={t["pgid"] for t in trains.values() if t.get("pgid")}
        t_pids=pg_pids(t_pgs)
        for t in trains.values():
            if t.get("pid"): t_pids.add(t["pid"])
            if t.get("host_pid"): t_pids.add(t["host_pid"])

        holder_gpu=0; train_gpu=0; ext_procs=0; ext_used=0
        for pid_i,u_mib in a_rows:
            if pid_i in h_pids: holder_gpu+=u_mib
            elif pid_i in t_pids: train_gpu+=u_mib
            else: ext_procs+=1; ext_used+=u_mib

        h_held=int(h_info.get("held_mib") or 0) if h_info else 0
        h_eff=max(holder_gpu,h_held) if holder_alive() else 0
        if holder_alive() and h_eff>holder_peak_mib: holder_peak_mib=h_eff
        eff_free=raw_free+h_eff
        target_need=c["next_need_mib"] if c["handoff_observer"] else c["need_mib"]
        dirty=False

        # 1) 检测到训练退出事件（prev_trains -> 变空或某场退出）
        exited_ids=[rid for rid in prev_trains if rid not in trains]
        if exited_ids and c["handoff_observer"]:
            # 若上一条仍在跟踪的新场次刚退出，检查是否 OOM/早退
            if active_ep and active_ep.get("next_run_id") in exited_ids:
                oom_ok,oom_msg=check_oom_for(active_ep["next_run_id"])
                if oom_ok:
                    active_ep["oom_detected"]=True; active_ep["oom_at"]=round(now,3); active_ep["oom_detail"]=oom_msg
                    push_ev(active_ep,"oom",run_id=active_ep["next_run_id"],detail=oom_msg,free_mib=raw_free)
                elif active_ep.get("next_first_gpu_at") is None and active_ep.get("next_spawn_at") and (now-float(active_ep["next_spawn_at"])<90):
                    active_ep["next_failed_early"]=True
                    push_ev(active_ep,"next_early_exit",run_id=active_ep["next_run_id"],free_mib=raw_free)
                active_ep["closed"]=True; dirty=True
            if not trains:
                ex_rid=exited_ids[0]; ex_info=prev_trains[ex_rid]
                # 退出瞬间确保无护航占卡，并按实测空闲判断
                if holder_alive(): stop_holder(False); _,raw_free,raw_used,a_rows=smi_snap()
                ep={
                    "episode_id":f"ep-{int(now*1000)}-{ex_rid}",
                    "shard":c["shard"] or "A","gpu_uuid":uuid,
                    "prev_run_id":ex_rid,"prev_pid":ex_info.get("pid"),
                    "prev_exit_at":round(now,3),
                    "free_before_exit_mib":last_free_while_train,
                    "free_after_exit_mib":raw_free,
                    "need_mib":target_need,
                    "next_candidate_run_id":c["next_candidate_run_id"] or None,
                    "shield_peak_mib":0,"shield_released_mib":0,"post_release_free_mib":None,
                    "shield_cycles":[],
                    "first_reached_need_at":round(now,3) if raw_free>=target_need else None,
                    "dropped_below_need_before_spawn_at":None,
                    "min_free_before_spawn_mib":raw_free,
                    "next_run_id":None,"next_pid":None,"next_spawn_at":None,"free_at_next_spawn_mib":None,
                    "next_first_gpu_at":None,"next_first_gpu_mib":None,"free_at_first_gpu_mib":None,
                    "min_free_during_cold_start_mib":None,"cold_start_ext_jump_mib":0,
                    "oom_detected":False,"oom_at":None,"oom_detail":None,"next_failed_early":False,
                    "closed":False,"events":[],
                }
                push_ev(ep,"prev_exit",run_id=ex_rid,free_before_mib=last_free_while_train,free_after_mib=raw_free,need_mib=target_need)
                if raw_free>=target_need:
                    push_ev(ep,"reached_need",free_mib=raw_free,need_mib=target_need,source="post_exit")
                episodes.append(ep); active_ep=ep; dirty=True

        # 2) 训练运行期：只观察，绝不占显存！
        if trains:
            if holder_alive():
                rel_m=h_eff; stop_holder(False)
                if active_ep and active_ep.get("next_spawn_at") is None:
                    active_ep["shield_released_mib"]=max(int(active_ep.get("shield_released_mib") or 0),rel_m)
                    push_ev(active_ep,"shield_release",released_mib=rel_m,reason="train_started")
                    dirty=True
            last_free_while_train=raw_free
            if not c["handoff_observer"]: break
            # 检测新训练启动与首次 GPU 占用
            new_ids=[rid for rid in trains if rid not in prev_trains]
            if active_ep and active_ep.get("next_spawn_at") is None and new_ids:
                nrid=new_ids[0]; ninfo=trains[nrid]
                active_ep["next_run_id"]=nrid; active_ep["next_pid"]=ninfo.get("pid")
                active_ep["next_spawn_at"]=round(now,3); active_ep["free_at_next_spawn_mib"]=raw_free
                active_ep["min_free_during_cold_start_mib"]=raw_free
                last_ext_used_at_spawn=ext_used
                push_ev(active_ep,"next_spawn",run_id=nrid,pid=ninfo.get("pid"),free_mib=raw_free,ext_used_mib=ext_used)
                dirty=True
            if active_ep and active_ep.get("next_spawn_at") is not None and active_ep.get("next_first_gpu_at") is None:
                cur_min=active_ep.get("min_free_during_cold_start_mib")
                if cur_min is None or raw_free<cur_min:
                    active_ep["min_free_during_cold_start_mib"]=raw_free; dirty=True
                if last_ext_used_at_spawn is not None:
                    ej=max(0,ext_used-last_ext_used_at_spawn)
                    if ej>int(active_ep.get("cold_start_ext_jump_mib") or 0):
                        active_ep["cold_start_ext_jump_mib"]=ej; dirty=True
                if train_gpu>0:
                    active_ep["next_first_gpu_at"]=round(now,3)
                    active_ep["next_first_gpu_mib"]=train_gpu
                    active_ep["free_at_first_gpu_mib"]=raw_free
                    push_ev(active_ep,"next_first_gpu",run_id=active_ep.get("next_run_id"),gpu_mib=train_gpu,free_mib=raw_free)
                    dirty=True
        else:
            # 3) 当前无训练：按准入与护航策略处理
            if active_ep and active_ep.get("next_spawn_at") is None:
                if active_ep.get("min_free_before_spawn_mib") is None or raw_free<int(active_ep["min_free_before_spawn_mib"]):
                    active_ep["min_free_before_spawn_mib"]=raw_free
            if holder_alive():
                if active_ep and active_ep.get("next_spawn_at") is None and h_eff>int(active_ep.get("shield_peak_mib") or 0):
                    active_ep["shield_peak_mib"]=h_eff; dirty=True
                rel_reason=None
                if os.path.exists(REL): rel_reason="controller_release"
                elif eff_free>=target_need: rel_reason="reached_need"
                elif now-holder_started_at>c["max_hold_s"]: rel_reason="timeout"
                elif ext_procs>c["max_ext_procs"]+1 or eff_free<c["abort_below_mib"]: rel_reason="abort"
                elif c["observe_only"]: rel_reason="observe_only"
                if rel_reason:
                    rel_m=h_eff; peak_m=holder_peak_mib
                    stop_holder(set_cd=(rel_reason=="timeout"),cd_s=c["cooldown_s"])
                    try: os.unlink(REL)
                    except OSError: pass
                    # 释放后立即重读 nvidia-smi，按真实空闲判断！
                    _,re_free,_,_=smi_snap()
                    if active_ep and active_ep.get("next_spawn_at") is None:
                        active_ep["shield_peak_mib"]=max(int(active_ep.get("shield_peak_mib") or 0),peak_m)
                        active_ep["shield_released_mib"]=max(int(active_ep.get("shield_released_mib") or 0),rel_m)
                        active_ep["post_release_free_mib"]=re_free
                        active_ep.setdefault("shield_cycles",[]).append({
                            "peak_mib":peak_m,"released_mib":rel_m,"post_release_free_mib":re_free,"reason":rel_reason,"at":round(now,3)
                        })
                        push_ev(active_ep,"shield_release",released_mib=rel_m,post_release_free_mib=re_free,reason=rel_reason)
                        if re_free is not None and re_free>=target_need and active_ep.get("first_reached_need_at") is None:
                            active_ep["first_reached_need_at"]=round(now,3)
                            push_ev(active_ep,"reached_need",free_mib=re_free,need_mib=target_need,source="post_release")
                        dirty=True
                    if not c["handoff_observer"]: break
            else:
                # 若控制器已通过 release_holder_command 清理了占位子进程，记录释放后实测空闲并清理 REL 标记
                if os.path.exists(REL):
                    try: os.unlink(REL)
                    except OSError: pass
                    if active_ep and active_ep.get("next_spawn_at") is None:
                        active_ep["post_release_free_mib"]=raw_free
                        if raw_free>=target_need and active_ep.get("first_reached_need_at") is None:
                            active_ep["first_reached_need_at"]=round(now,3)
                            push_ev(active_ep,"reached_need",free_mib=raw_free,need_mib=target_need,source="post_release")
                        dirty=True
                # 无 holder 时：若已满足准入则让现有 worker 优先派发，护航绝不抢占！
                elif raw_free>=target_need:
                    if active_ep and active_ep.get("next_spawn_at") is None and active_ep.get("first_reached_need_at") is None:
                        active_ep["first_reached_need_at"]=round(now,3)
                        push_ev(active_ep,"reached_need",free_mib=raw_free,need_mib=target_need,source="direct")
                        dirty=True
                    if not c["handoff_observer"]: break
                else:
                    if active_ep and active_ep.get("next_spawn_at") is None:
                        if active_ep.get("first_reached_need_at") is not None and active_ep.get("dropped_below_need_before_spawn_at") is None:
                            active_ep["dropped_below_need_before_spawn_at"]=round(now,3)
                            push_ev(active_ep,"dropped_below_need",free_mib=raw_free,need_mib=target_need)
                            dirty=True
                    if (not c["observe_only"]) and (not os.path.exists(REL)) and (not in_cooldown()):
                        if raw_free>=c["trigger_free_mib"] and ext_procs<=c["max_ext_procs"]:
                            if start_holder(c) and active_ep and active_ep.get("next_spawn_at") is None:
                                push_ev(active_ep,"shield_start",free_mib=raw_free,need_mib=target_need)
                                dirty=True

        if dirty and c["handoff_observer"]:
            save_episodes(episodes)
        prev_trains=trains
        write_state(last_uuid,read_hstate() if holder_alive() else None,c,c["handoff_observer"])
        time.sleep(c["watch_interval_s"])
finally:
    stop_holder(False)
    try: os.unlink(STATE)
    except OSError: pass
'''


def _pack(src: str) -> str:
    slim = "\n".join(
        re.sub(r"^ +", lambda m: " " * (len(m.group(0)) // 4), ln)
        for ln in src.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    )
    return base64.b64encode(zlib.compress(slim.encode("utf-8"), 9)).decode("ascii")


def start_or_touch_command(params: dict) -> str:
    d_b64 = _pack(DAEMON_SOURCE)
    h_b64 = _pack(HOLDER_SOURCE)
    cfg_json = json.dumps(params, separators=(",", ":"))
    return (
        f"date +%s > {LEASE_PATH}; "
        f"printf '%s' {shlex.quote(cfg_json)} > {CFG_PATH}.tmp && mv -f {CFG_PATH}.tmp {CFG_PATH}; "
        f"if pgrep -f '[a]gw_shield_daemon\\.py' >/dev/null 2>&1 && test -f {STATE_PATH} && ! grep -q '\"ver\":[ ]*{DAEMON_VER}' {STATE_PATH} 2>/dev/null; then "
        f"touch {STOP_PATH}; pkill -TERM -f '[a]gw_shield_(daemon|holder)\\.py' 2>/dev/null || true; "
        f"for i in 1 2 3 4 5; do pgrep -f '[a]gw_shield_(daemon|holder)\\.py' >/dev/null 2>&1 || break; sleep 0.5; done; "
        f"rm -f {STATE_PATH} {HOLDER_STATE_PATH} {COOLDOWN_PATH}; fi; "
        f"if ! pgrep -f '[a]gw_shield_daemon\\.py' >/dev/null 2>&1; then "
        f"python3 -c \"import base64,zlib;open('{DAEMON_PATH}','wb').write(zlib.decompress(base64.b64decode('{d_b64}')));open('{HOLDER_PATH}','wb').write(zlib.decompress(base64.b64decode('{h_b64}')))\"; "
        f"rm -f {STOP_PATH} {RELEASE_PATH}; "
        f"nohup setsid python3 {DAEMON_PATH} {shlex.quote(cfg_json)} >/tmp/agw-shield.log 2>&1 < /dev/null & "
        f"spid=$!; sleep 1.0; "
        f"if kill -0 $spid 2>/dev/null || pgrep -f '[a]gw_shield_daemon\\.py' >/dev/null 2>&1; then "
        f"echo __SHIELD_STARTED__; "
        f"else echo __SHIELD_FAILED__; tail -n 5 /tmp/agw-shield.log 2>/dev/null || true; fi; "
        f"else echo __SHIELD_TOUCHED__; fi"
    )


def release_holder_command() -> str:
    """仅释放 CUDA 占位子进程，保留 0 显存观察进程持续记录下场启动与首次 GPU 占用。"""
    return (
        f"touch {RELEASE_PATH}; "
        f"pkill -TERM -f '[a]gw_shield_holder\\.py' 2>/dev/null || true; "
        f"for i in 1 2 3 4 5; do pgrep -f '[a]gw_shield_holder\\.py' >/dev/null 2>&1 || break; sleep 0.4; done; "
        f"rm -f {HOLDER_STATE_PATH}; echo __SHIELD_STOPPED__"
    )


def stop_command() -> str:
    return (
        f"touch {STOP_PATH}; "
        f"pkill -TERM -f '[a]gw_shield_(daemon|holder)\\.py' 2>/dev/null || true; "
        f"for i in 1 2 3 4 5; do pgrep -f '[a]gw_shield_(daemon|holder)\\.py' >/dev/null 2>&1 || break; sleep 0.5; done; "
        f"rm -f {STATE_PATH} {HOLDER_STATE_PATH} {RELEASE_PATH}; echo __SHIELD_STOPPED__"
    )
