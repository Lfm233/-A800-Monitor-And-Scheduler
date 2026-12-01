"""从本机 ndos-revision 仓库导出 244 场队列顺序与非外部方法预估显存清单（JSON，不含个人信息）。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


def export_manifest(repo_root: Path, out_path: Path):
    sys.modules.setdefault("fcntl", types.SimpleNamespace())
    q_path = repo_root / "scripts" / "wave1_queue.py"
    spec = importlib.util.spec_from_file_location("wave1_queue", q_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs, peaks = mod.jobs_and_peaks(repo_root)
    items = []
    for j in jobs:
        est = mod.estimate(j, peaks)
        items.append(
            {
                "id": j.id,
                "priority": j.priority,
                "stage": j.stage,
                "dataset": j.dataset,
                "ratio": j.ratio,
                "seed": j.seed,
                "method": j.method,
                "pilot": j.pilot,
                "estimate_bytes": est,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"total": len(items), "jobs": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=r"D:\ai-oov实验\ndos-revision")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "state" / "wave1_manifest.json"))
    args = ap.parse_args()
    n = export_manifest(Path(args.repo), Path(args.out))
    print(f"已导出 {n} 场任务清单 -> {args.out}")


if __name__ == "__main__":
    main()
