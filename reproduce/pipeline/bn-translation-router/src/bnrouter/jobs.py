from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .config import REPO_ROOT, SLURM_SCRIPT, THESIS_ROOT


def submit_backtranslation(run_dir: Path, *, batch_size: int = 8, max_new_tokens: int = 512,
                           dry_run: bool = False) -> str | None:
    run_dir = Path(run_dir)
    input_csv = run_dir / "input.csv"
    if not input_csv.exists():
        raise FileNotFoundError(input_csv)
    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "THESIS_ROOT": str(THESIS_ROOT),
        "BT_INPUT": str(input_csv),
        "BT_OUTPUT": str(run_dir / "backtranslation.jsonl"),
        "BT_BATCH": str(batch_size),
        "BT_MAXNEW": str(max_new_tokens),
    }
    logs = REPO_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    command = ["sbatch", "--parsable", "--job-name", f"bt_{run_dir.name}",
               "--output", str(logs / f"{run_dir.name}_%j.out"), str(SLURM_SCRIPT)]
    if dry_run:
        print("DRY RUN:", " ".join(command))
        return None
    job_id = subprocess.check_output(command, env=env, text=True).strip().split(";")[0]
    record = {"job_id": job_id, "run": run_dir.name, "input": str(input_csv),
              "batch_size": batch_size, "max_new_tokens": max_new_tokens,
              "submitted_utc": datetime.now(timezone.utc).isoformat()}
    with (run_dir / "submission.json").open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    return job_id


def job_state(job_id: str) -> str:
    queued = subprocess.run(["squeue", "-j", job_id, "-h", "-o", "%T"], capture_output=True, text=True)
    if queued.stdout.strip():
        return queued.stdout.strip()
    done = subprocess.run(["sacct", "-j", job_id, "-X", "-n", "-o", "State"], capture_output=True, text=True)
    return done.stdout.strip() or "UNKNOWN"


def submit_resample(run_dir: Path, *, samples: int = 5, batch_size: int = 16, dry_run: bool = False) -> str | None:
    run_dir = Path(run_dir)
    if not (run_dir / "input.csv").exists():
        raise FileNotFoundError(run_dir / "input.csv")
    env = {**os.environ, "REPO_ROOT": str(REPO_ROOT), "THESIS_ROOT": str(THESIS_ROOT),
           "RS_INPUT": str(run_dir / "input.csv"), "RS_OUTPUT": str(run_dir / "samples.jsonl"),
           "RS_SAMPLES": str(samples), "RS_BATCH": str(batch_size)}
    logs = REPO_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    script = REPO_ROOT / "slurm" / "resample.sh"
    command = ["sbatch", "--parsable", "--job-name", f"rs_{run_dir.name}",
               "--output", str(logs / f"{run_dir.name}_%j.out"), str(script)]
    if dry_run:
        print("DRY RUN:", " ".join(command))
        return None
    job_id = subprocess.check_output(command, env=env, text=True).strip().split(";")[0]
    with (run_dir / "submission.json").open("w", encoding="utf-8") as stream:
        json.dump({"job_id": job_id, "script": "resample.sh", "samples": samples, "batch_size": batch_size,
                   "submitted_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
    return job_id
