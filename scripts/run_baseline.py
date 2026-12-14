"""Train QR-DQN and DQN for every seed in a config (CartPole: configs/baseline.yml; LunarLander: configs/lunar_baseline.yml).

Usage (from the repository root, inside the rlcw environment):
    python scripts/run_baseline.py
    python scripts/run_baseline.py --dry-run      # print the commands only
    python scripts/run_baseline.py --config configs/lunar_baseline.yml

Each run gets its own folder results/raw/baseline/<algo>_seed<k>/ so parallel runs never collide.
Finished runs are recorded in results/raw/baseline/run_log.csv and skipped if you rerun the script,
so it is safe to stop (Ctrl+C) and start again.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCK = threading.Lock()


def system_info():
    info = {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    for name in ["stable_baselines3", "sb3_contrib", "rl_zoo3", "gymnasium", "torch", "numpy"]:
        try:
            info[name] = __import__(name).__version__
        except Exception as exc:  # noqa: BLE001
            info[name] = f"unavailable ({exc})"
    return info


def done_runs(log_path):
    if not log_path.exists():
        return set()
    with open(log_path, newline="") as f:
        return {(r["algo"], int(r["seed"])) for r in csv.DictReader(f) if r["status"] == "ok"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    out = ROOT / cfg["log_folder"]
    (out / "stdout").mkdir(parents=True, exist_ok=True)
    log_path = out / "run_log.csv"

    with open(out / "system_info.json", "w", encoding="utf-8") as f:
        json.dump(system_info(), f, indent=2)

    finished = done_runs(log_path)
    jobs = [(a, s) for a in cfg["algos"] for s in cfg["seeds"] if (a, s) not in finished]
    print(f"{len(finished)} runs already finished, {len(jobs)} to go, {cfg['n_jobs']} in parallel.")

    def command(algo, seed):
        return [
            sys.executable, "-m", "rl_zoo3.train",
            "--algo", algo, "--env", cfg["env"], "--seed", str(seed),
            "-f", str(Path(cfg["log_folder"]) / f"{algo}_seed{seed}"),
            "--eval-freq", str(cfg["eval_freq"]), "--eval-episodes", str(cfg["eval_episodes"]),
            "--device", cfg["device"],
        ]

    if args.dry_run:
        for a, s in jobs:
            print(" ".join(command(a, s)))
        return

    def run(job):
        algo, seed = job
        env = os.environ.copy()
        threads = str(cfg.get("threads_per_run", 1))  # CartPole: 1 thread per run (default)
        env["OMP_NUM_THREADS"] = threads  # so parallel runs do not fight over the CPU
        env["MKL_NUM_THREADS"] = threads
        start = time.time()
        print(f"[{datetime.now():%H:%M:%S}] start {algo} seed {seed}", flush=True)
        with open(out / "stdout" / f"{algo}_seed{seed}.txt", "w", encoding="utf-8") as log:
            rc = subprocess.run(command(algo, seed), cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - start) / 60
        status = "ok" if rc == 0 else f"failed (code {rc})"
        print(f"[{datetime.now():%H:%M:%S}] {status}: {algo} seed {seed} in {minutes:.1f} min", flush=True)
        with LOCK:
            new = not log_path.exists()
            with open(log_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["experiment_id", "algo", "seed", "status", "minutes", "finished_at"])
                w.writerow([cfg["experiment_id"], algo, seed, status, f"{minutes:.2f}",
                            datetime.now().isoformat(timespec="seconds")])

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=cfg["n_jobs"]) as pool:
        list(pool.map(run, jobs))
    print(f"All done in {(time.time() - t0) / 60:.1f} min. Next: python scripts/analyse_baseline.py")


if __name__ == "__main__":
    main()
