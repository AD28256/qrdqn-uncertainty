"""LunarLander: exploratory analyses added after the pre-registered results (not pre-registered).

Usage (repository root): python scripts/lunar_exploratory.py
Reads only files written by earlier scripts:
  results/tables/lunar_auroc_per_seed.csv      (scripts/lunar_analyse.py)
  results/tables/physical_timing_per_seed.csv  (scripts/analyse_states.py, CartPole)
  results/raw/lunar/baseline/run_log.csv       (scripts/run_baseline.py)
Writes results/tables/lunar_exploratory.md with
  1. QR-DQN spread minus speed (time-matched AUROC, H = 20, 50, 100), paired by seed
  2. H3 with the two environments resampled independently (instead of pairing seeds by index)
  3. training time per run and in total, from the run log
All intervals: 95% percentile bootstrap over seeds, 10,000 resamples, generator seed 0.
"""
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
N = 10000


def per_seed(rows, signal, agent="qrdqn", horizon=None):
    sel = [r for r in rows if r["agent"] == agent and r["signal"] == signal
           and (horizon is None or r["horizon"] == str(horizon))]
    sel.sort(key=lambda r: int(r["seed"]))
    return np.array([float(r["auroc_time_matched"]) for r in sel])


def paired(d):
    rng = np.random.default_rng(0)
    m = rng.choice(d, (N, len(d))).mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def independent(a, b):
    rng = np.random.default_rng(0)
    ma = rng.choice(a, (N, len(a))).mean(1)
    mb = rng.choice(b, (N, len(b))).mean(1)
    d = ma - mb
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def main():
    lunar = list(csv.DictReader(open(TAB / "lunar_auroc_per_seed.csv", encoding="utf-8")))
    cart = list(csv.DictReader(open(TAB / "physical_timing_per_seed.csv", encoding="utf-8")))
    out = ["# LunarLander exploratory analyses (not pre-registered)\n",
           "Time-matched AUROC; mean over 10 seeds [95% bootstrap CI].\n",
           "## 1. QR-DQN quantile spread minus speed (paired by seed)\n"]
    for h in [20, 50, 100]:
        d = per_seed(lunar, "spread_sd", horizon=h) - per_seed(lunar, "speed", horizon=h)
        out.append(f"- H = {h}: {fmt(paired(d))}")

    lun = per_seed(lunar, "spread_sd", horizon=50) - per_seed(lunar, "impact", horizon=50)
    cp = per_seed(cart, "spread_sd") - per_seed(cart, "boundary")
    out += ["\n## 2. H3 with the environments resampled independently\n",
            f"- LunarLander spread - impact risk: {fmt(paired(lun))}",
            f"- CartPole spread - boundary distance: {fmt(paired(cp))}",
            f"- Difference, resampled independently: {fmt(independent(lun, cp))}",
            f"- Difference, seeds paired by index (pre-registered H3): {fmt(paired(lun - cp))}"]

    log = list(csv.DictReader(open(ROOT / "results" / "raw" / "lunar" / "baseline" / "run_log.csv", encoding="utf-8")))
    out.append("\n## 3. LunarLander training time (from results/raw/lunar/baseline/run_log.csv)\n")
    starts, ends = [], []
    for algo in ["qrdqn", "dqn"]:
        mins = [float(r["minutes"]) for r in log if r["algo"] == algo and r["status"] == "ok"]
        out.append(f"- {algo}: {len(mins)} runs, {min(mins):.1f}-{max(mins):.1f} min each, "
                   f"median {np.median(mins):.1f} min, sum {sum(mins):.0f} min")
    for r in log:
        end = datetime.fromisoformat(r["finished_at"])
        ends.append(end)
        starts.append(end - timedelta(minutes=float(r["minutes"])))
    out.append(f"- first run started {min(starts):%Y-%m-%d %H:%M:%S}; last run finished {max(ends):%Y-%m-%d %H:%M:%S}; "
               f"wall time {(max(ends) - min(starts)).total_seconds() / 3600:.1f} h")
    (TAB / "lunar_exploratory.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
