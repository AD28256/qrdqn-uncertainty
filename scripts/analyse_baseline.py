"""Make Table 1 and Figure 1 from the saved baseline runs.

Usage (from the repository root, inside the rlcw environment):
    python scripts/analyse_baseline.py

Reads   results/raw/baseline/<algo>_seed<k>/**/evaluations.npz   (written by RL Zoo during training)
Writes  results/tables/table1_baseline.md, table1_baseline.csv, baseline_per_seed.csv
        figures/fig1_learning_curves.pdf (+ .png)
        configs/resolved_<algo>_CartPole-v1.yml (RL Zoo's full hyperparameters, copied from one run)
"""
import argparse
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"qrdqn": "QR-DQN", "dqn": "DQN"}
COLOURS = {"qrdqn": "#1b6ca8", "dqn": "#d1495b"}


def load_runs(cfg):
    base = ROOT / cfg["log_folder"]
    runs = {}
    for algo in cfg["algos"]:
        for seed in cfg["seeds"]:
            files = sorted((base / f"{algo}_seed{seed}").glob("**/evaluations.npz"))
            if not files:
                print(f"missing: {algo} seed {seed}")
                continue
            d = np.load(files[-1])
            runs[(algo, seed)] = {"t": d["timesteps"], "returns": d["results"].mean(axis=1),
                                  "final_episodes": d["results"][-1]}
            resolved = files[-1].parent / cfg["env"] / "config.yml"
            target = ROOT / "configs" / f"resolved_{algo}_{cfg['env']}.yml"
            if resolved.exists() and not target.exists():
                shutil.copy(resolved, target)
    return runs


def reference_policies(env_id, episodes=100):
    """Random policy and the hand-written rule from Lecture 5 (push right if theta + 0.5*omega > 0)."""
    import gymnasium as gym

    out = {}
    rules = {
        "Random policy": None,
        "Hand-written rule (Lecture 5)": lambda o: int(o[2] + 0.5 * o[3] > 0),
    }
    for name, rule in rules.items():
        env = gym.make(env_id)
        env.action_space.seed(0)
        scores = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=1000 + ep)
            total, done = 0.0, False
            while not done:
                a = env.action_space.sample() if rule is None else rule(obs)
                obs, r, term, trunc, _ = env.step(a)
                total += r
                done = term or trunc
            scores.append(total)
        out[name] = np.array(scores)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yml")
    parser.add_argument("--skip-reference", action="store_true", help="for testing without gymnasium")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    runs = load_runs(cfg)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    # per-seed table
    with open(ROOT / "results/tables/baseline_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algo", "seed", "final_mean_return", "final_std_return", "episodes"])
        for (algo, seed), r in sorted(runs.items()):
            e = r["final_episodes"]
            w.writerow([algo, seed, f"{e.mean():.2f}", f"{e.std():.2f}", len(e)])

    # Table 1
    rows = []
    for algo in cfg["algos"]:
        finals = np.array([runs[(algo, s)]["returns"][-1] for s in cfg["seeds"] if (algo, s) in runs])
        if len(finals) == 0:
            continue
        ref = cfg["reference"][algo]
        rows.append([NAMES[algo], len(finals), f"{finals.mean():.1f} ± {finals.std(ddof=1) if len(finals) > 1 else 0:.1f}",
                     f"{np.median(finals):.1f}", f"{finals.min():.1f}–{finals.max():.1f}",
                     f"{(finals >= 500).sum()}/{len(finals)}", f"{ref['mean']:.1f} ± {ref['std']:.1f}"])
    refs = {} if args.skip_reference else reference_policies(cfg["env"])
    for name, s in refs.items():
        rows.append([name, "–", f"{s.mean():.1f} ± {s.std(ddof=1):.1f}", f"{np.median(s):.1f}",
                     f"{s.min():.0f}–{s.max():.0f}", f"{(s >= 500).sum()}/{len(s)} episodes", "–"])
    header = ["Method", "Seeds", "Final return (mean ± SD over seeds)", "Median", "Range",
              "Seeds at 500", "RL Zoo reference"]
    with open(ROOT / "results/tables/table1_baseline.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    with open(ROOT / "results/tables/table1_baseline.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    print(open(ROOT / "results/tables/table1_baseline.md", encoding="utf-8").read())

    # Figure 1: learning curves, median and interquartile band over seeds
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for algo in cfg["algos"]:
        curves = [runs[(algo, s)] for s in cfg["seeds"] if (algo, s) in runs]
        if not curves:
            continue
        n = min(len(c["t"]) for c in curves)
        t = curves[0]["t"][:n] / 1000
        y = np.stack([c["returns"][:n] for c in curves])
        ax.plot(t, np.median(y, axis=0), color=COLOURS[algo], lw=1.6,
                label=f"{NAMES[algo]} (median, n={len(curves)})")
        ax.fill_between(t, np.percentile(y, 25, axis=0), np.percentile(y, 75, axis=0),
                        color=COLOURS[algo], alpha=0.2, lw=0)
    if "Random policy" in refs:
        ax.axhline(refs["Random policy"].mean(), color="grey", ls=":", lw=1, label="Random policy")
    ax.axhline(500, color="black", ls="--", lw=0.8, label="Maximum / RL Zoo reference")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Evaluation return")
    ax.set_ylim(0, 520)
    ax.legend(fontsize=6, loc="lower right", frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/fig1_learning_curves.{ext}", dpi=300)
    print("Saved figures/fig1_learning_curves.pdf")


if __name__ == "__main__":
    main()
