"""Physical baselines and failure-timing analysis (added 12 Dec 2026 after feedback on the first draft).

Reads results/raw/perturbation/main (signals) and results/raw/states (states, from scripts/replay_states.py).

1. Physical baselines, computed from the observation the agent saw (zero cost, no learning):
     boundary   max(|theta| / 12 deg, |x| / 2.4)   closeness to CartPole's termination limits
     abs_theta  |theta|
     abs_omega  |theta_dot|
   These three were fixed before looking at any result.
2. Three metrics for every signal, H = 50 steps:
     standard     AUROC over all steps (as in Table 2): positive = within 50 steps of a failure
     within-episode  AUROC inside each failed episode only: its last 50 steps vs its earlier steps.
                  A signal that is simply higher in episodes that will fail scores 0.5 here; it measures
                  whether the signal knows *when* the failure is coming. Episodes of 50 steps or fewer
                  have no earlier steps and are skipped. Caution: any quantity that grows with time scores
                  well here (elapsed steps t scores 1.0), so this metric mixes timing with drift over time.
     time-matched  AUROC in which positive and negative steps are compared only at the same step t
                  (strata = exact t, over all episodes of the condition, failed or truncated). Elapsed
                  steps score exactly 0.5, so drift over time is removed. Added 12 Dec 2026 after feedback.
   Per seed: standard = mean over perturbed conditions; within-episode = mean over failed episodes in
   perturbed conditions. Mean over 10 seeds with 95% percentile bootstrap CI (10,000 resamples).
3. Figure: one QR-DQN failing episode with the spread, the QR-DQN action gap and the boundary signal.
   Chosen by a fixed rule: the first failed episode (lowest seed, then lowest episode number) at pole
   half-length 0.75 m that lasted at least 150 steps.

Usage: python scripts/analyse_states.py
Outputs: results/tables/table4_physical_timing.md, physical_timing_per_seed.csv, physical_timing_tests.md,
         figures/fig3_auroc_with_boundary.pdf/.png, figures/fig4_example_episode.pdf/.png
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_perturbation import ALL, KINDS, auroc  # noqa: E402  (same AUROC function as Table 2)

THETA_MAX = 12 * 2 * np.pi / 360  # Gymnasium CartPole termination angle (rad)
X_MAX = 2.4                        # Gymnasium CartPole termination position (m)
H = 50
N_BOOT = 10000

# (agent, signal) -> row label. Physical signals are computed on each agent's own episodes.
ROWS = [
    ("qrdqn", "elapsed", "Reference: elapsed steps t"),
    ("qrdqn", "spread_sd", "QR-DQN quantile spread"),
    ("qrdqn", "gap", "QR-DQN action gap (large = warning)"),
    ("qrdqn", "boundary", "Physical: distance to boundary"),
    ("qrdqn", "abs_theta", "Physical: |pole angle|"),
    ("qrdqn", "abs_omega", "Physical: |angular velocity|"),
    ("dqn", "elapsed", "Reference: elapsed steps t"),
    ("dqn", "ensemble_sd", "DQN 10-seed ensemble"),
    ("dqn", "gap", "DQN action gap (large = warning)"),
    ("dqn", "boundary", "Physical: distance to boundary"),
    ("dqn", "abs_theta", "Physical: |pole angle|"),
    ("dqn", "abs_omega", "Physical: |angular velocity|"),
]
TESTS = [  # (agent, signal A, signal B): difference A - B per seed
    ("qrdqn", "spread_sd", "boundary"),
    ("qrdqn", "spread_sd", "gap"),
    ("dqn", "ensemble_sd", "boundary"),
    ("dqn", "ensemble_sd", "gap"),
]
METRICS = [(0, "standard"), (1, "within-episode"), (2, "time-matched")]


def auroc_time_matched(score, label, t):
    """AUROC counting only pairs (positive, negative) observed at the same step t (pooled Mann-Whitney)."""
    label = label.astype(bool)
    num = den = 0.0
    for k in np.unique(t):
        m = t == k
        y, s = label[m], score[m]
        n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0:
            continue
        _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
        ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
        num += ranks[y].sum() - n1 * (n1 + 1) / 2.0
        den += n1 * n0
    return float(num / den) if den > 0 else np.nan


def ci(values):
    rng = np.random.default_rng(0)  # fixed per call: same data, same interval
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = rng.choice(v, (N_BOOT, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(t):
    return "n/a" if np.isnan(t[0]) else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def load(cfg, algo, seed):
    d = dict(np.load(ROOT / cfg["out_folder"] / "main" / f"{algo}_seed{seed}.npz"))
    s = np.load(ROOT / "results" / "raw" / "states" / f"{algo}_seed{seed}.npz")
    for k in ["cond", "episode", "t", "ep_len", "failed"]:
        if not np.array_equal(d[k], s[k]):
            sys.exit(f"{algo} seed {seed}: states do not match the main run ({k}). Rerun replay_states.py.")
    seen = s["seen"]
    d["gap"] = -d["neg_gap"]
    d["boundary"] = np.maximum(np.abs(seen[:, 2]) / THETA_MAX, np.abs(seen[:, 0]) / X_MAX)
    d["abs_theta"] = np.abs(seen[:, 2])
    d["abs_omega"] = np.abs(seen[:, 3])
    d["elapsed"] = d["t"].astype(float)
    return d


def per_seed_metrics(d, sig, perturbed):
    y = (d["failed"].astype(bool) & ((d["ep_len"] - d["t"]) <= H))
    std, within, tm = [], [], []
    for ci_ in perturbed:
        m = d["cond"] == ci_
        std.append(auroc(d[sig][m], y[m]))
        tm.append(auroc_time_matched(d[sig][m], y[m], d["t"][m]))
        for ep in np.unique(d["episode"][m & (d["failed"] == 1)]):
            e = m & (d["episode"] == ep)
            within.append(auroc(d[sig][e], y[e]))
    def mean(v):
        v = np.array(v, float)
        return np.nanmean(v) if np.any(~np.isnan(v)) else np.nan
    return mean(std), mean(within), mean(tm), int(np.sum(~np.isnan(np.array(within, float))))


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "perturbation.yml", encoding="utf-8"))
    tables, figs = ROOT / "results" / "tables", ROOT / "figures"
    data = {(a, s): load(cfg, a, s) for a in ["qrdqn", "dqn"] for s in cfg["seeds"]}
    names = [str(x) for x in data[("qrdqn", cfg["seeds"][0])]["cond_names"]]
    perturbed = [i for i, n in enumerate(names) if not n.startswith("nominal")]

    res = {}  # (algo, sig) -> {seed: (std, within, n_episodes)}
    for algo, sig, _ in ROWS:
        res[(algo, sig)] = {s: per_seed_metrics(data[(algo, s)], sig, perturbed) for s in cfg["seeds"]}

    with open(tables / "physical_timing_per_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "signal", "seed", "auroc_standard", "auroc_within_episode", "auroc_time_matched",
                    "failed_episodes_used"])
        for (algo, sig), v in res.items():
            for s, (a, b, c, n) in v.items():
                w.writerow([algo, sig, s] + ["" if np.isnan(x) else f"{x:.4f}" for x in (a, b, c)] + [n])

    with open(tables / "table4_physical_timing.md", "w", encoding="utf-8") as f:
        f.write("AUROC over the seven perturbed conditions, H = 50, mean over 10 seeds [95% bootstrap CI]. "
                "Standard: all steps (as Table 2). Within-episode: inside failed episodes only, last 50 steps vs "
                "earlier steps (drift over time also scores here: elapsed steps = 1.0). Time-matched: positive and "
                "negative steps compared only at the same step t (elapsed steps = 0.5). Physical signals use the "
                "observation the agent saw.\n\n")
        f.write("| Agent | Signal | Standard AUROC | Within-episode AUROC | Time-matched AUROC | Failed episodes used |"
                "\n|---|---|---|---|---|---|\n")
        for algo, sig, label in ROWS:
            v = res[(algo, sig)]
            n = sum(x[3] for x in v.values())
            f.write(f"| {'QR-DQN' if algo == 'qrdqn' else 'DQN'} | {label} | {fmt(ci([x[0] for x in v.values()]))} | "
                    f"{fmt(ci([x[1] for x in v.values()]))} | {fmt(ci([x[2] for x in v.values()]))} | {n} |\n")

    with open(tables / "physical_timing_tests.md", "w", encoding="utf-8") as f:
        f.write("# Paired differences (A minus B), per seed, mean over 10 seeds [95% bootstrap CI]\n\n")
        for algo, a, b in TESTS:
            for k, name in METRICS:
                diff = [res[(algo, a)][s][k] - res[(algo, b)][s][k] for s in cfg["seeds"]]
                d = ci(diff)
                verdict = "A higher" if d[1] > 0 else "B higher" if d[2] < 0 else "no clear difference"
                f.write(f"- {algo}, {name}: {a} - {b} = {fmt(d)} -> {verdict}\n")

    # ---------------- Figure 3 with the physical baseline: standard AUROC per condition
    y_of = {k: (d["failed"].astype(bool) & ((d["ep_len"] - d["t"]) <= H)) for k, d in data.items()}
    lines = [("qrdqn", "spread_sd"), ("dqn", "ensemble_sd"), ("dqn", "neg_gap"), ("dqn", "gap"), ("qrdqn", "boundary")]
    style = {**{k: (v[0], v[1], v[2]) for k, v in ALL.items()},
             ("qrdqn", "boundary"): ("Distance to boundary (QR-DQN episodes)", "#2a9d8f", "-")}
    kinds = [str(x) for x in data[("qrdqn", cfg["seeds"][0])]["cond_kind"]]
    levels = [float(x) for x in data[("qrdqn", cfg["seeds"][0])]["cond_level"]]
    present = [k for k in KINDS if k in kinds]
    fig, axes = plt.subplots(1, len(present), figsize=(7.2, 3.1), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], present):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        x = np.array([levels[i] for i in idx], dtype=float)
        span = (x.max() - x.min()) if len(x) > 1 else (abs(x[0]) or 1.0)
        for j, (algo, sig) in enumerate(lines):
            label, col, ls = style[(algo, sig)]
            st = []
            for i in idx:
                v = []
                for s in cfg["seeds"]:
                    d = data[(algo, s)]
                    m = d["cond"] == i
                    v.append(auroc(d[sig][m], y_of[(algo, s)][m]))
                st.append(ci(v))
            mm = np.array([q[0] for q in st])
            err = np.array([[q[0] - q[1] for q in st], [q[2] - q[0] for q in st]])
            ax.errorbar(x + (j - 2) * 0.015 * span, mm, yerr=err, color=col, ls=ls, marker="o", ms=3, lw=1.2,
                        capsize=2, label=label)
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_xlabel(KINDS[kind])
        ax.set_ylim(0.0, 1.0)
        if len(x) == 1:
            ax.set_xticks(x)
            ax.set_xlim(x[0] * 0.5, x[0] * 1.5)
    axes[0][0].set_ylabel(f"AUROC (H = {H})")
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(figs / f"fig3_auroc_with_boundary.{ext}", dpi=300)
    plt.close(fig)

    # ---------------- example episode
    pole = [i for i, n in enumerate(names) if n.startswith("pole_length") and abs(float(n.split("=")[1]) - 0.75) < 1e-9]
    pick = None
    for s in cfg["seeds"]:
        d = data[("qrdqn", s)]
        for ci_ in pole:
            for ep in np.unique(d["episode"][(d["cond"] == ci_) & (d["failed"] == 1) & (d["ep_len"] >= 150)]):
                pick = (s, ci_, int(ep))
                break
            if pick:
                break
        if pick:
            break
    if pick is None:
        print("No QR-DQN failed episode of >= 150 steps at pole length 0.75; figure skipped.")
    else:
        s, ci_, ep = pick
        d = data[("qrdqn", s)]
        m = (d["cond"] == ci_) & (d["episode"] == ep)
        t, T = d["t"][m], int(d["ep_len"][m][0])
        panels = [("spread_sd", "Quantile spread", "#1b6ca8"), ("gap", "Action gap", "#555555"),
                  ("boundary", "Distance to\nboundary", "#2a9d8f")]
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.2), sharex=True)
        for ax, (sig, lab, col) in zip(axes, panels):
            ax.axvspan(T - H, T, color="0.88", lw=0)
            ax.plot(t, d[sig][m], color=col, lw=1)
            ax.axvline(T - 1, color="k", lw=0.8)
            ax.set_ylabel(lab, fontsize=8)
            ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("Step", fontsize=8)
        axes[0].set_title(f"QR-DQN seed {s}, pole half-length 0.75 m, episode {ep}", fontsize=8)
        fig.tight_layout()
        for ext in ["pdf", "png"]:
            fig.savefig(figs / f"fig4_example_episode.{ext}", dpi=300)
        plt.close(fig)
        print(f"Example episode: QR-DQN seed {s}, episode {ep}, {T} steps")
    print("Wrote results/tables/table4_physical_timing.md, physical_timing_tests.md and figures/fig4_example_episode")


if __name__ == "__main__":
    main()
