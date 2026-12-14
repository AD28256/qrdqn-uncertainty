"""LunarLander extension: reproduction table, failure rates, AUROC of every signal and the pre-registered tests.

Usage (repository root): python scripts/lunar_analyse.py
Reads results/raw/lunar/baseline (training logs) and results/raw/lunar/test/main (per-step logs).
Writes results/tables/lunar_*.md/.csv and figures/lunar_*.pdf/.png.

Analysis fixed in PREREGISTRATION_lunarlander.md:
  label      step t positive if the episode failed (crash penalty) and T - t <= H (H = 50; 20 and 100 as checks)
  primary    time-matched AUROC: positive and negative steps compared only at the same step t
  per seed   mean over shifted conditions; 95% percentile bootstrap CI over 10 seeds (10,000 resamples)
  H1         QR-DQN: spread minus impact risk (time-matched), CI above 0
  H2         QR-DQN: spread minus its own action gap (time-matched), CI above 0
  H3         (LunarLander spread - impact risk) minus (CartPole spread - boundary distance), paired by seed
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
CFG = yaml.safe_load(open(ROOT / "configs" / "lunar_test.yml", encoding="utf-8"))
BCFG = yaml.safe_load(open(ROOT / "configs" / "lunar_baseline.yml", encoding="utf-8"))
A = CFG["analysis"]
SEEDS = CFG["seeds"]
TAB, FIG = ROOT / "results" / "tables", ROOT / "figures"
NAMES = {"qrdqn": "QR-DQN", "dqn": "DQN"}

# (agent, signal, label); every signal oriented so that larger = nearer failure
ROWS = [
    ("qrdqn", "elapsed", "Elapsed steps t (reference)"),
    ("qrdqn", "spread_sd", "QR-DQN quantile spread"),
    ("qrdqn", "gap", "QR-DQN action gap (large = warning)"),
    ("qrdqn", "impact", "Physical: impact risk (primary)"),
    ("qrdqn", "tilt", "Physical: |tilt|"),
    ("qrdqn", "speed", "Physical: speed"),
    ("dqn", "elapsed", "Elapsed steps t (reference)"),
    ("dqn", "ensemble_sd", "DQN 10-seed ensemble"),
    ("dqn", "gap", "DQN action gap (large = warning)"),
    ("dqn", "impact", "Physical: impact risk (primary)"),
    ("dqn", "tilt", "Physical: |tilt|"),
    ("dqn", "speed", "Physical: speed"),
]
FAM_LABEL = {"gravity": "Gravity (m/s²)", "wind_power": "Wind power", "turbulence_power": "Turbulence power",
             "obs_noise": "Observation noise SD"}


# ---------------------------------------------------------------- statistics
def ci(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(0)  # fixed per call: same data, same interval
    m = rng.choice(v, (A["bootstrap"], len(v))).mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(t, d=2):
    return "n/a" if np.isnan(t[0]) else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def _ranks(s):
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inv]


def auroc(score, label):
    label = label.astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = _ranks(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_time_matched(score, label, t):
    label = label.astype(bool)
    num = den = 0.0
    for k in np.unique(t):
        m = t == k
        y = label[m]
        n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = _ranks(score[m])
        num += r[y].sum() - n1 * (n1 + 1) / 2.0
        den += n1 * n0
    return float(num / den) if den > 0 else np.nan


def nanmean(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)) if np.any(~np.isnan(v)) else np.nan


# ---------------------------------------------------------------- data
def load(algo, seed):
    f = ROOT / CFG["out_folder"] / "main" / f"{algo}_seed{seed}.npz"
    if not f.exists():
        sys.exit(f"{f} missing: run python scripts/lunar_test.py --stage main first")
    d = dict(np.load(f))
    seen = d["seen"]
    d["elapsed"] = d["t"].astype(float)
    d["impact"] = np.maximum(0.0, -seen[:, 3]) / np.maximum(seen[:, 1], A["impact_floor"])
    d["tilt"] = np.abs(seen[:, 4])
    d["speed"] = np.hypot(seen[:, 2], seen[:, 3])
    # step-level outcome of each step's episode
    key = d["ep_cond"].astype(np.int64) * 100000 + d["ep_episode"]
    lookup = dict(zip(key.tolist(), range(len(key))))
    idx = np.array([lookup[c * 100000 + e] for c, e in zip(d["cond"].tolist(), d["episode"].tolist())])
    d["failed_step"] = d["ep_failed"][idx].astype(bool)
    d["len_step"] = d["ep_length"][idx]
    return d


def labels(d, h):
    return d["failed_step"] & ((d["len_step"] - d["t"]) <= h)


def per_seed(data, algo, sig, h, shifted):
    std, tm = [], []
    for s in SEEDS:
        d = data[(algo, s)]
        y = labels(d, h)
        a1, a2 = [], []
        for c in shifted:
            m = d["cond"] == c
            a1.append(auroc(d[sig][m], y[m]))
            a2.append(auroc_time_matched(d[sig][m], y[m], d["t"][m]))
        std.append(nanmean(a1))
        tm.append(nanmean(a2))
    return np.array(std), np.array(tm)


# ---------------------------------------------------------------- reproduction
def reproduction(data):
    rows = []
    curves = {}
    for algo in ["qrdqn", "dqn"]:
        last, best, final_ret, final_all, best_ret, best_all, n500 = [], [], [], [], [], [], []
        curves[algo] = []
        for s in SEEDS:
            ev = sorted((ROOT / BCFG["log_folder"] / f"{algo}_seed{s}").glob("**/evaluations.npz"))
            if ev:
                e = np.load(ev[-1])
                means = e["results"].mean(1)
                curves[algo].append((e["timesteps"], means))
                last.append(means[-1])
                best.append(means.max())
            d = data[(algo, s)]
            nom = d["ep_cond"] == 0
            final_ret.append(float(d["ep_ret"][nom].mean()))
            final_all.append(int(d["ep_failed"][nom].sum() == 0))
            if "best_ret" in d:
                best_ret.append(float(d["best_ret"].mean()))
                best_all.append(int(d["best_failed"].sum() == 0))
        ref = BCFG["reference"][algo]
        rows.append([NAMES[algo], f"{np.mean(last):.1f} ± {np.std(last):.1f}" if last else "n/a",
                     f"{np.mean(best):.1f} ± {np.std(best):.1f}" if best else "n/a",
                     f"{np.mean(final_ret):.1f} ± {np.std(final_ret):.1f}", f"{sum(final_all)}/{len(final_all)}",
                     f"{np.mean(best_ret):.1f} ± {np.std(best_ret):.1f}" if best_ret else "n/a",
                     f"{sum(best_all)}/{len(best_all)}" if best_all else "n/a",
                     f"{ref['mean']:.0f} ± {ref['std']:.0f}"])
    head = ["Method", "Last evaluation (10 ep.)", "Best evaluation", "Final model, nominal return (20 ep.)",
            "Final models with no crash", "best_model.zip, nominal return", "best models with no crash",
            "Reference (SB3-Contrib)"]
    with open(TAB / "lunar_table_reproduction.md", "w", encoding="utf-8") as f:
        f.write("LunarLander-v3 reproduction, mean ± SD over 10 seeds. Evaluations are RL Zoo's, during training; "
                "nominal returns are on the unmodified environment, reset seeds 10000-10019.\n\n")
        f.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
    # learning curves
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for algo, col in [("qrdqn", "#1b6ca8"), ("dqn", "#d1495b")]:
        if not curves[algo]:
            continue
        n = min(len(c[0]) for c in curves[algo])
        x = curves[algo][0][0][:n] / 1000
        y = np.array([c[1][:n] for c in curves[algo]])
        ax.plot(x, np.median(y, 0), color=col, label=f"{NAMES[algo]} (median, n={len(y)})")
        ax.fill_between(x, np.percentile(y, 25, 0), np.percentile(y, 75, 0), color=col, alpha=0.2, lw=0)
    ax.axhline(200, color="grey", ls="--", lw=0.8, label="Solved (200)")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Evaluation return")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"lunar_fig_learning_curves.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    data = {(a, s): load(a, s) for a in ["qrdqn", "dqn"] for s in SEEDS}
    d0 = data[("qrdqn", SEEDS[0])]
    fams = [str(x) for x in d0["cond_family"]]
    levels = [float(x) for x in d0["cond_level"]]
    shifted = [i for i, f in enumerate(fams) if f != "nominal"]
    names = ["nominal"] + [f"{fams[i]}={levels[i]:g}" for i in shifted]

    reproduction(data)

    # failure rates
    with open(TAB / "lunar_failure_rates.md", "w", encoding="utf-8") as f:
        f.write("Failure (crash) rate per condition, mean over 10 seeds [95% bootstrap CI]; landed and timed-out "
                "episodes are not failures.\n\n| Condition | QR-DQN | DQN |\n|---|---|---|\n")
        for i, n in enumerate(names):
            cells = []
            for a in ["qrdqn", "dqn"]:
                cells.append(fmt(ci([data[(a, s)]["ep_failed"][data[(a, s)]["ep_cond"] == i].mean() for s in SEEDS])))
            f.write(f"| {n} | {cells[0]} | {cells[1]} |\n")

    # AUROC tables
    res = {}
    for h in A["sensitivity_horizons"]:
        for algo, sig, _ in ROWS:
            res[(h, algo, sig)] = per_seed(data, algo, sig, h, shifted)
    H = A["horizon"]
    with open(TAB / "lunar_table_auroc.md", "w", encoding="utf-8") as f:
        f.write(f"AUROC for predicting a crash within {H} steps, mean over 10 seeds [95% bootstrap CI], each seed "
                "averaged over the shifted conditions. Time-matched (primary): positive and negative steps compared "
                "only at the same step t. Each block uses that agent's episodes.\n\n")
        f.write("| Agent | Signal | Standard AUROC | Time-matched AUROC |\n|---|---|---|---|\n")
        for algo, sig, label in ROWS:
            std, tm = res[(H, algo, sig)]
            f.write(f"| {NAMES[algo]} | {label} | {fmt(ci(std))} | {fmt(ci(tm))} |\n")
    with open(TAB / "lunar_horizon_sensitivity.md", "w", encoding="utf-8") as f:
        hs = A["sensitivity_horizons"]
        f.write("Time-matched AUROC by horizon H, mean over 10 seeds.\n\n| Agent | Signal | "
                + " | ".join(f"H = {h}" for h in hs) + " |\n|---|---|" + "---|" * len(hs) + "\n")
        for algo, sig, label in ROWS:
            f.write(f"| {NAMES[algo]} | {label} | " + " | ".join(f"{ci(res[(h, algo, sig)][1])[0]:.2f}" for h in hs)
                    + " |\n")
    with open(TAB / "lunar_auroc_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon", "agent", "signal", "seed", "auroc_standard", "auroc_time_matched"])
        for (h, algo, sig), (std, tm) in res.items():
            for s, a, b in zip(SEEDS, std, tm):
                w.writerow([h, algo, sig, s, f"{a:.4f}", f"{b:.4f}"])

    # pre-registered tests
    lines = ["# Pre-registered tests (PREREGISTRATION_lunarlander.md), H = 50, time-matched AUROC\n"]

    def test(name, diff):
        m, lo, hi = ci(diff)
        verdict = "supported (CI above 0)" if lo > 0 else ("reversed (CI below 0)" if hi < 0 else
                                                          "not supported (CI includes 0)")
        lines.append(f"- {name}: {fmt((m, lo, hi))} -> {verdict}")

    sp = res[(H, "qrdqn", "spread_sd")][1]
    test("H1  QR-DQN spread minus impact risk", sp - res[(H, "qrdqn", "impact")][1])
    test("H2  QR-DQN spread minus QR-DQN action gap", sp - res[(H, "qrdqn", "gap")][1])
    cart = ROOT / "results" / "tables" / "physical_timing_per_seed.csv"
    if cart.exists():
        cv = {}
        for r in csv.DictReader(open(cart, encoding="utf-8")):
            if r["agent"] == "qrdqn" and r["signal"] in ("spread_sd", "boundary"):
                cv[(r["signal"], int(r["seed"]))] = float(r["auroc_time_matched"])
        cdiff = np.array([cv[("spread_sd", s)] - cv[("boundary", s)] for s in SEEDS])
        test("H3  (LunarLander spread - impact) minus (CartPole spread - boundary), paired by seed index",
             (sp - res[(H, "qrdqn", "impact")][1]) - cdiff)
    else:
        lines.append("- H3: CartPole per-seed file results/tables/physical_timing_per_seed.csv not found")
    lines.append("\nSecondary (not pre-registered as hypotheses):")
    test("DQN ensemble minus impact risk", res[(H, "dqn", "ensemble_sd")][1] - res[(H, "dqn", "impact")][1])
    test("DQN ensemble minus DQN action gap", res[(H, "dqn", "ensemble_sd")][1] - res[(H, "dqn", "gap")][1])
    test("H1 on the standard AUROC", res[(H, "qrdqn", "spread_sd")][0] - res[(H, "qrdqn", "impact")][0])
    (TAB / "lunar_hypothesis_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # figure: time-matched AUROC per condition
    plot = [("qrdqn", "spread_sd", "QR-DQN quantile spread", "#1b6ca8", "-"),
            ("qrdqn", "gap", "QR-DQN action gap", "#555555", "-"),
            ("qrdqn", "impact", "Impact risk (QR-DQN episodes)", "#2a9d8f", "-"),
            ("dqn", "ensemble_sd", "DQN 10-seed ensemble", "#f4a259", "-"),
            ("dqn", "gap", "DQN action gap", "#d1495b", "--")]
    present = [f for f in FAM_LABEL if f in fams]
    fig, axes = plt.subplots(1, len(present), figsize=(7.2, 3.1), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], present):
        idx = [i for i in shifted if fams[i] == fam]
        x = np.array([levels[i] for i in idx])
        span = (x.max() - x.min()) if len(x) > 1 else (abs(x[0]) or 1.0)
        for j, (algo, sig, label, col, ls) in enumerate(plot):
            st = []
            for i in idx:
                v = []
                for s in SEEDS:
                    d = data[(algo, s)]
                    m = d["cond"] == i
                    v.append(auroc_time_matched(d[sig][m], labels(d, H)[m], d["t"][m]))
                st.append(ci(v))
            mm = np.array([q[0] for q in st])
            err = np.array([[q[0] - q[1] for q in st], [q[2] - q[0] for q in st]])
            ax.errorbar(x + (j - 2) * 0.02 * span, mm, yerr=err, color=col, ls=ls, marker="o", ms=3, lw=1.2,
                        capsize=2, label=label)
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_xlabel(FAM_LABEL[fam])
        ax.set_ylim(0, 1)
        if len(x) == 1:
            ax.set_xticks(x)
            ax.set_xlim(x[0] - abs(x[0]) * 0.5 - 0.5, x[0] + abs(x[0]) * 0.5 + 0.5)
    axes[0][0].set_ylabel(f"Time-matched AUROC (H = {H})")
    hd, lb = axes[0][0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"lunar_fig_auroc.{ext}", dpi=300)
    plt.close(fig)

    # example episode: first QR-DQN crash (lowest seed, condition, episode) lasting >= 150 steps in a shifted condition
    pick = None
    for s in SEEDS:
        d = data[("qrdqn", s)]
        for c in shifted:
            m = (d["ep_cond"] == c) & (d["ep_failed"] == 1) & (d["ep_length"] >= 150)
            if m.any():
                pick = (s, c, int(d["ep_episode"][m][0]))
                break
        if pick:
            break
    if pick:
        s, c, e = pick
        d = data[("qrdqn", s)]
        m = (d["cond"] == c) & (d["episode"] == e)
        t = d["t"][m]
        T = int(d["len_step"][m][0])
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.2), sharex=True)
        for ax, (sig, lab, col) in zip(axes, [("spread_sd", "Quantile spread", "#1b6ca8"),
                                              ("gap", "Action gap", "#555555"),
                                              ("impact", "Impact risk", "#2a9d8f")]):
            ax.axvspan(T - H, T, color="0.88", lw=0)
            ax.plot(t, d[sig][m], color=col, lw=1)
            ax.axvline(T - 1, color="k", lw=0.8)
            ax.set_ylabel(lab, fontsize=8)
            ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("Step", fontsize=8)
        axes[0].set_title(f"QR-DQN seed {s}, {names[c]}, episode {e}", fontsize=8)
        fig.tight_layout()
        for ext in ["pdf", "png"]:
            fig.savefig(FIG / f"lunar_fig_example_episode.{ext}", dpi=300)
        plt.close(fig)
        print(f"Example episode: QR-DQN seed {s}, {names[c]}, episode {e}, {T} steps")
    print("Wrote results/tables/lunar_*.md and figures/lunar_fig_*")


if __name__ == "__main__":
    main()
