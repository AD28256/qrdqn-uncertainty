"""Answer the coursework task from the main experiment's raw results.

Usage (repository root, rlcw environment):
    python scripts/analyse_perturbation.py

Reads   results/raw/perturbation/main/*.npz
Writes  results/tables/table2_auroc.md/.csv, auroc_per_seed.csv, horizon_sensitivity.md,
        hypothesis_test.md, main_failure_summary.csv
        figures/fig2_difficulty.pdf (mean, 95% bootstrap CI), fig3_auroc.pdf, fig4_example_trace.pdf (+ .png)
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# (algo, signal) -> label, colour, line style
SIGNALS = {  # pre-registered signals (larger value = predicted closer to failure)
    ("qrdqn", "spread_sd"): ("QR-DQN quantile spread (SD)", "#1b6ca8", "-"),
    ("qrdqn", "neg_gap"): ("QR-DQN action gap, small = doubt", "#1b6ca8", ":"),
    ("dqn", "neg_gap"): ("DQN action gap, small = doubt", "#d1495b", "-"),
    ("dqn", "ensemble_sd"): ("DQN 10-seed ensemble SD", "#edae49", "-"),
}
EXTRA = {  # added after seeing the results (post hoc), reported separately
    ("qrdqn", "spread_iqr"): ("QR-DQN quantile spread (IQR)", None, None),
    ("qrdqn", "gap"): ("QR-DQN action gap, large = warning (post hoc)", "#1b6ca8", "-."),
    ("dqn", "gap"): ("DQN action gap, large = warning (post hoc)", "#d1495b", "--"),
}
PLOT = [("qrdqn", "spread_sd"), ("dqn", "ensemble_sd"), ("dqn", "neg_gap"), ("dqn", "gap")]
KINDS = {"pole_length": "Pole half-length (m)", "gravity": "Gravity (m/s²)", "obs_noise": "Observation noise SD"}
ALL = {**SIGNALS, **EXTRA}
MAIN_SIGNAL, CONTROL_SIGNAL = ("qrdqn", "spread_sd"), ("dqn", "neg_gap")


def auroc(score, label):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula, ties averaged."""
    label = label.astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def boot_ci(values, n_boot, rng):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(m, lo, hi):
    return "n/a" if np.isnan(m) else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def load(cfg):
    folder = ROOT / cfg["out_folder"] / "main"
    data = {}
    for algo in ["qrdqn", "dqn"]:
        for seed in cfg["seeds"]:
            f = folder / f"{algo}_seed{seed}.npz"
            if f.exists():
                d = dict(np.load(f))
                d["gap"] = -d["neg_gap"]  # raw action gap (larger = more decisive)
                data[(algo, seed)] = d
            else:
                print(f"missing: {f.name}")
    return data


def labels(d, horizon):
    return (d["failed"].astype(bool) & ((d["ep_len"] - d["t"]) <= horizon)).astype(int)


def auroc_table(cfg, data, horizon):
    """rows of (algo, signal, seed, cond index, auroc)."""
    out = []
    for (algo, seed), d in data.items():
        y = labels(d, horizon)
        for (a, sig) in list(SIGNALS) + list(EXTRA):
            if a != algo or sig not in d:
                continue
            for ci in range(len(d["cond_names"])):
                m = d["cond"] == ci
                out.append((algo, sig, seed, ci, auroc(d[sig][m], y[m])))
    return out


def per_seed_average(rows, algo, sig, perturbed):
    """Mean AUROC over perturbed conditions, one value per seed."""
    seeds = sorted({r[2] for r in rows if r[0] == algo and r[1] == sig})
    vals = []
    for s in seeds:
        v = [r[4] for r in rows if r[0] == algo and r[1] == sig and r[2] == s and r[3] in perturbed]
        vals.append(np.nanmean(v) if np.any(~np.isnan(v)) else np.nan)
    return dict(zip(seeds, vals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/perturbation.yml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    acfg = cfg["analysis"]
    rng = np.random.default_rng(0)
    data = load(cfg)
    if not data:
        raise SystemExit("No results found. Run scripts/run_perturbation.py --stage main first.")
    first = next(iter(data.values()))
    names, kinds, levels = list(first["cond_names"]), list(first["cond_kind"]), list(first["cond_level"])
    perturbed = [i for i, k in enumerate(kinds) if k != "nominal"]
    tables, figs = ROOT / "results" / "tables", ROOT / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(exist_ok=True)

    # ---------------- difficulty of each condition (failure rate, return)
    diff = {}
    fr_seeds = {}  # algo, condition -> failure rate of each seed (for Fig. 2 intervals)
    with open(tables / "main_failure_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algo", "condition", "failure_rate_mean", "failure_rate_sd", "return_mean", "return_sd"])
        for algo in ["qrdqn", "dqn"]:
            for ci, name in enumerate(names):
                fr, ret = [], []
                for (a, s), d in data.items():
                    if a != algo:
                        continue
                    m = (d["cond"] == ci) & (d["t"] == 0)
                    fr.append(d["failed"][m].mean())
                    ret.append(d["ep_len"][m].mean())
                diff[(algo, ci)] = (np.mean(fr), np.std(fr), np.mean(ret), np.std(ret))
                fr_seeds[(algo, ci)] = fr
                w.writerow([algo, name, *[f"{x:.3f}" for x in diff[(algo, ci)]]])

    # ---------------- Table 1b: the saved final models on unmodified CartPole
    nominal = kinds.index("nominal")
    with open(tables / "table1b_final_models_nominal.md", "w", encoding="utf-8") as f:
        f.write(f"Saved final models (the ones used in every test), {cfg['episodes']} episodes each on "
                "unmodified CartPole-v1, reset seeds as in the main experiment.\n\n")
        f.write("| Method | Seed | Mean return | Episodes reaching 500 |\n|---|---|---|---|\n")
        agg = {}
        for (algo, seed), d in sorted(data.items()):
            m = (d["cond"] == nominal) & (d["t"] == 0)
            ret, full = d["ep_len"][m], (d["ep_len"][m] >= 500) & (d["failed"][m] == 0)
            agg.setdefault(algo, []).append((ret.mean(), full.all()))
            f.write(f"| {algo} | {seed} | {ret.mean():.1f} | {full.sum()}/{len(full)} |\n")
        f.write("\n| Method | Mean ± SD over seeds | Seeds with every episode at 500 |\n|---|---|---|\n")
        for algo, v in agg.items():
            r = np.array([x[0] for x in v])
            f.write(f"| {algo} | {r.mean():.1f} ± {r.std(ddof=1):.1f} | {sum(x[1] for x in v)}/{len(v)} |\n")

    # ---------------- AUROC at the main horizon
    rows = auroc_table(cfg, data, acfg["horizon"])
    with open(tables / "auroc_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algo", "signal", "seed", "condition", "auroc", "horizon"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], names[r[3]], "" if np.isnan(r[4]) else f"{r[4]:.4f}", acfg["horizon"]])

    header = ["Signal"] + names + ["Mean over perturbed"]
    table = []
    summary = {}
    for (algo, sig), (label, _, _) in {**SIGNALS, **EXTRA}.items():
        line = [label]
        for ci in range(len(names)):
            v = [r[4] for r in rows if r[0] == algo and r[1] == sig and r[3] == ci]
            line.append(fmt(*boot_ci(v, acfg["bootstrap"], rng)))
        ps = per_seed_average(rows, algo, sig, perturbed)
        summary[(algo, sig)] = ps
        line.append(fmt(*boot_ci(list(ps.values()), acfg["bootstrap"], rng)))
        table.append(line)
    with open(tables / "table2_auroc.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + table)
    with open(tables / "table2_auroc.md", "w", encoding="utf-8") as f:
        f.write(f"AUROC for predicting failure within {acfg['horizon']} steps; mean over seeds [95% bootstrap CI]. "
                "n/a = no failures in that condition.\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for line in table:
            f.write("| " + " | ".join(line) + " |\n")

    # ---------------- hypothesis test: paired over seed index
    lines = [f"# Hypothesis test (horizon {acfg['horizon']}, margin {acfg['hypothesis_margin']})\n"]
    for ctrl in [CONTROL_SIGNAL, ("dqn", "ensemble_sd"), ("qrdqn", "neg_gap"), ("dqn", "gap"), ("qrdqn", "gap")]:
        a, b = summary[MAIN_SIGNAL], summary[ctrl]
        common = sorted(set(a) & set(b))
        d = [a[s] - b[s] for s in common]
        m, lo, hi = boot_ci(d, acfg["bootstrap"], rng)
        verdict = ("supported" if lo > 0 and m >= acfg["hypothesis_margin"] else
                   "better, but below the margin" if lo > 0 else
                   "not supported (CI includes 0)" if hi > 0 else "reversed (control better)")
        lines.append(f"- {ALL[MAIN_SIGNAL][0]} minus {ALL[ctrl][0]}: "
                     f"{fmt(m, lo, hi)} over {len(common)} seed pairs -> {verdict}")
    lines.append("\nThe first three lines are the pre-registered comparisons. Lines marked post hoc reverse the "
                 "sign of the action gap after the results showed it rises, not falls, before failure.")
    lines.append("\nPairs match QR-DQN seed k with DQN seed k; the two agents act differently, so this is "
                 "a comparison of agent-plus-signal, not of signals on identical states.")
    (tables / "hypothesis_test.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # ---------------- horizon sensitivity
    with open(tables / "horizon_sensitivity.md", "w", encoding="utf-8") as f:
        f.write("| Signal | " + " | ".join(f"H = {h}" for h in acfg["sensitivity_horizons"]) + " |\n")
        f.write("|---|" + "---|" * len(acfg["sensitivity_horizons"]) + "\n")
        cache = {h: auroc_table(cfg, data, h) for h in acfg["sensitivity_horizons"]}
        for (algo, sig), (label, _, _) in ALL.items():
            cells = []
            for h in acfg["sensitivity_horizons"]:
                ps = per_seed_average(cache[h], algo, sig, perturbed)
                cells.append(fmt(*boot_ci(list(ps.values()), acfg["bootstrap"], rng)))
            f.write(f"| {label} | " + " | ".join(cells) + " |\n")

    kinds_present = [k for k in KINDS if k in kinds]

    # ---------------- Figure 2: failure rate vs level (mean over seeds, 95% bootstrap CI)
    fig_rng = np.random.default_rng(1)  # separate generator, so the tables above are unchanged
    fig, axes = plt.subplots(1, len(kinds_present), figsize=(7.2, 2.3), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds_present):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        x = [levels[i] for i in idx]
        for algo, col, lab in [("qrdqn", "#1b6ca8", "QR-DQN"), ("dqn", "#d1495b", "DQN")]:
            y = [diff[(algo, i)][0] for i in idx]
            cis = [boot_ci(fr_seeds[(algo, i)], acfg["bootstrap"], fig_rng) for i in idx]  # 95% CI over seeds
            e = [[m - lo for m, lo, hi in cis], [hi - m for m, lo, hi in cis]]
            ax.errorbar(x, y, yerr=e, color=col, marker="o", ms=3, lw=1.2, capsize=2, label=lab)
        ax.set_xlabel(KINDS[kind])
        ax.set_ylim(-0.03, 1.03)
        if len(x) == 1:
            ax.set_xticks(x)
            ax.set_xlim(x[0] * 0.5, x[0] * 1.5)
    axes[0][0].set_ylabel("Failure rate")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figs / f"fig2_difficulty.{ext}", dpi=300)

    # ---------------- Figure 3: AUROC vs level
    fig, axes = plt.subplots(1, len(kinds_present), figsize=(7.2, 3.0), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds_present):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        x = np.array([levels[i] for i in idx], dtype=float)
        for j, (algo, sig) in enumerate(PLOT):
            label, col, ls = ALL[(algo, sig)]
            stats = [boot_ci([r[4] for r in rows if r[0] == algo and r[1] == sig and r[3] == i],
                             acfg["bootstrap"], rng) for i in idx]
            m = np.array([s[0] for s in stats])
            err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
            span = (x.max() - x.min()) if len(x) > 1 else (abs(x[0]) or 1.0)
            dx = (j - 1.5) * 0.015 * span
            ax.errorbar(x + dx, m, yerr=err, color=col, ls=ls, marker="o", ms=3, lw=1.2, capsize=2, label=label)
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_xlabel(KINDS[kind])
        ax.set_ylim(0.0, 1.0)
        if len(x) == 1:
            ax.set_xticks(x)
            ax.set_xlim(x[0] * 0.5, x[0] * 1.5)
    axes[0][0].set_ylabel(f"AUROC (H = {acfg['horizon']})")
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(figs / f"fig3_auroc.{ext}", dpi=300)

    # ---------------- Figure 4: example traces before a failure
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), squeeze=False)
    for ax, (algo, sig) in zip(axes[0], [MAIN_SIGNAL, ("dqn", "gap")]):
        label, col, _ = ALL[(algo, sig)]
        found = False
        for ci in perturbed:
            for (a, s), d in sorted(data.items(), key=lambda kv: kv[0][1]):
                if a != algo:
                    continue
                m = (d["cond"] == ci) & (d["failed"] == 1) & (d["ep_len"] > acfg["horizon"] + 20)
                if m.any():
                    ep = d["episode"][m][0]
                    sel = (d["cond"] == ci) & (d["episode"] == ep)
                    t, y, n = d["t"][sel], d[sig][sel], d["ep_len"][sel][0]
                    ax.plot(t, y, color=col, lw=1)
                    ax.axvspan(n - acfg["horizon"], n, color="grey", alpha=0.15, lw=0)
                    ax.axvline(n, color="black", lw=0.8)
                    ax.set_title(f"{label}\n{names[ci]}, seed {s}", fontsize=7)
                    found = True
                    break
            if found:
                break
        ax.set_xlabel("Step")
        ax.set_ylabel("Signal value")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figs / f"fig4_example_trace.{ext}", dpi=300)
    print("\nWrote results/tables/table2_auroc.md and figures/fig2-fig4")


if __name__ == "__main__":
    main()
