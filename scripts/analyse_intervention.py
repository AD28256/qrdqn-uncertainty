"""Table 3 and Figure 5 for the intervention experiment.

Usage: python scripts/analyse_intervention.py
Reads  results/raw/intervention/*.csv
Writes results/tables/table3_intervention.md/.csv, intervention_test.md, figures/fig5_intervention.pdf/.png
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"qrdqn_spread": "QR-DQN quantile spread", "qrdqn_gap": "QR-DQN action gap",
          "dqn_gap": "DQN action gap", "dqn_ensemble": "DQN 10-seed ensemble"}
AGENT_OF = {"qrdqn_spread": "qrdqn", "qrdqn_gap": "qrdqn", "dqn_gap": "dqn", "dqn_ensemble": "dqn"}


def ci(v, n=10000):
    """Mean and 95% percentile bootstrap CI over seeds. A fresh generator with a fixed seed is used for every
    call, so the same data always give the same interval (e.g. the 'Agent alone' column in every row)."""
    rng = np.random.default_rng(0)
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = rng.choice(v, (n, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, pct=True):
    k = 100 if pct else 1
    return "n/a" if np.isnan(t[0]) else f"{k*t[0]:.1f} [{k*t[1]:.1f}, {k*t[2]:.1f}]"


def main():
    folder = ROOT / "results" / "raw" / "intervention"
    rows = []
    for f in sorted(folder.glob("*.csv")):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit("No results: run scripts/run_intervention.py first")
    pert = lambda r: r["kind"] != "nominal"  # noqa: E731

    # per seed: mean over perturbed conditions
    per_seed = defaultdict(dict)  # (signal, policy) -> seed -> (failure, intervention)
    agent_seed = defaultdict(dict)  # algo -> seed -> failure
    for algo in ["qrdqn", "dqn"]:
        seeds = sorted({r["seed"] for r in rows if r["algo"] == algo})
        for s in seeds:
            a = [float(r["failure_rate"]) for r in rows if r["algo"] == algo and r["seed"] == s
                 and r["policy"] == "agent" and pert(r)]
            agent_seed[algo][s] = np.mean(a)
            for sig in LABELS:
                if AGENT_OF[sig] != algo:
                    continue
                for pol in ["alarm", "random"]:
                    sel = [r for r in rows if r["algo"] == algo and r["seed"] == s and r["policy"] == pol
                           and r["signal"] == sig and pert(r)]
                    per_seed[(sig, pol)][s] = (np.mean([float(r["failure_rate"]) for r in sel]),
                                              np.mean([float(r["intervention_rate"]) for r in sel]))
    rule = [float(r["failure_rate"]) for r in rows if r["policy"] == "rule" and pert(r)]

    header = ["Trigger signal", "Agent alone: failure %", "Alarm switch: failure %", "Random switch: failure %",
              "Steps handed to rule %", "Alarm minus random (pp)"]
    table, tests = [], []
    for sig, label in LABELS.items():
        algo = AGENT_OF[sig]
        al, ra = per_seed[(sig, "alarm")], per_seed[(sig, "random")]
        seeds = sorted(set(al) & set(ra))
        diff = [al[s][0] - ra[s][0] for s in seeds]
        d = ci(diff)
        table.append([label, fmt(ci(list(agent_seed[algo].values()))), fmt(ci([al[s][0] for s in seeds])),
                      fmt(ci([ra[s][0] for s in seeds])), fmt(ci([al[s][1] for s in seeds])), fmt(d)])
        verdict = ("alarm better (CI below 0)" if d[2] < 0 else "random better (CI above 0)" if d[1] > 0
                   else "no clear difference (CI includes 0)")
        tests.append(f"- {label}: alarm minus random failure = {fmt(d)} percentage points over {len(seeds)} seeds "
                     f"-> {verdict}")
    table.append(["Rule alone (reference)", "–", "–", "–", "100", f"failure {100*np.mean(rule):.1f}%"])

    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table3_intervention.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + table)
    with open(out / "table3_intervention.md", "w", encoding="utf-8") as f:
        f.write("Failure rate over perturbed conditions, mean over 10 seeds [95% bootstrap CI]. Alarm switch: the "
                "Lecture 5 rule acts on steps where the signal exceeds the model's 90th-percentile nominal value. "
                "Random switch: the rule acts at random steps at the same rate.\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in table:
            f.write("| " + " | ".join(r) + " |\n")
    text = "# Intervention test (hypothesis written before running)\n\n" + "\n".join(tests)
    (out / "intervention_test.md").write_text(text, encoding="utf-8")
    print(open(out / "table3_intervention.md", encoding="utf-8").read())
    print(text)

    # Figure 5: failure rate by policy for each trigger signal
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    pols = [("agent", "Agent alone", "#9e9e9e"), ("random", "Random switch", "#edae49"),
            ("alarm", "Alarm switch", "#1b6ca8")]
    x = np.arange(len(LABELS))
    for j, (pol, lab, col) in enumerate(pols):
        stats = []
        for sig in LABELS:
            if pol == "agent":
                stats.append(ci(list(agent_seed[AGENT_OF[sig]].values())))
            else:
                stats.append(ci([v[0] for v in per_seed[(sig, pol)].values()]))
        m = np.array([s[0] for s in stats]) * 100
        e = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]) * 100
        ax.errorbar(x + (j - 1) * 0.22, m, yerr=e, fmt="o", color=col, ms=4, capsize=2, label=lab)
    ax.axhline(100 * np.mean(rule), color="black", ls="--", lw=0.8, label="Rule alone")
    ax.set_xticks(x)
    ax.set_xticklabels(["QR-DQN\nspread", "QR-DQN\ngap", "DQN\ngap", "DQN\nensemble"], fontsize=7)
    ax.set_ylabel("Failure rate, perturbed (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/fig5_intervention.{ext}", dpi=300)
    print("Saved figures/fig5_intervention.pdf")


if __name__ == "__main__":
    main()
