"""Follow-up experiment: hand control to the Lecture 5 rule when a warning signal fires.

Usage (repository root, rlcw environment, after the main experiment):
    python scripts/run_intervention.py
Then: python scripts/analyse_intervention.py

For every trained model and test condition (nominal + the levels in configs/perturbation_levels.yml):
  agent   the trained agent alone
  alarm   at each step, if the signal is above the model's threshold, the rule acts instead
  random  the rule acts at random steps, at the same rate as 'alarm' used (per model and condition)
  rule    the rule alone (computed once per condition; no agent involved)
Thresholds: the 90th percentile of each model's own signal on the nominal condition of the main experiment.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_perturbation as rp  # noqa: E402  (reuses environments, agents and model loading)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["algo", "seed", "condition", "kind", "level", "policy", "signal", "threshold",
          "episodes", "failure_rate", "mean_return", "intervention_rate"]


def rule(obs):
    return int(obs[2] + 0.5 * obs[3] > 0)


def read_signal(algo, name, sig):
    """sig is the tuple from agent.step(); returns a value where larger = alarm."""
    if algo == "qrdqn":
        spread_sd, _iqr, neg_gap = sig
        return {"spread_sd": spread_sd, "gap": -neg_gap}[name]
    neg_gap, ens = sig
    return {"gap": -neg_gap, "ensemble_sd": ens}[name]


def play(env, reset_seed, noise, rng, choose):
    """choose(seen_obs) -> (action, used_rule). Returns (length, failed, rule_steps)."""
    obs, _ = env.reset(seed=reset_seed)
    n = used = 0
    while True:
        seen = obs + noise * rng.standard_normal(obs.shape) if noise > 0 else obs
        a, by_rule = choose(np.asarray(seen, dtype=np.float32))
        used += by_rule
        obs, _, term, trunc, _ = env.step(a)
        n += 1
        if term or trunc:
            return n, bool(term), used


def run_policy(cfg, cond, choose_factory, rng_key):
    kind, level, pl, g, noise = cond
    env = rp.make_env(cfg["env"], pl, g)
    lens, fails, used = [], [], []
    for ep in range(cfg["episodes"]):
        rng = np.random.default_rng(list(rng_key) + [ep])
        n, f, u = play(env, cfg["episode_seed_offset"] + ep, noise, rng, choose_factory(rng))
        lens.append(n)
        fails.append(f)
        used.append(u)
    env.close()
    return float(np.mean(fails)), float(np.mean(lens)), float(np.sum(used) / np.sum(lens))


def thresholds(cfg, algo, seed):
    d = np.load(ROOT / cfg["main_folder"] / f"{algo}_seed{seed}.npz")
    nominal = list(d["cond_kind"]).index("nominal")
    m = d["cond"] == nominal
    out = {}
    for key, (a, name) in cfg["signals"].items():
        if a != algo:
            continue
        v = -d["neg_gap"][m] if name == "gap" else d[name][m]
        out[key] = float(np.percentile(v, cfg["threshold_percentile"]))
    return out


def run_model(job):
    import torch

    torch.set_num_threads(1)
    cfg, algo, seed, out_file = job
    model = rp.load(cfg, algo, seed)
    agent = rp.QRDQNAgent(model) if algo == "qrdqn" else rp.DQNAgent(
        model, [rp.load(cfg, "dqn", s) for s in cfg["seeds"]])
    thr = thresholds(cfg, algo, seed)
    rows = []
    for ci, cond in enumerate(rp.conditions(cfg, "main")):
        base = dict(algo=algo, seed=seed, condition=f"{cond[0]}={cond[1]}", kind=cond[0], level=cond[1],
                    episodes=cfg["episodes"])

        def agent_only(rng):
            return lambda o: (agent.step(o)[0], 0)

        fr, ret, ir = run_policy(cfg, cond, agent_only, (seed, ci, 0))
        rows.append({**base, "policy": "agent", "signal": "", "threshold": "", "failure_rate": fr,
                     "mean_return": ret, "intervention_rate": ir})

        for si, (key, (a, name)) in enumerate(cfg["signals"].items()):
            if a != algo:
                continue
            t = thr[key]

            def alarm(rng, t=t, name=name):
                def choose(o):
                    act, sig = agent.step(o)
                    return (rule(o), 1) if read_signal(algo, name, sig) > t else (act, 0)
                return choose

            fr, ret, ir = run_policy(cfg, cond, alarm, (seed, ci, 1, si))
            rows.append({**base, "policy": "alarm", "signal": key, "threshold": t, "failure_rate": fr,
                         "mean_return": ret, "intervention_rate": ir})

            def random_switch(rng, p=ir):
                def choose(o):
                    act, _ = agent.step(o)
                    return (rule(o), 1) if rng.random() < p else (act, 0)
                return choose

            fr, ret, ir2 = run_policy(cfg, cond, random_switch, (seed, ci, 2, si))
            rows.append({**base, "policy": "random", "signal": key, "threshold": "", "failure_rate": fr,
                         "mean_return": ret, "intervention_rate": ir2})

    with open(out_file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"done {algo} seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/intervention.yml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    out = ROOT / cfg["out_folder"]
    out.mkdir(parents=True, exist_ok=True)

    # rule alone: once per condition
    rule_file = out / "rule_only.csv"
    if not rule_file.exists():
        rows = []
        for ci, cond in enumerate(rp.conditions(cfg, "main")):
            fr, ret, ir = run_policy(cfg, cond, lambda rng: (lambda o: (rule(o), 1)), (99, ci))
            rows.append(dict(algo="rule", seed="", condition=f"{cond[0]}={cond[1]}", kind=cond[0], level=cond[1],
                             policy="rule", signal="", threshold="", episodes=cfg["episodes"],
                             failure_rate=fr, mean_return=ret, intervention_rate=ir))
        with open(rule_file, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print("done rule only")

    jobs = [(cfg, a, s, out / f"{a}_seed{s}.csv") for a in ["qrdqn", "dqn"] for s in cfg["seeds"]
            if not (out / f"{a}_seed{s}.csv").exists()]
    print(f"{len(jobs)} models to test, {cfg['n_jobs']} in parallel")
    with ProcessPoolExecutor(max_workers=cfg["n_jobs"]) as pool:
        list(pool.map(run_model, jobs))
    print("Next: python scripts/analyse_intervention.py")


if __name__ == "__main__":
    main()
