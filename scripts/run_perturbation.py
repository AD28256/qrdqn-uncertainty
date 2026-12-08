"""Test trained QR-DQN and DQN models on perturbed CartPole and log warning signals each step.

Usage (repository root, rlcw environment, after scripts/run_baseline.py has finished):
    python scripts/run_perturbation.py --stage pilot   # ~10-20 min; writes configs/perturbation_levels.yml
    python scripts/run_perturbation.py --stage main    # ~1 h; uses those levels

Signals logged at every step (computed from the observation the agent actually saw):
  QR-DQN: spread_sd   standard deviation of the chosen action's quantiles     (the contribution)
          spread_iqr  interquartile range of the chosen action's quantiles     (alternative)
          neg_gap     -(best minus second-best mean Q)                         (same model, gap)
  DQN:    neg_gap     -(best minus second-best Q-value)                        (control 1)
          ensemble_sd SD of Q(s, chosen action) across all 10 trained DQN seeds (control 2)
For every signal, a larger value should mean "more likely to fail soon".
Output: one .npz per model in results/raw/perturbation/<stage>/, safe to stop and restart.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = {"qrdqn": ["spread_sd", "spread_iqr", "neg_gap"], "dqn": ["neg_gap", "ensemble_sd"]}


# ---------------------------------------------------------------- environment and episodes
def make_env(env_id, pole_length, gravity):
    import gymnasium as gym

    env = gym.make(env_id)
    u = env.unwrapped
    u.length = pole_length
    u.polemass_length = u.masspole * pole_length  # derived quantity, must follow the length
    u.gravity = gravity
    return env


def run_episode(env, agent, reset_seed, noise_sd, rng):
    """Play one episode. Returns (signals array [T, k], episode length, failed)."""
    obs, _ = env.reset(seed=reset_seed)
    rows = []
    while True:
        seen = obs + noise_sd * rng.standard_normal(obs.shape) if noise_sd > 0 else obs
        action, signals = agent.step(np.asarray(seen, dtype=np.float32))
        rows.append(signals)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return np.array(rows, dtype=np.float32), len(rows), bool(terminated)


# ---------------------------------------------------------------- agents
class QRDQNAgent:
    def __init__(self, model):
        self.net = model.policy.quantile_net

    def step(self, obs):
        import torch

        with torch.no_grad():
            q = self.net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()  # [n_quantiles, n_actions]
        means = q.mean(axis=0)
        a = int(means.argmax())
        qa = q[:, a]
        top2 = np.sort(means)[-2:]
        return a, (qa.std(), np.percentile(qa, 75) - np.percentile(qa, 25), -(top2[1] - top2[0]))


class DQNAgent:
    def __init__(self, model, ensemble):
        self.net = model.policy.q_net
        self.ensemble = [m.policy.q_net for m in ensemble]

    def step(self, obs):
        import torch

        with torch.no_grad():
            x = torch.as_tensor(obs).unsqueeze(0)
            q = self.net(x)[0].numpy()
            a = int(q.argmax())
            ens = np.array([n(x)[0, a].item() for n in self.ensemble])
        top2 = np.sort(q)[-2:]
        return a, (-(top2[1] - top2[0]), ens.std())


def model_path(cfg, algo, seed):
    files = sorted((ROOT / cfg["baseline_folder"] / f"{algo}_seed{seed}").glob(f"**/{cfg['env']}.zip"))
    if not files:
        raise FileNotFoundError(f"No trained model for {algo} seed {seed}; run scripts/run_baseline.py first")
    return files[-1]


def load(cfg, algo, seed):
    custom = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "exploration_schedule": lambda _: 0.0}
    if algo == "qrdqn":
        from sb3_contrib import QRDQN as Algo
    else:
        from stable_baselines3 import DQN as Algo
    model = Algo.load(model_path(cfg, algo, seed), device="cpu", custom_objects=custom)
    model.policy.set_training_mode(False)
    return model


# ---------------------------------------------------------------- conditions
def conditions(cfg, stage):
    d = cfg["defaults"]
    conds = [("nominal", 0.0, d["pole_length"], d["gravity"], d["obs_noise"])]
    if stage == "pilot":
        levels = cfg["pilot"]["levels"]
    else:
        path = ROOT / "configs" / "perturbation_levels.yml"
        if not path.exists():
            sys.exit("configs/perturbation_levels.yml not found: run the pilot first (--stage pilot)")
        levels = yaml.safe_load(open(path, encoding="utf-8"))["levels"]
    for kind, values in levels.items():
        for v in values:
            pl = v if kind == "pole_length" else d["pole_length"]
            g = v if kind == "gravity" else d["gravity"]
            n = v if kind == "obs_noise" else d["obs_noise"]
            conds.append((kind, float(v), pl, g, n))
    return conds


# ---------------------------------------------------------------- one model, all conditions
def run_model(job):
    import torch

    torch.set_num_threads(1)
    cfg, stage, algo, seed, out_file = job
    episodes = cfg["pilot"]["episodes"] if stage == "pilot" else cfg["episodes"]
    model = load(cfg, algo, seed)
    if algo == "qrdqn":
        agent = QRDQNAgent(model)
    else:
        ensemble = [load(cfg, "dqn", s) for s in cfg["seeds"]]
        agent = DQNAgent(model, ensemble)

    conds = conditions(cfg, stage)
    cols = {k: [] for k in ["cond", "episode", "t", "ep_len", "failed"] + SIGNALS[algo]}
    summary = []
    for ci, (kind, level, pl, g, noise) in enumerate(conds):
        env = make_env(cfg["env"], pl, g)
        rng = np.random.default_rng([seed, ci, 0 if algo == "qrdqn" else 1])
        lens, fails = [], []
        for ep in range(episodes):
            sig, n, failed = run_episode(env, agent, cfg["episode_seed_offset"] + ep, noise, rng)
            cols["cond"] += [ci] * n
            cols["episode"] += [ep] * n
            cols["t"] += list(range(n))
            cols["ep_len"] += [n] * n
            cols["failed"] += [failed] * n
            for j, name in enumerate(SIGNALS[algo]):
                cols[name] += list(sig[:, j])
            lens.append(n)
            fails.append(failed)
        env.close()
        summary.append({"algo": algo, "seed": seed, "kind": kind, "level": level,
                        "failure_rate": float(np.mean(fails)), "mean_return": float(np.mean(lens))})

    arrays = {k: np.asarray(v, dtype=np.float32 if k in SIGNALS[algo] else np.int32) for k, v in cols.items()}
    np.savez_compressed(out_file, cond_names=np.array([f"{c[0]}={c[1]}" for c in conds]),
                        cond_kind=np.array([c[0] for c in conds]),
                        cond_level=np.array([c[1] for c in conds]), **arrays)
    with open(str(out_file).replace(".npz", "_summary.json"), "w") as f:
        json.dump(summary, f)
    print(f"done {algo} seed {seed}", flush=True)
    return summary


# ---------------------------------------------------------------- pilot level choice
def choose_levels(cfg, summaries):
    lo, hi = cfg["pilot"]["target_failure_rate"]
    chosen, table = {}, []
    for kind, values in cfg["pilot"]["levels"].items():
        rates = []
        for v in values:
            r = [s["failure_rate"] for s in summaries if s["kind"] == kind and s["level"] == v]
            rates.append(float(np.mean(r)))
            table.append([kind, v, f"{np.mean(r):.2f}"])
        ok = [v for v, r in zip(values, rates) if lo <= r <= hi]
        if not ok:  # nothing in range: mildest level that still causes failures, else closest to 50%
            failing = [v for v, r in zip(values, rates) if r > 0]
            ok = [min(failing, key=lambda v: rates[values.index(v)])] if failing else \
                 [values[int(np.argmin([abs(r - 0.5) for r in rates]))]]
        idx = sorted({0, len(ok) // 2, len(ok) - 1})
        chosen[kind] = [ok[i] for i in idx]
    return chosen, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/perturbation.yml")
    parser.add_argument("--stage", choices=["pilot", "main"], required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    out = ROOT / cfg["out_folder"] / args.stage
    out.mkdir(parents=True, exist_ok=True)
    seeds = cfg["pilot"]["seeds"] if args.stage == "pilot" else cfg["seeds"]

    jobs, summaries = [], []
    for algo in ["qrdqn", "dqn"]:
        for seed in seeds:
            f = out / f"{algo}_seed{seed}.npz"
            s = Path(str(f).replace(".npz", "_summary.json"))
            if f.exists() and s.exists():
                summaries += json.load(open(s))
            else:
                jobs.append((cfg, args.stage, algo, seed, f))
    print(f"{args.stage}: {len(jobs)} models to test, {cfg['n_jobs']} in parallel")
    with ProcessPoolExecutor(max_workers=cfg["n_jobs"]) as pool:
        for s in pool.map(run_model, jobs):
            summaries += s

    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / f"{args.stage}_failure_rates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)

    if args.stage == "pilot":
        chosen, table = choose_levels(cfg, summaries)
        print("\nPilot failure rate (both methods, pilot seeds):")
        for row in table:
            print(f"  {row[0]:12s} {row[1]:>6}  {row[2]}")
        with open(ROOT / "configs" / "perturbation_levels.yml", "w", encoding="utf-8") as f:
            f.write("# Written by the pilot: levels whose failure rate is in "
                    f"{cfg['pilot']['target_failure_rate']} (see results/tables/pilot_failure_rates.csv)\n")
            yaml.safe_dump({"levels": chosen}, f, sort_keys=False)
        print(f"\nChosen levels: {chosen}\nNext: python scripts/run_perturbation.py --stage main")
    else:
        print("Next: python scripts/analyse_perturbation.py")


if __name__ == "__main__":
    main()
