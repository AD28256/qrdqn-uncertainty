"""LunarLander extension: test trained models under shifted dynamics and log signals and observations every step.

Usage (repository root, rlcw environment, after
    python scripts/run_baseline.py --config configs/lunar_baseline.yml   has finished):
    python scripts/lunar_test.py --stage pilot   # chooses the shifted levels -> configs/lunar_levels.yml
    python scripts/lunar_test.py --stage main    # all models, all chosen conditions, 20 episodes each

Logged at every step, from the observation the agent actually saw:
  QR-DQN: spread_sd  SD of the chosen action's quantiles; gap  best minus second-best mean value
  DQN:    gap        best minus second-best Q-value;     ensemble_sd  SD of Q(s, chosen action) over 10 DQN seeds
  both:   seen (8 observation values after noise) and obs (before noise)
Per episode: length, return, failed (crash penalty -100 on the last step), landed (came to rest).
The main stage also plays RL Zoo's best_model.zip of every run on the nominal environment.
Output: one .npz per model in results/raw/lunar/test/<stage>/; safe to stop and restart.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "lunar_test.yml"
LEVELS = ROOT / "configs" / "lunar_levels.yml"
FAMILIES = ["gravity", "wind_power", "turbulence_power", "obs_noise"]


def make_env(env_id, gravity, wind_power, turbulence_power):
    import gymnasium as gym

    wind = wind_power > 0 or turbulence_power > 0
    return gym.make(env_id, gravity=gravity, enable_wind=wind, wind_power=wind_power,
                    turbulence_power=turbulence_power)


def conditions(cfg, stage):
    """List of (family, level, gravity, wind, turbulence, noise); the first is nominal."""
    d = cfg["defaults"]
    out = [("nominal", 0.0, d["gravity"], d["wind_power"], d["turbulence_power"], d["obs_noise"])]
    if stage == "pilot":
        levels = cfg["pilot"]["levels"]
    else:
        if not LEVELS.exists():
            sys.exit("configs/lunar_levels.yml not found: run --stage pilot first")
        levels = yaml.safe_load(open(LEVELS, encoding="utf-8"))["levels"]
    for fam in FAMILIES:
        for v in levels.get(fam, []):
            p = dict(d)
            p[fam] = float(v)
            out.append((fam, float(v), p["gravity"], p["wind_power"], p["turbulence_power"], p["obs_noise"]))
    return out


# ---------------------------------------------------------------- agents
class QRDQNAgent:
    def __init__(self, model):
        self.net = model.policy.quantile_net

    def step(self, obs):
        import torch

        with torch.inference_mode():
            q = self.net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()  # [n_quantiles, n_actions]
        means = q.mean(axis=0)
        a = int(means.argmax())
        top2 = np.sort(means)[-2:]
        return a, (float(q[:, a].std()), float(top2[1] - top2[0]))


class DQNAgent:
    def __init__(self, model, ensemble):
        self.net = model.policy.q_net
        self.ensemble = [m.policy.q_net for m in ensemble]

    def step(self, obs):
        import torch

        with torch.inference_mode():
            x = torch.as_tensor(obs).unsqueeze(0)
            q = self.net(x)[0].numpy()
            a = int(q.argmax())
            ens = np.array([float(n(x)[0, a]) for n in self.ensemble])
        top2 = np.sort(q)[-2:]
        return a, (float(top2[1] - top2[0]), float(ens.std()))


class PlainAgent:
    """Greedy policy without signals (used for best_model.zip)."""

    def __init__(self, algo, model):
        self.algo = algo
        self.net = model.policy.quantile_net if algo == "qrdqn" else model.policy.q_net

    def step(self, obs):
        import torch

        with torch.inference_mode():
            out = self.net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        v = out.mean(axis=0) if self.algo == "qrdqn" else out
        return int(v.argmax()), ()


SIGNALS = {"qrdqn": ["spread_sd", "gap"], "dqn": ["gap", "ensemble_sd"]}


def run_dir(cfg, algo, seed):
    files = sorted((ROOT / cfg["baseline_folder"] / f"{algo}_seed{seed}").glob(f"**/{cfg['env']}.zip"))
    if not files:
        raise FileNotFoundError(f"No trained model for {algo} seed {seed}: run the LunarLander training first")
    return files[-1].parent


def load(algo, path):
    custom = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "exploration_schedule": lambda _: 0.0}
    if algo == "qrdqn":
        from sb3_contrib import QRDQN as Algo
    else:
        from stable_baselines3 import DQN as Algo
    model = Algo.load(path, device="cpu", custom_objects=custom)
    model.policy.set_training_mode(False)
    return model


def play(env, agent, reset_seed, noise, rng):
    obs, _ = env.reset(seed=reset_seed)
    sig, seen_l, obs_l, ret = [], [], [], 0.0
    while True:
        seen = obs + noise * rng.standard_normal(obs.shape) if noise > 0 else obs
        seen = np.asarray(seen, dtype=np.float32)
        a, s = agent.step(seen)
        sig.append(s)
        seen_l.append(seen)
        obs_l.append(np.asarray(obs, dtype=np.float32))
        obs, r, terminated, truncated, _ = env.step(a)
        ret += float(r)
        if terminated or truncated:
            failed = bool(terminated and r <= -100.0)
            landed = bool(terminated and not failed)
            return np.array(sig, np.float32), np.array(seen_l), np.array(obs_l), ret, failed, landed


def run_model(job):
    import torch

    torch.set_num_threads(1)
    cfg, stage, algo, seed, out_file = job
    episodes = cfg["pilot"]["episodes"] if stage == "pilot" else cfg["episodes"]
    model = load(algo, run_dir(cfg, algo, seed) / f"{cfg['env']}.zip")
    if algo == "qrdqn":
        agent = QRDQNAgent(model)
    else:
        agent = DQNAgent(model, [load("dqn", run_dir(cfg, "dqn", s) / f"{cfg['env']}.zip") for s in cfg["seeds"]])
    conds = conditions(cfg, stage)
    steps = {k: [] for k in ["cond", "episode", "t"]}
    sigs, seens, obss = [], [], []
    ep = {k: [] for k in ["cond", "episode", "length", "ret", "failed", "landed"]}
    for ci, (fam, level, g, w, tp, noise) in enumerate(conds):
        env = make_env(cfg["env"], g, w, tp)
        rng = np.random.default_rng([seed, ci, 0 if algo == "qrdqn" else 1])
        for e in range(episodes):
            s, seen, obs, ret, failed, landed = play(env, agent, cfg["episode_seed_offset"] + e, noise, rng)
            n = len(s)
            steps["cond"] += [ci] * n
            steps["episode"] += [e] * n
            steps["t"] += list(range(n))
            sigs.append(s)
            seens.append(seen)
            obss.append(obs)
            for k, v in zip(["cond", "episode", "length", "ret", "failed", "landed"], [ci, e, n, ret, failed, landed]):
                ep[k].append(v)
        env.close()
    sig = np.concatenate(sigs)
    arrays = {k: np.asarray(v, np.int32) for k, v in steps.items()}
    for j, name in enumerate(SIGNALS[algo]):
        arrays[name] = sig[:, j]
    arrays["seen"] = np.concatenate(seens).astype(np.float32)
    arrays["obs"] = np.concatenate(obss).astype(np.float32)
    for k, v in ep.items():
        arrays["ep_" + k] = np.asarray(v, np.float32 if k == "ret" else np.int32)
    arrays["cond_family"] = np.array([c[0] for c in conds])
    arrays["cond_level"] = np.array([c[1] for c in conds], np.float64)

    if stage == "main":  # RL Zoo's best_model.zip on the nominal environment
        best = run_dir(cfg, algo, seed) / "best_model.zip"
        if best.exists():
            plain = PlainAgent(algo, load(algo, best))
            env = make_env(cfg["env"], *conds[0][2:5])
            rng = np.random.default_rng([seed, 99])
            res = [play(env, plain, cfg["episode_seed_offset"] + e, 0.0, rng) for e in range(cfg["episodes"])]
            env.close()
            arrays["best_ret"] = np.array([r[3] for r in res], np.float32)
            arrays["best_failed"] = np.array([r[4] for r in res], np.int32)
            arrays["best_landed"] = np.array([r[5] for r in res], np.int32)
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out_file)
    rate = float(np.mean(ep["failed"]))
    print(f"done {algo} seed {seed}: {len(arrays['t'])} steps, failure rate {rate:.2f}", flush=True)
    return algo, seed


def choose_levels(cfg, out):
    """Keep, per family, levels at which agents fail in the target range (failure rates only)."""
    lo, hi = cfg["pilot"]["target_failure_rate"]
    rates = {}
    for f in sorted(out.glob("*.npz")):
        d = np.load(f)
        for ci, (fam, lev) in enumerate(zip(d["cond_family"], d["cond_level"])):
            m = d["ep_cond"] == ci
            rates.setdefault((str(fam), float(lev)), []).append(float(d["ep_failed"][m].mean()))
    summary = {k: float(np.mean(v)) for k, v in rates.items()}
    chosen = {}
    for fam in FAMILIES:
        cand = sorted((lev, r) for (f, lev), r in summary.items() if f == fam)
        if not cand:
            continue
        ok = [c for c in cand if lo <= c[1] <= hi]
        if not ok:
            ok = [min(cand, key=lambda c: abs(c[1] - 0.5))]
        if len(ok) > cfg["pilot"]["max_levels_per_family"]:
            ok = sorted(ok, key=lambda c: abs(c[1] - 0.5))[: cfg["pilot"]["max_levels_per_family"]]
        chosen[fam] = sorted(float(c[0]) for c in ok)
    with open(out / "pilot_failure_rates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "level", "mean_failure_rate"])
        for (fam, lev), r in sorted(summary.items()):
            w.writerow([fam, lev, f"{r:.3f}"])
    with open(LEVELS, "w", encoding="utf-8") as f:
        f.write("# Written by scripts/lunar_test.py --stage pilot from failure rates only "
                f"(target {lo}-{hi}; see results/raw/lunar/test/pilot/pilot_failure_rates.csv)\n")
        yaml.safe_dump({"levels": chosen}, f, sort_keys=False)
    print("Pilot failure rates:")
    for (fam, lev), r in sorted(summary.items()):
        print(f"  {fam:17s} {lev:7.2f}  {r:.2f}")
    print("Chosen levels:", json.dumps(chosen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "main"], required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
    out = ROOT / cfg["out_folder"] / args.stage
    out.mkdir(parents=True, exist_ok=True)
    seeds = cfg["pilot"]["seeds"] if args.stage == "pilot" else cfg["seeds"]
    jobs = [(cfg, args.stage, a, s, out / f"{a}_seed{s}.npz") for a in ["qrdqn", "dqn"] for s in seeds
            if not (out / f"{a}_seed{s}.npz").exists()]
    print(f"{args.stage}: {len(jobs)} models to test, {cfg['n_jobs']} in parallel")
    with ProcessPoolExecutor(max_workers=cfg["n_jobs"]) as pool:
        list(pool.map(run_model, jobs))
    if args.stage == "pilot":
        choose_levels(cfg, out)
        print("Next: python scripts/lunar_test.py --stage main")
    else:
        print("Next: python scripts/lunar_analyse.py")


if __name__ == "__main__":
    main()
