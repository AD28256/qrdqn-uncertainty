"""Replay the main perturbation test episodes and record the CartPole state at every step.

Added 12 Dec 2026 after feedback on the first draft. The main experiment (scripts/run_perturbation.py) logged
the warning signals but not the state, so physical warning signals (distance to the failure boundary) could
not be computed. Testing is deterministic (same models, same reset seeds, same noise generator), so this
script plays exactly the same episodes again, without the ensemble, and stores
    state  the true state (x, x_dot, theta, theta_dot) before each action
    seen   the observation the agent saw (state + noise in the noise condition)
It then checks that every episode has the same length and outcome as in results/raw/perturbation/main.

It also tests the explanation of the reproduction gap (Table 1b): RL Zoo saves best_model.zip at the best
evaluation, and CartPole-v1.zip after the last 128 updates. Both are played on the nominal environment.

Usage (repository root, rlcw environment):
    python scripts/replay_states.py          # a few minutes
Outputs:
    results/raw/states/{algo}_seed{seed}.npz
    results/tables/replay_check.md
    results/tables/saved_vs_best_models.md, saved_vs_best_models.csv
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_perturbation as rp  # noqa: E402

CFG = ROOT / "configs" / "perturbation.yml"


def policy(algo, model):
    """Greedy action exactly as in run_perturbation.py (QR-DQN: mean of quantiles; DQN: Q-values)."""
    import torch

    net = model.policy.quantile_net if algo == "qrdqn" else model.policy.q_net

    def act(obs):
        with torch.no_grad():
            out = net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        values = out.mean(axis=0) if algo == "qrdqn" else out
        return int(values.argmax())

    return act


def load_file(algo, path):
    custom = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "exploration_schedule": lambda _: 0.0}
    if algo == "qrdqn":
        from sb3_contrib import QRDQN as Algo
    else:
        from stable_baselines3 import DQN as Algo
    model = Algo.load(path, device="cpu", custom_objects=custom)
    model.policy.set_training_mode(False)
    return model


def replay(job):
    import torch

    torch.set_num_threads(1)
    cfg, algo, seed, out_file = job
    act = policy(algo, rp.load(cfg, algo, seed))
    cols = {k: [] for k in ["cond", "episode", "t", "ep_len", "failed", "state", "seen"]}
    for ci, (kind, level, pl, g, noise) in enumerate(rp.conditions(cfg, "main")):
        env = rp.make_env(cfg["env"], pl, g)
        rng = np.random.default_rng([seed, ci, 0 if algo == "qrdqn" else 1])  # same generator as the main run
        for ep in range(cfg["episodes"]):
            obs, _ = env.reset(seed=cfg["episode_seed_offset"] + ep)
            states, seens = [], []
            while True:
                seen = obs + noise * rng.standard_normal(obs.shape) if noise > 0 else obs
                seen = np.asarray(seen, dtype=np.float32)
                states.append(np.asarray(obs, dtype=np.float32))
                seens.append(seen)
                obs, _, terminated, truncated, _ = env.step(act(seen))
                if terminated or truncated:
                    break
            n = len(states)
            cols["cond"] += [ci] * n
            cols["episode"] += [ep] * n
            cols["t"] += list(range(n))
            cols["ep_len"] += [n] * n
            cols["failed"] += [int(terminated)] * n
            cols["state"] += states
            cols["seen"] += seens
        env.close()
    arrays = {k: np.asarray(v, dtype=np.float32 if k in ("state", "seen") else np.int32) for k, v in cols.items()}
    np.savez_compressed(out_file, **arrays)

    # same episodes as the main run?
    ref = np.load(ROOT / cfg["out_folder"] / "main" / f"{algo}_seed{seed}.npz")
    same = len(ref["t"]) == len(arrays["t"]) and all(
        np.array_equal(ref[k], arrays[k]) for k in ["cond", "episode", "t", "ep_len", "failed"])
    print(f"replayed {algo} seed {seed}: identical to main run = {same}", flush=True)
    return algo, seed, same, len(arrays["t"]), len(ref["t"])


def play_nominal(model_algo_path, cfg):
    algo, path = model_algo_path
    act = policy(algo, load_file(algo, path))
    env = rp.make_env(cfg["env"], cfg["defaults"]["pole_length"], cfg["defaults"]["gravity"])
    lens = []
    for ep in range(cfg["episodes"]):
        obs, _ = env.reset(seed=cfg["episode_seed_offset"] + ep)
        n = 0
        while True:
            obs, _, terminated, truncated, _ = env.step(act(np.asarray(obs, dtype=np.float32)))
            n += 1
            if terminated or truncated:
                break
        lens.append(n)
    env.close()
    return float(np.mean(lens)), int(sum(x == 500 for x in lens))


def compare_models(job):
    import torch

    torch.set_num_threads(1)
    cfg, algo, seed = job
    final = rp.model_path(cfg, algo, seed)
    run_dir = final.parent
    best = run_dir / "best_model.zip"
    ev = np.load(run_dir / "evaluations.npz")
    means = ev["results"].mean(axis=1)
    steps = ev["timesteps"]
    row = {"algo": algo, "seed": seed,
           "last_eval_step": int(steps[-1]), "last_eval_mean": float(means[-1]),
           "best_eval_step": int(steps[int(np.argmax(means))]), "best_eval_mean": float(means.max())}
    row["final_model_mean"], row["final_model_n500"] = play_nominal((algo, final), cfg)
    if best.exists():
        row["best_model_mean"], row["best_model_n500"] = play_nominal((algo, best), cfg)
    else:
        row["best_model_mean"], row["best_model_n500"] = float("nan"), -1
    print(f"compared {algo} seed {seed}", flush=True)
    return row


def main():
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
    out = ROOT / "results" / "raw" / "states"
    out.mkdir(parents=True, exist_ok=True)
    tables = ROOT / "results" / "tables"
    jobs = [(cfg, a, s, out / f"{a}_seed{s}.npz") for a in ["qrdqn", "dqn"] for s in cfg["seeds"]]
    with ProcessPoolExecutor(max_workers=cfg["n_jobs"]) as pool:
        checks = list(pool.map(replay, jobs))
        rows = list(pool.map(compare_models, [(cfg, a, s) for a in ["qrdqn", "dqn"] for s in cfg["seeds"]]))

    with open(tables / "replay_check.md", "w", encoding="utf-8") as f:
        f.write("# Replay check\n\nEach model's test episodes were replayed to record the state. "
                "Identical = same number of steps, episode lengths and outcomes as results/raw/perturbation/main.\n\n")
        f.write("| Model | Seed | Identical | Steps (replay) | Steps (main) |\n|---|---|---|---|---|\n")
        for a, s, same, n1, n0 in checks:
            f.write(f"| {a} | {s} | {same} | {n1} | {n0} |\n")
        f.write(f"\nAll identical: {all(c[2] for c in checks)}\n")

    keys = ["algo", "seed", "last_eval_step", "last_eval_mean", "best_eval_step", "best_eval_mean",
            "final_model_mean", "final_model_n500", "best_model_mean", "best_model_n500"]
    with open(tables / "saved_vs_best_models.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(tables / "saved_vs_best_models.md", "w", encoding="utf-8") as f:
        f.write("# Saved final model vs RL Zoo best_model.zip on the nominal environment (20 test episodes)\n\n"
                "Last/best eval: RL Zoo's own evaluation during training (10 episodes). Final model: CartPole-v1.zip, "
                "saved after the last 128 updates. Best model: best_model.zip, saved at the best evaluation.\n\n")
        f.write("| Model | Seed | Last eval (step: mean) | Best eval (step: mean) | Final model: mean, n at 500 "
                "| Best model: mean, n at 500 |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['algo']} | {r['seed']} | {r['last_eval_step']}: {r['last_eval_mean']:.1f} | "
                    f"{r['best_eval_step']}: {r['best_eval_mean']:.1f} | {r['final_model_mean']:.1f}, "
                    f"{r['final_model_n500']}/20 | {r['best_model_mean']:.1f}, {r['best_model_n500']}/20 |\n")
        for a in ["qrdqn", "dqn"]:
            rr = [r for r in rows if r["algo"] == a]
            f.write(f"\n{a}: final models balanced all 20 episodes in "
                    f"{sum(r['final_model_n500'] == 20 for r in rr)}/10 seeds; best models in "
                    f"{sum(r['best_model_n500'] == 20 for r in rr)}/10 seeds.")
        f.write("\n")
    print("\nWrote results/raw/states/, results/tables/replay_check.md and saved_vs_best_models.md")
    if not all(c[2] for c in checks):
        print("WARNING: some replays differ from the main run - send results/tables/replay_check.md to Claude.")


if __name__ == "__main__":
    main()
