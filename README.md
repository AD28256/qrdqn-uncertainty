# Can a Distributional Agent Warn Before It Fails?

Code and data for the coursework paper *"Can a Distributional Agent Warn Before It Fails? QR-DQN Quantile Spread as a Failure Signal under Dynamics Shift"*, BIOE70077 Reinforcement Learning for Bioengineers, Imperial College London, 2026–27. Author: Wenzhuo Dong.

## Task

QR-DQN and DQN agents are trained on Gymnasium `CartPole-v1` and then tested, without retraining, under changed pole length, gravity or observation noise. At every step three warning signals are logged:

- **Quantile spread** of QR-DQN (standard deviation of the 10 return quantiles of the chosen action) — the signal under study;
- **Action gap** (best minus second-best action value), for DQN and QR-DQN — control 1;
- **Ensemble disagreement** across 10 DQN seeds — control 2;
- **Distance to the boundary** max(|θ|/12°, |x|/2.4) from the observed state — control 3, zero cost.

Each signal is scored by how well it predicts that the episode will fail within the next 50 steps (AUROC), over all steps and, to remove drift over the episode, comparing steps only at the same time step (time-matched AUROC). A follow-up experiment then tests whether handing control to a simple rule-based controller when a signal fires reduces failures.

## Inherited and own work

| Part | Source |
|---|---|
| QR-DQN method | Dabney et al., AAAI 2018 (no official code released) |
| QR-DQN and DQN implementations | [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) v2.9.2, MIT |
| Training script and tuned CartPole hyperparameters | [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) v2.9.2, MIT (used unchanged) |
| Environment | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) 1.4.0, MIT |
| Fallback rule (push right if θ + 0.5ω > 0) | Lecture 5 of the module |
| **Own work** | everything in `scripts/` and `configs/`: multi-seed baseline runs, test-time perturbations, signal extraction, failure labels, AUROC and bootstrap analysis, intervention follow-up, all tables and figures |

No third-party code was modified; it is installed from PyPI at the pinned versions.

## Setup (Windows, Anaconda)

```
conda create -n rlcw python=3.10 -y
conda activate rlcw
python -m pip install -r requirements.txt
```

`rl_zoo3` 2.9.2 does not install `requests`, which `rl_zoo3.enjoy` needs; it is included in `requirements.txt`.

## Reproduce everything

Main experiments (training, reproduction, pilot, perturbation tests and analysis):

```
run_all.bat
```

or step by step:

```
python scripts/run_baseline.py                      # trains 10 seeds x {QR-DQN, DQN}, 50,000 steps each
python scripts/analyse_baseline.py                  # Table 1, Fig. 1, random and rule references
python scripts/run_perturbation.py --stage pilot    # chooses perturbation levels
python scripts/run_perturbation.py --stage main     # logs signals at every test step
python scripts/analyse_perturbation.py              # Tables 1b and 2, hypothesis test, Figs. 2-4
```

Follow-up (acting on the warning):

```
python scripts/run_intervention.py
python scripts/analyse_intervention.py              # Table 3, Fig. 5
```

Physical baseline, within-episode AUROC and checkpoint check (added after feedback on the first draft):

```
run_update.bat
```

which runs `scripts/replay_states.py` (replays the deterministic test episodes to record the state, checks that every replayed episode matches the original, and plays RL Zoo's `best_model.zip` checkpoints), `scripts/analyse_states.py` (physical baseline, time-matched and within-episode AUROC with elapsed time as a reference; `results/tables/table4_physical_timing.md`, `physical_timing_tests.md`, Fig. 3 with the boundary line `figures/fig3_auroc_with_boundary`, Fig. 4 `figures/fig4_example_episode`). The paper uses these two figures; `analyse_perturbation.py` still writes the earlier `fig3_auroc` and `fig4_example_trace`, which are not used, and re-runs `analyse_perturbation.py` and `analyse_intervention.py`.

Every analysis script reads only the raw files in `results/raw/`, so tables and figures can be regenerated without retraining by running the `analyse_*` scripts.

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | experiment settings (`baseline.yml`, `perturbation.yml`, `intervention.yml`), the levels chosen in the pilot, and the resolved RL Zoo hyperparameters |
| `scripts/` | run and analysis scripts |
| `results/raw/baseline/` | training logs, evaluation files and trained models for each algorithm and seed; `system_info.json` |
| `results/raw/perturbation/` | per-step signals and labels for the pilot and main tests (`.npz`) |
| `results/raw/intervention/` | per-model results of the follow-up (`.csv`) |
| `results/raw/states/` | replayed states and observations for every test step (`.npz`) |
| `results/tables/` | all tables and statistical tests reported in the paper |
| `figures/` | Figs. 1–5 |

## Settings

- Seeds 0–9 for each algorithm; test episodes start from reset seeds 10000–10019.
- RL Zoo CartPole hyperparameters, identical for both algorithms except `n_quantiles: 10` for QR-DQN (see `configs/resolved_*.yml`).
- Test conditions: pole half-length 0.75, 1.5, 2.0 m; gravity 15, 30, 50 m/s²; Gaussian observation noise SD 0.05; 20 episodes each.
- Failure label: the episode terminated (not truncated at 500) within the next 50 steps; 20 and 100 steps as sensitivity checks.
- Statistics: AUROC per model and condition, averaged over perturbed conditions per seed; 95% percentile bootstrap over seeds (10,000 resamples); pre-set margin 0.10.

## Hardware and runtime

Windows 11 laptop, Intel CPU (32 threads), PyTorch 2.14.1 CPU build, no GPU (details in `results/raw/baseline/system_info.json`). The 20 training runs, four in parallel, took about 40 minutes in total (2.8–11.2 minutes each). Perturbation tests and analysis took under an hour.

## Main results

| Signal | Mean AUROC, all steps [95% CI] | Time-matched [95% CI] |
|---|---|---|
| Elapsed steps t (reference), QR-DQN episodes | 0.53 [0.39, 0.66] | 0.50 |
| QR-DQN quantile spread | 0.71 [0.67, 0.76] | 0.67 [0.65, 0.70] |
| QR-DQN action gap (large = warning, post hoc) | 0.69 [0.65, 0.74] | 0.65 [0.62, 0.69] |
| Distance to boundary, QR-DQN episodes | 0.70 [0.63, 0.77] | 0.66 [0.61, 0.71] |
| Elapsed steps t (reference), DQN episodes | 0.69 [0.59, 0.80] | 0.50 |
| DQN 10-seed ensemble | 0.71 [0.59, 0.84] | 0.65 [0.53, 0.78] |
| DQN action gap (large = warning, post hoc) | 0.63 [0.57, 0.68] | 0.57 [0.54, 0.60] |
| Distance to boundary, DQN episodes | 0.72 [0.62, 0.82] | 0.68 [0.57, 0.80] |
| DQN action gap (small = warning, stated in advance) | 0.37 [0.32, 0.43] | – |

The spread matches the ensemble and the zero-cost distance to the boundary, and still warns when time is controlled, but no better than its own agent's action gap (difference 0.02 [-0.01, 0.05]). A within-episode AUROC is also written to `table4_physical_timing.md`; it is confounded by time (elapsed steps score 1.0) and is not used for conclusions. In the follow-up, switching to the rule when any signal fired increased failures compared with switching at random steps at the same rate (by 13–32 percentage points). Full results are in `results/tables/`.

## Limitations

The reproduction of RL Zoo's scores is partial, because SB3 performs further updates after the last evaluation, so saved models differ from evaluated ones. DQN agents were weaker than QR-DQN agents. The reversed reading of the action gap, the physical baseline and the time-matched and within-episode AUROCs were added after the first results. The standard AUROC is partly confounded by time (elapsed steps alone score 0.69 on DQN's episodes). The hypotheses were written in a project plan (main experiment) and in `configs/intervention.yml` (follow-up) before the corresponding runs, but were committed together with the results, so the repository history alone cannot prove the order. The study uses one environment, ten seeds and 20 episodes per condition; the follow-up uses one fallback and one threshold and does not log why each episode ended. These are simulation results, not clinical evidence.

## Use of generative AI

Claude (Opus 5.5), Anthropic, https://claude.ai, was used to search the literature, write the experiment and analysis scripts, and draft and revise the paper and this README. I checked, ran and edited all of this work myself. I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

## Licence

This repository is released under the MIT licence (see `LICENSE`). Stable-Baselines3, SB3-Contrib, RL Baselines3 Zoo and Gymnasium are MIT-licensed and are used as installed dependencies.
