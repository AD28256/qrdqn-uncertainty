# Can a Distributional Agent Warn Before It Fails?

Code and data for the coursework paper *"Can a Distributional Agent Warn Before It Fails? QR-DQN Quantile Spread as a Failure Signal When the Failure Boundary Is and Is Not Explicit"*, BIOE70077 Reinforcement Learning for Bioengineers, Imperial College London, 2026–27. Author: Wenzhuo Dong.

Repository: https://github.com/AD28256/qrdqn-uncertainty. The paper names the exact commit it was produced from on its first page and in its Code and Data Availability section.

**Supplementary zip vs repository.** The supplementary zip submitted with the paper contains everything in the repository except the trained model files (`.zip`) and the `logs/` folder, which the coursework brief asks not to include. Both are in the online repository. No analysis script needs them: every table and figure is regenerated from the raw files in `results/raw/`.

## Task

QR-DQN and DQN agents are trained on Gymnasium `CartPole-v1` (failure = an observed variable crosses a known limit) and `LunarLander-v3` (failure = a crash, not a threshold on any one observed variable), then tested, without retraining, under shifted dynamics or observation noise. At every step these warning signals are logged:

- **Quantile spread** of QR-DQN (standard deviation of the return quantiles of the chosen action; 10 quantiles on CartPole and 170 on LunarLander, as set by RL Zoo) — the signal under study;
- **Action gap** (best minus second-best action value), for DQN and QR-DQN — control 1;
- **Ensemble disagreement** across 10 DQN seeds — control 2;
- **Physical signals**, zero cost, from the observed state — control 3: on CartPole the distance to the boundary max(|θ|/12°, |x|/2.4); on LunarLander impact risk max(0, −v_y)/max(y, 0.05) (primary), |tilt| and speed.

Each signal is scored by how well it predicts that the episode will fail within the next 50 steps (AUROC), over all steps and, to remove drift over the episode, comparing steps only at the same time step (time-matched AUROC). A follow-up experiment then tests whether handing control to a simple rule-based controller when a signal fires reduces failures.

## Inherited and own work

| Part | Source |
|---|---|
| QR-DQN method | Dabney et al., AAAI 2018 (no official code released) |
| QR-DQN and DQN implementations | [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) v2.9.2, MIT |
| Training script and tuned CartPole and LunarLander hyperparameters | [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) v2.9.2, MIT (used unchanged) |
| Environments | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) 1.4.0 with Box2D, MIT |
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

which runs `scripts/replay_states.py` (replays the deterministic test episodes to record the state, checks that every replayed episode matches the original, and plays RL Zoo's `best_model.zip` checkpoints), `scripts/analyse_states.py` (physical baseline, time-matched and within-episode AUROC with elapsed time as a reference; `results/tables/table4_physical_timing.md`, `physical_timing_tests.md`, Fig. 3 with the boundary line `figures/fig3_auroc_with_boundary`, Fig. 4 `figures/fig4_example_episode`). The paper uses these two figures; `analyse_perturbation.py` still writes the earlier `fig3_auroc` and `fig4_example_trace`, which are not used. `run_update.bat` also re-runs `analyse_perturbation.py` and `analyse_intervention.py`.

### LunarLander extension (pre-registered)

`PREREGISTRATION_lunarlander.md` states the question, failure label, signals, metrics and hypotheses H1–H3. It was committed together with all LunarLander code before the main LunarLander runs (see the repository history). Then:

```
run_lunar.bat
```

which runs `python scripts/run_baseline.py --config configs/lunar_baseline.yml` (10 seeds x {QR-DQN, DQN}, 100,000 steps each, RL Zoo's tuned settings), `python scripts/lunar_test.py --stage pilot` (chooses shift levels from failure rates only; writes `configs/lunar_levels.yml`), `python scripts/lunar_test.py --stage main` (logs signals and observations at every test step; also plays each run's `best_model.zip`) and `python scripts/lunar_analyse.py` (`results/tables/lunar_*.md`, `lunar_auroc_per_seed.csv`, `figures/lunar_fig_*`). The LunarLander pilot training runs made before the pre-registration are not part of the results.

Exploratory analyses added after the pre-registered results (spread minus speed; H3 with the environments resampled independently; training times from the run log):

```
python scripts/lunar_exploratory.py                 # results/tables/lunar_exploratory.md
```

Every analysis script reads only the raw files in `results/raw/`, so tables and figures can be regenerated without retraining by running the `analyse_*` scripts. As a check, a fresh clone of this repository regenerated every table in `results/tables/` identically by running `analyse_baseline.py`, `analyse_perturbation.py`, `analyse_states.py`, `analyse_intervention.py`, `lunar_analyse.py` and `lunar_exploratory.py` (no retraining).

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | experiment settings (`baseline.yml`, `perturbation.yml`, `intervention.yml`), the levels chosen in the pilot, and the resolved RL Zoo hyperparameters |
| `scripts/` | run and analysis scripts |
| `results/raw/baseline/` | training logs, evaluation files and trained models (models in the online repository only, not in the supplementary zip) for each algorithm and seed; `system_info.json` |
| `results/raw/perturbation/` | per-step signals and labels for the pilot and main tests (`.npz`) |
| `results/raw/intervention/` | per-model results of the follow-up (`.csv`) |
| `results/raw/states/` | replayed states and observations for every CartPole test step (`.npz`) |
| `logs/` | first smoke-test run of RL Zoo (QR-DQN on CartPole, before the experiments); not used in the paper; online repository only, not in the supplementary zip |
| `results/raw/lunar/` | LunarLander training logs and trained models (models in the online repository only) (`baseline/`) and per-step test logs (`test/pilot`, `test/main`) |
| `results/tables/` | all tables and statistical tests reported in the paper |
| `figures/` | all figures; the paper uses `fig2_difficulty`, `fig3_auroc_with_boundary`, `fig4_example_episode`, `fig5_intervention`, `lunar_fig_learning_curves`, `lunar_fig_auroc` and `lunar_fig_example_episode` (see the table below) |

## Which script makes each table and figure in the paper

| In the paper | File | Script |
|---|---|---|
| Table I | `results/tables/table1_baseline.md` (last evaluation), `table1b_final_models_nominal.md` (saved models) | `analyse_baseline.py`, `analyse_perturbation.py` |
| Table II | `results/tables/table2_auroc.md`, `hypothesis_test.md`, `horizon_sensitivity.md` | `analyse_perturbation.py` |
| Table III | `results/tables/table4_physical_timing.md`, `physical_timing_tests.md` | `analyse_states.py` |
| Table IV | `results/tables/table3_intervention.md`, `intervention_test.md` | `analyse_intervention.py` |
| Table V | `results/tables/lunar_table_auroc.md`, `lunar_hypothesis_tests.md` | `lunar_analyse.py` |
| LunarLander reproduction and crash rates (text) | `results/tables/lunar_table_reproduction.md`, `lunar_failure_rates.md` | `lunar_analyse.py` |
| Exploratory numbers (spread − speed, independent H3, run times) | `results/tables/lunar_exploratory.md` | `lunar_exploratory.py` |
| Fig. 1 | `figures/fig2_difficulty` | `analyse_perturbation.py` |
| Fig. 2 | `figures/fig3_auroc_with_boundary` | `analyse_states.py` |
| Fig. 3 | `figures/fig4_example_episode` | `analyse_states.py` |
| Fig. 4 | `figures/fig5_intervention` | `analyse_intervention.py` |
| Fig. 5 | `figures/lunar_fig_learning_curves` | `lunar_analyse.py` |
| Fig. 6 | `figures/lunar_fig_auroc` | `lunar_analyse.py` |
| Fig. 7 | `figures/lunar_fig_example_episode` | `lunar_analyse.py` |

File names keep the numbering used while the experiments were run, which differs from the paper's.

## Settings

- Seeds 0–9 for each algorithm; test episodes start from reset seeds 10000–10019.
- RL Zoo CartPole hyperparameters, identical for both algorithms except `n_quantiles: 10` for QR-DQN (see `configs/resolved_*.yml`).
- Test conditions: pole half-length 0.75, 1.5, 2.0 m; gravity 15, 30, 50 m/s²; Gaussian observation noise SD 0.05; 20 episodes each.
- Failure label: the episode terminated (not truncated at 500) within the next 50 steps; 20 and 100 steps as sensitivity checks.
- LunarLander: shifts gravity −2; wind power 10, 15, 20; turbulence power 1, 2; observation noise 0.05, 0.1, 0.2 (chosen by the pilot); failure = crash (reward −100 on the last step); 20 episodes per model and condition.
- Statistics: AUROC per model and condition, averaged over perturbed conditions per seed; 95% percentile bootstrap over seeds (10,000 resamples); pre-set margin 0.10.

## Hardware and runtime

Windows 11 laptop, Intel CPU (32 threads), PyTorch 2.14.1 CPU build, no GPU (details in `results/raw/baseline/system_info.json`). The 20 training runs, four in parallel, took about 40 minutes in total (2.8–11.2 minutes each). Perturbation tests and analysis took under an hour. LunarLander (five runs in parallel, four threads each): a QR-DQN run took 350–367 minutes and a DQN run 26–30 minutes, except DQN seed 9 (355 minutes, probably because the laptop slowed down overnight); 18.3 hours in total (`results/raw/lunar/baseline/run_log.csv`).

## Main results

### CartPole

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

### LunarLander (pre-registered, time-matched AUROC, H = 50)

| Signal | QR-DQN episodes | DQN episodes |
|---|---|---|
| Quantile spread | 0.81 [0.76, 0.86] | – |
| 10-seed ensemble | – | 0.79 [0.75, 0.83] |
| Own action gap (large = warning) | 0.66 [0.64, 0.69] | 0.64 [0.60, 0.68] |
| Impact risk (primary physical) | 0.65 [0.61, 0.69] | 0.79 [0.75, 0.82] |
| Speed | 0.78 [0.75, 0.82] | 0.79 [0.76, 0.82] |

H1 spread − impact risk 0.16 [0.10, 0.21]; H2 spread − own gap 0.15 [0.11, 0.18]; H3 advantage over CartPole 0.15 [0.08, 0.21]: all supported. Exploratory, not pre-registered (`results/tables/lunar_exploratory.md`): spread − speed 0.03 [−0.00, 0.06]; H3 with the environments resampled independently 0.15 [0.08, 0.22]. Reproduction: last evaluation QR-DQN 207.3 ± 83.0 (reference 168 ± 39), DQN 129.9 ± 96.9 (reference 195 ± 28).

## Limitations

The reproduction of RL Zoo's scores is partial, because SB3 performs further updates after the last evaluation, so saved models differ from evaluated ones. DQN agents were weaker than QR-DQN agents. The reversed reading of the action gap, the physical baseline and the time-matched and within-episode AUROCs were added after the first results. The standard AUROC is partly confounded by time (elapsed steps alone score 0.69 on DQN's episodes). The hypotheses were written in a project plan (main experiment) and in `configs/intervention.yml` (follow-up) before the corresponding runs, but were committed together with the results, so the repository history alone cannot prove the order. On LunarLander the two methods use different tuned settings, the primary physical signal is hand-crafted (speed came close), and only one gravity level met the pilot rule. The study uses two environments, ten seeds and 20 episodes per condition; the follow-up uses one fallback and one threshold and does not log why each episode ended. These are simulation results, not clinical evidence.

## Use of generative AI

Claude (Opus 5.5), Anthropic, https://claude.ai, was used to search the literature, write the experiment and analysis scripts, and draft and revise the paper and this README. Claude also worked as an agent with web search and code execution in Anthropic's cloud environment, which it used to check references, test the analysis scripts and render one figure from the raw results I had pushed. I checked, ran and edited all of this work myself. I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

## Licence

This repository is released under the MIT licence (see `LICENSE`). Stable-Baselines3, SB3-Contrib, RL Baselines3 Zoo and Gymnasium are MIT-licensed and are used as installed dependencies.
