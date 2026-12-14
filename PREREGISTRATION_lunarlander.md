# Pre-registration: LunarLander extension

Written before any LunarLander training run used in the paper. Committed to this repository before the main LunarLander runs, so the commit timestamp records that the questions, hypotheses and analysis below were fixed first. Two pilot runs (QR-DQN and DQN, seed 0) were made beforehand only to check installation, run time and that training learns; their test-time signals were not analysed.

The code that will produce every result is committed together with this document: `configs/lunar_baseline.yml`, `configs/lunar_test.yml`, `scripts/lunar_test.py` and `scripts/lunar_analyse.py` (run all with `run_lunar.bat`). The analysis script implements Sections 4–8 exactly; any later change to it will be visible in the repository history and reported in the paper as a deviation.

## 1. Why this extension

On CartPole, failure is defined by two thresholds on observed variables (|θ| > 12°, |x| > 2.4). A zero-cost distance to these thresholds predicted failure as well as QR-DQN's quantile spread, its action gap and a ten-seed DQN ensemble (time-matched AUROC 0.66–0.68 against 0.65–0.67). This leaves open whether the spread carries information beyond the observed state when failure is **not** a simple threshold on it.

LunarLander-v3 (Gymnasium 1.4.0) is used because a crash depends on a combination of height, vertical and horizontal speed, tilt, angular speed and leg contact, not on one observed variable crossing a limit; it has 8 state variables and 4 actions; and it has built-in parameters for gravity, wind and turbulence with which to shift the dynamics at test time.

## 2. Research question

When LunarLander's dynamics or observations are shifted at test time, does QR-DQN's quantile spread predict an imminent failure better than (a) a hand-crafted physical risk signal and (b) its own action gap, once drift over time is controlled?

## 3. Agents and training (inherited)

- QR-DQN (SB3-Contrib 2.9.2) and DQN (Stable-Baselines3 2.9.2), each with RL Baselines3 Zoo 2.9.2's tuned hyperparameters for LunarLander-v3, unchanged (100,000 environment steps each). The two methods use different tuned settings; both receive the same tuning effort (RL Zoo's), which is reported, not equalised.
- RL Zoo settings as printed by the pilot runs:

| Setting | QR-DQN | DQN |
|---|---|---|
| Environment steps | 100,000 | 100,000 |
| Learning rate | 1.5e-3, linear decay | 6.3e-4 |
| Batch size | 128 | 128 |
| Replay buffer | 100,000 | 50,000 |
| Learning starts | 10,000 | 0 |
| Discount γ | 0.995 | 0.99 |
| Train frequency / gradient steps | every 256 steps / one per step (−1) | every 4 steps / one per step (−1) |
| Target update interval | 1 | 250 |
| Exploration | fraction 0.24, final ε 0.18 | fraction 0.12, final ε 0.10 |
| Network | [256, 256], 170 quantiles | [256, 256] |

- Pilot (seed 0, not used in results): final evaluation 194 for both methods; both peaked at 75,000 steps (QR-DQN 231, DQN 283).
- Seeds 0–9 per method.
- Reproduction target: SB3-Contrib's reported LunarLander results, QR-DQN 168 ± 39 and DQN 195 ± 28. Saved final models and RL Zoo's `best_model.zip` are both reported, as on CartPole.

## 4. Failure label

An episode **fails** if it terminates with the environment's crash penalty (reward −100 on the last step: the lander body touches the ground or the lander leaves the screen, |x| ≥ 1). It succeeds if it terminates because the lander comes to rest. Truncation at 1,000 steps is neither. A step t of an episode of length T is positive if the episode failed and T − t ≤ H, with H = 50 (sensitivity: 20 and 100).

## 5. Signals (fixed now)

Each oriented so that larger = nearer failure.

| Signal | Definition | Role |
|---|---|---|
| Quantile spread | SD of QR-DQN's quantiles for the chosen action | under study |
| QR-DQN action gap | best minus second-best mean value, **large = warning** (direction found on CartPole) | control |
| DQN action gap | as above, from DQN | control |
| DQN ensemble | SD over 10 DQN seeds of Q(s, chosen action) | control (10× cost) |
| **Physical: impact risk** (primary physical baseline) | max(0, −v_y) / max(y, 0.05), downward speed divided by height: large when falling fast close to the ground | control, zero cost |
| Physical: tilt | \|angle\| | secondary |
| Physical: speed | √(v_x² + v_y²) | secondary |
| Elapsed steps t | step index | reference only |

All physical signals use the observation the agent saw. y, v_x, v_y and angle are LunarLander's normalised observation components 1, 2, 3 and 4.

## 6. Test conditions

The nominal environment plus shifted conditions from these families, without retraining: gravity (weaker, e.g. −5; stronger, up to the environment's limit −12), wind (`enable_wind=True`, wind_power 5–20), turbulence (turbulence_power 0.5–2.0), and Gaussian observation noise (SD 0.05–0.1). Candidate levels: gravity −2, −5, −11.99; wind power 5, 10, 15, 20 (no turbulence); turbulence power 0.5, 1, 2 (no wind); observation noise 0.05, 0.1, 0.2. Levels are chosen in a pilot (3 seeds, 5 episodes) by the same rule as on CartPole: keep levels where agents fail in 20–90% of episodes (at most 3 per family, those closest to 50%); if none, the level closest to 50%. The pilot uses only failure rates, never signals. 20 episodes per model and condition, reset seeds 10000–10019.

## 7. Metrics and statistics (as on CartPole)

- Primary metric: **time-matched AUROC** (positive and negative steps compared only at the same step t), averaged per seed over shifted conditions. Standard AUROC and horizon sensitivity are also reported.
- 10 seeds; mean with 95% percentile bootstrap CI over seeds (10,000 resamples, fixed generator seed 0); differences paired by seed.

## 8. Hypotheses

- **H1 (primary).** On LunarLander, the time-matched AUROC of the quantile spread exceeds that of the impact-risk signal, with the 95% CI of the paired difference above 0.
- **H2.** On LunarLander, the spread exceeds its own agent's action gap (time-matched), CI above 0.
- **H3 (contrast).** The spread's advantage over the primary physical signal is larger on LunarLander than on CartPole (0.01 [−0.03, 0.05]).

Outcomes are reported whichever way they fall. If H1 fails, the conclusion is that the spread did not add information beyond simple physics even where failure is not a threshold on the state.

## 9. Known limitations, stated in advance

- The physical baseline is hand-crafted; a better one might exist. It is fixed here before results so that it is not tuned to lose.
- LunarLander with wind is stochastic, so the spread may genuinely reflect randomness in the return; this is part of what is tested.
- One extra environment, 10 seeds, simulated results; not clinical evidence.
