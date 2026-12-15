# LunarLander exploratory analyses (not pre-registered)

Time-matched AUROC; mean over 10 seeds [95% bootstrap CI].

## 1. QR-DQN quantile spread minus speed (paired by seed)

- H = 20: 0.05 [0.02, 0.08]
- H = 50: 0.03 [-0.00, 0.06]
- H = 100: 0.01 [-0.02, 0.04]

## 2. H3 with the environments resampled independently

- LunarLander spread - impact risk: 0.16 [0.10, 0.21]
- CartPole spread - boundary distance: 0.01 [-0.03, 0.05]
- Difference, resampled independently: 0.15 [0.08, 0.22]
- Difference, seeds paired by index (pre-registered H3): 0.15 [0.08, 0.21]

## 3. LunarLander training time (from results/raw/lunar/baseline/run_log.csv)

- qrdqn: 10 runs, 349.8-367.1 min each, median 356.1 min, sum 3560 min
- dqn: 10 runs, 25.5-355.2 min each, median 27.6 min, sum 603 min
- first run started 2026-12-14 17:05:56; last run finished 2026-12-15 11:24:11; wall time 18.3 h
