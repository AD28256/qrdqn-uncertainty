Time-matched AUROC by horizon H, mean over 10 seeds.

| Agent | Signal | H = 20 | H = 50 | H = 100 |
|---|---|---|---|---|
| QR-DQN | Elapsed steps t (reference) | 0.50 | 0.50 | 0.50 |
| QR-DQN | QR-DQN quantile spread | 0.83 | 0.81 | 0.75 |
| QR-DQN | QR-DQN action gap (large = warning) | 0.71 | 0.66 | 0.62 |
| QR-DQN | Physical: impact risk (primary) | 0.69 | 0.65 | 0.60 |
| QR-DQN | Physical: |tilt| | 0.64 | 0.66 | 0.64 |
| QR-DQN | Physical: speed | 0.78 | 0.78 | 0.74 |
| DQN | Elapsed steps t (reference) | 0.50 | 0.50 | 0.50 |
| DQN | DQN 10-seed ensemble | 0.88 | 0.79 | 0.68 |
| DQN | DQN action gap (large = warning) | 0.72 | 0.64 | 0.59 |
| DQN | Physical: impact risk (primary) | 0.88 | 0.79 | 0.65 |
| DQN | Physical: |tilt| | 0.57 | 0.58 | 0.62 |
| DQN | Physical: speed | 0.78 | 0.79 | 0.69 |
