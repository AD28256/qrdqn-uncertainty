AUROC for predicting a crash within 50 steps, mean over 10 seeds [95% bootstrap CI], each seed averaged over the shifted conditions. Time-matched (primary): positive and negative steps compared only at the same step t. Each block uses that agent's episodes.

| Agent | Signal | Standard AUROC | Time-matched AUROC |
|---|---|---|---|
| QR-DQN | Elapsed steps t (reference) | 0.45 [0.39, 0.50] | 0.50 [0.50, 0.50] |
| QR-DQN | QR-DQN quantile spread | 0.84 [0.80, 0.87] | 0.81 [0.76, 0.86] |
| QR-DQN | QR-DQN action gap (large = warning) | 0.70 [0.68, 0.72] | 0.66 [0.64, 0.69] |
| QR-DQN | Physical: impact risk (primary) | 0.69 [0.65, 0.74] | 0.65 [0.61, 0.69] |
| QR-DQN | Physical: |tilt| | 0.72 [0.69, 0.75] | 0.66 [0.63, 0.69] |
| QR-DQN | Physical: speed | 0.79 [0.76, 0.82] | 0.78 [0.75, 0.82] |
| DQN | Elapsed steps t (reference) | 0.46 [0.38, 0.54] | 0.50 [0.50, 0.50] |
| DQN | DQN 10-seed ensemble | 0.89 [0.88, 0.91] | 0.79 [0.75, 0.83] |
| DQN | DQN action gap (large = warning) | 0.71 [0.68, 0.74] | 0.64 [0.60, 0.68] |
| DQN | Physical: impact risk (primary) | 0.86 [0.83, 0.89] | 0.79 [0.75, 0.82] |
| DQN | Physical: |tilt| | 0.72 [0.64, 0.78] | 0.58 [0.49, 0.66] |
| DQN | Physical: speed | 0.83 [0.81, 0.86] | 0.79 [0.76, 0.82] |
