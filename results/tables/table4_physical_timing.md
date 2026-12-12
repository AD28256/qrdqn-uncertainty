AUROC over the seven perturbed conditions, H = 50, mean over 10 seeds [95% bootstrap CI]. Standard: all steps (as Table 2). Within-episode: inside failed episodes only, last 50 steps vs earlier steps (drift over time also scores here: elapsed steps = 1.0). Time-matched: positive and negative steps compared only at the same step t (elapsed steps = 0.5). Physical signals use the observation the agent saw.

| Agent | Signal | Standard AUROC | Within-episode AUROC | Time-matched AUROC | Failed episodes used |
|---|---|---|---|---|---|
| QR-DQN | Reference: elapsed steps t | 0.53 [0.39, 0.66] | 1.00 [1.00, 1.00] | 0.50 [0.50, 0.50] | 514 |
| QR-DQN | QR-DQN quantile spread | 0.71 [0.67, 0.76] | 0.72 [0.63, 0.80] | 0.67 [0.65, 0.70] | 514 |
| QR-DQN | QR-DQN action gap (large = warning) | 0.69 [0.65, 0.74] | 0.63 [0.55, 0.71] | 0.65 [0.62, 0.69] | 514 |
| QR-DQN | Physical: distance to boundary | 0.70 [0.63, 0.77] | 0.76 [0.71, 0.82] | 0.66 [0.61, 0.71] | 514 |
| QR-DQN | Physical: |pole angle| | 0.64 [0.57, 0.71] | 0.62 [0.54, 0.69] | 0.61 [0.56, 0.65] | 514 |
| QR-DQN | Physical: |angular velocity| | 0.60 [0.54, 0.65] | 0.53 [0.47, 0.60] | 0.60 [0.57, 0.63] | 514 |
| DQN | Reference: elapsed steps t | 0.69 [0.59, 0.80] | 1.00 [1.00, 1.00] | 0.50 [0.50, 0.50] | 723 |
| DQN | DQN 10-seed ensemble | 0.71 [0.59, 0.84] | 0.81 [0.67, 0.92] | 0.65 [0.53, 0.78] | 723 |
| DQN | DQN action gap (large = warning) | 0.63 [0.57, 0.68] | 0.57 [0.49, 0.64] | 0.57 [0.54, 0.60] | 723 |
| DQN | Physical: distance to boundary | 0.72 [0.62, 0.82] | 0.77 [0.67, 0.87] | 0.68 [0.57, 0.80] | 723 |
| DQN | Physical: |pole angle| | 0.54 [0.44, 0.64] | 0.49 [0.36, 0.61] | 0.55 [0.47, 0.64] | 723 |
| DQN | Physical: |angular velocity| | 0.52 [0.44, 0.61] | 0.48 [0.39, 0.58] | 0.53 [0.50, 0.57] | 723 |
