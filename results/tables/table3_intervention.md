Failure rate over perturbed conditions, mean over 10 seeds [95% bootstrap CI]. Alarm switch: the Lecture 5 rule acts on steps where the signal exceeds the model's 90th-percentile nominal value. Random switch: the rule acts at random steps at the same rate.

| Trigger signal | Agent alone: failure % | Alarm switch: failure % | Random switch: failure % | Steps handed to rule % | Alarm minus random (pp) |
|---|---|---|---|---|---|
| QR-DQN quantile spread | 46.6 [32.8, 63.0] | 75.1 [62.1, 87.9] | 42.8 [26.6, 60.9] | 59.9 [46.6, 73.3] | 32.3 [15.4, 48.1] |
| QR-DQN action gap | 46.6 [32.8, 63.0] | 63.6 [49.6, 78.2] | 42.1 [29.1, 58.1] | 62.7 [48.4, 76.2] | 21.6 [11.5, 31.1] |
| DQN action gap | 75.9 [57.1, 92.2] | 80.2 [63.9, 93.6] | 66.9 [46.1, 86.8] | 46.7 [31.4, 62.9] | 13.3 [4.5, 23.6] |
| DQN 10-seed ensemble | 75.9 [57.1, 92.2] | 91.1 [78.9, 99.7] | 69.1 [49.4, 87.6] | 36.3 [17.6, 56.5] | 22.0 [7.9, 37.3] |
| Rule alone (reference) | – | – | – | 100 | failure 28.6% |
