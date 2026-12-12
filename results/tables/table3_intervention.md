Failure rate over perturbed conditions, mean over 10 seeds [95% bootstrap CI]. Alarm switch: the Lecture 5 rule acts on steps where the signal exceeds the model's 90th-percentile nominal value. Random switch: the rule acts at random steps at the same rate.

| Trigger signal | Agent alone: failure % | Alarm switch: failure % | Random switch: failure % | Steps handed to rule % | Alarm minus random (pp) |
|---|---|---|---|---|---|
| QR-DQN quantile spread | 46.6 [32.9, 62.9] | 75.1 [62.2, 88.1] | 42.8 [26.6, 60.7] | 59.9 [46.4, 73.0] | 32.3 [15.4, 48.1] |
| QR-DQN action gap | 46.6 [33.1, 62.6] | 63.6 [49.6, 78.4] | 42.1 [29.1, 57.6] | 62.7 [48.6, 76.3] | 21.6 [11.6, 31.4] |
| DQN action gap | 75.9 [57.9, 92.1] | 80.2 [64.1, 93.6] | 66.9 [46.9, 87.1] | 46.7 [31.4, 62.4] | 13.3 [4.1, 24.0] |
| DQN 10-seed ensemble | 75.9 [57.4, 92.1] | 91.1 [79.2, 99.8] | 69.1 [49.8, 87.9] | 36.3 [17.7, 56.1] | 22.0 [7.9, 37.3] |
| Rule alone (reference) | – | – | – | 100 | failure 28.6% |
