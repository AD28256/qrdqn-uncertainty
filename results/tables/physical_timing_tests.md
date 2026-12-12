# Paired differences (A minus B), per seed, mean over 10 seeds [95% bootstrap CI]

- qrdqn, standard: spread_sd - boundary = 0.01 [-0.04, 0.07] -> no clear difference
- qrdqn, within-episode: spread_sd - boundary = -0.05 [-0.13, 0.04] -> no clear difference
- qrdqn, time-matched: spread_sd - boundary = 0.01 [-0.03, 0.05] -> no clear difference
- qrdqn, standard: spread_sd - gap = 0.02 [-0.03, 0.06] -> no clear difference
- qrdqn, within-episode: spread_sd - gap = 0.09 [0.05, 0.12] -> A higher
- qrdqn, time-matched: spread_sd - gap = 0.02 [-0.01, 0.05] -> no clear difference
- dqn, standard: ensemble_sd - boundary = -0.00 [-0.08, 0.07] -> no clear difference
- dqn, within-episode: ensemble_sd - boundary = 0.04 [-0.06, 0.16] -> no clear difference
- dqn, time-matched: ensemble_sd - boundary = -0.03 [-0.11, 0.07] -> no clear difference
- dqn, standard: ensemble_sd - gap = 0.09 [-0.05, 0.22] -> no clear difference
- dqn, within-episode: ensemble_sd - gap = 0.24 [0.08, 0.40] -> A higher
- dqn, time-matched: ensemble_sd - gap = 0.08 [-0.05, 0.22] -> no clear difference
