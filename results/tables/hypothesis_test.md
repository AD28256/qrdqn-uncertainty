# Hypothesis test (horizon 50, margin 0.1)

- QR-DQN quantile spread (SD) minus DQN action gap, small = doubt: 0.34 [0.27, 0.43] over 10 seed pairs -> supported
- QR-DQN quantile spread (SD) minus DQN 10-seed ensemble SD: 0.00 [-0.12, 0.12] over 10 seed pairs -> not supported (CI includes 0)
- QR-DQN quantile spread (SD) minus QR-DQN action gap, small = doubt: 0.41 [0.32, 0.49] over 10 seed pairs -> supported
- QR-DQN quantile spread (SD) minus DQN action gap, large = warning (post hoc): 0.09 [0.03, 0.16] over 10 seed pairs -> better, but below the margin
- QR-DQN quantile spread (SD) minus QR-DQN action gap, large = warning (post hoc): 0.02 [-0.03, 0.06] over 10 seed pairs -> not supported (CI includes 0)

The first three lines are the pre-registered comparisons. Lines marked post hoc reverse the sign of the action gap after the results showed it rises, not falls, before failure.

Pairs match QR-DQN seed k with DQN seed k; the two agents act differently, so this is a comparison of agent-plus-signal, not of signals on identical states.