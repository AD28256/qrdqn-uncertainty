Saved final models (the ones used in every test), 20 episodes each on unmodified CartPole-v1, reset seeds as in the main experiment.

| Method | Seed | Mean return | Episodes reaching 500 |
|---|---|---|---|
| dqn | 0 | 500.0 | 20/20 |
| dqn | 1 | 500.0 | 20/20 |
| dqn | 2 | 500.0 | 20/20 |
| dqn | 3 | 500.0 | 20/20 |
| dqn | 4 | 144.7 | 0/20 |
| dqn | 5 | 244.1 | 0/20 |
| dqn | 6 | 246.2 | 0/20 |
| dqn | 7 | 106.8 | 0/20 |
| dqn | 8 | 156.7 | 0/20 |
| dqn | 9 | 500.0 | 20/20 |
| qrdqn | 0 | 500.0 | 20/20 |
| qrdqn | 1 | 173.7 | 0/20 |
| qrdqn | 2 | 500.0 | 20/20 |
| qrdqn | 3 | 500.0 | 20/20 |
| qrdqn | 4 | 500.0 | 20/20 |
| qrdqn | 5 | 500.0 | 20/20 |
| qrdqn | 6 | 500.0 | 20/20 |
| qrdqn | 7 | 500.0 | 20/20 |
| qrdqn | 8 | 500.0 | 20/20 |
| qrdqn | 9 | 500.0 | 20/20 |

| Method | Mean ± SD over seeds | Seeds with every episode at 500 |
|---|---|---|
| dqn | 339.8 ± 173.9 | 5/10 |
| qrdqn | 467.4 ± 103.2 | 9/10 |
