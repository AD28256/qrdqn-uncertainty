# Pre-registered tests (PREREGISTRATION_lunarlander.md), H = 50, time-matched AUROC

- H1  QR-DQN spread minus impact risk: 0.16 [0.10, 0.21] -> supported (CI above 0)
- H2  QR-DQN spread minus QR-DQN action gap: 0.15 [0.11, 0.18] -> supported (CI above 0)
- H3  (LunarLander spread - impact) minus (CartPole spread - boundary), paired by seed index: 0.15 [0.08, 0.21] -> supported (CI above 0)

Secondary (not pre-registered as hypotheses):
- DQN ensemble minus impact risk: 0.01 [-0.06, 0.06] -> not supported (CI includes 0)
- DQN ensemble minus DQN action gap: 0.15 [0.12, 0.19] -> supported (CI above 0)
- H1 on the standard AUROC: 0.15 [0.09, 0.20] -> supported (CI above 0)
