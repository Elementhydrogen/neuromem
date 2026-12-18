# NeuroMem v1 Benchmark Report

- **Population**: 150 learners × 120 cards = 18,000 card trajectories
- **Horizon**: 45 days (Exam Day = Day 45)
- **Ground-truth dynamics**: Power-law forgetting (`true_decay ~ Uniform(0.12, 0.28)`), RT-correlated latent strength, overnight sleep consolidation bonus (`S < 7d`), and orthographic interference penalty on confusable pairs.

| Algorithm | Log Loss (↓) | Binned Calibration RMSE (↓) | Exam-Day Recall % (Day 45) (↑) | Total Reviews / Learner |
| --- | ---: | ---: | ---: | ---: |
| **Legacy Ebbinghaus** | 2.9973 | 0.5003 | 96.17% | 1154.1 |
| **Classic SM-2** | 0.4342 | 0.0274 | 89.80% | 692.1 |
| **Vanilla FSRS-6** | 0.4720 | 0.0539 | 85.03% | 596.6 |
| **NeuroMem v1** | 0.4687 | 0.0641 | 95.97% | 720.1 |
