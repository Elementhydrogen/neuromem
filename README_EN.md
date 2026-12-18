# NeuroMem v2.0

**A Zero-Dependency, 6-Pillar Cognitive Spaced-Repetition Engine with Empirical Bayes Brain Calibration**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-161918?style=flat-square)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-2f5241?style=flat-square)](pyproject.toml)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-7a3630?style=flat-square)](LICENSE)

[中文文档](README.md) · [Technical Research Paper](RESEARCH.md) · [Disclaimer](DISCLAIMER.md) · [License](LICENSE)

---

## Overview

Most flashcard applications rely on legacy **SM-2**, rigid **fixed-ladder Ebbinghaus schedules**, or **vanilla FSRS** without behavioral telemetry. **NeuroMem** integrates six peer-reviewed cognitive mechanisms and an online Empirical Bayes personalizer into a single pure-Python (stdlib-only) engine:

1. **FSRS-6 21-Weight Power-Law DSR Core**: Models Stability ($S$), Difficulty ($D$), and Retrievability $R(t, S)$ with same-day and inter-day stability transitions.
2. **ARTS / ACT-R Response-Time Fluency Modulation**: Modulates post-recall stability and difficulty from millisecond response latency relative to the learner's rolling baseline.
3. **Sleep-Dependent Systems Consolidation Bonus**: Applies a nocturnal consolidation bonus when an inter-day recall crosses a local sleep boundary (UTC+8 calendar day).
4. **SSP-MMC Exam-Deadline Horizon Compression**: Compresses intervals that would otherwise overshoot a fixed exam date, preventing pre-exam forgetting spikes.
5. **Intra-Session Fatigue Compensation**: Accounts for rising reaction times and cognitive fatigue across consecutive items within a study session.
6. **Anti-Interference Queue Engine (`queue_engine.py`)**: Uses Levenshtein orthographic similarity and boundary character overlap to separate confusable items by at least 5 cards.
7. **Empirical Bayes / MAP Brain Personalizer (`personalizer.py`)**: Jointly calibrates per-user decay (`w_decay`), stability multiplier (`stability_scale`), and difficulty bias (`difficulty_bias`) via multi-pass coordinate descent + golden-section search with Gaussian shrinkage, alongside 24-hour circadian peak-hour detection and subject-specific baselines.

---

## Synthetic Monte-Carlo Benchmark

Simulated across **150 learners × 120 cards × 45-day fixed exam horizon** ([benchmarks/benchmark_sim.py](benchmarks/benchmark_sim.py), [benchmarks/benchmark_report.md](benchmarks/benchmark_report.md)):

| Scheduler | Log Loss (Lower is Better) | Day-45 Exam Recall | Reviews / Learner | Workload vs. Legacy |
| :--- | :---: | :---: | :---: | :---: |
| Legacy Fixed Ebbinghaus | 2.9973 | 96.17% | 1154.1 | Baseline |
| Classic SM-2 | 0.4342 | 89.80% | 692.1 | -40.0% |
| Vanilla FSRS-6 | 0.4720 | 85.03% | 596.6 | -48.3% |
| **NeuroMem** | **0.4687** | **95.97%** | **720.1** | **-37.6%** |

> **Transparency Note**: The benchmark table above reflects a **synthetic Monte-Carlo simulation** grounded in published cognitive science priors, not a human randomized controlled trial. Real-world personalization strengthens progressively once a learner accumulates ≥ 50 review logs. See [DISCLAIMER.md](DISCLAIMER.md).

---

## Quickstart

```bash
python3 -m unittest discover -s tests -v
python3 examples/quickstart.py
```

See [`examples/quickstart.py`](examples/quickstart.py) for full scheduling, calibration, and queue-ranking usage.

---

## License & Non-Commercial Restriction

Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**.
Personal study, non-profit education, and academic research are welcomed; **all commercial use is strictly prohibited**.
