# Changelog

## v2.0.0 (2026-12-18)
- **Empirical Bayes / MAP Brain Personalizer (`neuromem.personalizer`)**:
  - Added `calibrate_user_brain` to jointly optimize personal forgetting decay (`w_decay`), stability multiplier (`stability_scale`), and difficulty bias (`difficulty_bias`) via multi-pass coordinate descent + golden-section search with L2 Gaussian shrinkage toward FSRS-6 priors.
  - Added UTC+8 24-hour circadian accuracy profiling (`peak_hours`, `hourly_stats`), online response-time EMA (`update_online_rt_ema`), and `0–30` day personal vs. population forgetting curve generation.
  - Added subject-specific cognitive baselines (`SUBJECT_PROFILES` for `vocab`, `anatomy`, `physiology`, `politics`).
- **Core Scheduler Integration (`neuromem.core`)**:
  - Integrated optional `user_profile` and `subject` parameters across `schedule_neuromem`, `preview_neuromem`, and `estimate_retention_neuromem` while preserving 100% backward compatibility.
- **Open-Source Release**:
  - Packaged as pure Python 3.10+ stdlib-only library under `PolyForm Noncommercial License 1.0.0`.
  - Added `RESEARCH.md`, `DISCLAIMER.md`, `CITATION.cff`, `examples/quickstart.py`, and CI workflow.

## v1.0.0 (2026-12-18)
- Initial 6-pillar NeuroMem engine (`core.py` + `queue_engine.py`) and 150-learner × 45-day Monte-Carlo benchmark suite.
