"""NeuroMem v2.0 — Personalized Cognitive Spaced-Repetition Engine.

Pure Python 3.10+ standard-library implementation combining:
- FSRS-6 21-parameter power-law DSR memory core
- ARTS / ACT-R response-time fluency modulation
- Sleep-dependent systems consolidation bonus
- SSP-MMC exam-deadline horizon compression
- Intra-session cognitive fatigue compensation
- Anti-interference orthographic/semantic queue interleaving
- Empirical Bayes / MAP per-user brain calibration & circadian profiling
"""

from .core import (
    FSRS6_DEFAULT_WEIGHTS,
    estimate_retention_neuromem,
    format_minutes_label,
    optimize_user_decay,
    preview_neuromem,
    retrievability,
    schedule_neuromem,
    stage_from_stability,
    stage_label,
)
from .personalizer import (
    SUBJECT_PROFILES,
    calibrate_user_brain,
    get_subject_profile,
    update_online_rt_ema,
)
from .queue_engine import rank_study_candidates

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "FSRS6_DEFAULT_WEIGHTS",
    "SUBJECT_PROFILES",
    "retrievability",
    "schedule_neuromem",
    "preview_neuromem",
    "estimate_retention_neuromem",
    "optimize_user_decay",
    "stage_from_stability",
    "stage_label",
    "format_minutes_label",
    "get_subject_profile",
    "calibrate_user_brain",
    "update_online_rt_ema",
    "rank_study_candidates",
]
