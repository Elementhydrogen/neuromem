"""Realistic human-memory benchmark comparing Legacy Ebbinghaus, Classic SM-2,
Vanilla FSRS-6, and NeuroMem v1 (full 6-pillar engine + anti-interference queue).

Run directly:
    python3 benchmark_sim.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import random
from typing import Any

from neuromem.core import (
    FSRS6_DEFAULT_WEIGHTS,
    TZ_UTC8,
    _decay_factor,
    _initial_difficulty,
    _initial_stability,
    _interday_recall_stability,
    _next_difficulty,
    _post_lapse_stability,
    _same_day_stability,
    optimize_user_decay,
    retrievability,
    schedule_neuromem,
)
from neuromem.queue_engine import orthographic_similarity, rank_study_candidates

# ---------------------------------------------------------------------------
# Benchmark configuration
# ---------------------------------------------------------------------------
SEED = 20261218
N_LEARNERS = 150
N_CARDS = 120
HORIZON_DAYS = 45
NEW_CARDS_PER_DAY = 6  # 120 cards introduced over Days 0..19
MAX_DAILY_REVIEWS = 100

LEGACY_LADDER_MINUTES = [
    0,       # stage 0: unlearned
    5,       # stage 1: 5m
    30,      # stage 2: 30m
    720,     # stage 3: 12h
    1440,    # stage 4: 1d
    2880,    # stage 5: 2d
    5760,    # stage 6: 4d
    10080,   # stage 7: 7d
    21600,   # stage 8: 15d
    43200,   # stage 9: 30d
    86400,   # stage 10: 60d
]

CONFUSABLE_GROUPS = [
    ("adapt", "adopt"),
    ("affect", "effect"),
    ("emigrate", "immigrate"),
    ("compliment", "complement"),
    ("stationery", "stationary"),
    ("principal", "principle"),
    ("elicit", "illicit"),
    ("discrete", "discreet"),
    ("council", "counsel"),
    ("allusion", "illusion"),
    ("precede", "proceed"),
    ("ensure", "insure"),
    ("accept", "except"),
    ("desert", "dessert"),
    ("loose", "lose"),
    ("quiet", "quite"),
    ("advice", "advise"),
    ("conscience", "conscious"),
    ("persevere", "preserve"),
    ("statue", "statute"),
    ("eminent", "imminent"),
    ("veracious", "voracious"),
    ("prosecute", "persecute"),
    ("defer", "differ"),
]

DISTINCT_WORDS = [
    "abundant", "beacon", "cascade", "diligent", "eclipse", "fragile", "glacier",
    "harmony", "ignite", "javelin", "kinetic", "lantern", "meadow", "nebula",
    "orchard", "paradox", "quantum", "radiant", "summit", "triumph", "umbrella",
    "velocity", "whisper", "xenon", "yonder", "zenith", "alchemy", "bastion",
    "citadel", "dynamo", "emerald", "falcon", "granite", "horizon", "impulse",
    "journey", "kingdom", "labyrinth", "monarch", "nucleus", "obsidian", "pioneer",
    "quarry", "resilient", "sanctuary", "tempest", "universe", "vanguard", "walnut",
    "zephyr", "anchor", "brisk", "canyon", "dolphin", "ember", "forest", "gravity",
    "harbor", "island", "jasmine", "kestrel", "lagoon", "marble", "nectar", "oasis",
    "pebble", "quiver", "ripple", "sapphire", "timber", "uplift", "valley",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def build_deck(n_cards: int) -> list[str]:
    """Create a 120-card vocabulary deck with 48 confusable twins + 72 distinct words."""
    fronts: list[str] = []
    for a, b in CONFUSABLE_GROUPS:
        fronts.append(a)
        fronts.append(b)
    for w in DISTINCT_WORDS:
        if len(fronts) >= n_cards:
            break
        fronts.append(w)
    while len(fronts) < n_cards:
        fronts.append(f"term_{len(fronts):03d}")
    return fronts[:n_cards]


# ---------------------------------------------------------------------------
# Ground-truth human memory simulator
# ---------------------------------------------------------------------------
def simulate_human_review(
    rng: random.Random,
    truth: dict[str, Any],
    front: str,
    recent_fronts: list[str],
    now_dt: datetime,
    true_decay: float,
    user_median_rt_ms: float,
    session_step: int,
) -> tuple[int, float, bool]:
    """Simulate a learner's recall, response time, and latent stability update.

    Returns (rating, response_time_ms, recalled).
    """
    is_new = truth["reps"] == 0
    if is_new:
        # Initial exposure: 82% chance of immediate short-term encoding success
        r_eff = 0.82
        recalled = rng.random() < r_eff
        fluency = rng.gauss(0.0, 1.0)
        if not recalled:
            rating = 1
            rt_ms = user_median_rt_ms * rng.uniform(1.45, 2.35)
            truth["stability"] = rng.uniform(0.20, 0.38)
        elif fluency > 0.75:
            rating = 4
            rt_ms = user_median_rt_ms * rng.uniform(0.42, 0.65)
            truth["stability"] = rng.uniform(3.8, 6.2)
        elif fluency < -0.75:
            rating = 2
            rt_ms = user_median_rt_ms * rng.uniform(1.55, 2.15)
            truth["stability"] = rng.uniform(0.75, 1.35)
        else:
            rating = 3
            rt_ms = user_median_rt_ms * rng.uniform(0.75, 1.28)
            truth["stability"] = rng.uniform(1.7, 2.9)

        truth["reps"] = 1
        truth["last_reviewed_at"] = now_dt
        return rating, _clamp(rt_ms, 350.0, 25000.0), recalled

    elapsed_days = max(0.0, (now_dt - truth["last_reviewed_at"]).total_seconds() / 86400.0)
    r_base = retrievability(elapsed_days, truth["stability"], decay=true_decay)

    # Orthographic interference penalty if confusable card appeared in recent 3 items
    max_sim = 0.0
    for rf in recent_fronts[-3:]:
        sim = orthographic_similarity(front, rf)
        if sim > max_sim:
            max_sim = sim
    if max_sim > 0.35:
        r_eff = _clamp(r_base * (1.0 - 0.24 * max_sim), 0.02, 0.995)
    else:
        r_eff = r_base

    recalled = rng.random() < r_eff
    crossed_sleep = truth["last_reviewed_at"].date() < now_dt.date()

    # Cognitive fatigue slightly increases hesitation late in long sessions
    fatigue_rt_mult = 1.12 if session_step > 35 else 1.0

    if not recalled:
        rating = 1
        rt_ms = user_median_rt_ms * rng.uniform(1.50, 2.50) * fatigue_rt_mult
        truth["stability"] = max(0.18, truth["stability"] * rng.uniform(0.28, 0.48))
    else:
        # Latent fluency correlates with retrievability & hidden trace strength
        fluency = rng.gauss(0.35 * (r_eff - 0.75), 0.85)
        diff_factor = (11.0 - truth["difficulty"]) / 9.0
        base_gain = (
            1.0
            + 0.95
            * diff_factor
            * (truth["stability"] ** -0.20)
            * (1.0 + 1.85 * (1.0 - r_eff))
        )

        if r_eff > 0.78 and fluency > 0.65:
            # Fluent fast recall -> strong hidden trace
            rating = 4 if rng.random() < 0.45 else 3
            rt_ms = user_median_rt_ms * rng.uniform(0.42, 0.66) * fatigue_rt_mult
            strength_mult = 1.16
        elif fluency < -0.65 or r_eff < 0.62:
            # Hesitant slow recall -> fragile trace
            rating = 2 if rng.random() < 0.35 else 3
            rt_ms = user_median_rt_ms * rng.uniform(1.85, 2.45) * fatigue_rt_mult
            strength_mult = 0.76
        else:
            rating = 3
            rt_ms = user_median_rt_ms * rng.uniform(0.75, 1.32) * fatigue_rt_mult
            strength_mult = 1.0

        new_s = truth["stability"] * (1.0 + (base_gain - 1.0) * strength_mult)

        # Overnight sleep consolidation boost on early-stage traces
        if crossed_sleep and 0.1 < truth["stability"] < 7.0:
            new_s *= 1.12

        truth["stability"] = max(0.20, new_s)

    truth["reps"] += 1
    truth["last_reviewed_at"] = now_dt
    return rating, _clamp(rt_ms, 350.0, 25000.0), recalled


# ---------------------------------------------------------------------------
# Baseline schedulers (Legacy Ebbinghaus, Classic SM-2, Vanilla FSRS-6)
# ---------------------------------------------------------------------------
def step_legacy_ebbinghaus(
    state: dict[str, Any],
    rating: int,
    now_dt: datetime,
) -> tuple[float | None, dict[str, Any]]:
    """Return (predicted_p_before_review, updated_state)."""
    pred_p: float | None = None
    if state["reps"] > 0:
        elapsed_days = max(0.0, (now_dt - state["last_reviewed_at"]).total_seconds() / 86400.0)
        ivl_days = max(5.0 / 1440.0, LEGACY_LADDER_MINUTES[state["stage"]] / 1440.0)
        pred_p = _clamp(math.exp(-0.15 * elapsed_days / ivl_days), 1e-6, 1.0 - 1e-6)

    if state["reps"] == 0:
        stage = 1 if rating >= 2 else 1
    elif rating == 1:
        stage = max(1, state["stage"] - 2)
    else:
        stage = min(len(LEGACY_LADDER_MINUTES) - 1, state["stage"] + 1)

    ivl_min = LEGACY_LADDER_MINUTES[stage]
    new_state = {
        "stage": stage,
        "reps": state["reps"] + 1,
        "last_reviewed_at": now_dt,
        "due_at": now_dt + timedelta(minutes=ivl_min),
    }
    return pred_p, new_state


def step_sm2(
    state: dict[str, Any],
    rating: int,
    now_dt: datetime,
) -> tuple[float | None, dict[str, Any]]:
    """Classic SM-2 with EF starting at 2.5 and intervals 1d, 6d, EF*I."""
    pred_p: float | None = None
    if state["reps"] > 0:
        elapsed_days = max(0.0, (now_dt - state["last_reviewed_at"]).total_seconds() / 86400.0)
        ivl_days = max(0.5, state["interval_days"])
        pred_p = _clamp(0.9 ** (elapsed_days / ivl_days), 1e-6, 1.0 - 1e-6)

    q_map = {1: 1, 2: 3, 3: 4, 4: 5}
    q = q_map[rating]
    ef = state["ef"] + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    ef = max(1.3, ef)

    if rating == 1:
        reps = 0
        ivl_days = 1.0
    else:
        reps = state["reps"] + 1
        if reps == 1:
            ivl_days = 1.0
        elif reps == 2:
            ivl_days = 6.0
        else:
            ivl_days = round(state["interval_days"] * ef, 2)

    new_state = {
        "ef": ef,
        "reps": reps,
        "total_reps": state["total_reps"] + 1,
        "interval_days": ivl_days,
        "last_reviewed_at": now_dt,
        "due_at": now_dt + timedelta(days=ivl_days),
    }
    return pred_p, new_state


def step_vanilla_fsrs6(
    state: dict[str, Any],
    rating: int,
    now_dt: datetime,
    target_retention: float = 0.90,
) -> tuple[float | None, dict[str, Any]]:
    """Vanilla FSRS-6: no RT modulation, no sleep bonus, no deadline compression."""
    w = FSRS6_DEFAULT_WEIGHTS
    decay = w[20]
    pred_p: float | None = None

    if state["reps"] == 0:
        s_next = _initial_stability(rating, w)
        d_next = _initial_difficulty(rating, w)
    else:
        elapsed_days = max(0.0, (now_dt - state["last_reviewed_at"]).total_seconds() / 86400.0)
        r_before = retrievability(elapsed_days, state["stability"], decay=decay)
        pred_p = _clamp(r_before, 1e-6, 1.0 - 1e-6)
        d_next = _next_difficulty(state["difficulty"], rating, w, session_step=1)
        if elapsed_days < 1.0 and state["last_reviewed_at"].date() == now_dt.date():
            s_next = _same_day_stability(state["stability"], rating, w)
        elif rating >= 2:
            s_next = _interday_recall_stability(state["stability"], state["difficulty"], r_before, rating, w)
        else:
            s_next = _post_lapse_stability(state["stability"], state["difficulty"], r_before, w)

    factor = _decay_factor(decay)
    opt_days = (s_next / factor) * (target_retention ** (-1.0 / decay) - 1.0)
    opt_days = max(1.0 / 1440.0, opt_days)
    ivl_min = 10 if rating == 1 else max(1, int(round(opt_days * 1440.0)))

    new_state = {
        "stability": s_next,
        "difficulty": d_next,
        "reps": state["reps"] + 1,
        "last_reviewed_at": now_dt,
        "due_at": now_dt + timedelta(minutes=ivl_min),
    }
    return pred_p, new_state


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
def compute_metrics(
    preds: list[float],
    labels: list[int],
    exam_recalls: list[float],
    total_reviews: int,
    n_learners: int,
) -> dict[str, float]:
    eps = 1e-7
    n = len(preds)
    log_loss = 0.0
    bins_sum_p = [0.0] * 10
    bins_sum_y = [0.0] * 10
    bins_cnt = [0] * 10

    for p, y in zip(preds, labels):
        pc = _clamp(p, eps, 1.0 - eps)
        log_loss -= y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)
        b = min(9, int(pc * 10.0))
        bins_sum_p[b] += pc
        bins_sum_y[b] += y
        bins_cnt[b] += 1

    log_loss /= max(1, n)

    calib_mse = 0.0
    for b in range(10):
        cnt = bins_cnt[b]
        if cnt > 0:
            mean_p = bins_sum_p[b] / cnt
            mean_y = bins_sum_y[b] / cnt
            calib_mse += (cnt / max(1, n)) * ((mean_p - mean_y) ** 2)
    calib_rmse = math.sqrt(calib_mse)

    exam_recall_pct = 100.0 * sum(exam_recalls) / max(1, len(exam_recalls))
    reviews_per_learner = total_reviews / max(1, n_learners)

    return {
        "log_loss": log_loss,
        "calib_rmse": calib_rmse,
        "exam_recall_pct": exam_recall_pct,
        "reviews_per_learner": reviews_per_learner,
    }


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------
def run_benchmark() -> dict[str, dict[str, float]]:
    master_rng = random.Random(SEED)
    deck = build_deck(N_CARDS)
    start_dt = datetime(2026, 1, 1, 9, 0, tzinfo=TZ_UTC8)
    exam_dt = start_dt + timedelta(days=HORIZON_DAYS)

    # Pre-generate identical learner & card ground-truth parameters across all 4 algorithms
    learners = []
    for _ in range(N_LEARNERS):
        true_decay = master_rng.uniform(0.12, 0.28)
        median_rt = master_rng.uniform(2200.0, 3400.0)
        card_diffs = [master_rng.uniform(2.0, 8.5) for _ in range(N_CARDS)]
        seed_offset = master_rng.randint(0, 10**9)
        learners.append((true_decay, median_rt, card_diffs, seed_offset))

    algorithms = [
        "Legacy Ebbinghaus",
        "Classic SM-2",
        "Vanilla FSRS-6",
        "NeuroMem v1",
    ]
    results: dict[str, dict[str, float]] = {}

    for algo_name in algorithms:
        all_preds: list[float] = []
        all_labels: list[int] = []
        all_exam_recalls: list[float] = []
        total_reviews = 0

        for true_decay, median_rt, card_diffs, seed_offset in learners:
            rng = random.Random(seed_offset)
            truths = [
                {"stability": 0.0, "difficulty": card_diffs[c], "reps": 0, "last_reviewed_at": None}
                for c in range(N_CARDS)
            ]

            if algo_name == "Legacy Ebbinghaus":
                states = [
                    {"stage": 0, "reps": 0, "last_reviewed_at": None, "due_at": None}
                    for _ in range(N_CARDS)
                ]
            elif algo_name == "Classic SM-2":
                states = [
                    {
                        "ef": 2.5,
                        "reps": 0,
                        "total_reps": 0,
                        "interval_days": 0.0,
                        "last_reviewed_at": None,
                        "due_at": None,
                    }
                    for _ in range(N_CARDS)
                ]
            elif algo_name == "Vanilla FSRS-6":
                states = [
                    {"stability": 0.0, "difficulty": 0.0, "reps": 0, "last_reviewed_at": None, "due_at": None}
                    for _ in range(N_CARDS)
                ]
            else:
                states = [
                    {
                        "card_id": c,
                        "front": deck[c],
                        "stability": 0.0,
                        "difficulty": 0.0,
                        "reps": 0,
                        "lapses": 0,
                        "last_reviewed_at": None,
                        "due_at": None,
                    }
                    for c in range(N_CARDS)
                ]

            user_decay = 0.1542
            review_history: list[dict[str, Any]] = []
            next_new_idx = 0

            for day in range(HORIZON_DAYS):
                now_dt = start_dt + timedelta(days=day, minutes=rng.randint(-20, 20))
                due_ids = [
                    c for c in range(next_new_idx)
                    if states[c]["due_at"] is not None and states[c]["due_at"] <= now_dt
                ]

                new_ids: list[int] = []
                if next_new_idx < N_CARDS:
                    take = min(NEW_CARDS_PER_DAY, N_CARDS - next_new_idx)
                    new_ids = list(range(next_new_idx, next_new_idx + take))
                    next_new_idx += take

                session_pool = due_ids + new_ids
                if len(session_pool) > MAX_DAILY_REVIEWS:
                    session_pool = session_pool[:MAX_DAILY_REVIEWS]

                recent_fronts: list[str] = []
                session_step = 0

                if algo_name == "NeuroMem v1":
                    # Pre-sort by base desirable-difficulty score, then re-rank top-12 window
                    # with rank_study_candidates at each step for anti-interference & interleaving.
                    remaining = rank_study_candidates(
                        [states[c] for c in session_pool],
                        [],
                        now=now_dt,
                        decay=user_decay,
                    )
                    while remaining:
                        window = remaining[:12]
                        ranked_win = rank_study_candidates(
                            window,
                            recent_fronts,
                            now=now_dt,
                            decay=user_decay,
                        )
                        cand = ranked_win[0]
                        remaining = ranked_win[1:] + remaining[12:]
                        c = cand["card_id"]
                        session_step += 1

                        pred_p: float | None = None
                        if cand["reps"] > 0 and cand["last_reviewed_at"] is not None:
                            last_dt = datetime.fromisoformat(cand["last_reviewed_at"])
                            elapsed = max(0.0, (now_dt - last_dt).total_seconds() / 86400.0)
                            pred_p = retrievability(elapsed, cand["stability"], decay=user_decay)

                        rating, rt_ms, recalled = simulate_human_review(
                            rng, truths[c], deck[c], recent_fronts, now_dt, true_decay, median_rt, session_step
                        )
                        recent_fronts.append(deck[c])
                        total_reviews += 1

                        if pred_p is not None:
                            all_preds.append(pred_p)
                            all_labels.append(1 if recalled else 0)
                            review_history.append({
                                "elapsed_days": elapsed,
                                "stability": cand["stability"],
                                "rating": rating,
                            })

                        updated = schedule_neuromem(
                            card_state=cand if cand["reps"] > 0 else None,
                            rating=rating,
                            now=now_dt,
                            response_time_ms=rt_ms,
                            user_median_rt_ms=median_rt,
                            session_step=session_step,
                            exam_date=exam_dt,
                            decay=user_decay,
                        )
                        states[c] = {
                            "card_id": c,
                            "front": deck[c],
                            "stability": updated["stability"],
                            "difficulty": updated["difficulty"],
                            "reps": updated["reps"],
                            "lapses": updated["lapses"],
                            "last_reviewed_at": updated["last_reviewed_at"],
                            "due_at": datetime.fromisoformat(updated["due_at"]),
                        }
                    if day % 5 == 0 and len(review_history) >= 50:
                        user_decay = optimize_user_decay(review_history)
                else:
                    for c in session_pool:
                        session_step += 1
                        rating, _, recalled = simulate_human_review(
                            rng, truths[c], deck[c], recent_fronts, now_dt, true_decay, median_rt, session_step
                        )
                        recent_fronts.append(deck[c])
                        total_reviews += 1

                        if algo_name == "Legacy Ebbinghaus":
                            pred_p, states[c] = step_legacy_ebbinghaus(states[c], rating, now_dt)
                        elif algo_name == "Classic SM-2":
                            pred_p, states[c] = step_sm2(states[c], rating, now_dt)
                        else:
                            pred_p, states[c] = step_vanilla_fsrs6(states[c], rating, now_dt)

                        if pred_p is not None:
                            all_preds.append(pred_p)
                            all_labels.append(1 if recalled else 0)

            # Evaluate Exam-Day Recall (Day 45) across all 120 cards
            for c in range(N_CARDS):
                if truths[c]["last_reviewed_at"] is None or truths[c]["stability"] <= 0.0:
                    all_exam_recalls.append(0.0)
                else:
                    elapsed_exam = max(0.0, (exam_dt - truths[c]["last_reviewed_at"]).total_seconds() / 86400.0)
                    all_exam_recalls.append(
                        retrievability(elapsed_exam, truths[c]["stability"], decay=true_decay)
                    )

        results[algo_name] = compute_metrics(
            all_preds, all_labels, all_exam_recalls, total_reviews, N_LEARNERS
        )

    return results


def write_report(results: dict[str, dict[str, float]], out_path: Path) -> str:
    lines = [
        "# NeuroMem v1 Benchmark Report",
        "",
        f"- **Population**: {N_LEARNERS} learners × {N_CARDS} cards = {N_LEARNERS * N_CARDS:,} card trajectories",
        f"- **Horizon**: {HORIZON_DAYS} days (Exam Day = Day {HORIZON_DAYS})",
        "- **Ground-truth dynamics**: Power-law forgetting (`true_decay ~ Uniform(0.12, 0.28)`), "
        "RT-correlated latent strength, overnight sleep consolidation bonus (`S < 7d`), "
        "and orthographic interference penalty on confusable pairs.",
        "",
        "| Algorithm | Log Loss (↓) | Binned Calibration RMSE (↓) | Exam-Day Recall % (Day 45) (↑) | Total Reviews / Learner |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for algo, m in results.items():
        lines.append(
            f"| **{algo}** | {m['log_loss']:.4f} | {m['calib_rmse']:.4f} | "
            f"{m['exam_recall_pct']:.2f}% | {m['reviews_per_learner']:.1f} |"
        )
    lines.append("")
    report = "\n".join(lines)
    out_path.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_benchmark()
    report_path = Path(__file__).resolve().parent / "benchmark_report.md"
    md = write_report(res, report_path)
    print(md)
