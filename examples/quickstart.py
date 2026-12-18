"""NeuroMem v2.0 End-to-End Quickstart Example.

Demonstrates:
1. Scheduling a new card with response-time fluency & exam-deadline compression.
2. Calibrating a personalized brain profile from historical review logs via MAP.
3. Ranking study candidates with anti-interference orthographic spacing.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

# Allow running directly without pip install -e .
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuromem import (
    calibrate_user_brain,
    preview_neuromem,
    rank_study_candidates,
    schedule_neuromem,
)

TZ_UTC8 = timezone(timedelta(hours=8))


def main() -> None:
    now = datetime(2026, 12, 18, 20, 30, tzinfo=TZ_UTC8)
    exam_date = datetime(2027, 2, 1, 9, 0, tzinfo=TZ_UTC8)

    # 1. Preview intervals for a brand-new vocabulary card
    new_card: dict = {"stability": 0.0, "difficulty": 5.0, "reps": 0, "lapses": 0}
    previews = preview_neuromem(new_card, now=now, exam_date=exam_date, subject="vocab")
    print("1) New Card Rating Previews:")
    for rating, label in [(1, "Again"), (2, "Hard"), (3, "Good"), (4, "Easy")]:
        print(f"   - {label} ({rating}): {previews[rating]['interval_label']}")

    # 2. Schedule a fast, fluent recall (1.4s response time)
    result = schedule_neuromem(
        new_card,
        rating=3,
        now=now,
        response_time_ms=1400,
        exam_date=exam_date,
        session_step=1,
        subject="vocab",
    )
    print(
        f"\n2) Scheduled Result: interval={result['interval_label']}, "
        f"S={result['stability']}d, D={result['difficulty']}, "
        f"fluency={result['fluency_tag']}"
    )

    # 3. Calibrate a personalized brain profile from synthetic review logs
    sample_logs = []
    base = now - timedelta(days=20)
    for i in range(60):
        dt = base + timedelta(hours=i * 8)
        sample_logs.append(
            {
                "card_id": (i % 15) + 1,
                "subject": "vocab",
                "rating": 1 if (i % 9 == 0) else (4 if i % 4 == 0 else 3),
                "reviewed_at": dt.isoformat(),
                "response_time_ms": 1750 + (i % 5) * 180,
                "stability_before": 3.5 + (i % 4),
                "elapsed_days": 3.0 + (i % 3),
            }
        )

    profile = calibrate_user_brain(sample_logs, subject="all")
    print(
        f"\n3) Personalized Brain Profile ({profile['calibration_stage']}):\n"
        f"   - w_decay={profile['w_decay']}, stability_scale={profile['stability_scale']}, "
        f"difficulty_bias={profile['difficulty_bias']}\n"
        f"   - log_loss: prior={profile['prior_log_loss']} -> personal={profile['personal_log_loss']} "
        f"({profile['improvement_pct']:+.2f}%)\n"
        f"   - summary: {profile['brain_summary']}"
    )

    # 4. Anti-interference queue ranking
    candidates = [
        {"id": 101, "front": "affect", "due_at": (now - timedelta(hours=2)).isoformat(), "lapses": 0, "stage": 2},
        {"id": 102, "front": "adapt", "due_at": (now - timedelta(hours=1)).isoformat(), "lapses": 1, "stage": 1},
        {"id": 103, "front": "vascular", "due_at": now.isoformat(), "lapses": 0, "stage": 2},
    ]
    ranked = rank_study_candidates(candidates, recent_fronts=["effect"], now=now)
    print("\n4) Anti-Interference Queue Order (after recent word 'effect'):")
    for c in ranked:
        print(f"   - {c['front']} (id={c['id']})")


if __name__ == "__main__":
    main()
