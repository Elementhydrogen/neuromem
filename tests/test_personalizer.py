"""Comprehensive unit tests for NeuroMem Brain Personalizer & integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import random
import unittest

from neuromem.personalizer import (
    SUBJECT_PROFILES,
    calibrate_user_brain,
    get_subject_profile,
    update_online_rt_ema,
)
from neuromem.core import (
    estimate_retention_neuromem,
    preview_neuromem,
    retrievability,
    schedule_neuromem,
)

TZ8 = timezone(timedelta(hours=8))


class TestNeuroPersonalizer(unittest.TestCase):
    def test_subject_profiles_and_copy(self) -> None:
        self.assertEqual(set(SUBJECT_PROFILES.keys()), {"vocab", "anatomy", "physiology", "politics"})
        p = get_subject_profile("politics")
        self.assertEqual(p["label"], "政治")
        self.assertEqual(p["target_retention"], 0.93)
        self.assertEqual(p["deadline_weight"], 1.25)
        p["rt_baseline_ms"] = 9999.0
        self.assertEqual(SUBJECT_PROFILES["politics"]["rt_baseline_ms"], 6500.0)

        fallback = get_subject_profile("unknown_subject")
        self.assertEqual(fallback["label"], "英语单词")

    def test_cold_warming_personalized_stages(self) -> None:
        res0 = calibrate_user_brain([])
        self.assertEqual(res0["total_reviews"], 0)
        self.assertEqual(res0["calibration_stage"], "cold")
        self.assertEqual(res0["next_auto_at"], 10)
        self.assertEqual(res0["w_decay"], 0.1542)
        self.assertEqual(res0["stability_scale"], 1.0)
        self.assertEqual(len(res0["curve_points"]), 7)
        self.assertEqual(len(res0["hourly_stats"]), 24)

        t0 = datetime(2026, 12, 1, 9, 0, tzinfo=TZ8)
        logs_15 = [
            {"card_id": f"c{i}", "rating": 3, "reviewed_at": (t0 + timedelta(minutes=i)).isoformat()}
            for i in range(15)
        ]
        res15 = calibrate_user_brain(logs_15)
        self.assertEqual(res15["calibration_stage"], "warming")
        self.assertEqual(res15["next_auto_at"], 20)

        logs_55 = [
            {"card_id": f"c{i}", "rating": 3, "reviewed_at": (t0 + timedelta(minutes=i)).isoformat()}
            for i in range(55)
        ]
        res55 = calibrate_user_brain(logs_55)
        self.assertEqual(res55["calibration_stage"], "personalized")
        self.assertEqual(res55["next_auto_at"], 75)

    def test_subject_filtering_and_legacy_reconstruction(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        logs = [
            {"card_id": "v1", "subject": "vocab", "rating": 3, "reviewed_at": t0.isoformat()},
            {"card_id": "v1", "subject": "vocab", "rating": 3, "reviewed_at": (t0 + timedelta(days=2)).isoformat()},
            {"card_id": "a1", "subject": "anatomy", "rating": 1, "reviewed_at": (t0 + timedelta(days=1)).isoformat()},
        ]
        res_vocab = calibrate_user_brain(logs, subject="vocab")
        self.assertEqual(res_vocab["total_reviews"], 2)
        self.assertEqual(res_vocab["fit_reviews"], 1)

        res_all = calibrate_user_brain(logs, subject="all")
        self.assertEqual(res_all["total_reviews"], 3)
        self.assertEqual(res_all["fit_reviews"], 1)

    def test_map_optimization_fast_and_slow_forgetters(self) -> None:
        rng = random.Random(123)
        t0 = datetime(2026, 12, 1, 20, 0, tzinfo=TZ8)

        # Fast forgetter: high decay, smaller stability scale
        fast_logs = []
        for i in range(250):
            s = rng.uniform(2.0, 12.0)
            ed = rng.uniform(1.0, 15.0)
            p = retrievability(ed, s * 0.72, decay=0.34)
            passed = rng.random() < p
            fast_logs.append({
                "card_id": f"f{i}",
                "rating": 3 if passed else 1,
                "stability_before": s,
                "elapsed_days": ed,
                "reviewed_at": (t0 + timedelta(minutes=i)).isoformat(),
                "response_time_ms": 1800.0,
            })

        fast_prof = calibrate_user_brain(fast_logs, subject="vocab")
        self.assertEqual(fast_prof["calibration_stage"], "personalized")
        self.assertLess(fast_prof["personal_log_loss"], fast_prof["prior_log_loss"])
        self.assertGreater(fast_prof["improvement_pct"], 0.0)
        self.assertTrue(fast_prof["w_decay"] > 0.1542 or fast_prof["stability_scale"] < 1.0)

        # Slow forgetter: low decay, larger stability scale
        slow_logs = []
        for i in range(250):
            s = rng.uniform(2.0, 12.0)
            ed = rng.uniform(2.0, 25.0)
            p = retrievability(ed, s * 1.45, decay=0.08)
            passed = rng.random() < p
            slow_logs.append({
                "card_id": f"s{i}",
                "rating": 3 if passed else 1,
                "stability_before": s,
                "elapsed_days": ed,
                "reviewed_at": (t0 + timedelta(minutes=i)).isoformat(),
                "response_time_ms": 3000.0,
            })

        slow_prof = calibrate_user_brain(slow_logs, subject="vocab")
        self.assertLess(slow_prof["personal_log_loss"], slow_prof["prior_log_loss"])
        self.assertGreater(slow_prof["improvement_pct"], 0.0)
        self.assertTrue(slow_prof["w_decay"] < 0.1542 or slow_prof["stability_scale"] > 1.0)

    def test_rt_shrinkage_clamping_circadian_and_fatigue(self) -> None:
        t0 = datetime(2026, 12, 1, 9, 0, tzinfo=TZ8)
        logs = []
        # 5 reviews at hour 9 (all pass), 5 reviews at hour 21 (some fail), plus late session fatigue
        for i in range(5):
            logs.append({
                "rating": 3,
                "reviewed_at": (t0 + timedelta(minutes=i)).isoformat(),
                "response_time_ms": 100.0,  # clamped to 600
                "session_step": i + 1,
            })
        t_night = datetime(2026, 12, 1, 21, 0, tzinfo=TZ8)
        for i in range(5):
            logs.append({
                "rating": 1 if i < 3 else 3,
                "reviewed_at": (t_night + timedelta(minutes=i)).isoformat(),
                "response_time_ms": 50000.0,  # clamped to 20000
                "session_step": 30 + i,
            })

        prof = calibrate_user_brain(logs, subject="anatomy")
        self.assertGreaterEqual(prof["rt_median_ms"], 600.0)
        self.assertLessEqual(prof["rt_median_ms"], 20000.0)
        self.assertEqual(prof["peak_hours"][0], 9)
        self.assertLess(prof["fatigue_slope"], 0.0)
        self.assertGreaterEqual(prof["difficulty_bias"], -1.5)
        self.assertLessEqual(prof["difficulty_bias"], 1.5)
        self.assertTrue(len(prof["brain_summary"]) > 0)

    def test_update_online_rt_ema(self) -> None:
        val = update_online_rt_ema(2400.0, 1200.0, count=5, subject="vocab")
        self.assertLess(val, 2400.0)
        self.assertGreater(val, 1200.0)
        self.assertEqual(update_online_rt_ema(2400.0, None, count=5, subject="vocab"), 2400.0)
        self.assertEqual(update_online_rt_ema(600.0, 100.0, count=1, subject="vocab"), 600.0)
        self.assertEqual(update_online_rt_ema(20000.0, 99999.0, count=1, subject="vocab"), 20000.0)

    def test_neuromem_integration_with_user_profile_and_subject(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        card = {
            "stability": 6.0,
            "difficulty": 5.0,
            "reps": 3,
            "lapses": 0,
            "last_reviewed_at": (t0 - timedelta(days=5)).isoformat(),
        }
        strong_profile = {
            "w_decay": 0.10,
            "stability_scale": 1.35,
            "difficulty_bias": -0.5,
            "rt_median_ms": 2000.0,
        }
        weak_profile = {
            "w_decay": 0.30,
            "stability_scale": 0.70,
            "difficulty_bias": 0.8,
            "rt_median_ms": 4000.0,
        }

        res_strong = schedule_neuromem(card, rating=3, now=t0, user_profile=strong_profile, subject="vocab")
        res_weak = schedule_neuromem(card, rating=3, now=t0, user_profile=weak_profile, subject="vocab")
        self.assertGreater(res_strong["interval_days"], res_weak["interval_days"])

        prev = preview_neuromem(card, now=t0, user_profile=strong_profile, subject="politics")
        self.assertEqual(set(prev.keys()), {1, 2, 3, 4})

        r_strong = estimate_retention_neuromem(card, now=t0, user_profile=strong_profile, subject="vocab")
        r_weak = estimate_retention_neuromem(card, now=t0, user_profile=weak_profile, subject="vocab")
        self.assertGreater(r_strong, r_weak)


if __name__ == "__main__":
    unittest.main()
