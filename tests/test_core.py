"""Comprehensive unit tests for NeuroMem v1."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import random
import unittest

from neuromem.core import (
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

TZ8 = timezone(timedelta(hours=8))


class TestNeuroMemV1(unittest.TestCase):
    def test_weights_and_retrievability(self) -> None:
        self.assertEqual(len(FSRS6_DEFAULT_WEIGHTS), 21)
        self.assertAlmostEqual(retrievability(0.0, 5.0), 1.0)
        self.assertAlmostEqual(retrievability(5.0, 5.0), 0.9, places=6)
        self.assertEqual(retrievability(5.0, 0.0), 0.0)
        r_later = retrievability(20.0, 5.0)
        self.assertTrue(0.0 <= r_later < 0.9)

    def test_pillar1_new_card_and_interday_dsr(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        res = schedule_neuromem(None, rating=3, now=t0)
        self.assertAlmostEqual(res["stability"], FSRS6_DEFAULT_WEIGHTS[2], places=4)
        self.assertEqual(res["reps"], 1)
        self.assertEqual(res["lapses"], 0)
        self.assertFalse(res["requeue"])
        self.assertIn("stage", res)
        self.assertIn("stage_label", res)
        self.assertIn("interval_label", res)
        self.assertEqual(res["fluency_tag"], "正常提取")

        # Inter-day recall (2 days later)
        t1 = t0 + timedelta(days=2)
        res2 = schedule_neuromem(res, rating=3, now=t1)
        self.assertGreater(res2["stability"], res["stability"])
        self.assertEqual(res2["reps"], 2)
        self.assertLess(res2["retrievability_before"], 1.0)

        # Post-lapse (rating=1)
        t2 = t1 + timedelta(days=5)
        res_lapse = schedule_neuromem(res2, rating=1, now=t2)
        self.assertTrue(res_lapse["requeue"])
        self.assertEqual(res_lapse["lapses"], 1)
        self.assertGreaterEqual(res_lapse["stability"], 0.1)
        self.assertLess(res_lapse["stability"], res2["stability"])
        self.assertEqual(res_lapse["fluency_tag"], "重学巩固")

    def test_pillar1_same_day_stability(self) -> None:
        t0 = datetime(2026, 12, 1, 9, 0, tzinfo=TZ8)
        res0 = schedule_neuromem(None, rating=3, now=t0)
        t_same = datetime(2026, 12, 1, 15, 0, tzinfo=TZ8)
        res_same = schedule_neuromem(res0, rating=3, now=t_same)
        self.assertGreaterEqual(res_same["stability"], res0["stability"])
        self.assertFalse(res_same["sleep_bonus_applied"])

    def test_pillar2_rt_fluency_modulation(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        base_card = schedule_neuromem(None, rating=3, now=t0)
        t1 = t0 + timedelta(days=3)

        fast = schedule_neuromem(base_card, rating=3, now=t1, response_time_ms=900, user_median_rt_ms=2800)
        normal = schedule_neuromem(base_card, rating=3, now=t1, response_time_ms=2800, user_median_rt_ms=2800)
        slow = schedule_neuromem(base_card, rating=3, now=t1, response_time_ms=6000, user_median_rt_ms=2800)

        self.assertEqual(fast["fluency_tag"], "秒杀流畅")
        self.assertEqual(normal["fluency_tag"], "正常提取")
        self.assertEqual(slow["fluency_tag"], "犹豫脆弱")

        self.assertGreater(fast["stability"], normal["stability"])
        self.assertLess(fast["difficulty"], normal["difficulty"])
        self.assertLess(slow["stability"], normal["stability"])
        self.assertGreater(slow["difficulty"], normal["difficulty"])

        # RT clamped at [300, 30000]
        extreme_fast = schedule_neuromem(base_card, rating=3, now=t1, response_time_ms=10, user_median_rt_ms=2800)
        clamped_fast = schedule_neuromem(base_card, rating=3, now=t1, response_time_ms=300, user_median_rt_ms=2800)
        self.assertEqual(extreme_fast["stability"], clamped_fast["stability"])

    def test_pillar3_sleep_boundary_bonus(self) -> None:
        # 23:30 UTC+8 -> 00:30 next day UTC+8 (only 1 hour elapsed, but crosses UTC+8 day!)
        t_night = datetime(2026, 12, 1, 23, 30, tzinfo=TZ8)
        card = schedule_neuromem(None, rating=3, now=t_night)  # stability ~2.3065 in (0.1, 7.0)
        t_morning = datetime(2026, 12, 2, 0, 30, tzinfo=TZ8)
        res = schedule_neuromem(card, rating=3, now=t_morning)
        self.assertTrue(res["sleep_bonus_applied"])

        # High stability >= 7.0 should NOT get sleep bonus
        high_s_card = dict(card, stability=10.0)
        res_high = schedule_neuromem(high_s_card, rating=3, now=t_morning)
        self.assertFalse(res_high["sleep_bonus_applied"])

    def test_pillar4_exam_deadline_compression(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        card = {"stability": 10.0, "difficulty": 4.0, "reps": 3, "lapses": 0, "last_reviewed_at": (t0 - timedelta(days=9)).isoformat()}
        exam = datetime(2026, 12, 15, 9, 0, tzinfo=TZ8)  # 13.958 days away

        uncompressed = schedule_neuromem(card, rating=4, now=t0)
        compressed = schedule_neuromem(card, rating=4, now=t0, exam_date=exam, target_retention=0.90)
        self.assertTrue(compressed["deadline_compressed"])
        self.assertLess(compressed["interval_days"], uncompressed["interval_days"])
        self.assertLess(datetime.fromisoformat(compressed["due_at"]), exam)

    def test_pillar5_cognitive_fatigue_compensation(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        card = {"stability": 5.0, "difficulty": 5.0, "reps": 2, "lapses": 0, "last_reviewed_at": (t0 - timedelta(days=4)).isoformat()}

        fresh_lapse = schedule_neuromem(card, rating=1, now=t0, session_step=5)
        fatigued_lapse = schedule_neuromem(card, rating=1, now=t0, session_step=40)
        self.assertLess(fatigued_lapse["difficulty"], fresh_lapse["difficulty"])

        # Widened hesitation threshold > 2.20 when session_step > 35
        # rt_ratio = 5500 / 2800 = 1.964 -> hesitant at step 5, normal at step 40
        fresh_slow = schedule_neuromem(card, rating=3, now=t0, response_time_ms=5500, user_median_rt_ms=2800, session_step=5)
        fatigued_slow = schedule_neuromem(card, rating=3, now=t0, response_time_ms=5500, user_median_rt_ms=2800, session_step=40)
        self.assertEqual(fresh_slow["fluency_tag"], "犹豫脆弱")
        self.assertEqual(fatigued_slow["fluency_tag"], "正常提取")

    def test_pillar6_optimize_user_decay(self) -> None:
        # < 50 reviews returns default 0.1542
        short_hist = [{"elapsed_days": 5.0, "stability": 5.0, "rating": 3} for _ in range(49)]
        self.assertEqual(optimize_user_decay(short_hist), 0.1542)

        # Synthetic data generated with true decay = 0.40
        rng = random.Random(42)
        true_decay = 0.40
        history = []
        for _ in range(2000):
            s = rng.uniform(1.0, 10.0)
            elapsed = s * rng.uniform(1.0, 15.0)
            p = retrievability(elapsed, s, decay=true_decay)
            passed = rng.random() < p
            history.append({"elapsed_days": elapsed, "stability": s, "rating": 3 if passed else 1})

        estimated = optimize_user_decay(history)
        self.assertGreaterEqual(estimated, 0.10)
        self.assertLessEqual(estimated, 0.65)
        self.assertLess(abs(estimated - true_decay), 0.10)

    def test_helpers_and_preview(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=TZ8)
        prev = preview_neuromem(None, now=t0)
        self.assertEqual(set(prev.keys()), {1, 2, 3, 4})
        self.assertTrue(prev[1]["requeue"])
        self.assertFalse(prev[3]["requeue"])

        r_est = estimate_retention_neuromem(prev[3], now=t0 + timedelta(days=prev[3]["interval_days"]))
        self.assertAlmostEqual(r_est, 0.9, places=2)

        self.assertEqual(stage_from_stability(0.0), 0)
        self.assertEqual(stage_from_stability(150.0), 10)
        self.assertEqual(stage_label(0), "未学")
        self.assertEqual(stage_label(10), "永久")
        self.assertEqual(format_minutes_label(10), "10分钟")
        self.assertEqual(format_minutes_label(120), "2小时")
        self.assertEqual(format_minutes_label(2880), "2天")


if __name__ == "__main__":
    unittest.main()
