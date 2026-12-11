"""Motion landmarks remain causal and stable; travel is never task success."""

import unittest
from copy import deepcopy
from event_trigger.engine.press_evidence import select_stroke, compact_stroke


def records(z):
    return [
        dict(
            before_step_id=i,
            after_step_id=i + 1,
            after_images=[],
            after_eef={
                "left": dict(position=[0, 0, height], quaternion_wxyz=[1, 0, 0, 0])
            },
        )
        for i, height in enumerate(z)
    ]


class PressEvidenceTests(unittest.TestCase):
    def test_withdrawal_landmark_is_frozen_across_later_approach_and_rest(self):
        rows = records([0.50, 0.48, 0.46, 0.48, 0.52, 0.30, 0.29])
        first = compact_stroke(select_stroke(rows, 0, 4, ["left"]))
        self.assertEqual(first["acks"], [2, 3, 4])
        self.assertEqual(first["eef_down_up_mm"], [20.0, 20.0])
        for current in [5, 6, 7]:
            self.assertEqual(
                compact_stroke(select_stroke(rows, 0, current, ["left"])), first
            )

    def test_later_completed_cycle_replaces_prior_cycle_but_future_does_not(self):
        rows = records([0.50, 0.48, 0.46, 0.48, 0.52, 0.30, 0.29, 0.32])
        clipped = deepcopy(rows[:4])
        self.assertEqual(
            select_stroke(rows, 0, 4, ["left"]), select_stroke(clipped, 0, 4, ["left"])
        )
        self.assertEqual(
            compact_stroke(select_stroke(rows, 0, 8, ["left"]))["acks"], [6, 7, 8]
        )
        self.assertIsNone(select_stroke(rows, 7, 8, ["left"]))

    def test_repeated_extraction_is_pure_and_does_not_invent_target_displacement(self):
        rows = records([0.50, 0.48, 0.46, 0.48])
        before = deepcopy(rows)
        first = compact_stroke(select_stroke(rows, 0, 4, ["left"]))
        self.assertEqual(first, compact_stroke(select_stroke(rows, 0, 4, ["left"])))
        self.assertEqual(rows, before)
        self.assertEqual(
            set(first),
            {"arm", "acks", "eef_down_up_mm", "rotation_deg", "loading_ack_range"},
        )
        self.assertTrue(all(0 <= ack <= 4 for ack in first["loading_ack_range"]))

    def test_current_corrective_descent_is_visible_before_unloading(self):
        rows = records([0.50, 0.48, 0.46, 0.48, 0.52, 0.30, 0.29])
        rows[-1].update(source="GPT_ACTION", before_eef=rows[-2]["after_eef"])
        stroke = select_stroke(rows, 0, 7, ["left"])
        self.assertFalse(stroke["returned"])
        self.assertEqual(compact_stroke(stroke)["acks"], [6, 7, 7])

    def test_policy_continuation_preserves_same_stroke_correction_evidence(self):
        for source in ("GPT_ACTION", "GPT_SYSTEM0_EDIT"):
            with self.subTest(source=source):
                rows = records([0.50, 0.48, 0.46, 0.48, 0.52, 0.30, 0.29, 0.28])
                rows[5].update(source=source, before_eef=rows[4]["after_eef"])
                stroke = select_stroke(rows, 0, 8, ["left"])
                self.assertFalse(stroke["returned"])
                self.assertEqual(compact_stroke(stroke)["acks"][-2:], [8, 8])
                self.assertTrue(stroke["start_ack"] <= 5)
