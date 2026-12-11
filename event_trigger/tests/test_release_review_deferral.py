"""Routine release coalescing through real queue/event execution, without a model."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import test_release_windows as fixture
from support import mixed_response, evidence


class ReleaseReviewDeferralTests(unittest.TestCase):
    def setUp(self):
        fixture.ReleaseWindowTests.setUp(self)
        s = self.s
        s.task.step_lim = 150
        s.model.fixed_openings = lambda i, ack: [0.3 if ack >= 65 else 0.8, 1.0]
        s._progress_event = lambda: None
        s._submission_event = lambda: None
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [0.08 if i < 8 else 0.8, 1.0]
        s._next_event = s._operation_event()
        s.publish("Routine aligned release before opening")

    def run_prefix(self, steps=32):
        return self.s.run_approved_policy(mixed_response(self.s, "approve", steps))

    def test_one_call_reaches_next_acquisition_without_fabricating_release(self):
        s = self.s
        memory = deepcopy(s._condition_summary())
        original = deepcopy(list(s.model.pending_actions))
        reviews = len(s.reviews)
        reply = self.run_prefix()
        self.assertEqual(s.task.take_action_cnt, 65)
        np.testing.assert_array_equal(s.task.actuator_calls[:32], original)
        self.assertEqual(len(s.reviews), reviews + 1)
        self.assertEqual(s.action_reviews[-1]["executed_steps"], 32)
        self.assertEqual(s._condition_summary(), memory)
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "release"})
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "INTERACTION_MIX_REVIEW"
        )
        self.assertEqual(
            reply["packet"]["supervisor_event"]["evidence"]["deferred_release"][
                "outcome"
            ],
            "unverified",
        )
        self.assertFalse(any(r.get("release_outcomes") for r in s.mixed_grasp_events))
        self.assertEqual(len(s._experience), 64)
        # The next existing review can confirm old placement and authorize the
        # new closing candidate together. New acquisition is not silently lost.
        r = mixed_response(s, "keep_system0", 1)
        r.update(release_outcomes={"left": "released"}, evidence=evidence(s))
        s.run_mixed_keep(r)
        self.assertEqual(s.task.take_action_cnt, 66)
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "acquire"})
        self.assertNotIn("left", s._acquired_grasp_arms)

    def test_selected_short_prefix_preserves_immediate_feedback(self):
        self.run_prefix(16)
        self.assertEqual(self.s.task.take_action_cnt, 17)
        self.assertFalse(
            any(
                r["event"] == "release_review_deferred"
                for r in self.s.mixed_grasp_events
            )
        )

    def test_semantic_and_progress_events_interrupt_deferred_release(self):
        for name, kind in [
            ("_submission_event", "SUBTASK_SUBMISSION_REVIEW"),
            ("_progress_event", "PROGRESS_DECLINE_REVIEW"),
        ]:
            with self.subTest(event=kind):
                self.setUp()
                s = self.s
                setattr(
                    s,
                    name,
                    lambda: (
                        dict(type=kind, layer="SUBTASK", blocking=True, evidence={})
                        if s.task.take_action_cnt >= 40
                        else None
                    ),
                )
                reply = self.run_prefix()
                self.assertEqual(s.task.take_action_cnt, 40)
                self.assertEqual(reply["packet"]["supervisor_event"]["type"], kind)
                self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "release"})
                self.assertFalse(
                    any(r.get("release_outcomes") for r in s.mixed_grasp_events)
                )

    def test_no_defer_for_unopened_hand_other_interactions_or_execution_problem(self):
        for problem in ("no_open", "acquisition", "press", "tracking"):
            with self.subTest(problem=problem):
                self.setUp()
                s = self.s
                if problem == "no_open":
                    for a in s.model.pending_actions:
                        a[6] = 0.08
                elif problem == "acquisition":
                    s._mixed_grasp["goals"]["right"] = "acquire"
                    s._mixed_grasp["arms"].append("right")
                elif problem == "press":
                    s._mixed_grasp["press_motion"]["right"] = dict(
                        anchor_z=0.0, descended=True, retreated=False
                    )
                elif problem == "tracking":
                    original = s._record_system0_step_experience

                    def record(row, before):
                        row["controller_status"] = dict(
                            tracking_ok=False, executed=True
                        )
                        return original(row, before)

                    s._record_system0_step_experience = record
                s.publish("Preserve an unresolved interaction or execution exception")
                self.run_prefix()
                self.assertEqual(s.task.take_action_cnt, 33)
                self.assertFalse(
                    any(
                        r["event"] == "release_review_deferred"
                        for r in s.mixed_grasp_events
                    )
                )

    def test_new_cue_at_the_immediate_boundary_is_never_skipped(self):
        self.s.model.fixed_openings = [0.3, 1.0]
        self.run_prefix()
        self.assertEqual(self.s.task.take_action_cnt, 33)
        self.assertEqual(self.s.current_event["type"], "INTERACTION_MIX_REVIEW")

    def test_interrupted_or_stale_prefix_never_defers_or_replays(self):
        s = self.s
        r = mixed_response(s, "approve", 32)
        s.model.pending_actions[-1][0] += 0.01
        with self.assertRaises(ValueError):
            s.run_approved_policy(r)
        self.assertEqual(s.task.actuator_calls, [])
        self.assertFalse(
            any(r["event"] == "release_review_deferred" for r in s.mixed_grasp_events)
        )


if __name__ == "__main__":
    unittest.main()
