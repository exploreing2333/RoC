"""Expected placement defers one event; independent work and outcomes remain."""

from copy import deepcopy
import unittest
from test_release_windows import ReleaseWindowTests
from support import evidence, mixed_response


class SparseReleaseTests(unittest.TestCase):
    def setUp(self):
        ReleaseWindowTests.setUp(self)
        s = self.s
        s.task.step_lim = 150
        s._progress_event = lambda: None
        s._submission_event = lambda: None
        # Actual public handback provenance, rather than a predicted hold.
        s.mixed_grasp_events.append(
            dict(
                event="interaction_handback",
                step_id=1,
                scope=dict(
                    instance_id=s._condition_summary()["instance_id"],
                    owner_epoch=s.owner_epoch,
                ),
                acquired_arms=["left"],
                assessment=dict(intent_status="aligned"),
            )
        )
        for i, action in enumerate(s.model.pending_actions):
            action[[6, 13]] = [0.08 if i < 8 else 0.8, 1.0]
        s.model.fixed_openings = lambda i, ack: [0.3 if ack >= 65 else 0.8, 1.0]

    def test_ordinary_release_runs_without_model_review_and_joins_next_acquisition(
        self,
    ):
        s = self.s
        memory = deepcopy(s._condition_summary())
        queue = deepcopy(list(s.model.pending_actions))
        self.assertIsNone(s._operation_event())
        self.assertEqual(s.task.actuator_calls, [])
        self.assertEqual(s._acquired_grasp_arms, {"left"})
        s.publish("Ordinary policy before deferred release")
        s.current_event = None
        reply = s.run_until_event(
            request_id=s.request_id, reason="Continue ordinary policy"
        )
        self.assertEqual(s.task.take_action_cnt, 65)
        import numpy as np

        np.testing.assert_array_equal(s.task.actuator_calls[:32], queue)
        self.assertEqual(s._condition_summary(), memory)
        self.assertEqual(
            reply["packet"]["supervisor_event"]["type"], "INTERACTION_MIX_REVIEW"
        )
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "release"})
        self.assertEqual(
            reply["packet"]["supervisor_event"]["evidence"]["deferred_release"][
                "outcome"
            ],
            "unverified",
        )
        self.assertFalse(any(r.get("release_outcomes") for r in s.mixed_grasp_events))
        self.assertEqual(len(s._experience), 64)
        r = mixed_response(s, "keep_system0", 1)
        r.update(release_outcomes={"left": "released"}, evidence=evidence(s))
        s.run_mixed_keep(r)
        self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "acquire"})

    def test_independent_semantic_progress_and_new_grasp_interrupt(self):
        for name, kind in [
            ("_submission_event", "SUBTASK_SUBMISSION_REVIEW"),
            ("_progress_event", "PROGRESS_DECLINE_REVIEW"),
        ]:
            with self.subTest(kind=kind):
                self.setUp()
                s = self.s
                setattr(
                    s,
                    name,
                    lambda: (
                        dict(type=kind, layer="SUBTASK", blocking=True, evidence={})
                        if s.task.take_action_cnt >= 10
                        else None
                    ),
                )
                self.assertIsNone(s._operation_event())
                s.publish("Ordinary policy")
                s.current_event = None
                reply = s.run_until_event(
                    request_id=s.request_id, reason="Continue ordinary policy"
                )
                self.assertEqual(s.task.take_action_cnt, 10)
                self.assertEqual(reply["packet"]["supervisor_event"]["type"], kind)
                self.assertEqual(s._mixed_grasp_scope()["goals"], {"left": "release"})
        self.setUp()
        s = self.s
        for a in s.model.pending_actions:
            a[13] = 0.3
        self.assertEqual(s._operation_event()["type"], "INTERACTION_MIX_REVIEW")
        self.assertFalse(s._mixed_grasp_scope().get("release_review_deferred"))

    def test_stale_or_unaligned_hold_proof_cannot_suppress_a_review(self):
        for problem in ("stage", "owner", "intent", "missing"):
            with self.subTest(problem=problem):
                self.setUp()
                s = self.s
                fact = s.mixed_grasp_events[-1]
                if problem == "stage":
                    fact["scope"]["instance_id"] = "old"
                elif problem == "owner":
                    fact["scope"]["owner_epoch"] = -1
                elif problem == "intent":
                    fact["assessment"]["intent_status"] = "misaligned"
                else:
                    s.mixed_grasp_events = []
                self.assertEqual(s._operation_event()["type"], "INTERACTION_MIX_REVIEW")

    def test_tracking_exception_interrupts_coalesced_release(self):
        s = self.s
        self.assertIsNone(s._operation_event())
        s._experience.append(
            dict(
                after_step_id=2,
                controller_status=dict(executed=True, tracking_ok=False),
            )
        )
        event = s._operation_event()
        self.assertTrue(event["evidence"]["deferred_release_execution_exception"])
        self.assertEqual(s.task.actuator_calls, [])
