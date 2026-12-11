"""Presentation must preserve the boundary between intent and actual motion."""

import copy
import unittest

from event_trigger.video_presentation import acknowledged, actual_vector, event_record, kind


class VideoPresentationTests(unittest.TestCase):
    def packet(self):
        pose = dict(position=[0.0, 0.0, 1.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
        return dict(
            step_id=10,
            request_id="request",
            owner="system0",
            current_eef=dict(left=pose, right=copy.deepcopy(pose)),
            system0_proposal=dict(
                proposal_id="candidate", action_sha256="hash", execution_limit=32
            ),
        )

    def execution(self, steps):
        return dict(
            start_tick=10,
            end_tick=10 + steps,
            executed_steps=steps,
            response=dict(request_id="request", proposal_id="candidate"),
        )

    def candidate(self):
        return dict(
            source_native_step=10,
            proposal_id="candidate",
            action_sha256="hash",
            eef_trajectory=[
                dict(left=dict(delta_position_from_current_m=[0.0, 0.0, 0.005]))
                for _ in range(32)
            ],
        )

    def test_approved_prefix_discards_only_unapproved_candidate_commands(self):
        event = event_record(
            self.packet(),
            dict(mode="approve", steps=4),
            self.execution(4),
            self.candidate(),
        )
        self.assertEqual(event["candidate_commands"], 32)
        self.assertEqual(event["selected_commands"], 4)
        self.assertEqual(event["unapproved_candidate_commands"], 28)
        self.assertEqual(acknowledged(event, 10), 0)
        self.assertEqual(acknowledged(event, 13), 3)
        self.assertEqual(acknowledged(event, 50), 4)

    def test_requested_five_actual_two_and_partial_target_arrival_stay_distinct(self):
        target = dict(
            position=[0.0, 0.0, 0.977],
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            gripper_closed=True,
        )
        event = event_record(
            self.packet(),
            dict(mode="eef", steps=5, target=dict(left=target)),
            self.execution(2),
            self.candidate(),
        )
        self.assertEqual(event["selected_commands"], 5)
        self.assertEqual(event["executed_commands"], 2)
        self.assertEqual(event["unapproved_candidate_commands"], 32)
        self.assertAlmostEqual(event["vectors"]["left"]["delta_mm"][2], -23)
        transitions = [
            dict(after_eef=dict(left=dict(position=[0.0, 0.0, 0.982])))
            for _ in range(12)
        ]
        story = dict(transitions=transitions)
        self.assertEqual(actual_vector(story, event, 10, "left"), [0.0, 0.0, 0.0])
        self.assertAlmostEqual(actual_vector(story, event, 12, "left")[2], -18)
        self.assertEqual(acknowledged(event, 15), 2)

    def test_changed_candidate_and_other_request_are_rejected(self):
        for field, value in [
            ("source_native_step", 11),
            ("proposal_id", "new"),
            ("action_sha256", "changed"),
        ]:
            with self.subTest(field=field):
                candidate = self.candidate()
                candidate[field] = value
                with self.assertRaisesRegex(ValueError, "candidate does not match"):
                    event_record(
                        self.packet(),
                        dict(mode="approve", steps=4),
                        self.execution(4),
                        candidate,
                    )
        execution = self.execution(4)
        execution["response"]["request_id"] = "another"
        with self.assertRaisesRegex(ValueError, "request does not match"):
            event_record(
                self.packet(),
                dict(mode="approve", steps=4),
                execution,
                self.candidate(),
            )

    def test_semantic_review_and_delegation_never_invent_a_prefix(self):
        for mode in ("accept_transition", "keep_system0"):
            event = event_record(self.packet(), dict(mode=mode), None, self.candidate())
            self.assertIsNone(event["selected_commands"])
            self.assertIsNone(event["unapproved_candidate_commands"])
            self.assertEqual(event["executed_commands"], 0)

    def test_native_horizon_uses_valid_candidate_length(self):
        packet = self.packet()
        packet["system0_proposal"]["execution_limit"] = 4
        event = event_record(
            packet, dict(mode="approve", steps=4), self.execution(4), self.candidate()
        )
        self.assertEqual(event["unapproved_candidate_commands"], 0)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            event_record(
                packet,
                dict(mode="approve", steps=5),
                self.execution(4),
                self.candidate(),
            )

    def test_edit_offset_is_applied_to_candidate_pose_not_measured_pose(self):
        edit = dict(
            delta_position=[0.0, 0.0, -0.002],
            delta_rotation_vector=[0.0, 0.0, 0.0],
            gripper="keep",
        )
        event = event_record(
            self.packet(),
            dict(mode="edit", steps=2, edit=dict(left=edit)),
            self.execution(2),
            self.candidate(),
        )
        self.assertAlmostEqual(event["vectors"]["left"]["delta_mm"][2], 3.0)
        self.assertAlmostEqual(event["vectors"]["left"]["edit_offset_mm"][2], -2.0)

    def test_local_correction_does_not_become_whole_stage_takeover(self):
        self.assertEqual(kind("eef", "system0"), "correction")
        self.assertEqual(kind("eef", "gpt"), "takeover")
        self.assertEqual(kind("accept_transition"), "semantic")

    def test_missing_measured_eef_never_becomes_a_zero_displacement_claim(self):
        event = event_record(
            self.packet(),
            dict(mode="eef", steps=2),
            self.execution(2),
            self.candidate(),
        )
        self.assertIsNone(actual_vector(dict(transitions=[{}] * 12), event, 12, "left"))


if __name__ == "__main__":
    unittest.main()
