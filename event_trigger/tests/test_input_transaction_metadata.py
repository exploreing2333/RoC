"""Actor-visible transaction identity through the default input compactors."""

from copy import deepcopy
from pathlib import Path
import unittest

from event_trigger.engine.actor_observation import actor_observation
from event_trigger.engine.direct_input import direct_packet
from event_trigger.engine.action_history import original_packet


PRESS = "Press the middle button one time."
PAST = [PRESS, "Inspect the displayed count.", PRESS]


def raw_packet():
    return dict(
        protocol="synthetic-transaction",
        episode_id="synthetic-current-episode",
        task="episode_alpha",
        instruction="Perform the requested presses and confirm the displayed count",
        request_id="current-successor-review",
        step_id=17,
        owner="gpt",
        semantic_version=4,
        memory_version=11,
        control_phase="COMPLETED_STAGE_AWAITING_System05_SUCCESSOR_APPROVAL",
        allowed_decisions=["handoff", "retry_successor", "stop"],
        system05=dict(
            current_subtask=PRESS,
            approved_completed_subtasks=list(PAST),
            instance_id="s4_idx3",
            committed_idx=3,
            model_only_diagnostics=[0.2, 0.8],
        ),
        images=[
            dict(camera=camera, path=f"/synthetic/current/{camera}.png")
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        ],
        episode_experience=dict(
            manifest_path="/synthetic/experience.json",
            policy_history_path="/synthetic/policy_history.json",
            transition_count=0,
        ),
        supervisor_history_path="/synthetic/supervisor_history.json",
        system0_proposal=dict(proposal_id="unavailable-during-direct-ownership"),
        model_only_diagnostics=dict(token_probabilities=[0.3, 0.7]),
    )


def compact(packet):
    return actor_observation(
        packet,
        policy_history=[],
        transitions=[],
        delivered_segments=0,
        full_observation_path=Path("/synthetic/observation_full.json"),
    )


class InputTransactionMetadataTests(unittest.TestCase):
    def test_default_successor_projection_preserves_instance_permission_versions_and_duplicate_memory(
        self,
    ):
        for permission in (True, False):
            with self.subTest(same_text_event_allowed=permission):
                raw = raw_packet()
                completed = PAST + [PRESS]
                proposal = dict(
                    proposal_id="system05-successor-review2",
                    from_committed_idx=3,
                    to_committed_idx=4,
                    from_subtask=PRESS,
                    candidate_subtask=PRESS
                    if permission
                    else "Press the confirm button.",
                    memory_update=PRESS,
                    parse_valid=True,
                    completed_input=list(completed),
                    memory_version=11,
                    same_text_event_allowed=permission,
                )
                raw["successor_after_completion"] = dict(
                    at_step=17,
                    completed=list(completed),
                    proposal=dict(
                        proposal,
                        model_only_diagnostics=dict(token_probabilities=[0.1, 0.9]),
                        raw_generation_text="Internal provider diagnostic",
                    ),
                    completion_diagnostics="Internal provider diagnostic",
                )
                before = deepcopy(raw)
                actor = compact(raw)
                projected = actor["successor_after_completion"]
                self.assertEqual(projected["proposal"], proposal)
                self.assertIs(
                    projected["proposal"]["same_text_event_allowed"], permission
                )
                self.assertIs(type(projected["proposal"]["to_committed_idx"]), int)
                self.assertIs(type(projected["proposal"]["memory_version"]), int)
                self.assertEqual(projected["completed"], completed)
                self.assertEqual(projected["proposal"]["completed_input"], completed)
                self.assertEqual(projected["completed"].count(PRESS), 3)
                self.assertEqual(projected["at_step"], actor["step_id"])
                self.assertEqual(
                    projected["proposal"]["memory_version"], actor["memory_version"]
                )
                self.assertEqual(actor["system05"]["approved_completed_subtasks"], PAST)
                self.assertNotIn("completion_diagnostics", projected)
                self.assertNotIn("model_only_diagnostics", actor)
                self.assertNotIn("system0_proposal", actor)
                # The subsequent direct projector must leave successor review available.
                self.assertEqual(direct_packet(actor), actor)
                self.assertEqual(raw, before)
                projected["proposal"]["completed_input"].append("Actor-local note")
                self.assertEqual(raw, before)
                self.assertEqual(projected["completed"], completed)

    def test_direct_projection_retains_integer_versions_and_memory_without_system0_candidates(
        self,
    ):
        raw = raw_packet()
        raw["control_phase"] = "GPT_DIRECT_RECOVERY"
        raw["allowed_decisions"] = [
            "eef",
            "return_initial_joints",
            "complete_subtask",
            "stop",
        ]
        before = deepcopy(raw)
        for stage, packet in (("raw", raw), ("default_actor_projection", compact(raw))):
            with self.subTest(stage=stage):
                direct = direct_packet(packet)
                self.assertEqual(
                    (direct["semantic_version"], direct["memory_version"]), (4, 11)
                )
                self.assertIs(type(direct["semantic_version"]), int)
                self.assertIs(type(direct["memory_version"]), int)
                self.assertEqual(
                    direct["system05"]["approved_completed_subtasks"], PAST
                )
                self.assertEqual(direct["system05"]["instance_id"], "s4_idx3")
                self.assertEqual(direct["system05"]["committed_idx"], 3)
                self.assertEqual(direct["instruction"], raw["instruction"])
                self.assertEqual(direct["images"], raw["images"])
                self.assertNotIn("system0_proposal", direct)
                self.assertNotIn("successor_after_completion", direct)
                self.assertNotIn("model_only_diagnostics", direct)
                self.assertNotIn("model_only_diagnostics", direct["system05"])
                direct["system05"]["approved_completed_subtasks"].append(
                    "Actor-local note"
                )
                self.assertEqual(raw, before)

    def test_public_direct_history_addresses_are_consistent_after_canonical_projection(
        self,
    ):
        raw = raw_packet()
        raw["control_phase"] = "GPT_DIRECT_RECOVERY"
        direct = direct_packet(compact(raw))
        public = original_packet(direct, "/synthetic/original_policy_history.json")
        self.assertEqual(
            public["history_path"],
            public["same_episode_history"]["policy_history_path"],
        )
        self.assertEqual(
            public["history_path"], public["episode_experience"]["policy_history_path"]
        )
        self.assertEqual(
            public["same_episode_history"]["rgb_action_eef_manifest_path"],
            "/synthetic/experience.json",
        )


if __name__ == "__main__":
    unittest.main()
