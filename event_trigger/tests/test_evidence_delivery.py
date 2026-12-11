"""Actual model-facing evidence, causal references and transport commit scope."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery
from event_trigger.policy_agent.robodojo.skill.run import content_items
from event_trigger.engine.first_command_input import model_view


class EvidenceDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = self.root / "current.png"
        Image.new("RGB", (8, 8), "blue").save(image)
        obs = self.root / "observation.json"
        obs.write_text("{}")
        self.packet = dict(
            episode_id="one",
            request_id="request-1",
            step_id=2,
            owner="gpt",
            observation_path=str(obs),
            instruction="Manipulate the intended object and restore the required arrangement",
            current_state=[0.0] * 14,
            current_eef={
                a: dict(position=[0.0, 0.0, 0.3], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
                for a in ("left", "right")
            },
            system05=dict(
                current_subtask="Acquire and place the objects in the required locations",
                approved_completed_subtasks=["Prepare the workspace"],
                instance_id="stage-1",
            ),
            images=[
                dict(camera=c, path=str(image))
                for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            ],
        )

    def test_uncommitted_delivery_is_not_reused(self):
        delivery = EvidenceDelivery()
        first = delivery.prepare(self.packet)
        retry = delivery.prepare(self.packet)
        self.assertEqual(first["system05"], retry["system05"])
        self.assertEqual(retry["evidence_delivery"]["reused_blocks"], 0)

    def test_same_evidence_reuses_one_value_and_changed_evidence_remains_current(self):
        delivery = EvidenceDelivery()
        before = deepcopy(self.packet)
        first = delivery.prepare(self.packet)
        delivery.commit()
        changed = deepcopy(self.packet)
        changed["request_id"] = "request-2"
        changed["step_id"] = 3
        changed["current_eef"]["left"]["position"][2] -= 0.005
        second = delivery.prepare(changed)
        self.assertEqual(second["request_id"], "request-2")
        self.assertEqual(second["step_id"], 3)
        self.assertEqual(
            second["system05"],
            {"evidence_ref": first["evidence_delivery"]["input_id"] + "#/system05"},
        )
        self.assertEqual(
            second["current_state"], {"evidence_ref": "input-1#/current_state"}
        )
        self.assertEqual(second["current_eef"]["left"]["position"], [0.0, 0.0, 0.295])
        self.assertEqual(self.packet, before)

    def test_episode_change_clears_all_reference_scope(self):
        delivery = EvidenceDelivery()
        delivery.prepare(self.packet)
        delivery.commit()
        other = dict(self.packet, episode_id="two")
        value = delivery.prepare(other)
        self.assertEqual(value["evidence_delivery"]["reused_blocks"], 0)
        self.assertEqual(value["system05"], self.packet["system05"])

    def test_stable_history_paths_use_references_and_full_file_keeps_exact_values(self):
        packet = dict(
            self.packet,
            history_path="/episode/complete_history.json",
            notes_path="/episode/agent/NOTES.md",
            allowed_decisions=["eef", "stop"],
        )
        delivery = EvidenceDelivery()
        first = content_items(packet, images=True, delivery=delivery, max_image_edge=0)
        delivery.commit()
        second = content_items(
            dict(packet, step_id=3, request_id="fresh"), images=False, delivery=delivery
        )
        value = json.loads(second[0]["text"])
        self.assertIn("evidence_ref", value["history_path"])
        self.assertIn("evidence_ref", value["notes_path"])
        full = json.loads(
            Path(
                value["evidence_delivery"]["complete_current_evidence_path"]
            ).read_text()
        )
        self.assertEqual(full["history_path"], packet["history_path"])
        self.assertEqual(full["notes_path"], packet["notes_path"])
        self.assertEqual(full["allowed_decisions"], packet["allowed_decisions"])

    def test_direct_measured_finger_travel_is_not_replaced_by_commanded_opening(self):
        from event_trigger.engine.actor_observation import actor_observation
        from event_trigger.engine.camera_input import observation

        packet = deepcopy(self.packet)
        packet["episode_experience"] = dict(
            manifest_path="/episode/experience.json", transition_count=0
        )
        packet["supervisor_history_path"] = "/episode/supervisor.json"
        joints = dict(
            left=dict(fl_joint7=0.021, fl_joint8=0.025),
            right=dict(fr_joint7=0.045, fr_joint8=0.045),
        )
        packet["robot_tool_geometry"] = dict(
            arms={
                a: dict(measured_finger_joints_m=v, bodies=["large geometry"])
                for a, v in joints.items()
            }
        )
        packet["current_eef"]["left"]["gripper_opening_command"] = 0.0
        value = observation(
            actor_observation(
                packet,
                policy_history=[],
                transitions=[],
                delivered_segments=0,
                full_observation_path="/episode/full.json",
            )
        )
        self.assertEqual(value["measured_finger_joints_m"], joints)
        self.assertEqual(value["current_eef"]["left"]["gripper_opening_command"], 0.0)
        self.assertNotIn("robot_tool_geometry", value)
        # Production applies the exclusive-owner whitelist after these adapters.
        # Testing the intermediate observation alone hid a real measurement loss.
        from event_trigger.engine.direct_input import direct_packet

        value["allowed_decisions"] = ["eef"]
        delivered = direct_packet(value)
        self.assertEqual(delivered["measured_finger_joints_m"], joints)
        self.assertEqual(
            delivered["current_eef"]["left"]["gripper_opening_command"], 0.0
        )

    def test_unchanged_event_is_referenced_but_new_event_is_delivered(self):
        delivery = EvidenceDelivery()
        packet = dict(
            self.packet,
            supervisor_event=dict(
                type="CONTACT_REVIEW",
                evidence=dict(
                    arm="left",
                    action_offset=3,
                    current_relation="Finger approaches the intended body",
                ),
            ),
        )
        delivery.prepare(packet)
        delivery.commit()
        same = delivery.prepare(packet)
        self.assertEqual(
            same["supervisor_event"], {"evidence_ref": "input-1#/supervisor_event"}
        )
        changed = deepcopy(packet)
        changed["supervisor_event"]["evidence"]["action_offset"] = 7
        different = delivery.prepare(changed)
        self.assertEqual(different["supervisor_event"]["evidence"]["action_offset"], 7)

    def test_actual_content_references_resolve_in_complete_current_evidence_file(self):
        delivery = EvidenceDelivery()
        first = content_items(
            self.packet, images=True, delivery=delivery, max_image_edge=0
        )
        delivery.commit()
        second = content_items(
            dict(self.packet, request_id="new-preview"),
            images=False,
            reuse_previous_images=True,
            delivery=delivery,
        )
        visible = json.loads(second[0]["text"])
        source = json.loads(
            Path(
                visible["evidence_delivery"]["complete_current_evidence_path"]
            ).read_text()
        )
        self.assertEqual(source["system05"], self.packet["system05"])
        self.assertEqual(source["current_eef"], self.packet["current_eef"])
        self.assertIn("evidence_ref", visible["system05"])
        self.assertEqual(sum(item["type"] == "inputText" for item in first), 1)
        self.assertEqual(sum(item["type"] == "inputImage" for item in first), 3)
        self.assertEqual(sum(item["type"] == "inputImage" for item in second), 0)

    def test_same_packet_history_and_current_pose_have_single_canonical_homes(self):
        packet = deepcopy(self.packet)
        packet["history_path"] = "/episode/history.json"
        packet["episode_experience"] = dict(
            manifest_path="/episode/experience.json",
            policy_history_path=packet["history_path"],
        )
        packet["same_episode_history"] = dict(
            policy_history_path=packet["history_path"],
            rgb_action_eef_manifest_path=packet["episode_experience"]["manifest_path"],
        )
        packet["previous_result"] = dict(
            before_eef=deepcopy(packet["current_eef"]),
            after_eef=deepcopy(packet["current_eef"]),
        )
        packet["system0_proposal"] = dict(
            injected_condition=deepcopy(packet["system05"])
        )
        packet["supervisor_event"] = dict(
            prefix_replan=dict(
                system05_before=deepcopy(packet["system05"]),
                system05_after=deepcopy(packet["system05"]),
            )
        )
        projected = model_view(packet)
        self.assertEqual(projected["system0_proposal"], {"condition_ref": "#/system05"})
        self.assertNotIn("after_eef", projected["previous_result"])
        self.assertEqual(projected["previous_result"]["after_eef_ref"], "#/current_eef")
        self.assertNotIn("policy_history_path", projected["same_episode_history"])
        self.assertNotIn(
            "rgb_action_eef_manifest_path", projected["same_episode_history"]
        )
        self.assertIn("after_eef", packet["previous_result"])
        self.assertEqual(
            projected["supervisor_event"]["prefix_replan"],
            dict(system05_before_ref="#/system05", system05_after_ref="#/system05"),
        )

    def test_rejected_reply_does_not_advance_reference_counter(self):
        delivery = EvidenceDelivery()
        delivery.prepare(self.packet)
        delivery.commit()
        delivery.prepare(dict(self.packet, current_state=[1.0] * 14))
        # No commit: a failed transport cannot introduce these values.
        retry = delivery.prepare(dict(self.packet, current_state=[1.0] * 14))
        self.assertEqual(retry["current_state"], [1.0] * 14)
        self.assertEqual(retry["evidence_delivery"]["input_id"], "input-2")

    def test_ordinary_event_has_one_motion_table_and_exact_candidate_reference(self):
        from math import cos, sin

        packet = deepcopy(self.packet)
        packet["owner"] = "system0"
        rows = [
            dict(
                queue_index=i,
                **{
                    arm: dict(
                        position=[0.001 * i, -0.00004 * i, 0.3 + 0.00003 * i],
                        quaternion_wxyz=[cos(i * 0.001), 0.0, sin(i * 0.001), 0.0],
                        gripper_opening_command=0.123456 + i * 0.001001,
                    )
                    for arm in ("left", "right")
                },
            )
            for i in range(32)
        ]
        packet["system0_proposal"] = dict(
            proposal_id="candidate",
            action_sha256="digest",
            proposal_path="/episode/exact_candidate.json",
            actions_qpos=[[0.0] * 14] * 32,
            eef_trajectory=rows,
        )
        result = model_view(packet)["system0_proposal"]
        self.assertNotIn("actions_qpos", result)
        self.assertNotIn("eef_trajectory", result)
        self.assertEqual(len(result["candidate_full_motion_table"]), 32)
        columns = result["candidate_motion_columns"]
        self.assertEqual(
            result["candidate_full_motion_table"][-1][
                columns.index("left_native_EEF_delta_um_x")
            ],
            31000,
        )
        from event_trigger.engine.candidate_motion import candidate_motion_table

        legacy = candidate_motion_table(rows, packet["current_eef"])
        for old, new in zip(legacy, result["candidate_full_motion_table"]):
            decoded = [
                value / (1000000 if i % 10 == 9 else 1000)
                for i, value in enumerate(new[2:])
            ]
            self.assertEqual(
                [*new[:2], *decoded],
                [
                    old["action"],
                    old["queue_index"],
                    *old["arms"]["left"],
                    *old["arms"]["right"],
                ],
            )
            self.assertTrue(all(type(value) is int for value in new))
            self.assertEqual(len(new), len(columns))
        compact_size = len(
            json.dumps(result["candidate_full_motion_table"], separators=(",", ":"))
        )
        old_size = len(json.dumps(legacy, separators=(",", ":")))
        self.assertLess(compact_size, 0.8 * old_size)
        self.assertEqual(result["action_sha256"], "digest")
        self.assertEqual(result["proposal_path"], "/episode/exact_candidate.json")
        self.assertIn("actions_qpos", packet["system0_proposal"])

    def test_scoped_history_reader_keeps_actual_before_action_after_and_selected_arm(
        self,
    ):
        import importlib.util
        from event_trigger.paths import SKILL_ROOT

        spec = importlib.util.spec_from_file_location(
            "reader", SKILL_ROOT / "context/read_evidence.py"
        )
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        rows = [
            dict(
                before_step_id=i - 1,
                after_step_id=i,
                source="SYSTEM0_POLICY",
                executed_action=list(range(14)),
                before_eef=dict(left={"z": i - 1}, right={"z": 2 * (i - 1)}),
                after_eef=dict(left={"z": i}, right={"z": 2 * i}),
                before_images=[
                    dict(camera=c, path=f"{i - 1}/{c}.png")
                    for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                ],
                after_images=[
                    dict(camera=c, path=f"{i}/{c}.png")
                    for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                ],
            )
            for i in range(1, 11)
        ]
        result = reader.transitions(
            dict(transitions=rows), 3, 4, arm="right", camera="cam_right_wrist"
        )
        self.assertEqual([r["after_step_id"] for r in result], [3, 4])
        self.assertEqual(result[0]["executed_action"], list(range(7, 14)))
        self.assertEqual(result[0]["before_eef"], dict(right={"z": 4}))
        self.assertEqual(
            result[-1]["after_images"],
            [dict(camera="cam_right_wrist", path="4/cam_right_wrist.png")],
        )
        self.assertEqual(reader.pointer(dict(x={"a/b": [5, 6]}), "/x/a~1b/1"), 6)
