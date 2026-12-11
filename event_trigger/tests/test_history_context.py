"""API history thinning preserves current authority and addressable evidence."""

import base64
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery
from event_trigger.policy_agent.robodojo.skill.history_context import (
    EpisodeHistoryContext,
    HistoryContextError,
)
from event_trigger.policy_agent.robodojo.skill.interaction_images import InteractionImages


class HistoryContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "episode"
        self.native = self.root / "rollout"
        self.workspace = self.root / "agent"
        (self.workspace / "context").mkdir(parents=True)
        self.reader = self.workspace / "context/read_evidence.py"
        self.reader.write_text("# reader")
        self.delivery = EvidenceDelivery()
        self.inputs = [
            dict(
                role="developer", content=[dict(type="input_text", text="fixed rules")]
            )
        ]
        self.originals = []
        for step in range(0, 641, 32):
            directory = self.native / str(step)
            directory.mkdir(parents=True)
            images, blocks = [], []
            for camera, color in [
                ("cam_high", 10),
                ("cam_left_wrist", 20),
                ("cam_right_wrist", 30),
            ]:
                path = directory / (camera + ".png")
                Image.new("RGB", (8, 8), (step % 256, color, step // 256)).save(path)
                images.append(
                    dict(
                        camera=camera, path=str(path), attachment_index=len(images) + 1
                    )
                )
                blocks.append(
                    dict(
                        type="input_image",
                        image_url="data:image/png;base64,"
                        + base64.b64encode(path.read_bytes()).decode(),
                    )
                )
            packet = dict(
                episode_id="one",
                request_id="r" + str(step),
                step_id=step,
                observation_path=str(directory / "observation.json"),
                owner="system0",
                images=images,
                system05=dict(
                    committed_idx=0, instance_id="s0", approved_completed_subtasks=[]
                ),
                evidence_access=dict(reader_path=str(self.reader)),
                current_eef=dict(left=dict(position=[0.1, 0.2, 0.3])),
                system0_proposal=dict(
                    candidate_id=str(step), actions=[[i] * 14 for i in range(32)]
                ),
                mixed_control=None,
                skill_route={},
            )
            if step == 32:
                packet["input_guide"] = "An original instruction introduction."
            self.originals.append(packet)
            projected = self.delivery.prepare(packet)
            self.delivery.commit()
            self.inputs.append(
                dict(
                    role="user",
                    content=[
                        dict(type="input_text", text=json.dumps(projected)),
                        *blocks,
                    ],
                )
            )
            if step != 640:
                self.inputs.extend(
                    [
                        dict(type="reasoning", opaque="PRIVATE_NEVER_ARCHIVE"),
                        dict(
                            type="custom_tool_call",
                            call_id="c" + str(step),
                            input="read history",
                        ),
                        dict(
                            type="custom_tool_call_output",
                            call_id="c" + str(step),
                            output="public result",
                        ),
                        dict(
                            role="assistant",
                            content=[
                                dict(
                                    type="output_text",
                                    text="public decision " + str(step),
                                )
                            ],
                        ),
                    ]
                )
        self.payload = dict(
            model="gpt-6.1-sol",
            input=self.inputs,
            reasoning=dict(effort="xhigh"),
            text=dict(format=dict(type="json_schema", name="same_schema")),
        )
        self.current = self.originals[-1]
        self.context = EpisodeHistoryContext(self.native)

    def packets(self, result):
        packets = []
        for item in result["input"]:
            for block in item.get("content", []):
                if block.get("type") == "input_text":
                    try:
                        value = json.loads(block["text"])
                    except ValueError:
                        continue
                    if "request_id" in value:
                        packets.append(value)
        return packets

    def test_recent_continuity_stable_anchors_current_candidate_and_tool_chain(self):
        call = dict(type="custom_tool_call", call_id="live", input="read current file")
        output = dict(
            type="custom_tool_call_output", call_id="live", output="new public evidence"
        )
        self.payload["input"].extend([call, output])
        before = deepcopy(self.payload)
        result, receipt = self.context.project(self.payload, current=self.current)
        packets = self.packets(result)
        steps = [p["step_id"] for p in packets]
        self.assertTrue(set(range(384, 641, 32)) <= set(steps))
        self.assertTrue({0, 128, 256} <= set(steps))
        self.assertNotIn(64, steps)
        self.assertIn(32, steps)  # Original instruction remains available.
        self.assertEqual(
            packets[-1]["system0_proposal"], self.current["system0_proposal"]
        )
        self.assertEqual(packets[-1]["current_eef"], self.current["current_eef"])
        self.assertEqual(packets[-1]["request_id"], self.current["request_id"])
        self.assertEqual(result["input"][-2:], [call, output])
        self.assertEqual(result["text"], before["text"])
        self.assertEqual(self.payload, before)
        self.assertEqual(receipt["extra_model_calls"], 0)

    def test_recent_small_context_is_exactly_unchanged(self):
        current = self.originals[5]
        boundary = next(
            i
            for i, v in enumerate(self.inputs)
            if v.get("role") == "user"
            and json.loads(v["content"][0]["text"])["step_id"] == current["step_id"]
        )
        payload = dict(self.payload, input=self.inputs[: boundary + 1])
        result, receipt = self.context.project(payload, current=current)
        self.assertEqual(result, payload)
        self.assertFalse(receipt["applied"])
        self.assertFalse((self.native / "context_history").exists())

    def test_repeated_projection_is_stable_and_archives_only_public_data(self):
        first, _ = self.context.project(self.payload, current=self.current)
        second, _ = self.context.project(self.payload, current=self.current)
        self.assertEqual(first, second)
        archive = self.native / "context_history"
        self.assertTrue((archive / "index.json").is_file())
        entries = json.loads((archive / "index.json").read_text())["entries"]
        self.assertTrue(entries)
        for entry in entries:
            text = Path(entry["path"]).read_text()
            self.assertNotIn("PRIVATE_NEVER_ARCHIVE", text)
            item = json.loads(text)["item"]
            if item.get("role") == "user":
                for block in item["content"]:
                    if block.get("type") == "saved_image":
                        self.assertTrue(Path(block["path"]).is_file())
        self.assertTrue((self.native / "64/cam_high.png").is_file())

    def test_acceptance_then_append_preserves_the_preceding_projected_prefix(self):
        first, _ = self.context.project(self.payload, current=self.current)
        self.context.commit(first)
        next_packet = deepcopy(self.current)
        next_packet.update(step_id=672, request_id="r672")
        next_packet["system0_proposal"]["candidate_id"] = "new"
        original = self.delivery.prepare(next_packet)
        payload = deepcopy(self.payload)
        payload["input"].extend(
            [
                dict(
                    role="assistant",
                    content=[dict(type="output_text", text="accepted")],
                ),
                dict(
                    role="user",
                    content=[dict(type="input_text", text=json.dumps(original))],
                ),
            ]
        )
        second, _ = self.context.project(payload, current=next_packet)
        self.assertEqual(second["input"][: len(first["input"])], first["input"])

    def test_active_interaction_and_its_original_prefix_survive(self):
        last = self.inputs[-1]["content"][0]
        packet = json.loads(last["text"])
        packet["mixed_control"] = dict(
            entry_step_id=96, press_stroke=dict(acks=[96, 160, 192])
        )
        last["text"] = json.dumps(packet)
        result, _ = self.context.project(self.payload, current=self.current)
        steps = {p["step_id"] for p in self.packets(result)}
        self.assertTrue(set(range(96, 641, 32)) <= steps)

    def test_semantic_occurrence_anchor_resolves_references(self):
        user = [v for v in self.inputs if v.get("role") == "user"]
        packet = json.loads(user[3]["content"][0]["text"])
        packet["system05"] = dict(
            committed_idx=1, instance_id="s1", approved_completed_subtasks=["a"]
        )
        user[3]["content"][0]["text"] = json.dumps(packet)
        result, _ = self.context.project(self.payload, current=self.current)
        self.assertIn(96, {p["step_id"] for p in self.packets(result)})

    def test_current_three_views_restored_when_a_retry_omits_attachments(self):
        self.inputs[-1]["content"] = self.inputs[-1]["content"][:1]
        packet = json.loads(self.inputs[-1]["content"][0]["text"])
        packet["images"] = []
        self.inputs[-1]["content"][0]["text"] = json.dumps(packet)
        result, _ = self.context.project(self.payload, current=self.current)
        packet = self.packets(result)[-1]
        self.assertEqual(
            {d["camera"] for d in packet["images"]},
            {"cam_high", "cam_left_wrist", "cam_right_wrist"},
        )

    def test_no_delivery_commit_before_response_and_reset_expired_receipts(self):
        projected, _ = self.context.project(self.payload, current=self.current)
        receipt = self.workspace / "context/image_receipts.json"
        self.assertFalse(receipt.exists())
        self.context.commit(projected)
        actual = json.loads(receipt.read_text())
        self.assertEqual(actual["episode_id"], "one")
        self.assertNotIn(
            InteractionImages.identity(self.originals[2]["images"][0]),
            {tuple(k) for k in actual["images"]},
        )
        delivery = InteractionImages(receipt)
        delivery.prepare(
            dict(self.current, mixed_control=None), [], current_attached=False
        )
        self.assertEqual(delivery.sent, {tuple(k) for k in actual["images"]})
        delivery.reset()
        self.assertFalse(receipt.with_name("api_context_window.json").exists())

    def test_window_contains_only_images_actually_forwarded(self):
        projected, _ = self.context.project(self.payload, current=self.current)
        for item in projected["input"]:
            if isinstance(item.get("content"), list):
                item["content"] = [
                    b for b in item["content"] if b.get("type") != "input_image"
                ]
        self.context.commit(projected)
        window = json.loads(
            (self.workspace / "context/api_context_window.json").read_text()
        )
        self.assertEqual(window["images"], [])

    def test_retained_view_strip_counts_as_delivered_but_retired_strip_does_not(self):
        projected, _ = self.context.project(self.payload, current=self.current)
        key = InteractionImages.identity(self.originals[2]["images"][0])
        strip = self.native / "strip.png"
        Image.new("RGB", (24, 8), "red").save(strip)
        import hashlib

        digest = hashlib.sha256(strip.read_bytes()).hexdigest()
        receipt_path = self.workspace / "context/image_receipts.json"
        receipt_path.write_text(
            json.dumps(
                dict(episode_id="one", images=[key], view_sources={digest: [key]})
            )
        )
        projected["input"].append(
            dict(
                role="user",
                content=[
                    dict(
                        type="input_image",
                        image_url="data:image/png;base64,"
                        + base64.b64encode(strip.read_bytes()).decode(),
                    )
                ],
            )
        )
        self.context.commit(projected)
        receipt = json.loads(receipt_path.read_text())
        self.assertIn(key, {tuple(k) for k in receipt["images"]})
        generation = receipt["generation"]
        projected, _ = self.context.project(self.payload, current=self.current)
        self.context.commit(projected)
        receipt = json.loads(receipt_path.read_text())
        self.assertNotIn(key, {tuple(k) for k in receipt["images"]})
        self.assertNotEqual(generation, receipt["generation"])

    def test_stale_foreign_and_orphaned_input_cannot_dispatch(self):
        bad = [
            dict(self.current, request_id="other"),
            dict(self.current, episode_id="other"),
        ]
        for current in bad:
            with (
                self.subTest(current=current["request_id"]),
                self.assertRaises(HistoryContextError),
            ):
                self.context.project(self.payload, current=current)
        self.payload["input"].append(
            dict(type="custom_tool_call_output", call_id="missing", output="orphan")
        )
        with self.assertRaises(HistoryContextError):
            self.context.project(self.payload, current=self.current)

    def test_server_held_context_and_missing_reference_fail_before_transport(self):
        with self.assertRaises(HistoryContextError):
            self.context.project(
                dict(self.payload, previous_response_id="held"), current=self.current
            )
        packet = json.loads(self.inputs[-1]["content"][0]["text"])
        packet["current_eef"] = dict(evidence_ref="absent#/current_eef")
        self.inputs[-1]["content"][0]["text"] = json.dumps(packet)
        with self.assertRaises(HistoryContextError):
            self.context.project(self.payload, current=self.current)
