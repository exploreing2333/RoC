"""Batch lookup retains exact chronological evidence without outcome selection."""

import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
import numpy as np

from event_trigger.paths import SKILL_ROOT


class HistoryReaderTests(unittest.TestCase):
    def setUp(self):
        self.script = SKILL_ROOT / "context/read_evidence.py"
        spec = importlib.util.spec_from_file_location("history_reader", self.script)
        self.reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.reader)
        self.rows = [
            dict(
                before_step_id=i - 1,
                after_step_id=i,
                source="SYSTEM0_POLICY",
                executed_action=[0.0] * 6 + [float(i < 3)] + [0.0] * 6 + [1.0],
                after_eef=dict(left={"z": i}, right={"z": 2 * i}),
                after_images=[
                    dict(camera=c, path=f"{i}/{c}.png")
                    for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                ],
            )
            for i in range(1, 7)
        ]

    def test_long_ranges_keep_every_requested_actual_ack_by_default(self):
        rows = [dict(after_step_id=i, source="SYSTEM0_POLICY") for i in range(1, 1001)]
        result = self.reader.transitions(rows, 1, 1000)
        self.assertEqual([row["after_step_id"] for row in result], list(range(1, 1001)))
        self.assertEqual(len(rows), 1000)

    def test_irregular_history_remains_complete_without_an_explicit_stride(self):
        rows = [dict(after_step_id=i) for i in (1, 2, 3, 4, 500, 501, 900, 1000)]
        result = self.reader.transitions(rows, 1, 1000)
        self.assertEqual(
            [row["after_step_id"] for row in result], [1, 2, 3, 4, 500, 501, 900, 1000]
        )
        spaced = self.reader.transitions(rows, 1, 1000, stride=200)
        self.assertEqual(
            [row["after_step_id"] for row in spaced], [1, 4, 500, 501, 900, 1000]
        )

    def test_stride_keeps_endpoints_and_explicit_keyframes(self):
        rows = [dict(after_step_id=i) for i in range(1, 101)]
        result = self.reader.transitions(rows, ranges=[(1, 100)], steps=[5], stride=20)
        self.assertEqual(
            [row["after_step_id"] for row in result], [1, 5, 21, 41, 61, 81, 100]
        )
        self.assertEqual(len(self.reader.transitions(rows, 1, 100, stride=1)), 100)
        self.assertEqual(
            [
                r["after_step_id"]
                for r in self.reader.transitions(rows, steps=[100, 5, 1])
            ],
            [1, 5, 100],
        )

    def test_invalid_stride_is_rejected(self):
        for stride in (0, -1, False, 1.5):
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                self.reader.transitions(self.rows, 1, 6, stride=stride)

    def test_strip_preserves_pixels_order_and_omits_duplicate_image_paths(self):
        with TemporaryDirectory() as temp:
            rows, pixels = [], []
            for i in range(3):
                array = np.full((12, 16, 3), i * 60, dtype=np.uint8)
                pixels.append(array)
                path = Path(temp) / f"{i}.png"
                Image.fromarray(array).save(path)
                rows.append(
                    dict(
                        after_step_id=i + 10,
                        after_eef={
                            "left": dict(
                                position=[0.0, 0.0, i * 0.01],
                                gripper_opening_command=1.0,
                            )
                        },
                        after_images=[dict(camera="cam_left_wrist", path=str(path))],
                    )
                )
            result = self.reader.image_strip(
                rows, Path(temp) / "strip.png", camera="cam_left_wrist", arm="left"
            )
            rendered = np.asarray(Image.open(result["image_path"]))
            for i, array in enumerate(pixels):
                np.testing.assert_array_equal(
                    rendered[20:32, i * 16 : (i + 1) * 16], array
                )
            self.assertEqual([r["ack"] for r in result["actual_frames"]], [10, 11, 12])
            self.assertTrue(all(set(r) == {"ack"} for r in result["actual_frames"]))
            self.assertNotIn("after_images", json.dumps(result))
            larger = self.reader.image_strip(
                rows * 3, Path(temp) / "large.png", camera="cam_left_wrist"
            )
            self.assertEqual(
                [r["ack"] for r in larger["actual_frames"]], [10, 11, 12] * 3
            )
            self.reader.MAX_STRIP_PIXELS = 100
            rejected = Path(temp) / "too-large.png"
            with self.assertRaisesRegex(
                ValueError, "No frames were sampled or discarded"
            ):
                self.reader.image_strip(rows, rejected, camera="cam_left_wrist")
            self.assertFalse(rejected.exists())

    def test_fixed_camera_strip_preserves_a_common_baseline_for_all_six_frames(self):
        with TemporaryDirectory() as temp:
            rows = []
            for i in range(6):
                path = Path(temp) / f"{i}.png"
                source = Image.new("RGB", (40, 30), (i * 40, 0, 0))
                source.putpixel((4, 4), (255, 255, 255))
                source.save(path)
                rows.append(
                    dict(
                        after_step_id=i + 1,
                        after_images=[dict(camera="cam_high", path=str(path))],
                    )
                )
            result = self.reader.image_strip(
                rows,
                Path(temp) / "fixed.png",
                camera="cam_high",
                crop=(0, 0, 20, 20),
                scale=2,
            )
            with Image.open(result["image_path"]) as image:
                self.assertEqual(image.size, (240, 60))
                for i in range(6):
                    self.assertEqual(image.getpixel((i * 40 + 5, 25)), (i * 40, 0, 0))
                    for x in (8, 9):
                        for y in (28, 29):
                            self.assertEqual(
                                image.getpixel((i * 40 + x, y)), (255, 255, 255)
                            )
                    self.assertEqual(image.getpixel((i * 40 + 7, 28)), (i * 40, 0, 0))

    def test_disjoint_and_overlapping_ranges_preserve_actual_order_without_duplicates(
        self,
    ):
        batched = self.reader.transitions(
            dict(transitions=self.rows),
            ranges=[(4, 6), (2, 4)],
            arm="left",
            camera="cam_left_wrist",
            fields=["after_step_id", "executed_action", "after_eef", "after_images"],
        )
        separate = self.reader.transitions(
            dict(transitions=self.rows),
            2,
            6,
            arm="left",
            camera="cam_left_wrist",
            fields=["after_step_id", "executed_action", "after_eef", "after_images"],
        )
        self.assertEqual(batched, separate)
        self.assertEqual([r["after_step_id"] for r in batched], [2, 3, 4, 5, 6])
        self.assertEqual(len(self.rows[0]["executed_action"]), 14)

    def test_cli_strip_omits_current_camera_and_crops_before_delivery(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "experience").mkdir()
            (root / "context").mkdir()
            rows = []
            for step in (1, 2, 3):
                image = root / f"{step}.png"
                Image.new("RGB", (40, 30), (step * 40, 0, 0)).save(image)
                rows.append(
                    dict(
                        after_step_id=step,
                        after_images=[dict(camera="cam_high", path=str(image))],
                    )
                )
            path = root / "experience/manifest.json"
            path.write_text(json.dumps(dict(transitions=rows)))
            (root / "latest.json").write_text(
                json.dumps(dict(step_id=3, episode_id="one"))
            )
            output = subprocess.check_output(
                [
                    sys.executable,
                    str(self.script),
                    str(path),
                    "--steps",
                    "1",
                    "2",
                    "3",
                    "--camera",
                    "cam_high",
                    "--fields",
                    "after_eef",
                    "--crop",
                    "0",
                    "0",
                    "10",
                    "10",
                    "--scale",
                    "2",
                    "--strip",
                    str(root / "strip.png"),
                ],
                text=True,
            )
            result = json.loads(output)
            self.assertEqual([r["ack"] for r in result["actual_frames"]], [1, 2])
            with Image.open(result["image_path"]) as image:
                self.assertEqual(image.size, (40, 40))
                self.assertEqual(image.getpixel((0, 20)), (40, 0, 0))
                self.assertEqual(image.getpixel((20, 20)), (80, 0, 0))
            (root / "context/image_receipts.json").write_text(
                json.dumps(
                    dict(
                        episode_id="one",
                        images=[
                            [
                                "cam_high",
                                hashlib.sha256(
                                    (root / "2.png").read_bytes()
                                ).hexdigest(),
                            ]
                        ],
                    )
                )
            )
            output = subprocess.check_output(
                [
                    sys.executable,
                    str(self.script.resolve()),
                    str(path),
                    "--steps",
                    "1",
                    "2",
                    "3",
                    "--camera",
                    "cam_high",
                    "--strip",
                    str(root / "deduplicated.png"),
                ],
                text=True,
                cwd=root,
            )
            result = json.loads(output)
            self.assertEqual([row["ack"] for row in result["actual_frames"]], [1])
            self.assertEqual(result["reuse_delivered_acks"], [2, 3])

    def test_index_exposes_command_crossings_without_object_or_outcome_claims(self):
        index = self.reader.history_index(
            dict(transitions=self.rows, chunks=["large payload"])
        )
        self.assertEqual(index["ack_range"], [1, 6])
        self.assertEqual(
            index["opening_crossings"],
            [dict(after_step_id=3, arm="left", opening_before=1.0, opening_after=0.0)],
        )
        self.assertNotIn("chunks", index)
        self.assertNotIn("grasp_success", index)

    def test_cli_exact_steps_returns_both_requested_views_and_native_values(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "history.json"
            path.write_text(json.dumps(dict(transitions=self.rows)))
            output = subprocess.check_output(
                [
                    sys.executable,
                    str(self.script),
                    str(path),
                    "--steps",
                    "5",
                    "2",
                    "5",
                    "--fields",
                    "after_step_id",
                    "after_eef",
                    "after_images",
                ],
                text=True,
            )
            selected = json.loads(output)
            self.assertEqual(
                selected,
                [
                    {k: row[k] for k in ("after_step_id", "after_eef", "after_images")}
                    for row in (self.rows[1], self.rows[4])
                ],
            )

    def test_sparse_index_does_not_invent_a_command_crossing_across_missing_acks(self):
        first, last = self.rows[0].copy(), self.rows[3].copy()
        first["executed_action"] = [0.0] * 14
        last["before_state"] = [1.0] * 14
        last["executed_action"] = [1.0] * 14
        index = self.reader.history_index(dict(transitions=[first, last]))
        self.assertEqual(index["opening_crossings"], [])
        self.assertEqual(len(index["source_intervals"]), 2)

    def test_cli_batch_combines_cameras_and_fields_without_duplicate_delivery(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "experience").mkdir()
            (root / "context").mkdir()
            rows = []
            for step in range(1, 7):
                images = []
                for camera, offset in [("cam_high", 0), ("cam_left_wrist", 10)]:
                    path = root / f"{step}_{camera}.png"
                    Image.new("RGB", (20, 16), (step * 30, offset, 0)).save(path)
                    images.append(dict(camera=camera, path=str(path)))
                rows.append(
                    dict(
                        after_step_id=step,
                        executed_action=list(range(14)),
                        after_images=images,
                    )
                )
            manifest = root / "experience/manifest.json"
            manifest.write_text(json.dumps(dict(episode_id="one", transitions=rows)))
            (root / "latest.json").write_text(
                json.dumps(dict(episode_id="one", step_id=6))
            )
            receipts = root / "context/image_receipts.json"
            receipts.write_text(
                json.dumps(
                    dict(
                        episode_id="one",
                        images=[
                            [
                                "cam_high",
                                hashlib.sha256(
                                    (root / "2_cam_high.png").read_bytes()
                                ).hexdigest(),
                            ]
                        ],
                    )
                )
            )
            before = receipts.read_bytes()
            first = dict(
                steps=[1, 2, 3, 6], camera="cam_high", strip=str(root / "high.png")
            )
            batch = [
                first,
                dict(
                    steps=[2, 3, 5, 6],
                    camera="cam_left_wrist",
                    crop=[0, 0, 10, 10],
                    scale=2,
                    strip=str(root / "wrist.png"),
                ),
                dict(pointer="/episode_id"),
                dict(
                    steps=[2, 4],
                    fields=["after_step_id", "executed_action"],
                    arm="left",
                ),
                dict(first, strip=str(root / "duplicate.png")),
            ]
            output = subprocess.check_output(
                [
                    sys.executable,
                    str(self.script.resolve()),
                    str(manifest),
                    "--batch",
                    json.dumps(batch),
                ],
                text=True,
                cwd=root,
            )
            result = json.loads(output)
            self.assertEqual([f["ack"] for f in result[0]["actual_frames"]], [1, 3])
            self.assertEqual(result[0]["reuse_delivered_acks"], [2, 6])
            self.assertEqual([f["ack"] for f in result[1]["actual_frames"]], [2, 3, 5])
            self.assertEqual(result[2], "one")
            self.assertEqual(
                result[3],
                [dict(after_step_id=i, executed_action=list(range(7))) for i in (2, 4)],
            )
            self.assertEqual(result[4], dict(reuse_batch_result=0))
            self.assertFalse((root / "duplicate.png").exists())
            self.assertEqual(receipts.read_bytes(), before)
            self.assertEqual(json.loads(manifest.read_text())["transitions"], rows)
            with Image.open(result[1]["image_path"]) as strip:
                self.assertEqual(strip.size, (60, 40))
                self.assertEqual(strip.getpixel((0, 20)), (60, 10, 0))

    def test_batch_rejects_invalid_selections_before_creating_strips(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(transitions=[])))
            output = root / "strip.png"
            first = dict(steps=[1], camera="cam_high", strip=str(output))
            invalid = [
                [],
                {},
                [dict(path="/other_episode")],
                [first, dict(steps=[1], stride=0)],
                [first, dict(steps=[-1])],
                [first, dict(pointer="/transitions", strip=str(root / "bad.png"))],
                [first, dict(steps=[2], camera="cam_high", strip=str(output))],
                [dict(batch=[])],
            ]
            for batch in invalid:
                with self.subTest(batch=batch):
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(self.script.resolve()),
                            str(manifest),
                            "--batch",
                            json.dumps(batch),
                        ],
                        text=True,
                        capture_output=True,
                        cwd=root,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(output.exists())

    def test_transition_instructions_arrive_before_first_completion_review(self):
        from event_trigger.policy_agent.robodojo.skill.instruction_delivery import (
            InstructionDelivery,
        )

        delivery = InstructionDelivery()
        packet = dict(
            owner="system0",
            pending_transition={"proposal_id": "next"},
            skill_route=dict(skill="robot-event-review"),
        )
        first = delivery.prepare(packet, SKILL_ROOT)
        retry = delivery.prepare(packet, SKILL_ROOT)
        self.assertEqual(first, retry)
        delivery.commit()
        successor = dict(
            owner="system0",
            successor_after_completion={"proposal": {"proposal_id": "next"}},
            skill_route=dict(skill="robot-subtask-handoff"),
        )
        # All required methods were supplied with the first semantic review;
        # the actual producer successor still receives its own judgment.
        self.assertNotIn("input_guide", delivery.prepare(successor, SKILL_ROOT))
        self.assertIn(
            "input_guide", InstructionDelivery().prepare(successor, SKILL_ROOT)
        )
