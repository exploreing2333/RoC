"""Sparse physical landmarks preserve episode boundaries and delivery semantics."""

from pathlib import Path
import json
import hashlib
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
from event_trigger.policy_agent.robodojo.skill.interaction_images import InteractionImages


class InteractionImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.rows = []
        for step, z in enumerate([0.5, 0.4, 0.3, 0.2, 0.3, 0.4], 1):
            images = []
            for cam, offset in [
                ("cam_high", 0),
                ("cam_left_wrist", 10),
                ("cam_right_wrist", 20),
            ]:
                path = root / f"{step}_{cam}.png"
                Image.new("RGB", (8, 8), (step * 30, offset, 0)).save(path)
                images.append(dict(camera=cam, path=str(path)))
            self.rows.append(
                dict(
                    after_step_id=step,
                    after_images=images,
                    after_eef={"left": dict(position=[0.0, 0.0, z])},
                )
            )
        self.packet = dict(
            episode_id="one",
            step_id=6,
            images=self.rows[-1]["after_images"],
            mixed_control=dict(entry_step_id=0, goals={"left": "press"}),
        )

    def test_paired_fixed_before_low_after_and_wrist_contact_view(self):
        delivery = InteractionImages()
        frames = delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(3, "cam_high"), (4, "cam_high"), (5, "cam_high"), (4, "cam_left_wrist")],
        )
        self.assertEqual(
            [r["role"] for r in frames],
            ["fixed_before", "fixed_low", "fixed_after", "wrist_low"],
        )
        self.assertNotIn("success", str(frames))

    def test_images_use_host_selected_reference_even_when_motion_fallback_differs(self):
        self.packet["mixed_control"]["press_stroke"] = dict(
            arm="left", acks=[2, 4, 5], reference="reviewed"
        )
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(2, "cam_high"), (4, "cam_high"), (5, "cam_high"), (4, "cam_left_wrist")],
        )
        # A release does not discard the same arm's outstanding press evidence.
        self.packet["mixed_control"]["goals"] = {"left": "release"}
        self.assertEqual(
            InteractionImages().prepare(self.packet, self.rows, current_attached=True),
            frames,
        )

    def test_pre_ascent_view_has_no_after_retreat_image(self):
        self.packet.update(step_id=4, images=self.rows[3]["after_images"])
        self.packet["mixed_control"]["press_stroke"] = dict(
            arm="left", acks=[2, 4, 4], reference="current_pre_ascent_low"
        )
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=False
        )
        self.assertEqual(
            [f["role"] for f in frames], ["fixed_before", "fixed_low", "wrist_low"]
        )
        self.assertEqual([f["step_id"] for f in frames], [2, 4, 4])

    def test_confirmed_retired_press_is_not_automatically_delivered_again(self):
        self.packet["press_review"] = dict(confirmed_press=dict(retreated=True))
        self.assertEqual(
            InteractionImages().prepare(self.packet, self.rows, current_attached=True),
            [],
        )

    def test_host_landmark_outside_actual_prefix_is_a_contract_error(self):
        from event_trigger.policy_agent.robodojo.io import ControllerContractError

        self.packet["mixed_control"]["press_stroke"] = dict(arm="left", acks=[2, 4, 7])
        with self.assertRaises(ControllerContractError):
            InteractionImages().prepare(self.packet, self.rows, current_attached=True)

    def test_lower_resting_pose_does_not_replace_an_earlier_stroke(self):
        for row, z in zip(self.rows, [0.5, 0.3, 0.4, 0.5, 0.2, 0.2]):
            row["after_eef"]["left"]["position"][2] = z
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(1, "cam_high"), (2, "cam_high"), (3, "cam_high"), (2, "cam_left_wrist")],
        )
        self.assertEqual(len(frames), 4)

    def test_wrong_intended_arm_does_not_hide_actual_stroke_or_select_rest_jitter(self):
        self.packet["mixed_control"]["goals"] = {"right": "press"}
        for row, z in zip(self.rows, [0.6, 0.601, 0.6, 0.599, 0.6, 0.6]):
            row["after_eef"]["right"] = dict(position=[0.0, 0.0, z])
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(3, "cam_high"), (4, "cam_high"), (5, "cam_high"), (4, "cam_left_wrist")],
        )
        self.assertEqual({r["landmark_arm"] for r in frames}, {"left"})
        self.assertLessEqual(len(frames), 4)

    def test_arm_selection_ignores_larger_motion_outside_this_stage(self):
        self.packet["mixed_control"]["entry_step_id"] = 2
        for row, z in zip(self.rows, [2.0, 0.0, 0.6, 0.6, 0.6, 0.6]):
            row["after_eef"]["right"] = dict(position=[0.0, 0.0, z])
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual({r["landmark_arm"] for r in frames}, {"left"})
        self.assertTrue(all(r["step_id"] > 2 for r in frames))

    def test_rgb_peak_does_not_change_stable_motion_selection_or_image_budget(self):
        self.packet["mixed_control"]["target_edge"] = dict(
            status="measured", reference_ack=1, peak=[3, 0.8, 0.2], return_ack=5
        )
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(3, "cam_high"), (4, "cam_high"), (5, "cam_high"), (4, "cam_left_wrist")],
        )
        self.assertEqual(len(frames), 4)

    def test_static_edge_noise_does_not_displace_the_actual_contact_interval(self):
        self.packet["mixed_control"]["target_edge"] = dict(
            status="measured", reference_ack=1, peak=[2, 0.05, 0.2], return_ack=None
        )
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames],
            [(3, "cam_high"), (4, "cam_high"), (5, "cam_high"), (4, "cam_left_wrist")],
        )

    def test_transport_retry_repeats_uncommitted_payload_but_commit_deduplicates(self):
        delivery = InteractionImages()
        first = delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertEqual(
            delivery.prepare(self.packet, self.rows, current_attached=True), first
        )
        delivery.commit()
        self.assertEqual(
            delivery.prepare(self.packet, self.rows, current_attached=False), []
        )
        self.assertEqual(
            InteractionImages().prepare(self.packet, self.rows, current_attached=True),
            first,
        )

    def test_current_pixels_future_steps_and_previous_occurrences_are_excluded(self):
        self.packet.update(step_id=4, images=self.rows[3]["after_images"])
        frames = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            [(r["step_id"], r["camera"]) for r in frames], [(3, "cam_high")]
        )
        self.packet["mixed_control"]["entry_step_id"] = 3
        self.assertEqual(
            InteractionImages().prepare(self.packet, self.rows, current_attached=True),
            [],
        )

    def test_nonpress_and_other_episode_do_not_reuse_evidence(self):
        delivery = InteractionImages()
        first = delivery.prepare(self.packet, self.rows, current_attached=True)
        delivery.commit()
        self.packet["episode_id"] = "two"
        self.assertEqual(
            delivery.prepare(self.packet, self.rows, current_attached=True), first
        )
        self.packet["mixed_control"]["goals"] = {"left": "acquire"}
        self.assertEqual(
            delivery.prepare(self.packet, self.rows, current_attached=True), []
        )

    def test_disk_receipts_only_follow_accepted_delivery_and_clear_on_compaction(self):
        path = Path(self.temp.name) / "receipts.json"
        delivery = InteractionImages(path)
        delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertFalse(path.exists())
        delivery.commit()
        self.assertEqual(json.loads(path.read_text())["episode_id"], "one")
        first = len(json.loads(path.read_text())["images"])
        delivery.record_view(self.rows[1]["after_images"][0]["path"])
        self.assertEqual(len(json.loads(path.read_text())["images"]), first + 1)
        delivery.reset()
        self.assertEqual(json.loads(path.read_text()), dict(episode_id=None, images=[]))

    def test_prepared_strip_does_not_commit_until_view_receipt_and_changed_copy_is_ignored(
        self,
    ):
        delivery = InteractionImages()
        delivery.prepare(self.packet, self.rows, current_attached=True)
        delivery.commit()
        path = Path(self.temp.name) / "strip.png"
        source = self.rows[1]["after_images"][0]
        with Image.open(source["path"]) as image:
            image.save(path)
        receipt = path.with_suffix(".png.sources.json")
        receipt.write_text(
            json.dumps(
                dict(
                    image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    source_images=[source],
                )
            )
        )
        key = delivery.identity(source)
        self.assertNotIn(key, delivery.sent)
        delivery.record_view(path)
        self.assertIn(key, delivery.sent)
        delivery.sent.remove(key)
        Image.new("RGB", (8, 8), "white").save(path)
        delivery.record_view(path)
        self.assertNotIn(key, delivery.sent)
        receipt.write_text("{broken")
        delivery.record_view(path)
        self.assertNotIn(key, delivery.sent)

    def _selected_region(self):
        from event_trigger.policy_agent.robodojo.skill.evidence_tool import reader

        delivery = InteractionImages(Path(self.temp.name) / "receipts.json")
        self.packet["system05"] = dict(current_subtask="press", committed_idx=0)
        delivery.prepare(self.packet, self.rows, current_attached=True)
        delivery.commit()
        path = Path(self.temp.name) / "selected.png"
        reader().image_strip(self.rows[:2], path, camera="cam_high", crop=[1, 1, 7, 7])
        delivery.record_region(path)
        return delivery

    def test_low_review_supplies_same_arm_stroke_start_with_or_without_a_crop(self):
        crop = self._selected_region()
        self.packet["mixed_control"]["press_stroke"] = dict(
            arm="left", acks=[4, 5, 6], reference="localized"
        )
        item = dict(arm="left", start_ack=2, low_ack=5)
        self.packet["press_review"] = dict(low_point=dict(occurrences=[item]))
        full = InteractionImages().prepare(
            self.packet, self.rows, current_attached=True
        )
        self.assertEqual(
            (full[0]["role"], full[0]["step_id"]), ("fixed_stroke_start", 2)
        )
        strip = crop.prepare(self.packet, self.rows, current_attached=True)
        self.assertIn(2, strip[0]["actual_acks"])
        item["arm"] = "right"
        other = crop.prepare(self.packet, self.rows, current_attached=True)
        self.assertNotIn(2, other[0]["actual_acks"])

    def test_context_retirement_retains_selected_crop_but_never_seen_receipts(self):
        delivery = self._selected_region()
        before = dict(delivery.regions)
        self.assertEqual(before[("one", "press", "cam_high")]["reference_ack"], 1)
        delivery.reset(preserve_regions=True)
        self.assertFalse(delivery.sent)
        self.assertFalse(delivery.available)
        self.assertEqual(delivery.regions, before)
        frames = delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertEqual(frames[0]["actual_acks"], [1, 3, 4, 5, 6])
        self.assertTrue(frames[0]["role"].startswith("actor_selected_region"))
        # A crop is a preference, not proof of delivery of its full sources.
        self.assertNotIn(
            delivery.identity(self.rows[0]["after_images"][0]), delivery.sent
        )
        delivery.commit()
        self.assertFalse(
            delivery.prepare(self.packet, self.rows, current_attached=True)
        )
        self.packet["episode_id"] = "two"
        other = delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertEqual(other[0]["role"], "fixed_before")
        delivery.reset()
        self.assertFalse(delivery.regions)

    def test_previous_loading_reference_delivered_with_current_crop_without_promoting_claim(
        self,
    ):
        delivery = self._selected_region()
        delivery.reset(preserve_regions=True)
        self.packet["system05"]["committed_idx"] = 2
        self.packet["mixed_control"]["press_stroke"] = dict(arm="left", acks=[4, 5, 6])
        self.packet["press_review"] = dict(
            comparison_reference=dict(
                arm="left", low_ack=2, stage_index=0, basis="policy_trusted_unverified"
            )
        )
        frames = delivery.prepare(self.packet, self.rows, current_attached=True)
        self.assertEqual(frames[0]["actual_acks"], [1, 2, 4, 5, 6])
        self.assertEqual(
            frames[0]["historical_reference"]["basis"], "policy_trusted_unverified"
        )
        self.assertNotIn("confirmed_press", self.packet["press_review"])
        from event_trigger.policy_agent.robodojo.skill.run import content_items

        visible = json.loads(
            content_items(
                dict(self.packet, images=frames), images=True, max_image_edge=0
            )[0]["text"]
        )
        self.assertEqual(visible["images"][0]["actual_acks"], [1, 2, 4, 5, 6])
        self.assertEqual(
            visible["images"][0]["historical_reference"]["basis"],
            "policy_trusted_unverified",
        )
        # Future or same-stage references cannot become a historical attachment.
        for values in [dict(low_ack=7), dict(stage_index=2), dict(arm="right")]:
            old = dict(self.packet["press_review"]["comparison_reference"])
            self.packet["press_review"]["comparison_reference"].update(values)
            rejected = delivery.prepare(self.packet, self.rows, current_attached=True)
            self.assertEqual(rejected[0]["actual_acks"], [1, 4, 5, 6])
            self.assertNotIn("historical_reference", rejected[0])
            self.packet["press_review"]["comparison_reference"] = old
