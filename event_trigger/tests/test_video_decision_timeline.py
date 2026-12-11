"""Decision ticks must precede, rather than follow, the actions they release."""

import json
import tempfile
import unittest
from pathlib import Path

from event_trigger.video_render import decision_markers, executed_intents


class VideoDecisionTimelineTests(unittest.TestCase):
    def test_action_intent_follows_only_acknowledged_interval_without_relabeling_stage(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            live = Path(directory)
            records = [
                dict(
                    source="GPT_ACTION",
                    start_tick=410,
                    end_tick=415,
                    response=dict(reason="Clear the released block"),
                ),
                dict(
                    source="GPT_ACTION",
                    start_tick=415,
                    end_tick=415,
                    response=dict(reason="Unexecuted intent"),
                ),
                dict(
                    source="SYSTEM0_POLICY",
                    start_tick=415,
                    end_tick=420,
                    response=dict(reason="Policy transport"),
                ),
                dict(
                    source="GPT_ACTION",
                    start_tick=420,
                    end_tick=425,
                    response=dict(reason="Press the target"),
                ),
            ]
            path = live / "original_policy_history.json"
            path.write_text(json.dumps(records))
            original = path.read_bytes()
            intents = executed_intents(live, 423)
            self.assertNotIn(410, intents)
            self.assertNotIn(416, intents)
            self.assertNotIn(424, intents)
            self.assertEqual(intents[415], "Clear the released block")
            self.assertEqual(intents[421], "Press the target")
            self.assertEqual(path.read_bytes(), original)

    def test_semantic_correction_and_its_host_commit_are_not_motion_takeovers(self):
        with tempfile.TemporaryDirectory() as directory:
            live = Path(directory)
            (live / "reviews.json").write_text(
                json.dumps(
                    [
                        {"at_step": 4, "decision": "correct_successor"},
                        {"at_step": 5, "decision": "semantic_repair_no_takeover"},
                        {
                            "at_step": 6,
                            "decision": "reject_and_requery_system05_successor",
                        },
                    ]
                )
            )
            markers = decision_markers(live, 6)
            self.assertEqual([row["kind"] for row in markers], ["semantic"] * 3)

    def test_grasp_judgment_uses_observed_physical_step_and_takeover_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            live = Path(directory)
            (live / "reviews.json").write_text(
                json.dumps(
                    [
                        {"at_step": 4, "decision": "allow"},
                        {"at_step": 5, "decision": "gpt_direct_eef"},
                        {"at_step": 6, "decision": "takeover"},
                    ]
                )
            )
            (live / "grasp_action_reviews.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        {
                            "physical_before_step_id": 4,
                            "recorded_at_step_id": 9,
                            "response": {"mode": "allow"},
                        },
                        {
                            "physical_before_step_id": 6,
                            "recorded_at_step_id": 10,
                            "response": {"mode": "allow"},
                        },
                    ]
                )
                + "\n"
            )
            markers = decision_markers(live, 6)
            self.assertEqual([row["step"] for row in markers], [4, 6])
            self.assertEqual(markers[0]["grasp_judgments"], 1)
            self.assertEqual(markers[1]["kind"], "takeover")
            self.assertEqual(markers[1]["sources"], ["event_review", "grasp_review"])


if __name__ == "__main__":
    unittest.main()
