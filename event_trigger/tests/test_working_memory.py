"""Causal working memory records accepted judgments without another model turn."""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from event_trigger.policy_agent.robodojo.skill.working_memory import save_decision


class WorkingMemoryTests(unittest.TestCase):
    def minimal_record(self):
        return (
            dict(step_id=0, observation_path="/episode/initial.json"),
            dict(
                status="completed",
                turn_id="accepted",
                physical_before=0,
                physical_after=1,
                physical_actions=1,
                decision=dict(mode="approve"),
            ),
        )

    def test_public_judgment_is_preserved_once_without_overwriting_manual_notes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "NOTES.md"
            path.write_text("Unresolved: the object may be occluded.\n")
            packet = dict(
                step_id=4,
                observation_path="/episode/observations/4.json",
                system05=dict(
                    instance_id="stage-2", current_subtask="Acquire the object"
                ),
            )
            receipt = dict(
                status="completed",
                turn_id="turn-1",
                physical_before=4,
                physical_after=6,
                physical_actions=2,
                decision=dict(
                    mode="approve",
                    steps=2,
                    reason="Align the fingers",
                    assessment=dict(predicted_next_intent="Approach the target"),
                ),
            )
            originals = deepcopy((packet, receipt))
            save_decision(root, packet, receipt)
            saved = path.read_text()
            save_decision(root, packet, receipt)
            self.assertEqual(path.read_text(), saved)
            self.assertTrue(saved.startswith("Unresolved:"))
            row = json.loads(saved.split("```json\n")[1].split("\n```")[0])
            self.assertEqual(row["decision"], receipt["decision"])
            self.assertEqual(row["judged_at_step"], 4)
            self.assertEqual(
                row["acknowledged_operation"],
                dict(start_step=4, end_step=6, executed_steps=2),
            )
            self.assertNotIn("success", row)
            self.assertEqual((packet, receipt), originals)

    def test_rejected_or_uncertain_dispatch_never_creates_confirmed_memory(self):
        with TemporaryDirectory() as temp:
            for status in (
                "dispatching",
                "rejected_before_execution",
                "uncertain_do_not_replay",
                "host_contract_error",
            ):
                save_decision(temp, {}, dict(status=status))
            self.assertFalse((Path(temp) / "NOTES.md").exists())

    def test_host_never_follows_agent_note_symlinks_or_hardlinks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            agent = root / "agent"
            agent.mkdir()
            outside = root / "outside"
            outside.write_text("host-owned evidence")
            notes = agent / "NOTES.md"
            for link in ("symlink", "hardlink"):
                if link == "symlink":
                    notes.symlink_to(outside)
                else:
                    os.link(outside, notes)
                with self.assertRaises(OSError):
                    save_decision(agent, *self.minimal_record())
                self.assertEqual(outside.read_text(), "host-owned evidence")
                notes.unlink()

    @unittest.skipUnless(
        os.geteuid() == 0, "Isolated actor ownership requires a privileged test host"
    )
    def test_recreated_notes_remain_writable_by_isolated_actor(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            os.chown(root, 65534, 65534)
            save_decision(root, *self.minimal_record())
            notes = root / "NOTES.md"
            self.assertEqual((notes.stat().st_uid, notes.stat().st_gid), (65534, 65534))
            child = os.fork()
            if child == 0:
                try:
                    os.setgroups([])
                    os.setgid(65534)
                    os.setuid(65534)
                    with notes.open("a") as stream:
                        stream.write("Actor reference retained\n")
                except BaseException:
                    os._exit(1)
                os._exit(0)
            _, status = os.waitpid(child, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            self.assertTrue(notes.read_text().endswith("Actor reference retained\n"))
