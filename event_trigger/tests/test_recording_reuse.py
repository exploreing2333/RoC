"""Observation reuse must preserve executed commands and complete causal RGB."""

import json
import contextlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import imageio.v2 as imageio
import numpy as np

from event_trigger.history_io import FrameStore, copy_episode_tree, read_transitions
from event_trigger.observation_cache import ObservationCache
from event_trigger.engine.combined_session import CombinedSession
from support import CAMERAS, session_double


def execute_and_record(session):
    before = session._system0_observation_snapshot()
    row, event = session._execute_system0_step()
    session._record_system0_step_experience(row, before)
    return event


class ObservationReuseTests(unittest.TestCase):
    def test_composed_policy_ack_history_and_semantic_queries_match_without_double_render(
        self,
    ):
        with TemporaryDirectory() as temp:
            sessions = [session_double(Path(temp) / str(i)) for i in range(2)]
            for i, session in enumerate(sessions):
                session.task.get_obs = Mock(wraps=session.task.get_obs)
                if i:
                    cache = ObservationCache()
                    session.native.raw_observation = lambda: cache.read(
                        (
                            session.task.take_action_cnt,
                            session.task.scene.physics_steps,
                        ),
                        session.task.get_obs,
                    )
                    session.native.observation = session.native.raw_observation
                session.native.last_obs = session.native.observation()
                session._prepare_fresh_system0_proposal()
                for _ in range(4):
                    execute_and_record(session)
                # Semantic queries must still ingest exactly the same source frames.
                session._ingest_before_external_action()
                session._flush_history()
            baseline, optimized = sessions
            self.assertEqual(len(optimized._experience), 4)
            np.testing.assert_array_equal(
                baseline.task.actuator_calls, optimized.task.actuator_calls
            )
            self.assertEqual(
                baseline.model.progress_submissions,
                optimized.model.progress_submissions,
            )
            self.assertEqual(
                len(baseline.model.observations), len(optimized.model.observations)
            )
            self.assertEqual(optimized.task.get_obs.call_count, 5)
            self.assertGreater(
                baseline.task.get_obs.call_count, optimized.task.get_obs.call_count
            )
            for old, new in zip(baseline._experience, optimized._experience):
                for field in (
                    "executed_action",
                    "before_state",
                    "after_state",
                    "before_eef",
                    "after_eef",
                    "before_step_id",
                    "after_step_id",
                    "physics_substeps",
                    "source",
                ):
                    self.assertEqual(old[field], new[field])
                for phase in ("before_images", "after_images"):
                    for a, b in zip(old[phase], new[phase]):
                        np.testing.assert_array_equal(
                            imageio.imread(a["path"]), imageio.imread(b["path"])
                        )
            self.assertEqual(baseline.native.video.append_data.call_count, 4)
            self.assertEqual(optimized.native.video.append_data.call_count, 4)


class HistoryStorageTests(unittest.TestCase):
    def test_live_video_includes_journal_acks_before_manifest_refresh(self):
        from event_trigger.video_render import main as render

        with TemporaryDirectory() as temp:
            root = Path(temp)
            session = session_double(temp)
            session._prepare_fresh_system0_proposal()
            CombinedSession.publish(session, "initial")
            (root / "launch_manifest.json").write_text(
                json.dumps(dict(native_output=str(session.output)))
            )
            (session.output / "combined_manifest.json").write_text(
                json.dumps(dict(task="generic", seed=0))
            )
            execute_and_record(session)
            execute_and_record(session)
            self.assertEqual(
                json.loads((session.output / "experience/manifest.json").read_text())[
                    "transitions"
                ],
                [],
            )
            with (
                patch("sys.argv", ["render", "--run", str(root)]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                render()
            receipt = json.loads(
                (root / "preview/through_step2_source_annotated.json").read_text()
            )
            self.assertEqual(
                (receipt["through_step"], receipt["frames"], receipt["fps"]), (2, 3, 25)
            )

    def test_live_reader_sees_new_acks_before_snapshot_and_ignores_unfinished_append(
        self,
    ):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(transitions=[{"after_step_id": 1}])))
            self.assertEqual(read_transitions(manifest), [{"after_step_id": 1}])
            journal = root / "transitions.jsonl"
            journal.write_text(
                '{"after_step_id":1}\n{"after_step_id":2}\n{"after_step_id":'
            )
            self.assertEqual(
                read_transitions(manifest), [{"after_step_id": 1}, {"after_step_id": 2}]
            )
            with journal.open("a") as stream:
                stream.write("3}\n")
            self.assertEqual(
                [r["after_step_id"] for r in read_transitions(manifest)], [1, 2, 3]
            )
            with journal.open("ab") as stream:
                stream.write(b'{"reason":"\xe4')
            self.assertEqual(
                [r["after_step_id"] for r in read_transitions(manifest)], [1, 2, 3]
            )

    def test_failed_journal_append_recovers_ack_at_cleanup_boundary(self):
        with TemporaryDirectory() as temp:
            session = session_double(temp)
            session._prepare_fresh_system0_proposal()
            CombinedSession.publish(session, "initial")
            journal = session.output / "experience/transitions.jsonl"
            journal.touch()
            with patch(
                "event_trigger.engine.hybrid_session.append_record",
                side_effect=OSError("disk write"),
            ):
                with self.assertRaises(OSError):
                    execute_and_record(session)
            session._flush_history()
            manifest = session.output / "experience/manifest.json"
            self.assertEqual(
                [r["after_step_id"] for r in read_transitions(manifest)], [1]
            )
            self.assertEqual(len(json.loads(manifest.read_text())["transitions"]), 1)

    def test_cleanup_errors_do_not_skip_archival_or_credential_removal(self):
        from event_trigger.engine.episode_tools import cleanup_episode

        with TemporaryDirectory() as temp:
            root = Path(temp)
            native, out, public, credentials = [
                root / name for name in ("native", "out", "public", "credentials")
            ]
            for path in (native, out, public / "agent", credentials):
                path.mkdir(parents=True)
            (native / "transitions.jsonl").write_text("recorded ACK\n")
            (public / "agent/NOTES.md").write_text("episode notes")
            worker = SimpleNamespace(
                close=Mock(side_effect=RuntimeError("actor close failed"))
            )
            rollout = SimpleNamespace(
                session=SimpleNamespace(close=Mock(side_effect=OSError("flush failed")))
            )
            with patch("event_trigger.engine.episode_tools.traceback.print_exc"):
                errors = cleanup_episode(
                    worker, rollout, native, out, public, credentials
                )
            self.assertEqual(
                [e["stage"] for e in errors], ["actor_close", "session_close"]
            )
            self.assertTrue((out / "episode/transitions.jsonl").is_file())
            self.assertTrue((out / "policy_workspace/NOTES.md").is_file())
            self.assertTrue((out / "cleanup_failure.json").is_file())
            self.assertFalse(credentials.exists())

    def test_archive_retains_internal_links_without_linking_to_runtime(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, destination = root / "live", root / "archive"
            source.mkdir()
            (source / "first").write_bytes(b"RGB")
            os.link(source / "first", source / "second")
            copy_episode_tree(source, destination)
            self.assertTrue(
                os.path.samefile(destination / "first", destination / "second")
            )
            self.assertFalse(os.path.samefile(source / "first", destination / "first"))

    def test_same_rgb_encodes_once_and_existing_historical_path_is_immutable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            store = FrameStore(root / "frames")
            rgb = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
            first, second = root / "after.png", root / "next_before.png"
            store.link(first, rgb)
            store.link(second, rgb.copy())
            self.assertTrue(os.path.samefile(first, second))
            self.assertEqual(store.stats["png_encodes"], 1)
            np.testing.assert_array_equal(imageio.imread(first), rgb)
            with self.assertRaisesRegex(RuntimeError, "Historical RGB path changed"):
                store.link(first, rgb + 1)

    def test_journal_keeps_every_ack_and_publication_materializes_complete_original_schema(
        self,
    ):
        with TemporaryDirectory() as temp:
            session = session_double(temp)
            session._prepare_fresh_system0_proposal()
            CombinedSession.publish(session, "initial")
            path = session.output / "experience/manifest.json"
            initial = path.read_bytes()
            for _ in range(3):
                execute_and_record(session)
            self.assertEqual(path.read_bytes(), initial)
            journal = session.output / "experience/transitions.jsonl"
            rows = [json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual([r["after_step_id"] for r in rows], [1, 2, 3])
            CombinedSession.publish(session, "review")
            self.assertEqual(json.loads(path.read_text())["transitions"], rows)
            self.assertEqual(json.loads(path.read_text())["chunks"], session._chunks)
            for earlier, later in zip(rows, rows[1:]):
                for a, b in zip(earlier["after_images"], later["before_images"]):
                    self.assertTrue(os.path.samefile(a["path"], b["path"]))
            for row in rows:
                for phase in ("before_images", "after_images"):
                    self.assertEqual([i["camera"] for i in row[phase]], list(CAMERAS))

    def test_cleanup_materializes_last_ack_even_without_a_final_review(self):
        with TemporaryDirectory() as temp:
            session = session_double(temp)
            session._prepare_fresh_system0_proposal()
            execute_and_record(session)
            session.native.close = Mock()
            with patch("event_trigger.bindings.release_system0"):
                session.close()
            manifest = json.loads(
                (session.output / "experience/manifest.json").read_text()
            )
            self.assertEqual([r["after_step_id"] for r in manifest["transitions"]], [1])


if __name__ == "__main__":
    unittest.main()
