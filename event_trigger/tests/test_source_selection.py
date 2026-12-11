"""A missing or unimportable source tree must fail before another relaunch."""

from unittest.mock import Mock

import pytest

from event_trigger.launcher import source_tree


def test_missing_source_never_starts_a_child(tmp_path, monkeypatch):
    launch = Mock()
    monkeypatch.setattr(source_tree.subprocess, "call", launch)
    with pytest.raises(FileNotFoundError, match="Controller source"):
        source_tree.ensure_source(tmp_path, ["delegate"])
    launch.assert_not_called()


def test_failed_source_selection_does_not_relaunch_again(tmp_path, monkeypatch):
    entry = tmp_path / "src/event_trigger/launcher/cli.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("")
    monkeypatch.setenv("EVENT_TRIGGER_SOURCE_ENTRY", str(tmp_path))
    launch = Mock()
    monkeypatch.setattr(source_tree.subprocess, "call", launch)
    with pytest.raises(RuntimeError, match="was not imported"):
        source_tree.ensure_source(tmp_path, ["delegate"])
    launch.assert_not_called()
