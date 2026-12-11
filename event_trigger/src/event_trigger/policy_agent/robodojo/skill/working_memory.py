"""Persist existing public judgments after acknowledged host operations."""

import json
import os
from pathlib import Path
import stat
import sys


NOTES_HEADER = (
    "# Current episode working memory\n\n"
    "Host entries preserve the agent judgment made before execution and its "
    "acknowledged operation interval. An ACK proves execution, not object "
    "success. Current evidence can supersede earlier judgments. Add only new "
    "facts, uncertainties or control references not already in a decision.\n"
)


def evidence_access(workspace, native=None):
    root = Path(workspace)
    index_path = root / "workspace.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    access = dict(
        python_executable=index.get("python_executable", sys.executable),
        reader_path=str(root / "context/read_evidence.py"),
    )
    streams = dict(substeps=False) if native is not None else {}
    if type(getattr(native, "actor_rgb_scale", None)) is int:
        streams["detail"] = native.actor_rgb_scale > 0
    if streams:
        access["stream_recording"] = dict(ack=True, **streams)
    return access


def save_decision(workspace, packet, receipt):
    """No new inference, inferred outcome, or rejected/uncertain action memory."""
    if receipt.get("status") != "completed":
        return
    identity = receipt["turn_id"]
    if receipt.get("decision_tool_call_id"):
        identity += ":" + receipt["decision_tool_call_id"]
    marker = "<!-- accepted-decision:" + identity + " -->"
    goal = packet.get("system05") or {}
    entry = dict(
        judged_at_step=packet["step_id"],
        stage={k: goal[k] for k in ("instance_id", "current_subtask") if k in goal},
        observation_path=packet["observation_path"],
        decision=receipt["decision"],
        acknowledged_operation=dict(
            start_step=receipt["physical_before"],
            end_step=receipt["physical_after"],
            executed_steps=receipt["physical_actions"],
        ),
    )
    # The actor owns this directory, but the host may run outside its chroot
    # with greater privileges. Never follow a redirected notes path.
    directory = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    descriptor = None
    try:
        flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            descriptor = os.open(
                "NOTES.md", flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory
            )
            created = True
        except FileExistsError:
            descriptor = os.open("NOTES.md", flags, dir_fd=directory)
            created = False
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("NOTES.md must be a regular workspace file with one link")
        if created:
            owner = os.fstat(directory)
            if (info.st_uid, info.st_gid) != (owner.st_uid, owner.st_gid):
                os.fchown(descriptor, owner.st_uid, owner.st_gid)
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "r+", encoding="utf-8") as stream:
            descriptor = None
            existing = stream.read()
            if marker in existing:
                return
            if not existing:
                stream.write(NOTES_HEADER)
            stream.write(
                "\n"
                + marker
                + "\n```json\n"
                + json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
                + "\n```\n"
            )
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory)
