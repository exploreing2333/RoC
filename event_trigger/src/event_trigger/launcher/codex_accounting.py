"""Retain one Codex thread's provider usage before isolated credentials expire."""

import json
from pathlib import Path
import threading

from .local_channel import atomic
from .session_usage import SessionUsage


class CodexAccounting:
    def __init__(self, root, sessions, thread_id):
        self.root, self.sessions = Path(root), Path(sessions)
        self.thread_id, self.source, self.offset = thread_id, None, 0
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.archive = self.root / "private/codex_session.jsonl"
        self.archive.parent.mkdir(parents=True, exist_ok=True)
        self.archive.touch(exist_ok=False)
        binding = self.root / "actor_binding.json"
        if binding.exists():
            raise RuntimeError("An episode already has a bound control actor")
        atomic(
            binding,
            dict(
                thread_id=thread_id,
                session_path=str(self.archive),
                controller="one persistent Codex actor; host-driven event transport",
            ),
        )
        self.usage = SessionUsage(self.root)
        self.error = None
        self.sources = []
        self.thread = threading.Thread(target=self._collect, daemon=True)
        self.thread.start()

    def refresh(self):
        with self.lock:
            if self.source is None:
                matches = list(
                    self.sessions.glob("*/*/*/*" + self.thread_id + ".jsonl")
                )
                if len(matches) > 1:
                    raise RuntimeError(
                        "Ambiguous provider session for the episode actor"
                    )
                if not matches:
                    return None
                self.source = matches[0]
            if self.source.stat().st_size < self.offset:
                raise RuntimeError(
                    "Provider session shrank; refusing mixed-attempt accounting"
                )
            with self.source.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
            boundary = data.rfind(b"\n") + 1
            if boundary:
                with self.archive.open("ab") as stream:
                    stream.write(data[:boundary])
                self.offset += boundary
            return self.usage.refresh()

    def _collect(self):
        while not self.stop.wait(5):
            try:
                self.refresh()
            except Exception as error:
                self.error = error
                atomic(
                    self.root / "ACCOUNTING_ATTENTION.json",
                    dict(
                        error_type=type(error).__name__,
                        error=str(error),
                        tokens_finalized=False,
                    ),
                )
                return

    def follow_segment(self, native_path):
        """Archive a confirmed same-thread revert segment, without losing costs."""
        with self.lock:
            self.refresh()
            name = Path(native_path).name
            if not (name.endswith(".jsonl") and ("-" + self.thread_id + "_") in name):
                raise RuntimeError(
                    "Reverted usage segment does not belong to the episode thread"
                )
            matches = list(self.sessions.glob("*/*/*/" + name))
            if (
                len(matches) != 1
                or matches[0] == self.source
                or str(matches[0]) in self.sources
            ):
                raise RuntimeError("Reverted usage segment must be new and unambiguous")
            if self.source is not None:
                self.sources.append(str(self.source))
            self.source, self.offset = matches[0], 0
            atomic(
                self.root / "usage_segments.json",
                dict(
                    thread_id=self.thread_id,
                    paths=[*self.sources, str(self.source)],
                    scope="one attempt; all retained usage",
                ),
            )
            self.refresh()

    def close(self):
        """The caller closes the model process first; no last response is omitted."""
        self.stop.set()
        self.thread.join(10)
        if self.thread.is_alive():
            raise RuntimeError("Provider usage collector did not finish")
        self.refresh()
        if self.error:
            raise self.error
        usage = self.root / "controller_token_usage.json"
        current = json.loads(usage.read_text()) if usage.exists() else {}
        atomic(
            self.root / "TOKEN_FINALIZATION.json",
            dict(
                thread_id=self.thread_id,
                tokens_finalized=bool(current.get("available")),
                source=str(self.archive),
                source_bytes=self.archive.stat().st_size,
                total_tokens=current.get("usage", {}).get("total_tokens"),
                accounting="One current-attempt provider thread; cached input is within input.",
            ),
        )
