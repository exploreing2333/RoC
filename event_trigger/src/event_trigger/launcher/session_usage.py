"""Actual reported existing-agent usage; never add cumulative snapshots."""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import threading

from .local_channel import atomic

_LOCK = threading.RLock()
KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
)
CAMEL = dict(
    zip(
        KEYS,
        (
            "inputTokens",
            "cachedInputTokens",
            "cacheWriteInputTokens",
            "outputTokens",
            "reasoningOutputTokens",
            "totalTokens",
        ),
    )
)


class SessionUsage:
    def __init__(self, root):
        self.root = Path(root)
        self.path = None
        self.offset = 0
        self.latest = None
        self.provider_latest = None
        self.compactions = set()
        self.actor_finished_at = None
        self.seen = set()
        self.provider_seen = set()
        self.provider_sum = dict.fromkeys(KEYS, 0)
        journal = self.root / "token_events.jsonl"
        if journal.exists():
            for line in journal.open():
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                self.seen.add(
                    hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()
                    ).hexdigest()
                )

    def refresh(self):
        # A monitor and the host may be separate processes. Thread locks and
        # each instance's cached `seen` set do not protect the shared journal.
        with _LOCK, (self.root / "token_usage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cursor = self.root / "usage_cursor.json"
            if cursor.exists():
                saved = json.loads(cursor.read_text())
                if saved.get("offset", 0) >= self.offset:
                    self.path = Path(saved["path"]) if saved.get("path") else None
                    self.offset = saved.get("offset", 0)
                    self.latest = saved.get("latest")
                    self.provider_latest = saved.get("provider_latest")
                    self.compactions = {tuple(x) for x in saved.get("compactions", [])}
                    self.actor_finished_at = saved.get("actor_finished_at")
            journal = self.root / "token_events.jsonl"
            if journal.exists():
                for line in journal.open():
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    self.seen.add(
                        hashlib.sha256(
                            json.dumps(record, sort_keys=True).encode()
                        ).hexdigest()
                    )
            provider_journal = self.root / "provider_token_events.jsonl"
            if provider_journal.exists():
                self.provider_seen = set()
                self.provider_sum = dict.fromkeys(KEYS, 0)
                for line in provider_journal.open():
                    record = json.loads(line)
                    if record["response_id"] not in self.provider_seen:
                        self.provider_seen.add(record["response_id"])
                        for key in KEYS:
                            self.provider_sum[key] += record.get("usage", {}).get(
                                key, 0
                            )
            return self._refresh_locked()

    def _refresh_locked(self):
        with _LOCK:
            binding = self.root / "actor_binding.json"
            if not binding.exists():
                self._save()
                return None
            path = Path(json.loads(binding.read_text())["session_path"])
            if self.path not in (None, path):
                raise RuntimeError("Usage source changed within one episode")
            self.path = path
            if path.stat().st_size < self.offset:
                self.offset = 0
            with path.open() as stream:
                stream.seek(self.offset)
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith("\n"):
                        stream.seek(position)
                        break
                    if not any(
                        marker in line[:256]
                        for marker in (
                            '"token_count"',
                            '"token_usage_record"',
                            '"compacted"',
                            '"context_compacted"',
                            '"type": "message"',
                            '"type":"message"',
                            '"turn_context"',
                        )
                    ):
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    payload = row.get("payload", {})
                    if row.get("type") == "turn_context":
                        self.actor_finished_at = None
                        continue
                    if row.get("type") == "token_usage_record" or (
                        row.get("type") == "event_msg"
                        and payload.get("type") == "token_usage_record"
                    ):
                        # Provider accounting includes automatic compaction calls
                        # which the legacy token_count cumulative may omit.
                        record = payload.get("record", payload)
                        total = record.get("thread_token_usage")
                        if isinstance(total, dict):
                            binding_id = json.loads(binding.read_text()).get(
                                "thread_id"
                            )
                            if binding_id and record.get("thread_id") not in (
                                None,
                                binding_id,
                            ):
                                continue
                            self.provider_latest = dict(
                                timestamp=row["timestamp"],
                                total=total,
                                last=record.get("usage", record.get("token_usage", {})),
                                response_id=record.get("response_id"),
                            )
                            identity = record.get("response_id")
                            if identity and identity not in self.provider_seen:
                                with (self.root / "provider_token_events.jsonl").open(
                                    "a"
                                ) as journal:
                                    journal.write(
                                        json.dumps(
                                            dict(
                                                timestamp=row["timestamp"],
                                                response_id=identity,
                                                usage=self.provider_latest["last"],
                                                thread_token_usage=total,
                                            )
                                        )
                                        + "\n"
                                    )
                                self.provider_seen.add(identity)
                                for key in KEYS:
                                    self.provider_sum[key] += self.provider_latest[
                                        "last"
                                    ].get(key, 0)
                        continue
                    if (
                        row.get("type") == "response_item"
                        and payload.get("type") == "message"
                        and payload.get("role") == "assistant"
                        and payload.get("phase") in ("final", "final_answer")
                    ):
                        # A lifecycle marker only; never copy message contents.
                        self.actor_finished_at = row["timestamp"]
                        continue
                    if row.get("type") == "compacted" or (
                        row.get("type") == "event_msg"
                        and payload.get("type") == "context_compacted"
                    ):
                        # Only the marker identity crosses this boundary. Do not
                        # publish replacement history, summaries or reasoning.
                        self.compactions.add((row.get("type"), row.get("timestamp")))
                        continue
                    if (
                        row.get("type") != "event_msg"
                        or payload.get("type") != "token_count"
                        or not payload.get("info")
                    ):
                        continue
                    if not isinstance(payload["info"].get("total_token_usage"), dict):
                        continue
                    self.latest = dict(timestamp=row["timestamp"], info=payload["info"])
                    record = dict(
                        timestamp=row["timestamp"],
                        source_path=str(path),
                        **payload["info"],
                    )
                    identity = hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()
                    ).hexdigest()
                    if identity not in self.seen:
                        with (self.root / "token_events.jsonl").open("a") as output:
                            output.write(json.dumps(record) + "\n")
                        self.seen.add(identity)
                self.offset = stream.tell()
            self._save()
            if not self.latest and not self.provider_latest:
                return None
            info = self._effective_info()
            result = {
                out: {
                    CAMEL[k]: v
                    for k, v in (info.get(source) or {}).items()
                    if k in CAMEL
                }
                for out, source in (
                    ("total", "total_token_usage"),
                    ("last", "last_token_usage"),
                )
            }
            result["contextCompactionGeneration"] = len(self.compactions)
            return result

    def _save(self):
        info = self._effective_info()
        atomic(
            self.root / "controller_token_usage.json",
            dict(
                updated_at=datetime.now(timezone.utc).isoformat(),
                reported_through=self.provider_latest["timestamp"]
                if self.provider_latest
                else self.latest["timestamp"]
                if self.latest
                else None,
                source_path=str(self.path) if self.path else None,
                usage=info.get("total_token_usage", {key: 0 for key in KEYS}),
                available=bool(self.latest or self.provider_latest),
                measurement="Unique provider response usage across retained same-thread segments; cumulative snapshot fallback"
                if self.provider_latest
                else "Latest actual token_count cumulative snapshot",
                legacy_token_count_usage=self.latest["info"].get("total_token_usage")
                if self.latest
                else None,
                actor_finished_at=self.actor_finished_at,
                context_compaction_generation=len(self.compactions),
                scope="This persistent controller session, including evidence inspection and decisions",
                notes=[
                    "Cached input is included in input; reasoning is included in output.",
                    "An active/final response may not yet have reported usage.",
                    "A local channel adds no separate model transport.",
                ],
            ),
        )
        atomic(
            self.root / "usage_cursor.json",
            dict(
                path=str(self.path) if self.path else None,
                offset=self.offset,
                latest=self.latest,
                provider_latest=self.provider_latest,
                compactions=sorted(self.compactions),
                actor_finished_at=self.actor_finished_at,
            ),
        )

    def _effective_info(self):
        legacy = self.latest["info"] if self.latest else {}
        if not self.provider_latest:
            return legacy
        if self.provider_sum["total_tokens"] >= max(
            legacy.get("total_token_usage", {}).get("total_tokens", 0),
            self.provider_latest["total"].get("total_tokens", 0),
        ):
            return dict(
                total_token_usage=self.provider_sum,
                last_token_usage=self.provider_latest["last"],
            )
        if legacy.get("total_token_usage", {}).get(
            "total_tokens", 0
        ) > self.provider_latest["total"].get("total_tokens", 0):
            return legacy
        return dict(
            total_token_usage=self.provider_latest["total"],
            last_token_usage=self.provider_latest["last"],
        )
