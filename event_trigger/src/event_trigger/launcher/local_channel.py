"""Delivery receipts for an existing agent, without another model transport.

The framework's unmodified decision loop owns projection and execution. Local
turn labels are channel receipts; they do not represent remote app-server turns.
"""

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import tempfile


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".pending",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(
                json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class LocalChannel:
    def __init__(self, root, rollout, usage_provider=None):
        self.root = Path(root)
        self.rollout = rollout
        self.usage_provider = usage_provider
        self.serial = 0
        self.pending = None
        self.messages = deque()
        self.compaction_generation = 0
        self.context_refresh = None
        self.latest_usage = None

    def _retire_context(self, generation):
        from event_trigger.policy_agent.robodojo.io import DecisionContextRetired

        event_id = None
        if self.pending is not None:
            folder, event, _ = self.pending
            event_id = event["event_id"]
            atomic(
                folder / "retired.json",
                dict(
                    event_id=event_id,
                    index=event["index"],
                    context_generation=generation,
                    physical_actions=0,
                    decision_received=(folder / "decision.json").exists(),
                    disposition="not_executed",
                ),
            )
        self.pending = None
        self.messages.clear()
        self.compaction_generation = generation
        self.context_refresh = dict(
            context_generation=generation,
            retired_event_id=event_id,
            prior_decision_disposition="not_executed"
            if event_id
            else "no_pending_decision",
            physical_actions=0,
            instruction="Review the complete current evidence and schema again; no retired approval carries over.",
        )
        raise DecisionContextRetired(generation, event_id, self.latest_usage)

    def _refresh_usage(self):
        usage = self.usage_provider() if self.usage_provider else None
        if usage:
            self.latest_usage = {
                k: v for k, v in usage.items() if k != "contextCompactionGeneration"
            }
        if (
            usage
            and usage.get("contextCompactionGeneration", 0) > self.compaction_generation
        ):
            self._retire_context(usage["contextCompactionGeneration"])
        return usage

    def _cancel(self):
        failure = self.root / "contract_failure.json"
        if failure.exists():
            raise RuntimeError(json.loads(failure.read_text())["error"])
        if (self.root / "cancel_requested.json").exists():
            raise KeyboardInterrupt("Operator cancellation at decision boundary")
        usage = self.root / "controller_token_usage.json"
        generation = self.compaction_generation
        if usage.exists():
            receipt = json.loads(usage.read_text())
            from .session_usage import CAMEL

            self.latest_usage = dict(
                total={
                    CAMEL[k]: v
                    for k, v in receipt.get("usage", {}).items()
                    if k in CAMEL
                },
                last={},
            )
            generation = max(
                generation, receipt.get("context_compaction_generation", 0)
            )
            if receipt.get("actor_finished_at"):
                raise RuntimeError(
                    "Controller ended while an unexecuted event was awaiting a decision"
                )
        refresh = self.root / "context_refresh_requested.json"
        if refresh.exists():
            generation = max(
                generation, json.loads(refresh.read_text())["context_generation"]
            )
        if generation > self.compaction_generation:
            self._retire_context(generation)

    def request(self, method, params, timeout):
        self._cancel()
        if method != "turn/start" or self.pending is not None:
            raise RuntimeError("Expected one new, immutable local decision request")
        index = self.serial
        self.serial += 1
        event_id = f"local-{index:04d}"
        folder = self.root / "events" / event_id
        folder.mkdir(parents=True)
        visible = json.loads(params["input"][0]["text"])
        if self.context_refresh:
            visible["context_refresh"] = self.context_refresh
            self.context_refresh = None
        for extra in params["input"][1:]:
            if extra.get("type") == "text":
                visible["validation_correction"] = extra["text"]
        count = sum(item.get("type") == "image" for item in params["input"])
        # Unchanged current RGB remains referenced in the text with ZERO new
        # attachments. Only indexed, actually attached descriptors are viewed.
        images = [
            item
            for item in visible.get("images", [])
            if type(item.get("attachment_index")) is int
            and 1 <= item["attachment_index"] <= count
        ]
        if [item["attachment_index"] for item in images] != list(range(1, count + 1)):
            raise RuntimeError("New image attachment indexes/descriptors differ")
        atomic(folder / "input.json", visible)
        atomic(folder / "schema.json", params["outputSchema"])
        fingerprint = hashlib.sha256((folder / "input.json").read_bytes()).hexdigest()
        event = dict(
            event_id=event_id,
            index=index,
            step_id=self.rollout.tick,
            request_id=self.rollout.request["request_id"],
            input_path=str(folder / "input.json"),
            schema_path=str(folder / "schema.json"),
            input_sha256=fingerprint,
            images=images,
            thread_id=params["threadId"],
            context_generation=self.compaction_generation,
            decision_path=str(folder / "decision.json"),
            delivered_path=str(folder / "delivered.json"),
        )
        atomic(folder / "event.json", event)
        atomic(self.root / "current_event.json", event)
        atomic(
            self.root / "status.json",
            dict(
                phase="awaiting_delivery",
                index=index,
                event_id=event_id,
                step_id=self.rollout.tick,
                pid=os.getpid(),
                time=datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.pending = folder, event, params
        while not (folder / "delivered.json").exists():
            self._cancel()
            time.sleep(0.15)
        self._refresh_usage()
        self._cancel()
        receipt = json.loads((folder / "delivered.json").read_text())
        if (
            receipt.get("event_id") != event_id
            or receipt.get("input_sha256") != fingerprint
        ):
            raise RuntimeError("Stale local delivery receipt")
        # The caller commits EvidenceDelivery/InstructionDelivery/InteractionImages
        # only now, after the actor acknowledged its successful previous view.
        return dict(turn=dict(id=event_id, status="inProgress"))

    def next_message(self, timeout):
        if self.messages:
            return self.messages.popleft()
        if self.pending is None:
            raise RuntimeError("No local decision pending")
        folder, event, params = self.pending
        while not (folder / "decision.json").exists():
            self._cancel()
            time.sleep(0.15)
        # Recheck even when the file appeared between polls. Never consume a
        # decision made after its delivery context was retired.
        self._cancel()
        usage = self._refresh_usage()
        self._cancel()
        decision = json.loads((folder / "decision.json").read_text())
        self.pending = None
        if usage:
            usage = dict(usage)
            generation = usage.pop("contextCompactionGeneration", 0)
            self.messages.append(
                dict(
                    method="thread/tokenUsage/updated",
                    params=dict(
                        threadId=params["threadId"],
                        turnId=event["event_id"],
                        tokenUsage=usage,
                    ),
                )
            )
        self.messages.append(
            dict(
                method="turn/completed",
                params=dict(
                    threadId=params["threadId"],
                    turn=dict(
                        id=event["event_id"],
                        status="completed",
                        items=[
                            dict(
                                type="agentMessage",
                                phase="final_answer",
                                text=json.dumps(decision),
                            )
                        ],
                    ),
                ),
            )
        )
        atomic(
            self.root / "status.json",
            dict(
                phase="decision_completed",
                index=event["index"],
                step_id=self.rollout.tick,
                pid=os.getpid(),
            ),
        )
        return self.messages.popleft()

    def close(self):
        pass
