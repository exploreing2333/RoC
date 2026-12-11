"""Bound model-visible history at committed occurrences, without a new actor.

Raw conversation/ACK evidence stays on disk. Only completed, acknowledged
stage boundaries can retire model context; local repair and equal-label
proposals cannot. No summarizer inference or physical operation is involved.
"""

from copy import deepcopy
import json
from pathlib import Path
import re

from ..io import write_json


class StageContext:
    def __init__(self, packet, initial_scene=None):
        source = packet if initial_scene is None else initial_scene
        if not packet.get("rollout_finished") and (
            source.get("step_id", 0) != 0
            or source.get("episode_id") != packet.get("episode_id")
        ):
            raise ValueError(
                "The episode reference must originate at reset in this episode"
            )
        self.initial = deepcopy(source)
        self.goal = deepcopy(packet.get("system05") or {})
        self.first_turn = None
        self.generation = 0
        self.pending = None

    def started(self, turn_id):
        if self.first_turn is None:
            self.first_turn = turn_id

    def boundary(self, packet, session):
        goal = packet.get("system05") or {}
        old = self.goal.get("approved_completed_subtasks", [])
        new = goal.get("approved_completed_subtasks", [])
        if goal and new == old:
            self.goal = deepcopy(goal)
            return False
        if (
            not self.first_turn
            or goal.get("instance_id") == self.goal.get("instance_id")
            or len(new) != len(old) + 1
            or new[:-1] != old
        ):
            return False
        # Commit journals, unlike prose or a candidate successor, are written
        # after the provider confirms its exact semantic transaction.
        from event_trigger.launcher.stage_memory import receipts

        cards = receipts(Path(session.output).parents[1])
        card = next(
            (r for r in cards if r["stage_instance"] == self.goal.get("instance_id")),
            None,
        )
        if not card or card["accepted_successor"] != goal.get("current_subtask"):
            return False
        return cards

    def packet(self, policy, packet, cards):
        notes = (policy.agent_workspace / "NOTES.md").read_text()
        # Keep actor-written calibration, protected relations and unresolved
        # facts verbatim. Host decision bodies remain available by path.
        notes = re.sub(
            r"\n<!-- accepted-decision:[^>]+ -->\n```json\n.*?\n```\n",
            "\n",
            notes,
            flags=re.S,
        ).strip()
        carry = None
        for decision_path in sorted(
            policy.workspace.glob("decision_*.json"), reverse=True
        ):
            receipt = json.loads(decision_path.read_text())
            if receipt.get("status") == "completed" and receipt.get("decision", {}).get(
                "carry_forward"
            ):
                carry = dict(
                    text=receipt["decision"]["carry_forward"],
                    judged_before_ack=receipt["physical_before"],
                    acknowledged_through=receipt["physical_after"],
                    provenance="Actor public working state before acknowledged operation; not object GT",
                )
                break
        # This remains public actor evidence with original provenance, never a
        # host-generated visual inference or a physical completion assertion.
        for card in cards:
            reference = card["evidence_record"]
            source = json.loads(Path(reference["path"]).read_text())[reference["index"]]
            card["accepted_reason"] = (source.get("evidence") or {}).get("reason")
        goal = packet.get("system05") or {}
        memory = dict(
            kind="committed_stage_working_memory",
            generation=self.generation + 1,
            instruction=self.initial.get("instruction"),
            current_stage=goal,
            accepted_occurrences=cards,
            actor_notes=notes,
            carry_forward=carry,
            notes_path=str(policy.agent_workspace / "NOTES.md"),
            initial_observation_path=self.initial.get("observation_path"),
            initial_images=self.initial.get("images", []),
            history_path=packet.get("history_path"),
            episode_experience=packet.get("episode_experience"),
            previous_result=packet.get("previous_result"),
            semantics="Same physical episode, owner and thread. Old detailed conversation is retired; "
            "accepted occurrences are ordered and retain their evidence provenance. ACKs are not "
            "object success. Initial RGB is a reference, never current state. Current packet supplies "
            "current robot, held-object/interaction obligations and current evidence. Read exact "
            "same-episode records for missing detail; do not replay old commands or approvals.",
        )
        path = policy.workspace / f"stage_context_{self.generation + 1:03d}.json"
        write_json(path, memory)
        return memory, path

    def advance(self, policy, rollout, packet):
        cards = self.boundary(packet, rollout.session)
        if not cards:
            return False
        if policy._active_turn_id is not None:
            raise RuntimeError(
                "Stage context retirement requires a completed model turn"
            )
        memory, path = self.packet(policy, packet, cards)
        accounting = getattr(policy, "accounting", None)
        if accounting:
            accounting.refresh()
        parameters = dict(threadId=policy.thread_id, beforeTurnId=self.first_turn)
        # A durable intent and native receipt bind this zero-motion operation.
        write_json(
            path.with_suffix(".intent.json"),
            dict(
                **parameters,
                request_id=packet["request_id"],
                step_id=packet["step_id"],
                physical_actions=0,
            ),
        )
        try:
            result = policy.transport.request(
                "thread/revert", parameters, policy.timeout
            )
        except TimeoutError:
            # Revert is not replayed after a missing receipt. Empty paginated
            # history in this same idle thread proves the requested boundary.
            result = policy.transport.request(
                "thread/read",
                dict(threadId=policy.thread_id, includeTurns=True),
                policy.timeout,
            )
        thread = result.get("thread") or {}
        if (
            thread.get("id") != policy.thread_id
            or thread.get("historyMode") != "paginated"
            or thread.get("turns")
            or result.get("turnsBackwardsCursor")
            or (thread.get("status") or {}).get("type") != "idle"
            or not thread.get("path")
        ):
            raise RuntimeError(
                "Native context retirement lacks an empty idle same-thread receipt"
            )
        if accounting:
            accounting.follow_segment(thread["path"])
        # Native counters restart with the new history segment; the episode
        # budget and response-id ledger never restart.
        raw = getattr(policy, "_raw_usage_total", {})
        offset = getattr(policy, "_usage_offset", {})
        policy._usage_offset = {
            key: offset.get(key, 0) + value for key, value in raw.items()
        }
        policy._raw_usage_total = {}
        self.generation += 1
        self.goal = deepcopy(packet["system05"])
        self.first_turn = None
        self.pending = memory
        write_json(
            path.with_suffix(".receipt.json"),
            dict(
                thread_id=policy.thread_id,
                generation=self.generation,
                step_id=packet["step_id"],
                request_id=packet["request_id"],
                source_path=thread["path"],
                physical_actions=0,
                same_thread=True,
                memory_path=str(path),
                retired_before_turn_id=parameters["beforeTurnId"],
            ),
        )
        return True
