from event_trigger.engine.causal_history import ContactHistoryDirectSession
from event_trigger.engine.release_phase import ReleaseDirectSession
from event_trigger.engine.combined_session import write_json


class EventGatedContactSession(ContactHistoryDirectSession):
    def _release_feedback_event(self):
        return None

    def _pre_release_event(self):
        return None

    def _fresh_pre_action_event(self):
        before = len(self.system0_prefix_replans)
        event = super()._fresh_pre_action_event()
        if event and event["type"] == "SYSTEM0_PREFIX_REPLANNED_REVIEW":
            event = None
        if len(self.system0_prefix_replans) > before:
            self.system0_prefix_replans[-1].update(
                gpt_review_trigger=None if event is None else event["type"],
                resumed_normal_system0_without_review=event is None,
            )
            write_json(
                self.output / "system0_prefix_replans.json", self.system0_prefix_replans
            )
        return event

    def run_until_event(self, *, request_id, reason, steps=None):
        if request_id != self.request_id:
            raise ValueError("Stale GPT response request_id")
        if self.owner != "system0":
            raise ValueError("SYSTEM0 execution prohibited while GPT owns the subtask")
        evidence = (self.current_event or {}).get("closure_evidence") or (
            self.current_event or {}
        ).get("evidence", {})
        if steps is None and any(
            evidence.get(key) for key in ("trends", "closures", "presses", "releases")
        ):
            raise ValueError(
                "Choose SYSTEM0 prefix steps at an interaction review, or take over"
            )
        limit = self._system0_prefix_max_steps(self.packet["remaining_steps"])
        if steps is not None and (type(steps) is not int or not 1 <= steps <= limit):
            raise ValueError(f"SYSTEM0 prefix steps must be an integer in [1,{limit}]")
        # These identifiers come from host event construction, never the actor.
        # Validate the complete set before mutating approvals or dispatching.
        from event_trigger.policy_agent.robodojo.io import ControllerContractError

        cue_keys = []
        for kind in ("trends", "presses", "releases"):
            for cue in evidence.get(kind, []):
                key = cue.get("key")
                if (
                    not isinstance(key, (list, tuple))
                    or not key
                    or any(type(part) not in (int, str) for part in key)
                ):
                    raise ControllerContractError(
                        f"Host {kind} cue is missing its command binding key"
                    )
                cue_keys.append(tuple(key))
        self._approved_prefix_trends.update(cue_keys)
        self._pending_system0_prefix = (
            None
            if steps is None
            else dict(
                start_step=int(self.task.take_action_cnt),
                requested_steps=steps,
                source_chunk_serial=self._chunk_serial,
            )
        )
        outcome = ReleaseDirectSession.run_until_event(
            self, request_id=request_id, reason=reason, steps=steps
        )
        due = getattr(self, "_observation_due_step", None)
        if (
            outcome.get("result") is None
            and due is not None
            and (int(self.task.take_action_cnt) >= due)
            and (not self._terminal())
        ):
            prior = dict(self.current_event or {})
            fresh = self._fresh_pre_action_event()
            if prior.get("layer") == "SUBTASK":
                prior.pop("closure_evidence", None)
                if fresh:
                    closure = fresh.get("closure_evidence")
                    if closure is None and fresh["type"] in (
                        "PRE_GRASP_TREND_REVIEW",
                        "INTERACTION_MIX_REVIEW",
                    ):
                        closure = fresh.get("evidence")
                    if closure is not None:
                        prior["closure_evidence"] = closure
                prior["prefix_replan"] = self.system0_prefix_replans[-1]
                fresh = prior
            if fresh is None:
                raise RuntimeError(
                    "A post-action return must identify an actual supervision event"
                )
            self._next_event = fresh
            return dict(result=None, packet=self.publish(fresh["type"].lower()))
        return outcome

    def publish(self, reason):
        packet = super().publish(reason)
        packet["system0_prefix_contract"].update(
            omitted_non_grasp_steps="ordinary SYSTEM0 until acquisition, reviewed press, semantic or progress event",
            prefix_end_review="only if a fresh candidate or state raises an event or an interaction window remains open",
            release_only_reviews=False,
            fixed_or_prefix_timer_reviews=False,
        )
        packet["direct_control_contract"].update(
            release_event="gripper opening continues under the policy"
        )
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    def setup(self):
        packet = super().setup()
        import json

        path = self.output / "combined_manifest.json"
        data = json.loads(path.read_text())
        data.update(
            event_gated_system0_reviews=True,
            release_only_reviews=False,
            fixed_or_prefix_timer_reviews=False,
            gripper_review="new acquisition; opening continues under the policy",
        )
        write_json(path, data)
        return packet

    def _finish(self, reason, *, early_stop=False):
        result = super()._finish(reason, early_stop=early_stop)
        result.update(event_gated_system0_reviews=True)
        write_json(self.output / "result.json", result)
        return result
