from __future__ import annotations
from copy import deepcopy
from event_trigger.engine.release_phase import ReleaseDirectSession
from event_trigger.engine.combined_session import write_json


def successor_content(proposal):
    """Compare semantic content, excluding query IDs and provider diagnostics."""
    content = {
        key: deepcopy(proposal.get(key))
        for key in (
            "from_committed_idx",
            "to_committed_idx",
            "from_subtask",
            "candidate_subtask",
            "memory_update",
            "completed_input",
            "memory_version",
            "parse_valid",
            "parse_error",
            "same_text_event_allowed",
            "source_event_instance_mode",
        )
    }
    normalize = lambda text: (
        " ".join(text.casefold().split()) if isinstance(text, str) else text
    )
    for key in ("from_subtask", "candidate_subtask", "memory_update"):
        content[key] = normalize(content[key])
    if isinstance(content["completed_input"], list):
        content["completed_input"] = [
            normalize(text) for text in content["completed_input"]
        ]
    content["parse_error"] = content["parse_error"] or None
    for key in ("same_text_event_allowed", "source_event_instance_mode"):
        content[key] = content[key] is True
    return content


def can_retarget_current(packet):
    """A goal repair cannot erase an executed interaction or exclusive goal."""
    scope = packet.get("mixed_control")
    return (
        packet.get("owner") == "system0"
        and not packet.get("successor_after_completion")
        and not packet.get("task_completion_review")
        and not (packet.get("press_review") or {}).get("states")
        and (
            not scope
            or (
                scope.get("entry_step_id") == packet.get("step_id")
                and set(scope.get("goals", {}).values()) == {"acquire"}
            )
        )
    )


class System05SuccessorDirectSession(ReleaseDirectSession):
    SUCCESSOR_QUERY_LIMIT = 3

    def _successor_decisions(self):
        pending = self.awaiting_successor or {}
        attempts = pending.get("query_attempts", 0)
        terminal = self._is_terminal_candidate(
            (pending.get("proposal") or {}).get("candidate_subtask")
        )
        modes = [
            "verify_completion" if terminal else "handoff",
            "correct_successor"
            if attempts >= self.SUCCESSOR_QUERY_LIMIT
            else "retry_successor",
            "withdraw_completion",
            "stop",
        ]
        if not terminal and self._successor_was_rejected(pending):
            modes.remove("handoff")
        if pending.get("queried_before_joint_return") and self.owner == "gpt":
            # Querying the real successor is nonphysical. A terminal result
            # must not require releasing a held goal or resetting the robot.
            # An actionable handoff retains its existing return prerequisite.
            modes += ["eef", "return_initial_joints"]
            if not (self._initial_joint_return_status or {}).get("verified"):
                modes = [
                    mode
                    for mode in modes
                    if mode not in ("handoff", "correct_successor")
                ]
        return modes

    def _successor_was_rejected(self, pending):
        content = successor_content(pending.get("proposal") or {})
        return any(
            (
                row["content"] == content
                or row.get("pending_rejection")
                and all(
                    row["content"][k] == content[k]
                    for k in (
                        "from_committed_idx",
                        "to_committed_idx",
                        "from_subtask",
                        "candidate_subtask",
                        "memory_update",
                    )
                )
            )
            and row["at_step"] == int(self.task.take_action_cnt)
            and row.get("context") == self._successor_rejection_context()
            for row in pending.get("rejected_candidates", [])
        )

    def _successor_rejection_context(self):
        return dict(
            stage=self._semantic_identity(self._condition_summary()),
            owner_epoch=self.owner_epoch,
            owner=self.owner,
            memory_version=self.memory_version,
        )

    def __init__(
        self, *args, grasp_trend_prefix=False, system0_max_approved_steps=None, **kwargs
    ):
        if system0_max_approved_steps is not None:
            if (
                type(system0_max_approved_steps) is not int
                or not 1 <= system0_max_approved_steps <= 32
            ):
                raise ValueError("SYSTEM0 approval limit must be an integer in [1,32]")
            if not grasp_trend_prefix:
                raise ValueError(
                    "SYSTEM0 approval limit requires grasp-trend prefix replanning"
                )
        self.system0_max_approved_steps = system0_max_approved_steps
        super().__init__(*args, **kwargs)
        self.awaiting_successor = None
        self.successor_queries = []
        self.successor_corrections = []
        self.current_goal_corrections = []
        self.transition_acceptances = []
        self.task_completion_review = None
        self._accepting_transition = None
        self.memory_version = 0
        self.grasp_trend_prefix = bool(grasp_trend_prefix)
        self._approved_prefix_trends = set()
        self._pending_system0_prefix = None
        self.system0_prefix_replans = []

    def _operation_event(self):
        if not getattr(self, "grasp_trend_prefix", False):
            return super()._operation_event()
        if self.owner != "system0":
            return None
        feedback = self._release_feedback_event()
        if feedback:
            return feedback
        actions = list(self.model.pending_actions)
        current = list(self._grippers())
        trends = []
        for index, arm in enumerate(("left", "right")):
            column = 6 if index == 0 else 13
            peak = current[index]
            key = (self._chunk_serial, arm, "closing_trend")
            for offset, action in enumerate(actions):
                opening = float(action[column])
                peak = max(peak, opening)
                if peak - opening >= 0.02 - 1e-09:
                    if key not in self._approved_prefix_trends:
                        trends.append(
                            dict(
                                arm=arm,
                                action_offset=offset,
                                command_peak=peak,
                                command_after=opening,
                                cumulative_drop=peak - opening,
                                key=list(key),
                            )
                        )
                    break
        closures = self._new_closure_events()
        if trends or closures:
            return dict(
                type="PRE_GRASP_TREND_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=dict(
                    scan_scope="entire_valid_chunk_gripper_commands",
                    trends=trends,
                    closures=closures,
                    current_grippers=current,
                    meaningful_drop=0.02,
                    queued_grippers=[[float(a[6]), float(a[13])] for a in actions],
                    future_eef_provided=False,
                    actual_closure_not_yet_executed=True,
                ),
            )
        return self._pre_release_event()

    def _system0_prefix_max_steps(self, remaining_steps):
        limit = min(len(self.model.pending_actions), int(remaining_steps))
        approval_limit = getattr(self, "system0_max_approved_steps", None)
        return limit if approval_limit is None else min(limit, approval_limit)

    def run_until_event(self, *, request_id, reason, steps=None):
        if not getattr(self, "grasp_trend_prefix", False):
            return super().run_until_event(
                request_id=request_id, reason=reason, steps=steps
            )
        if request_id != self.request_id:
            raise ValueError("Stale GPT response request_id")
        if self.owner != "system0":
            raise ValueError("SYSTEM0 execution prohibited while GPT owns the subtask")
        event = self.current_event or {}
        evidence = event.get("closure_evidence") or event.get("evidence", {})
        if steps is None and (evidence.get("trends") or evidence.get("closures")):
            raise ValueError(
                "Choose SYSTEM0 prefix steps at a grasp trend review, or take over"
            )
        limit = self._system0_prefix_max_steps(self.packet["remaining_steps"])
        if (
            steps is None
            and getattr(self, "system0_max_approved_steps", None) is not None
        ):
            steps = limit
        if steps is not None and (type(steps) is not int or not 1 <= steps <= limit):
            raise ValueError(
                f"SYSTEM0 prefix steps must be an integer in [1,{limit}], within approval/chunk/horizon limits"
            )
        for trend in evidence.get("trends", []):
            self._approved_prefix_trends.add(tuple(trend["key"]))
        self._pending_system0_prefix = (
            None
            if steps is None
            else dict(
                start_step=int(self.task.take_action_cnt),
                requested_steps=steps,
                source_chunk_serial=self._chunk_serial,
            )
        )
        outcome = super().run_until_event(
            request_id=request_id, reason=reason, steps=steps
        )
        due = getattr(self, "_observation_due_step", None)
        if (
            outcome.get("result") is None
            and due is not None
            and (int(self.task.take_action_cnt) >= due)
            and (not self._terminal())
        ):
            prior = dict(self.current_event or {})
            event = self._fresh_pre_action_event()
            if prior.get("layer") == "SUBTASK" and event.get("layer") != "SUBTASK":
                prior.pop("closure_evidence", None)
                closure = event.get("closure_evidence")
                if closure is None and event["type"] == "PRE_GRASP_TREND_REVIEW":
                    closure = event.get("evidence")
                if closure is not None:
                    prior["closure_evidence"] = closure
                prior["prefix_replan"] = event["prefix_replan"]
                event = prior
            self._next_event = event
            return dict(result=None, packet=self.publish(event["type"].lower()))
        return outcome

    def _fresh_pre_action_event(self):
        due = getattr(self, "_observation_due_step", None)
        if (
            getattr(self, "grasp_trend_prefix", False)
            and self.owner == "system0"
            and (due is not None)
            and (int(self.task.take_action_cnt) >= due)
            and (not self._terminal())
        ):
            prefix = self._pending_system0_prefix
            (before_native, before_model) = (
                int(self.task.take_action_cnt),
                int(self.model.step_count),
            )
            condition_before = self._condition_summary()
            self._observation_due_step = None
            discarded = self._discard_system0_suffix()
            self._prepare_fresh_system0_proposal()
            if (int(self.task.take_action_cnt), int(self.model.step_count)) != (
                before_native,
                before_model,
            ):
                raise RuntimeError(
                    "A prefix replan must execute zero native actions and preserve the model cursor"
                )
            receipt = dict(
                prefix or {},
                end_step=before_native,
                executed_steps=before_native
                - (prefix or {}).get("start_step", before_native),
                discarded_suffix=discarded,
                new_chunk_serial=self._chunk_serial,
                fresh_actions=len(self.model.pending_actions),
                native_actions_during_replan=0,
                system05_before=condition_before,
                system05_after=self._condition_summary(),
            )
            self.system0_prefix_replans.append(receipt)
            self._pending_system0_prefix = None
            write_json(
                self.output / "system0_prefix_replans.json", self.system0_prefix_replans
            )
            event = super()._fresh_pre_action_event()
            if event is None:
                event = dict(
                    type="SYSTEM0_PREFIX_REPLANNED_REVIEW",
                    layer="ACTION",
                    blocking=True,
                    evidence=dict(
                        source="model-selected executed prefix and fresh SYSTEM0 proposal"
                    ),
                )
            event["prefix_replan"] = receipt
            return event
        return super()._fresh_pre_action_event()

    def publish(self, reason):
        packet = super().publish(reason)
        packet.update(
            protocol="system05-proposed-successor/exclusive-direct.v1",
            memory_version=self.memory_version,
            successor_after_completion=self.awaiting_successor,
        )
        # Freeze the reviewed proposal, including nested provider metadata.
        packet["pending_transition"] = deepcopy(packet.get("pending_transition"))
        packet["successor_after_completion"] = deepcopy(self.awaiting_successor)
        packet["semantic_candidate_decision"] = self._semantic_candidate_decision()
        if getattr(self, "grasp_trend_prefix", False):
            packet["protocol"] = "system05-successor/grasp-trend-prefix-replan.v2"
            packet["direct_control_contract"].update(
                grasp_event="whole-chunk meaningful closing trend or closing edge",
                keep_system0_steps="GPT-selected prefix; discard suffix and immediately replan at its end",
            )
            packet["system0_prefix_contract"] = dict(
                grasp_review="meaningful closing trend or semantic closing edge in the valid chunk",
                steps="GPT chooses a positive prefix within max_steps",
                max_steps=self._system0_prefix_max_steps(packet["remaining_steps"]),
                approval_limit=getattr(self, "system0_max_approved_steps", None),
                omitted_non_grasp_steps="uses max_steps"
                if getattr(self, "system0_max_approved_steps", None) is not None
                else "runs until the next event",
                suffix="discarded at prefix end before fresh SYSTEM0 replan and review",
                replan_steps=32,
                latest_replan=self.system0_prefix_replans[-1]
                if self.system0_prefix_replans
                else None,
            )
        if self.task_completion_review is not None:
            packet["task_completion_review"] = deepcopy(self.task_completion_review)
            packet["control_phase"] = "TASK_COMPLETION_REVIEW"
            packet["allowed_decisions"] = self._completion_review_decisions()
        elif self.awaiting_successor is not None:
            packet["control_phase"] = (
                "COMPLETED_STAGE_AWAITING_System05_SUCCESSOR_APPROVAL"
            )
            packet["allowed_decisions"] = self._successor_decisions()
        elif self.owner == "system0":
            packet["allowed_decisions"].append("complete_subtask")
        if self.task_completion_review is None and self.awaiting_successor is None:
            decision = packet["semantic_candidate_decision"]
            if decision and decision not in packet["allowed_decisions"]:
                packet["allowed_decisions"].append(decision)
        for acceptance in reversed(self.transition_acceptances):
            active = packet.get("system05") or {}
            if (active.get("committed_idx"), active.get("current_subtask")) == (
                acceptance["to_committed_idx"],
                acceptance["current_subtask"],
            ):
                active["current_subtask_source"] = (
                    "system05_pending_transition_acceptance"
                )
                break
        if self.successor_corrections:
            correction = self.successor_corrections[-1]
            active = packet.get("system05") or {}
            if (active.get("committed_idx"), active.get("current_subtask")) == (
                correction["to_committed_idx"],
                correction["current_subtask"],
            ):
                active["current_subtask_source"] = "gpt_semantic_correction"
        if self.current_goal_corrections:
            correction = self.current_goal_corrections[-1]
            active = packet.get("system05") or {}
            if (active.get("committed_idx"), active.get("current_subtask")) == (
                correction["committed_idx"],
                correction["current_subtask"],
            ):
                active["current_subtask_source"] = "gpt_current_goal_correction"
        self.packet = packet
        self._rewrite_packet(packet)
        return packet

    @staticmethod
    def _is_terminal_candidate(candidate):
        return isinstance(candidate, str) and " ".join(
            candidate.casefold().replace("_", " ").split()
        ) in {"task complete", "task completed", "stage completed"}

    @staticmethod
    def _semantic_identity(active):
        return {
            key: deepcopy(active.get(key))
            for key in (
                "instance_id",
                "committed_idx",
                "current_subtask",
                "approved_completed_subtasks",
            )
        }

    def _validate_provider_candidate(self, proposal, active, *, memory_version):
        if (
            not isinstance(proposal, dict)
            or not isinstance(proposal.get("proposal_id"), str)
            or not proposal["proposal_id"]
        ):
            raise ValueError("A current System05 proposal is required")
        index = active["committed_idx"]
        if (
            type(proposal.get("from_committed_idx")) is not int
            or proposal["from_committed_idx"] != index
            or type(proposal.get("to_committed_idx")) is not int
            or proposal["to_committed_idx"] != index + 1
            or proposal.get("from_subtask") != active["current_subtask"]
        ):
            raise ValueError("Proposal must advance exactly the current stage instance")
        normalize = lambda value: " ".join(str(value or "").casefold().split())
        if normalize(proposal.get("memory_update")) != normalize(
            active["current_subtask"]
        ):
            raise ValueError(
                "Proposal must acknowledge exactly the current canonical stage"
            )
        candidate = proposal.get("candidate_subtask")
        # Monitor's original pending-candidate shape is emitted only after parsing
        # succeeds; explicit successor queries carry their own parse_valid.
        parsed = proposal.get(
            "parse_valid", proposal.get("schema") == "monitor.transition_candidate.v1"
        )
        if (
            parsed is not True
            or proposal.get("parse_error")
            or not isinstance(candidate, str)
            or not candidate.strip()
        ):
            raise ValueError("A valid parsed System05 candidate is required")
        if (
            normalize(candidate) == normalize(active["current_subtask"])
            and proposal.get("same_text_event_allowed") is not True
        ):
            raise ValueError(
                "Same-text successor requires explicit provider event permission"
            )
        if "memory_version" in proposal and (
            type(proposal["memory_version"]) is not int
            or proposal["memory_version"] != memory_version
        ):
            raise ValueError("Proposal must bind the current memory version")
        expected = list(active["approved_completed_subtasks"]) + [
            active["current_subtask"]
        ]
        if "completed_input" in proposal and proposal["completed_input"] != expected:
            raise ValueError(
                "Proposal memory must preserve completed stage occurrences in order"
            )

    def _validate_candidate_acceptance(
        self, *, request_id, reason, evidence, proposal_id, completed, terminal=False
    ):
        """Side-effect-free preflight for core APIs and mixed-window callers.

        Returns detached (pending transaction, provider proposal, active state).
        terminal=True validates verify_completion, including whole-task evidence.
        """
        if self.task_completion_review is not None:
            raise ValueError("Task completion verification is already active")
        packet = self.packet or {}
        if (
            request_id != self.request_id
            or request_id != packet.get("request_id")
            or request_id in self._resolved_request_ids
            or packet.get("step_id") != int(self.task.take_action_cnt)
        ):
            raise ValueError(
                "Candidate approval requires the current unresolved request and physical step"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Explicit candidate acceptance reason required")
        active = self._condition_summary()
        if self._semantic_identity(active) != self._semantic_identity(
            packet.get("system05") or {}
        ):
            raise ValueError(
                "The current semantic stage differs from the visible packet"
            )
        if packet.get("memory_version") != self.memory_version:
            raise ValueError("The visible memory version is stale")
        if self.awaiting_successor is not None:
            if not terminal:
                raise ValueError("Use handoff for a queried actionable successor")
            pending, proposal, active = self._successor_transaction(
                request_id, proposal_id
            )
            if pending != packet.get("successor_after_completion"):
                raise ValueError(
                    "Live successor differs from the visible completion transaction"
                )
        else:
            proposal = self._pending_transition()
            if not isinstance(proposal, dict) or proposal != packet.get(
                "pending_transition"
            ):
                raise ValueError(
                    "Live pending candidate must exactly equal the visible proposal"
                )
            pending = dict(
                proposal=proposal,
                completed=completed,
                evidence=evidence,
                at_step=int(self.task.take_action_cnt),
            )
        if proposal_id != proposal.get("proposal_id"):
            raise ValueError("Current System05 proposal_id required")
        self._validate_provider_candidate(
            proposal, active, memory_version=self.memory_version
        )
        if self._is_terminal_candidate(proposal["candidate_subtask"]) != terminal:
            raise ValueError(
                "Terminal candidates require verify_completion; acceptance requires an actionable successor"
            )
        self._check_evidence(evidence)
        from .press_policy_trust import authorizes_acceptance

        trusted = authorizes_acceptance(self, request_id, evidence, terminal)
        if (
            not trusted and evidence.get("entire_subtask_complete") is not True
        ) or evidence.get("instance_id") != active["instance_id"]:
            raise ValueError(
                "Whole current stage completion with matching instance required"
            )
        if not trusted:
            self._check_satisfied_requirements(
                evidence.get("requirements"), context="candidate acceptance"
            )
        if terminal and evidence.get("entire_task_complete") is not True:
            raise ValueError(
                "Terminal verification requires entire_task_complete=true visual evidence for the full instruction"
            )
        expected = list(active["approved_completed_subtasks"]) + [
            active["current_subtask"]
        ]
        if completed != expected:
            raise ValueError(
                "Completed memory must preserve every stage occurrence in order"
            )
        if self.owner == "gpt":
            if (
                not self.takeover
                or self.takeover["instance_id"] != active["instance_id"]
            ):
                raise ValueError("Matching whole-stage takeover required")
            if not terminal and self.require_initial_joint_return:
                initial = self._initial_arm_qpos
                if (self._initial_joint_return_status or {}).get(
                    "verified"
                ) is not True or initial is None:
                    raise ValueError(
                        "Verified exact initial-joint return required before completion acceptance"
                    )
                measured = self.native.controller.entity.get_qpos()
                if not all(
                    abs(float(measured[index]) - float(target)) <= 0.003
                    for arm in ("left", "right")
                    for index, target in zip(
                        self.native.controller.ids[arm], initial[arm]
                    )
                ):
                    raise ValueError(
                        "Current measured arms must still satisfy the exact initial-joint return"
                    )
        elif self.owner != "system0":
            raise ValueError("Completion requires the current control owner")
        return deepcopy(pending), deepcopy(proposal), deepcopy(active)

    def _semantic_candidate_decision(self):
        """Advertise reuse only for an intact current pending candidate."""
        if (
            self.awaiting_successor is not None
            or self.task_completion_review is not None
        ):
            return None
        proposal = self._pending_transition()
        try:
            self._validate_provider_candidate(
                proposal, self._condition_summary(), memory_version=self.memory_version
            )
        except ValueError:
            return None
        return (
            "verify_completion"
            if self._is_terminal_candidate(proposal["candidate_subtask"])
            else "accept_transition"
        )

    def _refresh_candidate_acceptance(self, **kwargs):
        bound = self._validate_candidate_acceptance(**kwargs)
        if not self._discarded_prepared_observation:
            if kwargs.get("terminal"):
                self._record_verification_observation()
            else:
                self._ingest_before_external_action()
        self._sync_semantic_source_history()
        self.model._collect_completed_progress()
        fresh = self._validate_candidate_acceptance(**kwargs)
        if bound[:2] != fresh[:2] or self._semantic_identity(
            bound[2]
        ) != self._semantic_identity(fresh[2]):
            raise ValueError(
                "Candidate or semantic memory changed while draining source history"
            )
        return fresh

    def _before_completion_commit(self):
        """Mixed sessions may close an already-validated interaction here."""

    def _sync_semantic_source_history(self):
        super()._sync_semantic_source_history()
        binding = self._accepting_transition
        if binding is not None:
            # The atomic provider repair below must still see the exact Monitor
            # candidate, even if a late history drain delivered another result.
            self.model._collect_completed_progress()
            if (
                self._pending_transition() != binding["proposal"]
                or self._semantic_identity(self._condition_summary())
                != binding["active"]
            ):
                raise ValueError("Candidate changed before the atomic semantic commit")

    def _record_review(self, *, request_id, decision, reason):
        binding = self._accepting_transition
        acceptance = binding is not None and decision in {
            "semantic_repair_no_takeover",
            "complete_subtask_and_handoff",
        }
        if acceptance:
            decision = (
                "accept_policy_transition"
                if getattr(self, "_policy_trust_response", None)
                else "accept_transition"
            )
        withdrawn = None
        if (
            self.awaiting_successor is not None
            and self.owner == "gpt"
            and decision in {"gpt_direct_eef", "return_initial_joints"}
        ):
            # The motion has passed its normal action/evidence validation.
            # Never carry a zero-motion completion approval across that motion.
            pending, _, active = self._successor_transaction(
                request_id, self.awaiting_successor["proposal"]["proposal_id"]
            )
            withdrawn = deepcopy(pending)
        super()._record_review(request_id=request_id, decision=decision, reason=reason)
        if withdrawn is not None:
            version = self.memory_version + 1
            self.model.conditioner.sync_gpt_memory(
                expected_subtask=active["current_subtask"],
                expected_committed_idx=active["committed_idx"],
                completed_subtasks=list(active["approved_completed_subtasks"]),
                memory_version=version,
                clear_pending=True,
            )
            self.memory_version = version
            self.awaiting_successor = None
            if self._pending_transition() is not None or self._semantic_identity(
                self._condition_summary()
            ) != self._semantic_identity(active):
                raise RuntimeError(
                    "Completion withdrawal changed the current goal or retained an obsolete proposal"
                )
            self.history[-1]["response"]["withdrawn_completion_query"] = dict(
                proposal_id=withdrawn["proposal"]["proposal_id"],
                at_step=withdrawn["at_step"],
                reason="Explicit direct motion requires fresh completion evidence and successor binding",
                committed_completed=list(active["approved_completed_subtasks"]),
            )
            write_json(self.output / "history.json", self.history)
        if acceptance:
            self.history[-1]["response"].update(
                proposal_id=binding["proposal"]["proposal_id"],
                source="system05_pending_transition_acceptance",
                candidate_source="System05",
            )

    def _apply_semantic_state(self, *, next_text, completed, advance):
        condition = super()._apply_semantic_state(
            next_text=next_text, completed=completed, advance=advance
        )
        if self._accepting_transition is not None:
            self._accepting_transition["record"]["status"] = "committed"
            # Future progress belongs to the new stage. Release the binding
            # before the parent resumes System0 or drains another frame.
            self._accepting_transition = None
        return condition

    def accept_transition(
        self, *, request_id, reason, evidence, proposal_id, completed
    ):
        pending, proposal, active = self._refresh_candidate_acceptance(
            request_id=request_id,
            reason=reason,
            evidence=evidence,
            proposal_id=proposal_id,
            completed=completed,
        )
        self._before_completion_commit()
        previous_version = self.memory_version
        record = dict(
            source="system05_pending_transition_acceptance",
            status="prepared",
            request_id=request_id,
            at_step=int(self.task.take_action_cnt),
            proposal=proposal,
            from_committed_idx=active["committed_idx"],
            to_committed_idx=proposal["to_committed_idx"],
            current_subtask=proposal["candidate_subtask"],
            completed_subtasks=list(completed),
            memory_version=previous_version + 1,
            evidence=deepcopy(evidence),
            language_queries=0,
        )
        self.transition_acceptances.append(record)
        self.memory_version += 1
        self._accepting_transition = dict(
            proposal=proposal, active=self._semantic_identity(active), record=record
        )
        try:
            if self.owner == "gpt":
                self._discard_system0_suffix()
            return self._commit_successor(
                pending=pending,
                candidate=proposal["candidate_subtask"],
                request_id=request_id,
                reason=reason,
                evidence=evidence,
            )
        finally:
            self._accepting_transition = None
            after = self._condition_summary()
            committed = record["status"] == "committed" or (
                after["committed_idx"],
                after["current_subtask"],
                after["approved_completed_subtasks"],
            ) == (
                proposal["to_committed_idx"],
                proposal["candidate_subtask"],
                completed,
            )
            record["status"] = "committed" if committed else "not_committed"
            if not committed:
                self.memory_version = previous_version
            write_json(
                self.output / "transition_acceptances.json", self.transition_acceptances
            )

    def _completion_review_decisions(self):
        # A terminal proposal grants no new motion authority. Policy-owned
        # verification uses exact candidates/local corrections and the ordinary
        # escalation gate. Existing approved direct ownership is preserved.
        if self.owner == "system0":
            return ["approve", "edit", "eef", "takeover", "repair_semantics", "stop"]
        return ["eef", "stop"]

    def verify_completion(
        self, *, request_id, reason, evidence, proposal_id, completed
    ):
        pending, proposal, active = self._refresh_candidate_acceptance(
            request_id=request_id,
            reason=reason,
            evidence=evidence,
            proposal_id=proposal_id,
            completed=completed,
            terminal=True,
        )
        self._before_completion_commit()
        review = dict(
            source="system05_terminal_candidate_verification",
            status="agent_approved",
            request_id=request_id,
            at_step=int(self.task.take_action_cnt),
            proposal=proposal,
            instance_id=active["instance_id"],
            current_subtask=active["current_subtask"],
            completed_subtasks=list(completed),
            memory_version=self.memory_version,
            evidence=deepcopy(evidence),
            entire_task_complete=True,
            native_success_required=True,
            agent_approved_task_complete=True,
            record_path=str(self.output / "task_completion_review.json"),
        )
        self.task_completion_review = review
        self.awaiting_successor = None
        self._record_review(
            request_id=request_id, decision="verify_completion", reason=reason
        )
        # Keep the exact current candidate when policy-owned. A visual
        # completion claim must not create an exclusive recovery or its facts.
        if self.owner != "system0":
            self._discard_system0_suffix()
        if self.takeover is not None:
            self.takeover.update(
                completed=True,
                completed_step=int(self.task.take_action_cnt),
                completion_evidence=deepcopy(evidence),
                terminal_verification=True,
            )
        if not any(
            item.get("instance_id") == active["instance_id"]
            for item in self.completion_events
        ):
            self.completion_events.append(
                dict(
                    deepcopy(self.takeover or {}),
                    instance_id=active["instance_id"],
                    text=active["current_subtask"],
                    completed=True,
                    completed_subtasks=list(completed),
                    completion_evidence=deepcopy(evidence),
                    source=review["source"],
                )
            )
        self.history[-1]["response"]["decision"] = "verify_completion"
        self.reviews[-1]["decision"] = "verify_completion"
        self.history[-1]["result"] = dict(
            source="TASK_COMPLETION_REVIEW",
            executed_steps=0,
            task_completion_review=deepcopy(review),
        )
        write_json(self.output / "task_completion_review.json", review)
        write_json(self.output / "completion_events.json", self.completion_events)
        write_json(self.output / "takeovers.json", self.takeovers)
        write_json(self.output / "reviews.json", self.reviews)
        write_json(self.output / "history.json", self.history)
        # This decision is the actor's explicit approval of task completion.
        # End without another model turn, successor query, replan or motion.
        # The recorded native outcome remains authoritative even when false.
        return dict(
            result=self._finish(
                "agent_approved_task_complete", early_stop=not self._terminal()
            ),
            packet=None,
        )

    def _ingest_before_external_action(self):
        if self.task_completion_review is None:
            return super()._ingest_before_external_action()
        self._record_verification_observation()

    def _record_verification_observation(self):
        # A terminal proposal does not stop the numeric source-frame cadence.
        # Transactional proposals still cannot change the committed final goal.
        identity = (int(self.task.take_action_cnt), int(self.model.step_count))
        super()._ingest_before_external_action()
        if self.owner == "system0" and self.model.pending_actions:
            # Verification may ingest a frame while retaining a partially
            # consumed candidate. Its next ACK must not ingest that frame again.
            self._system0_preview_prepared_for = identity

    def setup(self):
        packet = super().setup()
        if getattr(self, "grasp_trend_prefix", False):
            import json

            path = self.output / "combined_manifest.json"
            manifest = json.loads(path.read_text())
            manifest.update(
                grasp_trend_prefix=True,
                system0_max_approved_steps=getattr(
                    self, "system0_max_approved_steps", None
                ),
                gripper_review="whole-chunk meaningful narrowing or closing edge",
                meaningful_gripper_drop=0.02,
                system0_prefix_end="discard old suffix then immediate zero-action fresh replan",
            )
            write_json(path, manifest)
        return packet

    def _validate_completion_query(
        self, *, request_id, reason, evidence, completed, next_text=None
    ):
        if self.task_completion_review is not None:
            raise ValueError(
                "Task completion verification retains the current final goal"
            )
        if self.awaiting_successor is not None:
            raise ValueError("A completed stage already awaits System05 approval")
        if next_text is not None:
            raise ValueError(
                "Completion cannot supply a GPT-written next_text; query System05 first"
            )
        if (
            request_id != self.request_id
            or request_id in self._resolved_request_ids
            or self.packet.get("request_id") != request_id
            or self.packet.get("step_id") != int(self.task.take_action_cnt)
        ):
            raise ValueError(
                "Completion requires the current unresolved request and physical step"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Explicit completion reason required")
        active = self._condition_summary()
        if self._semantic_identity(active) != self._semantic_identity(
            self.packet.get("system05") or {}
        ):
            raise ValueError(
                "The current semantic stage differs from the visible completion review"
            )
        self._check_evidence(evidence)
        if (
            evidence.get("entire_subtask_complete") is not True
            or evidence.get("instance_id") != active["instance_id"]
        ):
            raise ValueError(
                "Whole current stage completion with matching instance required"
            )
        self._check_satisfied_requirements(
            evidence.get("requirements"), context="complete-stage"
        )
        expected = list(active["approved_completed_subtasks"]) + [
            active["current_subtask"]
        ]
        if completed != expected:
            raise ValueError(
                "Completed memory must preserve approved past and the whole current canonical stage"
            )
        if self.owner == "gpt":
            if (
                not self.takeover
                or self.takeover["instance_id"] != active["instance_id"]
            ):
                raise ValueError("Matching whole-stage takeover required")
            # A successor query executes no motion and transfers no ownership.
            # Exact initial joints are checked at actionable handoff, not here.
        elif self.owner != "system0":
            raise ValueError("Completion requires the current control owner")
        return deepcopy(active)

    def complete_subtask(
        self,
        *,
        request_id,
        reason,
        evidence,
        completed,
        next_text=None,
        rejected_successor_id=None,
    ):
        arguments = dict(
            request_id=request_id,
            reason=reason,
            evidence=evidence,
            completed=completed,
            next_text=next_text,
        )
        active = self._validate_completion_query(**arguments)
        self._ingest_before_external_action()
        self._sync_semantic_source_history()
        self.model._collect_completed_progress()
        fresh = self._validate_completion_query(**arguments)
        if self._semantic_identity(fresh) != self._semantic_identity(active):
            raise ValueError("Semantic stage changed while draining completion history")
        rejected = None
        if rejected_successor_id is not None:
            rejected = deepcopy(self._pending_transition())
            if (
                not rejected
                or rejected.get("proposal_id") != rejected_successor_id
                or rejected != self.packet.get("pending_transition")
            ):
                raise ValueError(
                    "Completion rejection must name the exact visible current successor"
                )
        self._before_completion_commit()
        self._record_review(
            request_id=request_id,
            decision="complete_stage_query_system05",
            reason=reason,
        )
        self._discard_system0_suffix()
        previous_version = self.memory_version
        self.memory_version += 1
        try:
            self.model.conditioner.sync_gpt_memory(
                expected_subtask=active["current_subtask"],
                expected_committed_idx=active["committed_idx"],
                completed_subtasks=list(active["approved_completed_subtasks"]),
                memory_version=self.memory_version,
                clear_pending=True,
            )
        except BaseException:
            self.memory_version = previous_version
            raise
        event = self.current_event or {}
        blocking = [
            deepcopy(item)
            for item in [event, *event.get("additional_events", [])]
            if item.get("layer") == "SUBTASK" and item.get("blocking")
        ]
        self.awaiting_successor = dict(
            completed=list(completed),
            evidence=evidence,
            at_step=int(self.task.take_action_cnt),
            blocking_events=blocking,
        )
        if (
            self.owner == "gpt"
            and self.require_initial_joint_return
            and not (self._initial_joint_return_status or {}).get("verified")
        ):
            self.awaiting_successor["queried_before_joint_return"] = True
        if rejected is not None:
            self.awaiting_successor["rejected_candidates"] = [
                dict(
                    content=successor_content(rejected),
                    pending_rejection=True,
                    at_step=int(self.task.take_action_cnt),
                    request_id=request_id,
                    context=self._successor_rejection_context(),
                )
            ]
        return self._query_successor()

    def _query_successor(self):
        pending = self.awaiting_successor
        while True:
            self._collect_successor_proposal(pending)
            if pending[
                "query_attempts"
            ] >= self.SUCCESSOR_QUERY_LIMIT or not self._successor_was_rejected(
                pending
            ):
                break
            # Same semantic content, stage/memory and actual ACK: reuse the
            # actor's explicit rejection. These are real provider queries, not
            # invented review counts or authorization of a new candidate.
            pending.setdefault("reused_rejections", []).append(
                dict(
                    proposal_id=pending["proposal"]["proposal_id"],
                    at_step=int(self.task.take_action_cnt),
                    source_request_id=pending["rejected_candidates"][-1]["request_id"],
                )
            )
        proposal = pending["proposal"]
        self.history[-1]["result"] = dict(
            source="System05_SUCCESSOR_FROM_COMPLETED_MEMORY",
            executed_steps=0,
            proposal=proposal,
            reused_rejections=deepcopy(pending.get("reused_rejections", [])),
        )
        self._next_event = dict(
            type="COMPLETED_STAGE_SUCCESSOR_REVIEW",
            layer="SUBTASK",
            blocking=True,
            evidence=proposal,
        )
        if pending.get("blocking_events"):
            self._next_event["additional_events"] = deepcopy(pending["blocking_events"])
        return dict(
            result=None, packet=self.publish("system05_successor_from_completed_memory")
        )

    def _collect_successor_proposal(self, pending):
        proposal = self.model.conditioner.propose_after_gpt_completion(
            instruction=str(self.task.get_instruction()),
            source_task_name=self.task_name,
            completed_subtasks=pending["completed"],
            memory_version=self.memory_version,
        )
        proposal = dict(
            proposal,
            system05_proposal_id=proposal["proposal_id"],
            proposal_id=f"{proposal['proposal_id']}-review{len(self.successor_queries) + 1}",
        )
        pending["proposal"] = proposal
        pending["query_attempts"] = pending.get("query_attempts", 0) + 1
        self.successor_queries.append(proposal)
        write_json(self.output / "successor_queries.json", self.successor_queries)

    def retry_successor(self, *, request_id, reason, evidence):
        if self.awaiting_successor is None:
            raise ValueError("No System05 successor is awaiting review")
        if (
            self.awaiting_successor.get("query_attempts", 0)
            >= self.SUCCESSOR_QUERY_LIMIT
        ):
            raise ValueError(
                "Three proposals exhausted; approve or correct the successor instead of repeating the query"
            )
        self._successor_transaction(
            request_id, self.awaiting_successor["proposal"]["proposal_id"]
        )
        self._check_evidence(evidence)
        self._check_completion_not_retracted(evidence)
        self._record_review(
            request_id=request_id,
            decision="reject_and_requery_system05_successor",
            reason=reason,
        )
        self.awaiting_successor.setdefault("rejected_candidates", []).append(
            dict(
                content=successor_content(self.awaiting_successor["proposal"]),
                at_step=int(self.task.take_action_cnt),
                request_id=request_id,
                context=self._successor_rejection_context(),
            )
        )
        return self._query_successor()

    @staticmethod
    def _check_completion_not_retracted(evidence):
        if evidence.get("entire_subtask_complete") is False or any(
            item.get("satisfied") is False for item in evidence.get("requirements", [])
        ):
            raise ValueError(
                "The current goal is unfinished: use withdraw_completion, not successor retry or advancement"
            )

    def withdraw_completion(self, *, request_id, reason, evidence, proposal_id):
        """Retract an uncommitted goal claim without erasing executed interactions."""
        pending, _, active = self._successor_transaction(request_id, proposal_id)
        if (
            request_id in self._resolved_request_ids
            or self.packet.get("request_id") != request_id
            or self.packet.get("successor_after_completion") != pending
            or self._semantic_identity(self.packet.get("system05") or {})
            != self._semantic_identity(active)
        ):
            raise ValueError(
                "Completion withdrawal requires the current exact unresolved transaction"
            )
        self._check_evidence(evidence)
        requirements = evidence.get("requirements")
        if (
            evidence.get("entire_subtask_complete") is not False
            or not isinstance(requirements, list)
            or not requirements
            or any(
                not isinstance(item, dict)
                or not isinstance(item.get("description"), str)
                or not item["description"].strip()
                or item.get("satisfied") is not False
                for item in requirements
            )
        ):
            raise ValueError(
                "Completion withdrawal requires explicit unmet current-goal requirements"
            )
        pending, active = deepcopy(pending), deepcopy(active)
        # Drain only already scheduled observations, then revalidate before any
        # provider mutation. No extra language generation or robot command.
        self._sync_semantic_source_history()
        self.model._collect_completed_progress()
        fresh = self._successor_transaction(request_id, proposal_id)
        if fresh[0] != pending or self._semantic_identity(
            fresh[2]
        ) != self._semantic_identity(active):
            raise ValueError("Completion transaction changed during withdrawal")
        self._record_review(
            request_id=request_id, decision="withdraw_completion", reason=reason
        )
        version = self.memory_version + 1
        self.model.conditioner.sync_gpt_memory(
            expected_subtask=active["current_subtask"],
            expected_committed_idx=active["committed_idx"],
            completed_subtasks=list(active["approved_completed_subtasks"]),
            memory_version=version,
            clear_pending=True,
        )
        if self._pending_transition() is not None or self._semantic_identity(
            self._condition_summary()
        ) != self._semantic_identity(active):
            from event_trigger.policy_agent.robodojo.io import ControllerContractError

            raise ControllerContractError(
                "Completion withdrawal changed the active goal or retained a stale proposal"
            )
        self.memory_version = version
        self.awaiting_successor = None
        discarded = self._discard_system0_suffix()
        record = dict(
            at_step=int(self.task.take_action_cnt),
            proposal_id=proposal_id,
            evidence=deepcopy(evidence),
            withdrawn=deepcopy(pending),
            owner=self.owner,
            committed_idx=active["committed_idx"],
            completed=list(active["approved_completed_subtasks"]),
            executed_steps=0,
            discarded_system0_suffix=discarded,
        )
        records = getattr(self, "completion_withdrawals", [])
        records.append(record)
        self.completion_withdrawals = records
        self.history[-1]["response"]["evidence"] = deepcopy(evidence)
        self.history[-1]["result"] = dict(
            source="COMPLETION_WITHDRAWAL",
            executed_steps=0,
            current_goal_preserved=True,
            completed_memory_preserved=True,
            proposal_id=proposal_id,
        )
        write_json(self.output / "completion_withdrawals.json", records)
        write_json(self.output / "history.json", self.history)
        if self.owner == "system0":
            self._prepare_fresh_system0_proposal()
        self._next_event = dict(
            type="CURRENT_STAGE_INCOMPLETE",
            layer="SUBTASK",
            blocking=True,
            evidence=dict(
                unfinished_requirements=deepcopy(requirements),
                completion_claim_withdrawn=True,
            ),
        )
        return dict(
            result=None, packet=self.publish("current_stage_completion_withdrawn")
        )

    def _successor_transaction(self, request_id, proposal_id):
        pending = self.awaiting_successor
        if pending is None or proposal_id != pending["proposal"]["proposal_id"]:
            raise ValueError("Current System05 successor proposal required")
        if (
            request_id != self.request_id
            or int(self.task.take_action_cnt) != pending["at_step"]
        ):
            raise ValueError(
                "Successor approval must bind the current nonphysical completion transaction"
            )
        proposal = pending["proposal"]
        active = self._condition_summary()
        expected_completed = list(active["approved_completed_subtasks"]) + [
            active["current_subtask"]
        ]
        if (
            pending["completed"] != expected_completed
            or proposal.get("completed_input") != expected_completed
        ):
            raise ValueError(
                "Successor memory must preserve every completed stage instance in order"
            )
        if (
            type(proposal.get("memory_version")) is not int
            or proposal["memory_version"] != self.memory_version
        ):
            raise ValueError("Successor proposal must bind the approved memory version")
        index = active["committed_idx"]
        if (
            type(proposal.get("from_committed_idx")) is not int
            or proposal["from_committed_idx"] != index
            or type(proposal.get("to_committed_idx")) is not int
            or proposal["to_committed_idx"] != index + 1
            or proposal.get("from_subtask") != active["current_subtask"]
        ):
            raise ValueError(
                "Successor proposal must advance exactly the current stage instance"
            )
        return pending, proposal, active

    def handoff(self, *, request_id, reason, evidence, proposal_id, next_text=None):
        pending, proposal, active = self._successor_transaction(request_id, proposal_id)
        if self._successor_was_rejected(pending):
            raise ValueError(
                "This successor was already rejected on unchanged physical evidence; "
                "requery or correct it before any motion"
            )
        normalize = lambda text: " ".join(str(text or "").casefold().split())
        if normalize(proposal.get("memory_update")) != normalize(
            active["current_subtask"]
        ):
            raise ValueError(
                "Successor must acknowledge exactly the completed current stage"
            )
        candidate = proposal.get("candidate_subtask")
        if (
            not proposal.get("parse_valid")
            or not isinstance(candidate, str)
            or (not candidate.strip())
        ):
            raise ValueError(
                "Invalid System05 proposal: reject and requery without moving"
            )
        if next_text is not None and next_text != candidate:
            raise ValueError(
                "System0 next_text must exactly equal this System05 candidate; no paraphrase"
            )
        if self._is_terminal_candidate(candidate):
            raise ValueError("Completion prediction is not a new actionable stage")
        if (
            normalize(candidate) == normalize(active["current_subtask"])
            and proposal.get("same_text_event_allowed") is not True
        ):
            raise ValueError(
                "Same-text successor requires an explicit new-event contract from System05"
            )
        return self._commit_successor(
            pending=pending,
            candidate=candidate,
            request_id=request_id,
            reason=reason,
            evidence=evidence,
        )

    def correct_successor(
        self, *, request_id, reason, evidence, proposal_id, current_subtask
    ):
        pending, proposal, active = self._successor_transaction(request_id, proposal_id)
        if pending.get("query_attempts", 0) < self.SUCCESSOR_QUERY_LIMIT:
            raise ValueError(
                "Semantic fallback requires three real successor proposals"
            )
        if not isinstance(current_subtask, str) or not current_subtask.strip():
            raise ValueError("A concise actionable successor is required")
        candidate = current_subtask.strip()
        normalize = lambda text: " ".join(str(text or "").casefold().split())
        if normalize(candidate).replace("_", " ") in {
            "task complete",
            "task completed",
            "stage completed",
        }:
            raise ValueError(
                "A terminal label cannot replace an actionable successor or native success"
            )
        if (
            normalize(candidate) == normalize(proposal.get("candidate_subtask"))
            and proposal.get("parse_valid") is True
            and normalize(proposal.get("memory_update"))
            == normalize(active["current_subtask"])
        ):
            raise ValueError("Use handoff for the unchanged System05 candidate")
        if normalize(candidate) == normalize(active["current_subtask"]) and not (
            proposal.get("same_text_event_allowed") is True
            or proposal.get("source_event_instance_mode") is True
        ):
            raise ValueError(
                "Repeated current text requires the provider event-instance contract"
            )
        self._check_evidence(evidence)
        if self.owner == "gpt" and (
            not self.takeover or self.takeover["instance_id"] != active["instance_id"]
        ):
            raise ValueError(
                "Semantic handoff requires the matching completed takeover"
            )
        if (
            self.owner == "gpt"
            and self.require_initial_joint_return
            and not (self._initial_joint_return_status or {}).get("verified")
        ):
            raise ValueError(
                "Verified exact initial-joint return required before semantic handoff"
            )
        previous_version = self.memory_version
        self.memory_version += 1
        record = dict(
            source="gpt_semantic_correction",
            status="prepared",
            at_step=int(self.task.take_action_cnt),
            request_id=request_id,
            from_committed_idx=active["committed_idx"],
            to_committed_idx=active["committed_idx"] + 1,
            current_subtask=candidate,
            memory_update=active["current_subtask"],
            completed_subtasks=list(pending["completed"]),
            memory_version=self.memory_version,
            query_attempts=pending["query_attempts"],
            rejected_proposal=deepcopy(proposal),
            evidence=deepcopy(evidence),
        )
        self.successor_corrections.append(record)
        try:
            return self._commit_successor(
                pending=pending,
                candidate=candidate,
                request_id=request_id,
                reason=reason,
                evidence=evidence,
            )
        finally:
            after = self._condition_summary()
            record["status"] = (
                "committed"
                if (after["committed_idx"], after["current_subtask"])
                == (record["to_committed_idx"], candidate)
                else "not_committed"
            )
            if record["status"] == "not_committed":
                self.memory_version = previous_version
            write_json(
                self.output / "successor_corrections.json", self.successor_corrections
            )

    def _commit_successor(self, *, pending, candidate, request_id, reason, evidence):
        self._check_evidence(evidence)
        self._check_completion_not_retracted(evidence)
        full_evidence = dict(
            pending["evidence"],
            reason=evidence["reason"],
            observation_paths=evidence["observation_paths"],
        )
        previous_pending = self.awaiting_successor
        self.awaiting_successor = None
        try:
            if self.owner == "system0":
                return super().repair_semantics(
                    request_id=request_id,
                    reason=reason,
                    evidence=full_evidence,
                    next_text=candidate,
                    completed=pending["completed"],
                    advance=True,
                )
            return super().complete_subtask(
                request_id=request_id,
                reason=reason,
                evidence=full_evidence,
                next_text=candidate,
                completed=pending["completed"],
            )
        except BaseException:
            if (
                self._condition_summary()["committed_idx"]
                == pending["proposal"]["from_committed_idx"]
            ):
                self.awaiting_successor = previous_pending
            raise

    def _validate_repair_memory(self, *, next_text, completed, advance):
        if self.task_completion_review is not None and self.owner != "system0":
            raise ValueError(
                "Direct verification retains its approved goal until an authorized handoff"
            )
        active = self._condition_summary()
        if advance is not False:
            raise ValueError("Advancement needs completion/query/approval")
        if (
            not isinstance(completed, list)
            or len(completed) != active["committed_idx"]
            or any(not isinstance(text, str) or not text.strip() for text in completed)
        ):
            raise ValueError(
                "Repair requires exactly one nonempty entry per previously committed stage; "
                "use complete_subtask to append the completed current stage"
            )
        if next_text != active["current_subtask"]:
            if (
                not isinstance(next_text, str)
                or not next_text.strip()
                or next_text != next_text.strip()
                or self._is_terminal_candidate(next_text)
            ):
                raise ValueError(
                    "A goal repair requires a concise actionable replacement, not a terminal label"
                )
            if not can_retarget_current(self.packet):
                raise ValueError(
                    "A goal repair cannot discard an executed interaction or pending completion transaction"
                )
            if completed != active["approved_completed_subtasks"]:
                raise ValueError(
                    "A goal repair preserves the evidenced completed sequence exactly"
                )

    def repair_semantics(self, *, next_text, completed, advance, **kwargs):
        self._validate_repair_memory(
            next_text=next_text, completed=completed, advance=advance
        )
        active = self._condition_summary()
        record = None
        if next_text != active["current_subtask"]:
            request_id = kwargs.get("request_id")
            if (
                request_id != self.request_id
                or request_id in self._resolved_request_ids
                or self.packet.get("request_id") != request_id
                or self.packet.get("step_id") != int(self.task.take_action_cnt)
                or self.owner != "system0"
                or self.awaiting_successor is not None
                or self._semantic_identity(active)
                != self._semantic_identity(self.packet.get("system05") or {})
                or (
                    "memory_version" in self.packet
                    and self.packet["memory_version"] != self.memory_version
                )
            ):
                raise ValueError(
                    "Goal repair requires the current unresolved System0 review"
                )
            if (
                not isinstance(kwargs.get("reason"), str)
                or not kwargs["reason"].strip()
            ):
                raise ValueError("An evidenced goal correction reason is required")
            self._check_evidence(kwargs.get("evidence"))
            self.memory_version += 1
            record = dict(
                source="gpt_current_goal_correction",
                status="prepared",
                at_step=int(self.task.take_action_cnt),
                committed_idx=active["committed_idx"],
                previous_subtask=active["current_subtask"],
                current_subtask=next_text,
                completed_subtasks=list(completed),
                memory_version=self.memory_version,
                request_id=request_id,
                evidence=deepcopy(kwargs["evidence"]),
            )
            self.current_goal_corrections.append(record)
        review, before = self.task_completion_review, int(self.task.take_action_cnt)
        self.task_completion_review = None
        try:
            reply = super().repair_semantics(
                next_text=next_text, completed=completed, advance=False, **kwargs
            )
        except BaseException:
            if (
                int(self.task.take_action_cnt) == before
                and kwargs.get("request_id") not in self._resolved_request_ids
            ):
                self.task_completion_review = review
            raise
        finally:
            if record is not None:
                after = self._condition_summary()
                record["status"] = (
                    "committed"
                    if (
                        after["current_subtask"],
                        after["committed_idx"],
                        after["approved_completed_subtasks"],
                    )
                    == (next_text, active["committed_idx"], completed)
                    else "unconfirmed"
                )
                write_json(
                    self.output / "current_goal_corrections.json",
                    self.current_goal_corrections,
                )
        if review is not None:
            review.update(status="withdrawn_by_visual_review", withdrawn_step=before)
            write_json(self.output / "task_completion_review.json", review)
        return reply

    def resume_system0(self, **kwargs):
        if self.task_completion_review is not None:
            raise ValueError(
                "Task completion verification does not authorize a policy handoff"
            )
        return super().resume_system0(**kwargs)

    def _finish(self, reason, *, early_stop=False):
        result = super()._finish(reason, early_stop=early_stop)
        result.update(
            system05_successor_direct=True,
            successor_queries=len(self.successor_queries),
            awaiting_successor_approval=self.awaiting_successor is not None,
        )
        review = getattr(self, "task_completion_review", None)
        if review is not None:
            review.update(
                status="native_success"
                if result.get("native_success")
                else "native_truncation"
                if result.get("truncated")
                else "stopped",
                finished_step=int(self.task.take_action_cnt),
                finish_reason=reason,
                native_success=bool(result.get("native_success")),
            )
            result.update(
                task_completion_review=deepcopy(review),
                terminal_verification_entered=True,
                terminal_verification_native_success=bool(result.get("native_success")),
                agent_approved_task_complete=bool(
                    review.get("agent_approved_task_complete")
                ),
            )
            write_json(self.output / "task_completion_review.json", review)
        result["accepted_pending_transitions"] = sum(
            item["status"] == "committed"
            for item in getattr(self, "transition_acceptances", [])
        )
        if getattr(self, "grasp_trend_prefix", False):
            result.update(
                grasp_trend_prefix=True,
                system0_prefix_replans=len(self.system0_prefix_replans),
                system0_max_approved_steps=getattr(
                    self, "system0_max_approved_steps", None
                ),
            )
        write_json(self.output / "result.json", result)
        return result
