"""Local acquire/release windows and event-gated press outcome review."""

from contextlib import contextmanager
from copy import deepcopy

from .hybrid_session import (
    HybridDirectSession,
    requires_action_prefix,
    system0_decisions,
)
from .release_cue import release_cues
from .interaction_geometry import coordinate, directions, bind_directions


FINAL_CORRECTIONS = {"eef", "edit", "takeover"}


class GraspMixSession(HybridDirectSession):
    review_gripper_release = False

    def __init__(self, *args, **kwargs):
        self._mixed_grasp = None
        self._acquired_grasp_arms = set()
        self._released_grasp_arms = {}
        self._press_profile = None
        self._policy_finish = None
        self._press_action_context = None
        self._memory_repair_scope = None
        self._press_continuation = None
        self.mixed_grasp_events = []
        super().__init__(*args, **kwargs)

    def _operation_goal(self):
        goal = self._condition_summary() or {}
        return (goal.get("committed_idx"), goal.get("current_subtask"))

    def _policy_finish_active(self):
        finish = getattr(self, "_policy_finish", None)
        return finish is not None and finish[:2] == self._operation_goal()

    def _classify_policy_finish(self, goal, final):
        finish = self._policy_finish
        if final is True and (finish is None or finish[:2] != goal):
            self._policy_finish = (*goal, int(self.task.take_action_cnt))
        elif final is False and finish is not None and finish[0] == goal[0]:
            self._policy_finish = None

    def _route_final_execution(self, packet):
        active = self._policy_finish_active()
        packet["finish_routing"] = {"policy_finishes": active}
        if not active or packet.get("rollout_finished"):
            return
        # Reserve the last horizon ACK for the original policy after a correction.
        budget = max(0, packet["remaining_steps"] - 1)
        packet["finish_routing"]["correction_budget"] = budget
        blocked = {"return_initial_joints"}
        if not budget:
            blocked.update(FINAL_CORRECTIONS)
        last = self._experience[-1] if self._experience else {}
        if (
            self.owner != "system0"
            or last.get("source") != "SYSTEM0_POLICY"
            or last.get("after_step_id", -1) <= self._policy_finish[2]
        ):
            blocked.update(("complete_subtask", "verify_completion"))
        packet["allowed_decisions"] = [
            m for m in packet["allowed_decisions"] if m not in blocked
        ]
        if (
            self.owner == "gpt"
            and self.takeover
            and not self.awaiting_successor
            and not self.task_completion_review
        ):
            packet["allowed_decisions"].append("resume_system0")

    def _press_arms(self):
        profile = self._press_profile
        # Motion candidates cannot replace intent or erase an executed attempt.
        return (
            set(profile["arms"]) | set(profile.get("cycles", {}))
            if profile and profile["goal"] == self._operation_goal()
            else set()
        )

    def _press_cycles(self):
        profile = self._press_profile
        if profile and profile["goal"] == self._operation_goal():
            return profile.setdefault("cycles", {})
        return {}

    def _press_preparation_arms(self):
        """Only explicitly identified preparation bypasses acquisition cues."""
        profile = self._press_profile or {}
        if not self._press_arms():
            return set()
        return (
            set(profile.get("preparation_arms", profile.get("arms", ())))
            - self._acquired_grasp_arms
        )

    def _acquisition_cues(self, event=None):
        """Preserve independent closing cues beside a declared press."""
        if event is None:
            event = super()._operation_event()
        cue = (event or {}).get("evidence") or {}
        actions = list(self.model.pending_actions)[
            : min(32, max(0, int(self.task.step_lim - self.task.take_action_cnt)))
        ]
        guarded = self._acquired_grasp_arms | self._released_grasp_arms.keys()
        preparation = self._press_preparation_arms()
        return {
            key: [
                row
                for row in cue.get(key, [])
                if row["arm"] not in preparation
                and (
                    row["arm"] not in guarded
                    or self._new_closing_cycle(row["arm"], actions)
                )
            ]
            for key in ("trends", "closures")
        }

    def operation_review_request(self):
        if self.awaiting_successor is not None:
            return dict(target="successor", press_arms=[])
        if self.owner == "system0" and (
            not self._mixed_grasp_scope()
            or not self._press_profile
            or self._press_profile["goal"] != self._operation_goal()
        ):
            return dict(target="current_subtask", press_arms=sorted(self._press_arms()))
        return None

    @contextmanager
    def bind_operation_review(self, response):
        """Bind a small intent declaration in an existing decision, with no extra turn.

        Initial/ordinary reviews describe the current stage. Handoff describes
        the actual proposed successor. Candidate motion never updates this
        semantic declaration. Invalid zero-action requests roll it back.
        """
        before = int(self.task.take_action_cnt)
        previous_finish = self._policy_finish
        saved = deepcopy((self._press_profile, self._mixed_grasp))
        saved_trust_cycles = getattr(self, "_policy_trust_cycles", None)
        from . import press_lowpoint

        press_lowpoint.materialize_target(self, response)
        saved_receipt = getattr(self, "_press_completion_receipt", None)
        self._press_completion_receipt = press_lowpoint.confirmed(self)
        if response.get("mode") == "accept_policy_transition":
            # Successor intent updates the profile before the old outcome is
            # committed. Preserve that exact old occurrence's actual receipts.
            self._policy_trust_cycles = dict(
                request_id=self.request_id,
                goal=self._operation_goal(),
                cycles=deepcopy(self._press_cycles()),
                loading_directions=deepcopy(directions(self)),
            )
        try:
            from event_trigger.interaction_intent import requests_press_intent

            retarget = (
                response.get("mode") == "repair_semantics"
                and "current_subtask" in response
            )
            required = retarget or requests_press_intent(
                self.packet, response.get("mode")
            )
            if required != ("press_arms" in response):
                raise ValueError(
                    "Supply press_arms exactly when requested by the current decision schema"
                )
            if "press_preparation_arms" in response and not required:
                raise ValueError(
                    "Press preparation intent requires an existing operation review"
                )
            if "loading_directions" in response and not required:
                raise ValueError("Loading direction needs the current operation review")
            if "press_arms" in response:
                if response.get("request_id") != self.request_id:
                    raise ValueError("Current request required for operation intent")
                arms = response["press_arms"]
                if (
                    not isinstance(arms, list)
                    or any(a not in ("left", "right") for a in arms)
                    or len(set(arms)) != len(arms)
                ):
                    raise ValueError(
                        "press_arms must list distinct left/right arms, or be empty"
                    )
                preparation = response.get("press_preparation_arms", arms)
                if (
                    not isinstance(preparation, list)
                    or any(a not in ("left", "right") for a in preparation)
                    or len(set(preparation)) != len(preparation)
                    or preparation
                    and not arms
                ):
                    raise ValueError(
                        "Press preparation must name distinct arms in a declared press operation"
                    )
                request = self.packet.get("operation_review")
                if retarget:
                    text = response["current_subtask"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(
                            "An explicit nonempty corrected goal is required"
                        )
                    if text.strip() == self._condition_summary()["current_subtask"]:
                        raise ValueError(
                            "Omit current_subtask for an unchanged-goal memory repair"
                        )
                    goal = (self._condition_summary()["committed_idx"], text.strip())
                elif response["mode"] in (
                    "accept_transition",
                    "accept_policy_transition",
                ):
                    proposal = self.packet["pending_transition"]
                    goal = (proposal["to_committed_idx"], proposal["candidate_subtask"])
                elif not request:
                    raise ValueError("Operation intent is not requested in this phase")
                elif request["target"] == "successor":
                    if response["mode"] not in ("handoff", "correct_successor"):
                        raise ValueError("Successor intent requires accepted handoff")
                    proposal = self.awaiting_successor["proposal"]
                    text = (
                        response["current_subtask"].strip()
                        if response["mode"] == "correct_successor"
                        else proposal["candidate_subtask"]
                    )
                    goal = (proposal["to_committed_idx"], text)
                else:
                    goal = self._operation_goal()
                self._classify_policy_finish(
                    goal, (response.get("evidence") or {}).get("final_policy_stage")
                )
                prior = self._press_profile or {}
                same_goal = prior.get("goal") == goal
                frames = bind_directions(
                    prior,
                    response.get(
                        "loading_directions",
                        prior.get("loading_directions", {}) if same_goal else {},
                    ),
                    same_goal=same_goal,
                    step=before,
                )
                if "loading_directions" in response and frames and not arms:
                    raise ValueError(
                        "Loading directions require an intentional loading interaction"
                    )
                self._press_profile = dict(
                    prior
                    if prior.get("goal") == goal
                    else dict(entry_step_id=before, outcome_verified=False),
                    goal=goal,
                    arms=tuple(arms),
                    preparation_arms=tuple(preparation),
                )
                if frames:
                    self._press_profile["loading_directions"] = frames
                    if same_goal and not prior.get("arms"):
                        self._press_profile["entry_step_id"] = before
                else:
                    self._press_profile.pop("loading_directions", None)
                scope = self._mixed_grasp_scope()
                if (
                    scope
                    and not retarget
                    and response["mode"]
                    not in ("accept_transition", "accept_policy_transition")
                    and request["target"] == "current_subtask"
                ):
                    for arm in scope["arms"]:
                        if scope["goals"][arm] != "release":
                            scope["goals"][arm] = (
                                "press"
                                if arm in arms and arm in preparation
                                else "acquire"
                            )
                    self._init_press_motion(scope)
            if "press_actions" in response:
                from event_trigger.interaction_intent import press_outcome_arms

                if response.get("mode") not in ("approve", "edit", "eef") or not (
                    self._press_arms() or press_outcome_arms(self._mixed_grasp_scope())
                ):
                    raise ValueError(
                        "Press action phases require an existing reviewed press operation"
                    )
            # The existing low judgment can identify a provisional other-arm
            # stroke. Bind its actual landmarks before validating withdrawal;
            # the transaction restores them if any zero-motion check fails.
            if self._policy_finish_active() and response["mode"] in FINAL_CORRECTIONS:
                budget = int(self.task.step_lim - self.task.take_action_cnt) - 1
                if budget < 1 or response.get("steps", 0) > budget:
                    raise ValueError(
                        "Leave one native action for the original policy to finish"
                    )
            press_lowpoint.bind(self, response)
            if (
                response.get("mode") in ("approve", "edit", "eef")
                and self._press_arms()
            ):
                from .press_cycles import validate

                # A combined verified effect resolves this attempt before the
                # separately reviewed continuation. Validate it before exemption.
                completed_press = (response.get("interaction_outcome") or {}).get(
                    "press_actuation_steps"
                )
                if completed_press:
                    self._combined_outcome(response)
                phase_packet = dict(
                    self.packet,
                    press_review=dict(
                        self.packet.get("press_review") or {},
                        loading_directions=directions(self),
                    ),
                )
                actions = validate(
                    {} if completed_press else self._press_cycles(),
                    phase_packet,
                    response,
                )
                self._press_action_context = dict(
                    actions=actions, goal=self._operation_goal()
                )
                from .press_policy_continuation import approved

                if approved(self._press_cycles(), self.packet, response):
                    self._press_action_context.update(
                        policy_reloads={
                            a: deepcopy(c)
                            for a, c in self._press_cycles().items()
                            if actions.get(a) == "load"
                        },
                        request_id=self.request_id,
                        proposal_id=(self.packet.get("system0_proposal") or {}).get(
                            "proposal_id"
                        ),
                    )
            from .press_routine import bind_manual

            bind_manual(self, response)
            yield
        except BaseException:
            if int(self.task.take_action_cnt) == before:
                self._press_profile, self._mixed_grasp = saved
                self._policy_finish = previous_finish
            raise
        finally:
            self._press_action_context = None
            self._policy_trust_cycles = saved_trust_cycles
            self._press_completion_receipt = saved_receipt

    def _record_experience(self, row, before):
        after = super()._record_experience(row, before)
        context = self._press_action_context
        if context and context["goal"] != self._operation_goal():
            context = None
        if self._press_arms():
            from .press_cycles import observe

            observe(
                self._press_cycles(), context, self._experience[-1], directions(self)
            )
            retries = context.pop("acknowledged_retries", None) if context else None
            if retries:
                # Rebind only after the validated retry's first actual ACK.
                # Keeping the failed arm as an active goal would constrain the
                # wrong hand and lose the new arm's press receipts at handback.
                scope = self._mixed_grasp_scope()
                arms = set(self._press_profile["arms"])
                for arm, previous in retries.items():
                    source = previous["source"]
                    arms.discard(source)
                    arms.add(arm)
                    if scope and scope["goals"].get(source) == "press":
                        scope["goals"].pop(source)
                        scope.setdefault("press_motion", {}).pop(source, None)
                        scope["goals"][arm] = "press"
                        scope["arms"] = sorted(scope["goals"])
                        scope["press_motion"][arm] = dict(
                            anchor_z=coordinate(
                                self._experience[-1]["before_eef"][arm]["position"],
                                arm,
                                directions(self),
                            ),
                            descended=False,
                            retreated=False,
                        )
                        from .press_intent import update_motion

                        update_motion(
                            scope["press_motion"][arm],
                            coordinate(
                                self._experience[-1]["after_eef"][arm]["position"],
                                arm,
                                directions(self),
                            ),
                        )
                self._press_profile["arms"] = tuple(sorted(arms))
                self._record_mixed_grasp(
                    "failed_press_retry",
                    previous_attempts=retries,
                    effect_status="failed",
                    first_ack=self._experience[-1]["after_step_id"],
                )
            retired = (
                context.pop("acknowledged_policy_reloads", None) if context else None
            )
            if retired:
                self._record_mixed_grasp(
                    "policy_continuation",
                    previous_attempts=retired,
                    effect_status="unverified",
                    completion_basis="policy_trusted",
                    request_id=context["request_id"],
                    proposal_id=context["proposal_id"],
                    first_ack=self._experience[-1]["after_step_id"],
                )
            if context and any(
                phase in ("load", "retry_failed")
                for phase in context["actions"].values()
            ):
                # Only an acknowledged new loading action rearms the effect
                # review. Candidate motion alone never invalidates old facts.
                self._press_profile["outcome_verified"] = False
        from .press_routine import record_ack

        record_ack(self, self._experience[-1])
        return after

    def _init_press_motion(self, scope, cue_arms=()):
        measured = self._eef_summary()
        motion = scope.setdefault("press_motion", {})
        cues = set(cue_arms)
        scope["press_cue_arms"] = sorted(set(scope.get("press_cue_arms", ())) | cues)
        arms = {arm for arm, goal in scope["goals"].items() if goal == "press"} | cues
        for arm in arms:
            if arm not in motion:
                motion[arm] = dict(
                    anchor_z=coordinate(
                        measured[arm]["position"], arm, directions(self)
                    ),
                    descended=False,
                    retreated=False,
                )

    def _open_stage_press_review(self, packet):
        """Review task effects at a real semantic/progress event, never a z cue.

        Reconstruct mechanical prerequisites from already recorded actual ACKs.
        This neither captures images nor labels contact/actuation as successful.
        A correction of an unresolved event may then use normal bounded review.
        """
        from .press_intent import outcome_review_due, update_motion

        arms = self._press_arms()
        if (
            not arms
            or self.owner != "system0"
            or packet.get("rollout_finished")
            or self._press_profile.get("outcome_verified")
            or not outcome_review_due(packet)
        ):
            return
        scope = self._mixed_grasp_scope()
        if scope and scope.get("press_motion"):
            return
        entry = self._press_profile.get("entry_step_id", packet["step_id"])
        rows = [
            row
            for row in self._experience
            if entry < row["after_step_id"] <= packet["step_id"]
        ]
        if scope is None:
            goal = self._condition_summary()
            scope = self._mixed_grasp = dict(
                owner_epoch=self.owner_epoch,
                **{
                    k: goal[k]
                    for k in ("instance_id", "committed_idx", "current_subtask")
                },
                entry_step_id=entry,
                arms=sorted(arms),
                goals={arm: "press" for arm in arms},
            )
        else:
            scope["entry_step_id"] = min(entry, scope["entry_step_id"])
            for arm in arms:
                scope["goals"].setdefault(arm, "press")
            scope["arms"] = sorted(scope["goals"])
        scope["stage_outcome_review"] = True
        self._init_press_motion(scope, arms)
        for arm in arms:
            if rows:
                phase = scope["press_motion"][arm]
                phase.update(
                    anchor_z=coordinate(
                        rows[0]["before_eef"][arm]["position"], arm, directions(self)
                    ),
                    descended=False,
                    retreated=False,
                )
                for row in rows:
                    update_motion(
                        phase,
                        coordinate(
                            row["after_eef"][arm]["position"], arm, directions(self)
                        ),
                    )
        self._record_mixed_grasp(
            "stage_outcome_review", trigger=deepcopy(packet.get("supervisor_event"))
        )

    def _new_closing_cycle(self, arm, actions):
        """A held/released hand needs a real open-to-closed candidate cycle.

        This preserves early trends for ordinary empty hands, while an opening
        release followed only by open-range jitter cannot create acquisition.
        Future openings do not rearm observed state.
        """
        index = 6 if arm == "left" else 13
        previous = float(self._grippers()[0 if arm == "left" else 1])
        for action in actions:
            opening = float(action[index])
            if previous >= 0.5 and opening < 0.5:
                return True
            previous = opening
        return False

    def _mixed_grasp_scope(self):
        scope = self._mixed_grasp
        goal = self._condition_summary() or {}
        repair = self._memory_repair_scope
        if (
            scope
            and repair
            and self.owner == "system0"
            and self.owner_epoch == repair["owner_epoch"] + 1
            and self._operation_goal() == repair["goal"]
        ):
            # A completed-memory correction changes bindings, not the physical
            # interaction. Rebind that scope; all old action approvals expire.
            scope.update(
                owner_epoch=self.owner_epoch, instance_id=goal.get("instance_id")
            )
        if scope and (
            self.owner != "system0"
            or scope["owner_epoch"] != self.owner_epoch
            or any(
                scope[k] != goal.get(k)
                for k in ("instance_id", "committed_idx", "current_subtask")
            )
        ):
            self._mixed_grasp = None
            scope = None
        return scope

    def repair_semantics(self, *, next_text, completed, advance, **kwargs):
        self._validate_repair_memory(
            next_text=next_text, completed=completed, advance=advance
        )
        scope = self._mixed_grasp_scope()
        if scope and advance is False and next_text == self._operation_goal()[1]:
            self._memory_repair_scope = dict(
                owner_epoch=self.owner_epoch, goal=self._operation_goal()
            )
        try:
            return super().repair_semantics(
                next_text=next_text, completed=completed, advance=advance, **kwargs
            )
        finally:
            self._memory_repair_scope = None

    def _apply_semantic_state(self, *, next_text, completed, advance):
        retarget = (
            not advance and next_text != self._condition_summary()["current_subtask"]
        )
        condition = super()._apply_semantic_state(
            next_text=next_text, completed=completed, advance=advance
        )
        if retarget:
            if self._mixed_grasp is not None:
                self._record_mixed_grasp("cancel_unexecuted_for_goal_repair")
            self._mixed_grasp = None
            self._hybrid_active = False
            self._contact_monitor = "release"
            self._grasp_continuation = None
            self._contact_review_after_prefix = False
            self._active_action_review = None
        return condition

    def _prune_press_preparation(self, scope, press_cues):
        if scope is None or not self._press_arms():
            return scope
        active_press = {row["arm"] for row in press_cues}
        active_press.update(scope.get("press_cue_arms", ()))
        active_press.update(
            arm
            for arm, motion in scope.get("press_motion", {}).items()
            if motion.get("descended") or scope.get("stage_outcome_review")
        )
        preparation = self._press_preparation_arms()
        goals = {
            arm: goal
            for arm, goal in scope["goals"].items()
            if goal == "release"
            or goal == "press"
            and arm in active_press
            or goal == "acquire"
            and (
                arm not in preparation
                or int(self.task.take_action_cnt) > scope["entry_step_id"]
            )
        }
        if goals == scope["goals"]:
            return scope
        self._record_mixed_grasp("press_preparation_bypass")
        if goals:
            scope.update(
                goals=goals,
                arms=sorted(goals),
                press_motion={
                    arm: motion
                    for arm, motion in scope.get("press_motion", {}).items()
                    if arm in active_press
                },
            )
            return scope
        # Reclassification supplies no acquisition/release/actuation fact.
        self._mixed_grasp = None
        self._hybrid_active = False
        self._contact_monitor = "release"
        self._grasp_continuation = None
        self._contact_review_after_prefix = False
        return None

    def _operation_event(self):
        from .release_review import execution_exception

        exception = execution_exception(self)
        if (
            not self.review_gripper_release
            and self.owner == "system0"
            and self._experience
        ):
            last = self._experience[-1]
            status = last.get("controller_status") or {}
            if (
                last.get("source") == "SYSTEM0_POLICY"
                and last.get("after_step_id") == int(self.task.take_action_cnt)
                and (
                    status.get("tracking_ok") is False
                    or status.get("executed") is False
                )
            ):
                return dict(
                    type="SYSTEM0_EXECUTION_EXCEPTION",
                    layer="ACTION",
                    blocking=True,
                    evidence=dict(
                        at_ack=last["after_step_id"], controller_status=deepcopy(status)
                    ),
                )
        if exception:
            return exception
        from .press_continuation import completion_event

        complete = completion_event(self)
        if complete:
            return complete
        from .press_lowpoint import event as low_event

        low = low_event(self)
        if low:
            return low
        if self.owner != "system0":
            return None
        from .press_routine import suppress_nominal_review

        if suppress_nominal_review(self):
            return None
        due = self._observation_due_step
        if due is not None and int(self.task.take_action_cnt) >= due:
            # The selected prefix has ended. Its suffix will be discarded by
            # _fresh_pre_action_event before the next candidate is eligible.
            return None
        scope = self._mixed_grasp_scope()
        approval = self._active_action_review
        if (
            approval is not None
            and approval["source_chunk_serial"] == self._chunk_serial
            and approval["executed_steps"] < approval["requested_steps"]
        ):
            return None
        event = super()._operation_event()
        cue = deepcopy((event or {}).get("evidence") or {})
        actions = list(self.model.pending_actions)[
            : min(32, max(0, int(self.task.step_lim - self.task.take_action_cnt)))
        ]
        if not actions:
            return None
        goal = self._operation_goal()
        self._released_grasp_arms = {
            arm: prior
            for arm, prior in self._released_grasp_arms.items()
            if prior == goal
        }
        press_arms = self._press_arms()
        cue.update(self._acquisition_cues(event))
        # Only a button operation declared in an existing semantic transaction
        # enables descent review. Ordinary grasp and held-object release retain
        # their original cues. FK uses the current valid queue, never physics.
        cue["presses"] = []
        if press_arms and not (scope and scope.get("press_motion")):
            from .press_intent import descent_cues

            trajectory = []
            for action in actions[:3]:
                row = {}
                for arm in press_arms:
                    offset = 0 if arm == "left" else 7
                    transform = (
                        self.native.root_transform
                        @ self.native.fks[arm].matrix(action[offset : offset + 6])
                        @ self.native.offsets[arm]
                    )
                    row[arm] = dict(position=transform[:3, 3].tolist())
                trajectory.append(row)
            cue["presses"] = descent_cues(
                self._eef_summary(), trajectory, press_arms, directions(self)
            )
            for row in cue["presses"]:
                row["key"] = [self._chunk_serial, row["arm"], row["kind"]]
        opening = release_cues(
            actions, self._grippers(), self._acquired_grasp_arms, self._chunk_serial
        )
        opening_arms = {row["arm"] for row in opening}
        cue["presses"] = [
            row for row in cue["presses"] if row["arm"] not in opening_arms
        ]
        cue["releases"] = opening if self.review_gripper_release else []
        release_arms = {row["arm"] for row in cue["releases"]}
        acquiring = {row["arm"] for key in ("trends", "closures") for row in cue[key]}
        scope = self._prune_press_preparation(scope, cue["presses"])
        arms = sorted(
            {
                row["arm"]
                for key in ("trends", "closures", "presses", "releases")
                for row in cue.get(key, [])
                if row.get("arm") in ("left", "right")
            }
        )

        def objective(arm):
            return (
                "release"
                if arm in release_arms
                else "acquire"
                if arm in acquiring
                else "press"
            )

        if scope:
            if (
                scope.get("release_review_deferred")
                and not acquiring
                and not cue["presses"]
                and set(arms) <= set(scope["goals"])
                and set(scope["goals"].values()) == {"release"}
            ):
                return None
            for arm in arms:
                if (
                    arm in release_arms
                    or arm not in scope["goals"]
                    or arm in acquiring
                    and scope["goals"][arm] != "release"
                ):
                    scope["goals"][arm] = objective(arm)
            scope["arms"] = sorted(scope["goals"])
            self._init_press_motion(scope, (row["arm"] for row in cue["presses"]))
            return dict(
                type="INTERACTION_MIX_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=dict(
                    entry_step_id=scope["entry_step_id"],
                    goals=scope["goals"],
                    fresh_candidate=True,
                ),
            )
        if arms:
            goal = self._condition_summary()
            self._mixed_grasp = dict(
                owner_epoch=self.owner_epoch,
                **{
                    k: goal[k]
                    for k in ("instance_id", "committed_idx", "current_subtask")
                },
                entry_step_id=int(self.task.take_action_cnt),
                arms=arms,
                goals={arm: objective(arm) for arm in arms},
            )
            self._init_press_motion(
                self._mixed_grasp, (row["arm"] for row in cue["presses"])
            )
            self._record_mixed_grasp("enter", cue=cue)
            from .release_review import defer_entry

            if defer_entry(self, cue):
                return None
            return dict(
                type="INTERACTION_MIX_REVIEW",
                layer="ACTION",
                blocking=True,
                evidence=cue,
            )
        return None

    def _submission_event(self):
        from .prefix_events import hold

        return hold(self, super()._submission_event())

    def _progress_event(self):
        from .prefix_events import hold

        return hold(self, super()._progress_event())

    def _fresh_pre_action_event(self):
        from .prefix_events import deliver
        from .release_review import defer_completed_prefix, resume_at_event

        defer_completed_prefix(self)
        from .press_routine import deliver_repeat_decline

        event = deliver(self, resume_at_event(self, super()._fresh_pre_action_event()))
        return deliver_repeat_decline(self, event)

    def _before_system0_dispatch(self):
        from .press_continuation import active

        active(self)
        # Ordinary press motion stays on the exact policy candidate. Corrections
        # require the actor's existing structured decision; no automatic EEF.
        return None

    def _append_native_row(self, row):
        for arm, index in (("left", 6), ("right", 13)):
            if float(row["action"][index]) >= 0.5 and arm in self._acquired_grasp_arms:
                self._acquired_grasp_arms.discard(arm)
                self._released_grasp_arms[arm] = self._operation_goal()
        scope = self._mixed_grasp_scope()
        if scope:
            for arm, index in (("left", 6), ("right", 13)):
                if (
                    scope["goals"].get(arm) == "release"
                    and float(row["action"][index]) >= 0.5
                ):
                    scope.setdefault("release_opening_observed", {})[arm] = True
            from .press_intent import update_motion

            measured = self._eef_summary()
            for arm, phase in scope.get("press_motion", {}).items():
                z = coordinate(measured[arm]["position"], arm, directions(self))
                update_motion(phase, z)
        return super()._append_native_row(row)

    def _record_mixed_grasp(self, event, **fields):
        from .combined_session import write_json

        self.mixed_grasp_events.append(
            dict(
                event=event,
                step_id=int(self.task.take_action_cnt),
                scope=deepcopy(self._mixed_grasp),
                **fields,
            )
        )
        write_json(self.output / "mixed_control_events.json", self.mixed_grasp_events)

    def _release_handback_options(self, scope):
        """Mechanical eligibility only; the actor still judges visual outcomes."""
        from .release_review import open_command_complete

        release_arms = {
            arm for arm, goal in scope["goals"].items() if goal == "release"
        }
        openings = self._grippers()
        future_releases = {
            row["arm"]
            for row in release_cues(
                list(self.model.pending_actions)[
                    : min(32, self.task.step_lim - self.task.take_action_cnt)
                ],
                openings,
                release_arms,
                self._chunk_serial,
            )
        }
        options = {}
        for arm in release_arms:
            opening = float(openings[0 if arm == "left" else 1])
            if scope.get("release_opening_observed", {}).get(
                arm
            ) and open_command_complete(self, arm, opening):
                options[arm] = ["released"]
            elif opening < 0.5 and arm not in future_releases:
                options[arm] = ["retained"]
            else:
                options[arm] = []
        return options

    def _validate_interaction_handback(
        self, response, *, semantic=False, validate_action=True
    ):
        scope = self._mixed_grasp_scope()
        if scope is None:
            return None
        evidence = response.get("evidence") or {}
        assessment = response.get("assessment") or {}
        if assessment.get("execution_status") not in ("progressing", "recovered"):
            raise ValueError(
                "An unsuccessful or unresolved interaction cannot end the mixed segment"
            )
        if int(self.task.take_action_cnt) <= scope["entry_step_id"]:
            raise ValueError(
                "New physical execution is required before interaction handback"
            )
        from event_trigger.interaction_intent import press_outcome_arms, reusable_press_receipt
        from .press_intent import receipt_candidates

        press_arms = press_outcome_arms(scope)
        candidates = (
            receipt_candidates(
                self._experience,
                scope["entry_step_id"],
                int(self.task.take_action_cnt),
                directions(self.packet),
            )
            if press_arms
            else {}
        )
        from .press_lowpoint import confirmed

        cached = confirmed(self)
        cached = (
            cached if reusable_press_receipt(scope, cached, response["mode"]) else None
        )
        if press_arms and not cached and not any(candidates.values()):
            raise ValueError(
                "Press handback requires actual descent followed by retreat, plus visual completion evidence"
            )
        actuation = response.get("press_actuation_steps", {})
        if (
            not isinstance(actuation, dict)
            or (not cached and bool(actuation) != bool(press_arms))
            or not set(actuation) <= {"left", "right"}
        ):
            raise ValueError(
                "Press completion requires observed effect ACKs keyed by the actual acting arms, not a prior intent guess"
            )
        actual_steps = {row["after_step_id"] for row in self._experience}
        if any(
            type(step) is not int
            or not scope["entry_step_id"] < step <= int(self.task.take_action_cnt)
            or step not in actual_steps
            for step in actuation.values()
        ):
            raise ValueError(
                "Press actuation must cite an actual ACK inside this interaction, never a candidate or an earlier occurrence"
            )
        if any(step not in candidates[arm] for arm, step in actuation.items()):
            raise ValueError(
                "Each cited acting arm needs actual descent through its effect ACK followed by retreat"
            )
        self._check_evidence(evidence)
        checked = dict(response)
        if (
            semantic
            and validate_action
            and self.packet.get("system0_proposal") is None
            and response["mode"] in ("verify_completion", "complete_subtask")
        ):
            # A queried terminal successor has no next motion candidate. Still
            # validate the full previous outcome/intent assessment, below the
            # actual ACK/press/retreat checks and before semantic commit. Only
            # prospective candidate validation is inapplicable here.
            from event_trigger.policy_agent.robodojo.robodojo_server.gate_assessment import (
                validate_assessment,
            )
            from event_trigger.policy_agent.robodojo.robodojo_server.validation import (
                validate_public_language,
            )

            validate_assessment(response, dict(step_id=int(self.task.take_action_cnt)))
            validate_public_language(response)
            validate_action = False
        if semantic and validate_action:
            checked.update(
                mode="keep_system0",
                proposal_id=self.packet["system0_proposal"]["proposal_id"],
            )
        if validate_action:
            self._validate_mixed(checked)
        if not semantic and response["assessment"]["intent_status"] != "aligned":
            raise ValueError(
                "Handback requires aligned exact continuation; uncertainty stays supervised"
            )
        openings = self._grippers()
        acquire_arms = {
            arm for arm, goal in scope["goals"].items() if goal == "acquire"
        }
        acquired = response.get("acquired_arms", [])
        if (
            bool(acquire_arms) != ("acquired_arms" in response)
            or not isinstance(acquired, list)
            or len(set(acquired)) != len(acquired)
            or not set(acquired) <= acquire_arms
        ):
            raise ValueError(
                "Declare only visually acquired arms from the current acquisition goals"
            )
        if any(float(openings[0 if arm == "left" else 1]) >= 0.5 for arm in acquired):
            raise ValueError("A declared acquisition also requires a closed command")
        release_arms = {
            arm for arm, goal in scope["goals"].items() if goal == "release"
        }
        outcomes = response.get("release_outcomes") or {}
        if set(outcomes) != release_arms:
            raise ValueError(
                "Release handback requires an explicit outcome for each release arm"
            )
        eligible = self._release_handback_options(scope)
        for arm in release_arms:
            if outcomes[arm] not in eligible[arm]:
                raise ValueError(
                    "Release handback requires actual opening to complete the robot command phase, or closed retention with no pending release"
                )
        return acquire_arms, acquired, release_arms, outcomes

    def _close_interaction(self, response, verified):
        acquire_arms, acquired, release_arms, outcomes = verified
        from .press_lowpoint import confirmed

        cached = confirmed(self)
        if (
            (response.get("press_actuation_steps") or cached and cached["retreated"])
            and self._press_profile
            and self._press_profile.get("goal") == self._operation_goal()
        ):
            self._press_profile["outcome_verified"] = True
            self._press_profile["cycles"] = {}
            self._press_action_context = None
        self._acquired_grasp_arms.difference_update(release_arms)
        self._acquired_grasp_arms.update(
            arm for arm in release_arms if outcomes[arm] == "retained"
        )
        for arm in release_arms:
            if outcomes[arm] == "retained":
                self._released_grasp_arms.pop(arm, None)
        self._acquired_grasp_arms.difference_update(acquire_arms)
        self._acquired_grasp_arms.update(acquired)
        for arm in acquired:
            self._released_grasp_arms.pop(arm, None)
        self._record_mixed_grasp(
            "interaction_handback",
            assessment=deepcopy(response["assessment"]),
            release_outcomes=deepcopy(outcomes),
            acquired_arms=list(acquired),
            press_actuation_steps=deepcopy(response.get("press_actuation_steps", {})),
            **({"press_confirmation": deepcopy(cached)} if cached else {}),
            **(
                {
                    key: response["evidence"][key]
                    for key in ("completion_basis", "effect_status")
                }
                if response["mode"] == "accept_policy_transition"
                else {}
            ),
            continuation={
                k: response[k]
                for k in ("mode", "steps", "proposal_id")
                if k in response
            },
        )
        self._mixed_grasp = None
        self._hybrid_active = False
        self._contact_monitor = "release"
        self._grasp_continuation = None
        self._contact_review_after_prefix = False
        self._active_action_review = None

    def _interaction_pending_event(self, rejected_successor_id=None):
        """Local outcome commits do not approve semantic/progress events."""
        pending = self._pending_transition()
        if pending is not None and pending["proposal_id"] != rejected_successor_id:
            self._announced_transition_ids.discard(str(pending["proposal_id"]))
            return self._submission_event()
        prior = self.current_event or {}
        event = next(
            (
                deepcopy(e)
                for e in [prior, *prior.get("additional_events", [])]
                if e.get("layer") == "SUBTASK"
                and e.get("blocking")
                and not (
                    rejected_successor_id is not None
                    and e.get("type") == "SUBTASK_SUBMISSION_REVIEW"
                    and e.get("evidence", {}).get("proposal_id")
                    == rejected_successor_id
                )
            ),
            None,
        )
        if event:
            event.pop("closure_evidence", None)
            event.pop("combined_trigger_reasons", None)
        return event

    def _continue_verified_interaction(self, response, verified):
        """Commit observed outcomes, retain the exact reviewed candidate."""
        self._close_interaction(response, verified)
        rejected = response.get("rejected_successor_id")
        event = self._interaction_pending_event(rejected)
        if rejected is not None:
            # Review the exact pending proposal without accepting or regenerating
            # it. This permission covers this candidate only; other events remain.
            self._announced_transition_ids.add(str(rejected))
            self._record_mixed_grasp(
                "successor_rejected_for_continuation",
                proposal_id=rejected,
                reason=response["reason"],
            )
        if event is not None:
            self._unexecuted_interaction_continuation = dict(
                at_step=int(self.task.take_action_cnt),
                goal=self._operation_goal(),
                mode=response["mode"],
                steps=response.get("steps"),
                remaining=deepcopy(response["assessment"].get("task_progress")),
                reason=response["reason"],
                request_id=response["request_id"],
            )
            self._record_review(
                request_id=response["request_id"],
                decision="interaction_handback",
                reason=response["reason"],
            )
            self._next_event = event
            return dict(
                result=None, packet=self.publish("interaction_handback_pending_event")
            )
        # Scan the SAME current candidate with the newly observed acquisition or
        # release state before execution. A new release window is supervised in
        # this very decision; no zero-action model turn is necessary.
        cue = self._operation_event()
        new_presses = {
            row["arm"] for row in (cue or {}).get("evidence", {}).get("presses", [])
        }
        phases = response.get("press_actions") or {}
        if new_presses and (
            response["mode"] == "keep_system0" or not new_presses <= phases.keys()
        ):
            # The old effect receipt does not classify a newly discovered press.
            # In particular keep_system0 has no next-press phase assessment.
            # Keep the exact candidate unexecuted so whole-stage completion may
            # cancel it, or a fresh mixed decision may explicitly review it.
            self._record_review(
                request_id=response["request_id"],
                decision="interaction_handback",
                reason=response["reason"],
            )
            self._next_event = cue
            return dict(
                result=None, packet=self.publish("interaction_handback_new_press")
            )
        self.current_event = cue or dict(
            type="INTERACTION_HANDBACK", layer="ACTION", blocking=False, evidence={}
        )
        self._next_event = None
        return None

    def _combined_outcome(self, response):
        outcome = response.get("interaction_outcome")
        rejected = response.get("rejected_successor_id")
        if rejected is not None:
            pending = self._pending_transition()
            if (
                outcome is None
                or not pending
                or pending.get("proposal_id") != rejected
                or pending != self.packet.get("pending_transition")
            ):
                raise ValueError(
                    "Continuation rejection must name the exact visible pending successor"
                )
        if outcome is None:
            return None
        if not isinstance(outcome, dict) or set(outcome) - {
            "acquired_arms",
            "release_outcomes",
            "press_actuation_steps",
        }:
            raise ValueError("Expected explicit observed interaction outcome fields")
        if self._mixed_grasp_scope() is None:
            raise ValueError("Combined outcome requires an active interaction")
        checked = dict(response, **outcome)
        verified = self._validate_interaction_handback(
            checked, semantic=True, validate_action=False
        )
        return checked, verified

    def run_approved_policy(self, response):
        if response.get("interaction_outcome") is not None:
            self._validate_mixed(response)
        combined = self._combined_outcome(response)
        if combined:
            blocked = self._continue_verified_interaction(*combined)
            if blocked is not None:
                return blocked
        from .press_transaction import prepare, finish, abort

        transaction = prepare(self, response)
        try:
            reply = super().run_approved_policy(response)
            return finish(self, response, transaction, reply)
        except BaseException:
            abort(self, transaction)
            raise

    def run_mixed_correction(self, response):
        if response.get("interaction_outcome") is not None:
            self._validate_mixed(response)
        combined = self._combined_outcome(response)
        if combined:
            blocked = self._continue_verified_interaction(*combined)
            if blocked is not None:
                return blocked
        from .press_transaction import prepare, finish, abort

        transaction = prepare(self, response)
        try:
            reply = super().run_mixed_correction(response)
            return finish(self, response, transaction, reply)
        except BaseException:
            abort(self, transaction)
            raise

    def start_mixed_takeover(self, response):
        self._validate_mixed(response, takeover=True)
        scope = deepcopy(self._mixed_grasp_scope())
        reply = super().start_mixed_takeover(response)
        if scope:
            self._record_mixed_grasp("exclusive_recovery_started", previous_scope=scope)
        return reply

    def _before_completion_commit(self):
        # The semantic transaction calls this only after validating the exact
        # visible proposal and draining/rechecking provider state. No old action
        # is approved by this combined outcome/completion judgment.
        pending = getattr(self, "_completion_interaction", None)
        if pending is not None:
            response, verified = pending
            self._close_interaction(response, verified)
        cancelled = getattr(self, "_completion_cancel_scope", None)
        if cancelled is not None:
            if (
                self._mixed_grasp_scope() != cancelled
                or int(self.task.take_action_cnt) != cancelled["entry_step_id"]
            ):
                raise ValueError(
                    "Only the unchanged unexecuted interaction can be cancelled by completion"
                )
            # Completion rejects an obsolete proposed interaction. It supplies
            # no new acquisition/release fact and approves no candidate motion.
            self._record_mixed_grasp("cancel_unexecuted_for_completion")
            self._mixed_grasp = None
            self._hybrid_active = False
            self._contact_monitor = "release"
            self._grasp_continuation = None
            self._contact_review_after_prefix = False
            self._active_action_review = None

    def complete_subtask(self, **kwargs):
        scope = self._mixed_grasp_scope()
        if (
            scope
            and int(self.task.take_action_cnt) != scope["entry_step_id"]
            and getattr(self, "_completion_interaction", None) is None
        ):
            raise ValueError(
                "Resolve the executed interaction before requesting a successor"
            )
        self._completion_cancel_scope = (
            deepcopy(scope)
            if scope and int(self.task.take_action_cnt) == scope["entry_step_id"]
            else None
        )
        try:
            return super().complete_subtask(**kwargs)
        finally:
            self._completion_cancel_scope = None

    def run_completed_transition(self, response):
        from .press_policy_trust import MODE, validate

        trusted = response["mode"] == MODE
        verified = (
            validate(self, response)
            if trusted
            else self._validate_interaction_handback(response, semantic=True)
        )
        from .press_lowpoint import confirmed

        cached = confirmed(self)
        if cached and cached["retreated"] and not trusted:
            response = deepcopy(response)
            response["evidence"]["press_confirmation"] = {
                k: deepcopy(cached[k])
                for k in (
                    "identity",
                    "basis",
                    "effect_ack",
                    "arms",
                    "native_success_inferred",
                )
            }
        if (
            not trusted
            and verified is None
            and any(
                key in response
                for key in (
                    "acquired_arms",
                    "release_outcomes",
                    "press_actuation_steps",
                    "assessment",
                )
            )
        ):
            raise ValueError(
                "Interaction outcome fields require an active mixed window"
            )
        state_keys = (
            "_mixed_grasp",
            "_press_profile",
            "_acquired_grasp_arms",
            "_released_grasp_arms",
            "_hybrid_active",
            "_contact_monitor",
            "_grasp_continuation",
            "_contact_review_after_prefix",
            "_active_action_review",
            "mixed_grasp_events",
        )
        saved = {key: deepcopy(getattr(self, key)) for key in state_keys}
        before = (
            int(self.task.take_action_cnt),
            self.owner_epoch,
            self._operation_goal(),
        )
        self._completion_interaction = (
            (response, verified) if verified is not None else None
        )
        self._policy_trust_response = deepcopy(response) if trusted else None
        try:
            if response["mode"] == "complete_subtask":
                return self.complete_subtask(
                    **{
                        key: response.get(key)
                        for key in (
                            "request_id",
                            "reason",
                            "evidence",
                            "completed",
                            "rejected_successor_id",
                        )
                    }
                )
            method = (
                self.accept_transition
                if response["mode"] in ("accept_transition", MODE)
                else self.verify_completion
            )
            return method(
                **{
                    key: response.get(key)
                    for key in (
                        "request_id",
                        "reason",
                        "evidence",
                        "proposal_id",
                        "completed",
                    )
                }
            )
        except BaseException:
            if before == (
                int(self.task.take_action_cnt),
                self.owner_epoch,
                self._operation_goal(),
            ):
                for key, value in saved.items():
                    setattr(self, key, value)
                from .combined_session import write_json

                write_json(
                    self.output / "mixed_control_events.json", self.mixed_grasp_events
                )
            raise
        finally:
            self._completion_interaction = None
            self._policy_trust_response = None

    def run_mixed_keep(self, response):
        from .press_continuation import offered, run

        if offered(self.packet):
            return run(self, response)
        scope = self._mixed_grasp_scope()
        if scope is None:
            if self.packet.get("initial_goal_review"):
                if (
                    int(self.task.take_action_cnt) != 0
                    or (self.current_event or {}).get("type") != "INITIAL_REVIEW"
                    or requires_action_prefix(self.current_event)
                ):
                    raise ValueError(
                        "Initial goal approval is only valid before motion without an action cue"
                    )
                if any(
                    key in response
                    for key in (
                        "assessment",
                        "proposal_id",
                        "steps",
                        "release_outcomes",
                        "acquired_arms",
                    )
                ):
                    raise ValueError(
                        "Initial goal approval does not approve a motion prefix"
                    )
                self._check_evidence(response.get("evidence"))
                self._mixed_response = deepcopy(response)
                try:
                    return self.run_until_event(
                        request_id=response["request_id"], reason=response["reason"]
                    )
                finally:
                    self._mixed_response = None
            return super().run_mixed_keep(response)
        verified = self._validate_interaction_handback(response)
        if type(response.get("steps")) is not int:
            raise ValueError(
                "Interaction handback selects an exact continuation prefix"
            )
        blocked = self._continue_verified_interaction(response, verified)
        if blocked is not None:
            return blocked
        self._mixed_response = deepcopy(response)
        try:
            return self.run_until_event(
                request_id=response["request_id"],
                reason=response["reason"],
                steps=response["steps"],
                proposal_id=response["proposal_id"],
                prediction=self._assessment_prediction(response["assessment"]),
            )
        finally:
            self._mixed_response = None

    def publish(self, reason):
        from .prefix_events import deliver

        if self._next_event:
            self._next_event = deliver(self, self._next_event)
        from .press_continuation import finish_review

        finish_review(self)
        from .press_cycles import finish_segment

        finish_segment(
            self._press_cycles(),
            self._experience,
            int(self.task.take_action_cnt),
            directions(self),
        )
        # Share initial semantic review and an already visible action cue.
        # No command executes and no extra inference is needed to discover it.
        if (
            (self._next_event or {}).get("type") == "INITIAL_REVIEW"
            and getattr(self, "model", None) is not None
            and self.model.pending_actions
        ):
            cue = self._operation_event()
            if cue:
                self._next_event["closure_evidence"] = cue["evidence"]
        packet = super().publish(reason)
        unfinished = getattr(self, "_unexecuted_interaction_continuation", None)
        if unfinished and (
            unfinished["at_step"] != packet["step_id"]
            or unfinished["goal"] != self._operation_goal()
        ):
            self._unexecuted_interaction_continuation = unfinished = None
        if unfinished:
            packet["unexecuted_continuation"] = {
                k: deepcopy(v) for k, v in unfinished.items() if k != "goal"
            }
            packet["unexecuted_continuation"]["status"] = (
                "Selected action was not executed; reconsider the remaining requirement explicitly before completion."
            )
        if self._press_arms() and not packet.get("rollout_finished"):
            from .press_cycles import review

            packet["press_review"] = review(self._press_cycles())
            if directions(self):
                packet["press_review"]["loading_directions"] = deepcopy(
                    directions(self)
                )
            if self._press_profile.get("outcome_verified"):
                for prior in reversed(self.mixed_grasp_events):
                    scope = prior.get("scope") or {}
                    if (
                        prior.get("press_actuation_steps")
                        and scope.get("committed_idx") == self._operation_goal()[0]
                        and scope.get("current_subtask") == self._operation_goal()[1]
                    ):
                        packet["press_review"]["verified_outcome"] = dict(
                            at_step=prior["step_id"],
                            press_actuation_steps=deepcopy(
                                prior["press_actuation_steps"]
                            ),
                        )
                        break
            if self.owner == "gpt":
                from .press_cycles import stroke
                from .press_evidence import compact_stroke

                evidence = compact_stroke(
                    stroke(
                        self._experience,
                        packet["step_id"],
                        self._press_cycles(),
                        directions(self),
                    ),
                    directions(self),
                )
                if evidence:
                    packet["press_review"]["stroke"] = evidence
        self._open_stage_press_review(packet)
        from .press_routine import attach as attach_press_routine

        attach_press_routine(self, packet)
        packet["interaction_control_mode"] = "acquisition_and_stage_press_review"
        self.packet = packet
        self._rewrite_packet(packet)
        scope = self._mixed_grasp_scope()
        if scope and not packet.get("rollout_finished"):
            from event_trigger.interaction_intent import press_outcome_arms

            if press_outcome_arms(scope):
                from .press_intent import receipt_candidates

                candidates = receipt_candidates(
                    self._experience,
                    scope["entry_step_id"],
                    packet["step_id"],
                    directions(self),
                )
                scope["press_retreat_available"] = any(candidates.values())
                from .press_evidence import select_stroke, compact_stroke
                from .press_cycles import stroke

                scope["stroke_evidence"] = compact_stroke(
                    stroke(
                        self._experience,
                        packet["step_id"],
                        self._press_cycles(),
                        directions(self),
                    )
                    or select_stroke(
                        self._experience,
                        scope["entry_step_id"],
                        packet["step_id"],
                        [
                            arm
                            for arm, goal in scope["goals"].items()
                            if goal == "press"
                        ],
                        directions(self),
                    ),
                    directions(self),
                )
            scope["release_handback_options"] = self._release_handback_options(scope)
            packet["mixed_control"] = dict(
                goals=deepcopy(scope["goals"]),
                entry_step_id=scope["entry_step_id"],
                policy_execution_limit=min(
                    32, self._system0_prefix_max_steps(packet["remaining_steps"])
                ),
                correction_execution_limit=min(5, packet["remaining_steps"]),
            )
            if scope.get("press_motion"):
                packet["mixed_control"]["press_motion"] = {
                    arm: {key: phase[key] for key in ("descended", "retreated")}
                    for arm, phase in scope["press_motion"].items()
                }
            if scope.get("stroke_evidence"):
                packet["mixed_control"]["press_stroke"] = deepcopy(
                    scope["stroke_evidence"]
                )
            if scope["release_handback_options"]:
                packet["mixed_control"]["release_handback_options"] = deepcopy(
                    scope["release_handback_options"]
                )
            packet["execution_mode"] = "hybrid"
            packet["allowed_decisions"] = system0_decisions(
                packet.get("supervisor_event"), grasp=scope, step_id=packet["step_id"]
            )
            proposal = packet.get("system0_proposal")
            if proposal:
                proposal["interpretation"] = (
                    "Unexecuted own-robot intent for exact prefix approval or edit/EEF correction. FK does not simulate contact or object outcomes."
                )
            bodies = self._measured_tool_body_geometry()
            if bodies:
                packet["measured_finger_joints_m"] = {
                    a: deepcopy(v["measured_finger_joints_m"])
                    for a, v in bodies["arms"].items()
                    if v.get("measured_finger_joints_m") is not None
                }
            self.packet = packet
            self._rewrite_packet(packet)
        request = self.operation_review_request()
        if request and not packet.get("rollout_finished"):
            packet["operation_review"] = request
        if (
            packet["step_id"] == 0
            and packet.get("owner") == "system0"
            and not scope
            and (packet.get("supervisor_event") or {}).get("type") == "INITIAL_REVIEW"
            and not requires_action_prefix(packet.get("supervisor_event"))
        ):
            packet["initial_goal_review"] = True
            packet["allowed_decisions"] = ["keep_system0", "repair_semantics", "stop"]
        if not packet.get("rollout_finished"):
            if packet.get("task_completion_review") is not None:
                packet["control_phase"] = "TASK_COMPLETION_REVIEW"
                packet["allowed_decisions"] = self._completion_review_decisions()
            elif self.awaiting_successor is not None:
                packet["allowed_decisions"] = self._successor_decisions()
            else:
                decision = self._semantic_candidate_decision()
                if scope and packet["step_id"] == scope["entry_step_id"]:
                    packet["allowed_decisions"].append("complete_subtask")
                eligible = not scope or "keep_system0" in packet["allowed_decisions"]
                returned = (
                    self.owner != "gpt"
                    or not self.require_initial_joint_return
                    or (self._initial_joint_return_status or {}).get("verified") is True
                )
                if scope and eligible and returned:
                    packet["allowed_decisions"].append("complete_subtask")
                if (
                    decision
                    and eligible
                    and (returned or decision == "verify_completion")
                ):
                    packet["allowed_decisions"].append(decision)
            packet["allowed_decisions"] = list(
                dict.fromkeys(packet["allowed_decisions"])
            )
            from .press_policy_trust import MODE, eligible

            if eligible(packet):
                packet["allowed_decisions"].append(MODE)
        from .press_continuation import attach as attach_continuation

        attach_continuation(self, packet)
        from .press_lowpoint import attach as attach_low_point

        attach_low_point(self, packet)
        from .direct_escalation import filter_decisions

        filter_decisions(self, packet)
        from event_trigger.failure_contract import filter_decisions as filter_stopping

        filter_stopping(packet)
        from .press_reference import attach
        from .tool_contact_reference import attach as attach_tool_contact

        attach_tool_contact(packet)
        # Publish passive context once in the canonical packet, so native and
        # actor views carry identical current review evidence.
        attach(packet, self._experience)
        self._route_final_execution(packet)
        self.packet = packet
        self._rewrite_packet(packet)
        return packet


def main():
    """Install mixed execution without the prospective/preview review pipeline."""
    from . import routed_tools as routed, policy_context
    from .camera_tools import CameraEpisodeTools
    from .unified_tools import UnifiedEpisodeTools
    from .action_history import (
        original_history,
        original_packet,
        validate_original_eef_response,
    )
    from .direct_step_limit import limited_session, prepare_context
    from .direct_input import pose_specs

    adapter = routed.adapter
    adapter.HybridDirectSession = limited_session(GraspMixSession)

    class GraspMixTools(routed.RoutedEpisodeTools):
        def _packet(self, reply):
            packet = CameraEpisodeTools._packet(self, reply)
            return self._publish(packet)

        def _publish(self, packet):
            if not packet.get("rollout_finished"):
                history = self.output / "original_policy_history.json"
                adapter.write_json(
                    history,
                    original_history(self.session._policy_history, packet["step_id"]),
                )
                packet = original_packet(packet, history)
                proposal = packet.get("system0_proposal")
                if proposal:
                    # The raw commands are in proposal_path; present own FK once.
                    proposal.pop("actions_qpos", None)
            return super()._publish(packet)

        def act(self, observation_path, response=None, **kwargs):
            if (
                not isinstance(response, dict)
                or response.get("request_id") != self.session.request_id
                or response.get("request_id") in self.session._resolved_request_ids
            ):
                raise adapter.InputError(
                    "Current unresolved response/request_id required"
                )
            before = int(self.session.task.take_action_cnt)
            try:
                if not isinstance(response, dict):
                    raise ValueError("Structured response required")
                from .press_lowpoint import materialize_target

                materialize_target(self.session, response)
                validate_original_eef_response(response)
                if self.phase != "act" or observation_path != str(
                    self.observation_path
                ):
                    raise ValueError("Current observation path required")
                with self.session.bind_operation_review(response):
                    return UnifiedEpisodeTools.act(
                        self, observation_path, response, **kwargs
                    )
            except (ValueError, KeyError, TypeError) as error:
                if (
                    int(self.session.task.take_action_cnt) == before
                    and (response or {}).get("request_id")
                    not in self.session._resolved_request_ids
                ):
                    raise adapter.InputError(str(error)) from error
                raise

    routed.RoutedEpisodeTools = GraspMixTools
    original_prepare = policy_context.prepare
    policy_context.prepare = lambda role, root: prepare_context(
        original_prepare, role, root
    )
    original_specs = adapter.tool_specs
    adapter.tool_specs = lambda *a, **kw: pose_specs(original_specs(*a, **kw))
    routed.main()
