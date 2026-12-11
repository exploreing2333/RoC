"""One completed model turn, then one host operation, in one persistent thread."""

import json
import os
import time
from datetime import datetime, timezone

from ..io import ControllerContractError, DecisionContextRetired, InputError, write_json
from .decision_contract import DecisionTicket, digest, validate_shape
from .evidence_delivery import EvidenceDelivery
from .instruction_delivery import InstructionDelivery
from .interaction_images import InteractionImages
from .network_recovery import (
    is_network_error,
    is_provider_refusal,
    provider_rejection_diagnosis,
    retry_delay,
    terminal_turn,
)
from .working_memory import evidence_access, save_decision


class TokenBudgetExceeded(RuntimeError):
    """A requested episode spending boundary, not a transport failure."""

    def __init__(self, total_tokens, limit):
        self.total_tokens = total_tokens
        self.limit = limit
        super().__init__(f"Episode token budget reached: {total_tokens} >= {limit}")


class DecisionValidationExhausted(RuntimeError):
    """Legacy exception name; zero-action input correction no longer expires by count."""


def _check_budget(policy):
    limit = int(os.environ.get("CODEX_MAX_TOTAL_TOKENS", "0"))
    total = getattr(policy, "_reported_total_tokens", 0)
    if limit and total >= limit:
        raise TokenBudgetExceeded(total, limit)


def _record(policy, event, **values):
    row = dict(
        event=event,
        timestamp=datetime.now(timezone.utc).isoformat(),
        thread_id=policy.thread_id,
        **values,
    )
    with (policy.workspace / "decision_events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _usage(policy, params, rollout):
    from . import run

    usage = dict(params.get("tokenUsage", {}))
    raw = dict(usage.get("total", {}))
    policy._raw_usage_total = raw
    offset = getattr(policy, "_usage_offset", {})
    usage["total"] = {
        key: raw.get(key, 0) + offset.get(key, 0) for key in raw.keys() | offset.keys()
    }
    accounting = getattr(policy, "accounting", None)
    ledger = accounting.refresh() if accounting else None
    if ledger and ledger.get("total", {}).get("totalTokens", 0) > usage["total"].get(
        "totalTokens", 0
    ):
        usage["total"] = ledger["total"]
    limit = int(os.environ.get("CODEX_MAX_TOTAL_TOKENS", "0"))
    write_json(
        policy.workspace.parent / "token_usage.json",
        dict(
            model=run.MODEL,
            effort=run.EFFORT,
            provider=run.PROVIDER,
            usage=usage,
            total_tokens_include_cached_input=True,
            configured_limit=limit,
        ),
    )
    _record(
        policy,
        "token_usage",
        step_id=rollout.tick,
        turn_id=params.get("turnId"),
        total=usage.get("total", {}),
        last=usage.get("last", {}),
    )
    policy._reported_total_tokens = max(
        getattr(policy, "_reported_total_tokens", 0),
        usage.get("total", {}).get("totalTokens", 0),
    )
    _check_budget(policy)


def _reset_delivery_context(policy, generation=None):
    policy._evidence_epoch = max(
        getattr(policy, "_evidence_epoch", 0) + 1, generation or 0
    )
    policy._evidence_delivery = EvidenceDelivery(
        prefix=f"input-c{policy._evidence_epoch}"
    )
    policy._last_attached_images = None
    policy._instruction_delivery = InstructionDelivery()
    policy._interaction_images.reset(preserve_regions=True)
    policy._pending_evidence_receipts = {}
    policy._expected_public_view = None
    policy._active_turn_id = None
    presentation = getattr(policy, "event_presentation", None)
    if presentation is not None:
        presentation.retire()


def _start_decision(policy, params, rollout):
    """A missing start receipt cannot authorize a second inference turn."""
    known = getattr(policy, "_known_turn_ids", set())
    try:
        result = policy.transport.request("turn/start", params, policy.timeout)
    except TimeoutError:
        _record(
            policy,
            "decision_start_receipt_uncertain",
            step_id=rollout.tick,
            physical_actions=0,
            retry_start=False,
        )
        attempts = 0
        while True:
            try:
                state = policy.transport.request(
                    "thread/read",
                    dict(threadId=policy.thread_id, includeTurns=True),
                    min(policy.timeout, 30),
                )
            except (TimeoutError, ConnectionError):
                state = None
            except RuntimeError as error:
                if not is_network_error(str(error)):
                    raise
                state = None
            thread = (state or {}).get("thread", {})
            if thread.get("id") == policy.thread_id:
                fresh = [
                    turn
                    for turn in thread.get("turns", [])
                    if turn.get("id") and turn["id"] not in known
                ]
                if len(fresh) > 1:
                    raise ControllerContractError(
                        "Multiple unbound turns after an uncertain decision start"
                    )
                if fresh:
                    result = dict(turn=fresh[0])
                    _record(
                        policy,
                        "decision_start_receipt_recovered",
                        step_id=rollout.tick,
                        turn_id=fresh[0]["id"],
                        physical_actions=0,
                        retry_start=False,
                    )
                    break
            delay = retry_delay(attempts)
            attempts += 1
            _record(
                policy,
                "decision_waiting_for_start_receipt",
                step_id=rollout.tick,
                physical_actions=0,
                delay_seconds=delay,
                retry_start=False,
            )
            time.sleep(delay)
    except RuntimeError as error:
        if is_provider_refusal(str(error)):
            _hold_provider_refusal(policy, None, rollout, str(error))
            return _start_decision(policy, params, rollout)
        raise
    turn_id = result["turn"]["id"]
    policy._known_turn_ids = known | {turn_id}
    return result


def _hold_provider_refusal(policy, turn_id, rollout, error):
    """Retain this scene and ticket; do not retry a provider-blocked workflow."""
    since = time.time()
    request = rollout.request
    record = dict(
        status="provider_blocked",
        thread_id=policy.thread_id,
        turn_id=turn_id,
        step_id=rollout.tick,
        request_id=request["request_id"],
        observation_path=request.get("observation_path"),
        error=error,
        since_epoch=since,
        physical_actions=0,
        automatic_model_retry=False,
        scene_retained=True,
        resolution="Await provider-confirmed resolution recorded by the operator; no prompt rewriting.",
        diagnosis=provider_rejection_diagnosis(error),
        resolution_requirement_source="local_framework_policy",
        resolution_path=str(policy.workspace / "provider_resolution.json"),
    )
    _record(
        policy,
        "decision_provider_blocked",
        turn_id=turn_id,
        step_id=rollout.tick,
        physical_actions=0,
        automatic_model_retry=False,
        status_path=str(policy.workspace / "provider_blocked.json"),
    )
    while True:
        _check_budget(policy)
        record["updated_epoch"] = time.time()
        write_json(policy.workspace / "provider_blocked.json", record)
        resolution_path = policy.workspace / "provider_resolution.json"
        try:
            resolution = json.loads(resolution_path.read_text())
        except (OSError, ValueError):
            resolution = None
        if (
            isinstance(resolution, dict)
            and all(
                resolution.get(key) == record[key]
                for key in ("thread_id", "turn_id", "step_id", "request_id")
            )
            and resolution.get("resolution") == "provider_confirmed_cleared"
            and all(
                isinstance(resolution.get(key), str) and resolution[key].strip()
                for key in ("provider_reference", "reason")
            )
        ):
            record.update(
                status="provider_resolution_recorded", provider_resolution=resolution
            )
            write_json(policy.workspace / "provider_blocked.json", record)
            _record(
                policy,
                "decision_provider_resolution_recorded",
                turn_id=turn_id,
                step_id=rollout.tick,
                physical_actions=0,
            )
            return
        # Local heartbeat only; no extra model call or simulated robot motion.
        time.sleep(30)


def _await_decision(policy, turn_id, rollout, *, finish_only=False):
    """Only native read/calculation tools run here; no environment service exists."""
    deadline = time.monotonic() + policy.timeout
    final = None
    provider_refusal = None
    network_interrupt = None
    boundary_received = False
    while True:
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Decision event wait expired")
            event = policy.transport.next_message(remaining)
        except TimeoutError:
            # A silent stream does not prove that generation failed. Keep this
            # exact ticket/scene and inspect the same turn before doing anything.
            _record(
                policy,
                "decision_wait_probe",
                turn_id=turn_id,
                step_id=rollout.tick,
                physical_actions=0,
            )
            try:
                state = policy.transport.request(
                    "thread/read",
                    dict(threadId=policy.thread_id, includeTurns=True),
                    min(policy.timeout, 30),
                )
            except (TimeoutError, ConnectionError):
                state = None
            except RuntimeError as error:
                if not is_network_error(str(error)):
                    raise
                state = None
            turn = terminal_turn(state, policy.thread_id, turn_id)
            deadline = time.monotonic() + (
                min(policy.timeout, 30) if network_interrupt else policy.timeout
            )
            if turn is None:
                _record(
                    policy,
                    "decision_network_terminal_pending"
                    if network_interrupt
                    else "decision_waiting_for_model",
                    turn_id=turn_id,
                    step_id=rollout.tick,
                    physical_actions=0,
                )
                continue
            event = dict(
                method="turn/completed",
                params=dict(threadId=policy.thread_id, turn=turn),
            )
        method, params = event.get("method"), event.get("params", {})
        if params.get("threadId") not in (None, policy.thread_id):
            continue
        if method == "thread/tokenUsage/updated":
            _usage(policy, params, rollout)
            continue
        if params.get("turnId") not in (None, turn_id):
            continue
        if method == "item/tool/call":
            from . import decision_tool

            if (
                decision_tool.enabled(policy)
                and params.get("tool") == decision_tool.NAME
            ):
                if finish_only:
                    policy.transport.reply(
                        event["id"],
                        dict(
                            success=False,
                            contentItems=[
                                dict(
                                    type="inputText",
                                    text="This stage/episode is closed. Finish this turn; no action executed.",
                                )
                            ],
                        ),
                    )
                    continue
                _record(
                    policy,
                    "decision_tool_submitted",
                    step_id=rollout.tick,
                    turn_id=turn_id,
                    call_id=params.get("callId"),
                    decision_tool_pending=True,
                )
                return decision_tool.capture(policy, rollout, event)
            if params.get("tool") == "read_evidence":
                from .evidence_tool import respond

                receipt = respond(policy, rollout, event)
                _record(policy, "evidence_tool_result", step_id=rollout.tick, **receipt)
                deadline = time.monotonic() + policy.timeout
                continue
            # No robot dynamic tools are advertised. Never dispatch a stray call.
            policy.transport.reply(
                event["id"],
                dict(
                    success=False,
                    contentItems=[
                        dict(
                            type="inputText",
                            text="No physical service during a decision turn. Finish with the current structured decision.",
                        )
                    ],
                ),
            )
            _record(policy, "rejected_active_turn_service", step_id=rollout.tick)
        elif method in ("item/started", "item/completed"):
            item = params.get("item", {})
            kind = item.get("type")
            if kind == "dynamicToolCall" and method == "item/completed":
                from . import decision_tool

                if decision_tool.enabled(policy) and decision_tool.acknowledge(
                    policy, item
                ):
                    receipt = policy._tool_delivery
                    if not receipt["ending"]:
                        policy._tool_view_commit()
                    policy._tool_delivery = None
                    _record(
                        policy,
                        "decision_tool_result_received",
                        step_id=rollout.tick,
                        turn_id=turn_id,
                        call_id=item["id"],
                        physical_actions=0,
                    )
                    if finish_only and receipt["ending"]:
                        boundary_received = True
                        # The action is durable and the native tool has accepted
                        # the closing result. Stop only this text continuation.
                        _record(
                            policy,
                            "boundary_turn_close_requested",
                            step_id=rollout.tick,
                            turn_id=turn_id,
                            physical_actions=0,
                        )
                        try:
                            policy.transport.request(
                                "turn/interrupt",
                                dict(threadId=policy.thread_id, turnId=turn_id),
                                min(policy.timeout, 10),
                            )
                        except (TimeoutError, ConnectionError, RuntimeError) as error:
                            # Natural completion can win the race. The terminal
                            # event (or the same-turn read probe) is authoritative.
                            _record(
                                policy,
                                "boundary_close_rpc_unconfirmed",
                                step_id=rollout.tick,
                                turn_id=turn_id,
                                error=str(error),
                                physical_actions=0,
                            )
            if kind == "contextCompaction" and method == "item/completed":
                active = policy._active_turn_id
                _reset_delivery_context(policy)
                policy._active_turn_id = active
            if kind == "imageView" and method == "item/completed" and item.get("path"):
                # Nested code-mode image reads may not be forwarded by image().
                # Preserve selected crop intent, but do not claim pixel delivery.
                policy._interaction_images.record_region(item["path"])
            if (
                kind == "dynamicToolCall"
                and method == "item/completed"
                and item.get("tool") == "read_evidence"
            ):
                from .evidence_tool import commit_delivery

                delivered = commit_delivery(policy, item)
                _record(
                    policy,
                    "evidence_delivery_receipt",
                    step_id=rollout.tick,
                    images_verified=delivered,
                    physical_actions=0,
                )
            if kind in (
                "imageView",
                "commandExecution",
                "agentMessage",
                "contextCompaction",
            ):
                # Public artifacts only; private reasoning is never copied.
                with (policy.workspace / "agent_events.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(method=method, **params)) + "\n")
                deadline = time.monotonic() + policy.timeout
            if (
                kind == "agentMessage"
                and method == "item/completed"
                and item.get("phase") in (None, "final_answer")
            ):
                final = item.get("text")
        elif method == "turn/completed":
            turn = params.get("turn", {})
            if turn.get("id") != turn_id:
                continue
            policy._active_turn_id = None
            write_json(policy.workspace / ("turn_" + turn_id + "_completed.json"), turn)
            error = turn.get("error") or provider_refusal
            if provider_refusal is not None or is_provider_refusal(error):
                _hold_provider_refusal(
                    policy, turn_id, rollout, provider_refusal or error
                )
                raise ConnectionError(
                    "Provider-confirmed resolution recorded; resume only the unchanged unexecuted request"
                )
            if (
                finish_only
                and boundary_received
                and turn.get("status") == "interrupted"
                and not error
            ):
                _record(
                    policy,
                    "boundary_turn_closed",
                    step_id=rollout.tick,
                    turn_id=turn_id,
                    native_status="interrupted",
                    physical_actions=0,
                )
                return {}
            if turn.get("status") != "completed":
                error = turn.get("error") or dict(
                    message="Decision turn " + str(turn.get("status"))
                )
                if network_interrupt is not None or is_network_error(error):
                    _record(
                        policy,
                        "decision_network_terminal_confirmed",
                        turn_id=turn_id,
                        step_id=rollout.tick,
                        status=turn.get("status"),
                        physical_actions=0,
                    )
                    raise ConnectionError(json.dumps(error))
                raise RuntimeError(
                    "Decision turn did not complete: " + json.dumps(error)
                )
            if not final:
                for item in turn.get("items", []):
                    if item.get("type") == "agentMessage" and item.get("phase") in (
                        None,
                        "final_answer",
                    ):
                        final = item.get("text")
            _record(
                policy, "decision_turn_completed", turn_id=turn_id, step_id=rollout.tick
            )
            if finish_only:
                if not boundary_received:
                    raise ControllerContractError(
                        "Stage close lacks the native tool result receipt"
                    )
                return {}
            from . import decision_tool

            if decision_tool.enabled(policy):
                raise InputError(
                    "The turn ended before submit_decision. No action executed; submit the current bound event through the decision tool."
                )
            try:
                from .decision_json import decode

                value, normalized = decode(final or "")
                if normalized:
                    _record(
                        policy,
                        "decision_envelope_normalized",
                        step_id=rollout.tick,
                        turn_id=turn_id,
                        repair="one_surplus_closing_brace",
                        fields_unchanged=True,
                        physical_actions=0,
                    )
                return value
            except json.JSONDecodeError as error:
                raise InputError(
                    "Final output must be the current decision JSON; no action executed"
                ) from error
        elif method in ("error", "turn/failed"):
            error = params.get("error", params)
            if is_provider_refusal(error):
                provider_refusal = error
                _record(
                    policy,
                    "decision_provider_refusal_pending_terminal",
                    turn_id=turn_id,
                    step_id=rollout.tick,
                    physical_actions=0,
                )
            elif not params.get("willRetry") and not is_network_error(error):
                raise RuntimeError("Decision protocol error: " + json.dumps(params))
            elif is_network_error(error):
                from .model_transport import diagnosis

                _record(
                    policy,
                    "decision_network_reconnecting",
                    turn_id=turn_id,
                    step_id=rollout.tick,
                    will_retry=params.get("willRetry", False),
                    **diagnosis(error),
                )
                if params.get("willRetry") and network_interrupt is None:
                    # Cancel only the native client's retry loop. The scene and
                    # current ticket remain owned; acknowledgement is not proof
                    # that generation ended, so wait for the terminal receipt.
                    network_interrupt = dict(error=error)
                    _record(
                        policy,
                        "decision_network_interrupt_requested",
                        turn_id=turn_id,
                        step_id=rollout.tick,
                        physical_actions=0,
                    )
                    try:
                        policy.transport.request(
                            "turn/interrupt",
                            dict(threadId=policy.thread_id, turnId=turn_id),
                            min(policy.timeout, 30),
                        )
                    except (TimeoutError, ConnectionError, RuntimeError):
                        _record(
                            policy,
                            "decision_network_interrupt_unconfirmed",
                            turn_id=turn_id,
                            step_id=rollout.tick,
                            physical_actions=0,
                        )
            # Wait for terminal confirmation, never start a parallel turn.
            deadline = time.monotonic() + (
                min(policy.timeout, 30) if network_interrupt else policy.timeout
            )
        elif "id" in event and "method" in event:
            raise RuntimeError("Unexpected capability request: " + str(method))


def run_decision_cycle(policy, rollout):
    from . import run
    from . import decision_tool

    policy._active_turn_id = None
    policy._known_turn_ids = set()
    _record(
        policy, "host_initialize_start", step_id=rollout.tick, active_model_turn=False
    )
    call = dict(rollout.next_call())
    if call.pop("tool") != "robodojo_start":
        raise RuntimeError("A decision cycle starts one fresh episode")
    packet = rollout.start(**call)
    write_json(policy.workspace / "initial_result.json", packet)
    _record(
        policy,
        "host_initialize_completed",
        step_id=rollout.tick,
        active_model_turn=False,
    )
    serial, errors, retries = 0, 0, 0
    correction = None
    rejected_ticket, rejection_count = None, 0

    def reject(ticket, error):
        nonlocal rejected_ticket, rejection_count
        rejection_count = (
            rejection_count + 1 if rejected_ticket == ticket.identity else 1
        )
        rejected_ticket = ticket.identity
        _record(
            policy,
            "decision_validation_rejected",
            step_id=rollout.tick,
            ticket_sha256=ticket.identity,
            rejected_decisions=rejection_count,
            physical_actions=0,
            actor_retry=True,
        )

    policy._instruction_delivery = InstructionDelivery()
    policy._interaction_images = InteractionImages(
        policy.agent_workspace / "context/image_receipts.json"
    )
    access = evidence_access(
        policy.agent_workspace, getattr(rollout.session, "native", None)
    )
    from .stage_context import StageContext

    stage_context = StageContext(
        packet, getattr(rollout.session, "initial_scene", None)
    )
    while rollout.phase != "done":
        _check_budget(policy)
        if (
            decision_tool.enabled(policy)
            and policy._active_turn_id is not None
            and stage_context.boundary(packet, rollout.session)
        ):
            decision_tool.finish_stage(policy, rollout)
        if stage_context.advance(policy, rollout, packet):
            _reset_delivery_context(policy)
            _record(
                policy,
                "committed_stage_context_retired",
                step_id=rollout.tick,
                generation=stage_context.generation,
                physical_actions=0,
                same_thread=True,
            )
        ticket = DecisionTicket(packet, policy.operation_specs)
        schema_path = policy.agent_workspace / "context/decision_schema.json"
        write_json(schema_path, ticket.schema)
        image_key = run.image_delivery_key(packet)
        attach = image_key is not None and image_key != policy._last_attached_images
        input_packet = policy._instruction_delivery.prepare(
            packet, policy.agent_workspace
        )
        input_packet = dict(input_packet, evidence_access=access)
        if stage_context.pending:
            input_packet["stage_working_memory"] = stage_context.pending
        landmarks = policy._interaction_images.prepare(
            packet,
            getattr(rollout.session, "_experience", []),
            current_attached=attach,
            include_landmarks=not bool(input_packet.get("current_frame_review")),
        )
        if landmarks:
            # A transient effect may lie between review boundaries. Add only
            # unseen recorded frames, in this same turn, not a lookup roundtrip.
            input_packet = dict(
                input_packet,
                images=[*(packet.get("images", []) if attach else []), *landmarks],
            )
            if not attach:
                input_packet["image_delivery"] = (
                    "Current RGB is unchanged and already delivered; these attachments are missing historical frames."
                )
        if stage_context.pending or (
            stage_context.first_turn is None and packet.get("step_id", 0) > 0
        ):
            # A sparse first review and a new stage context both need the true reset frame.
            reference = [
                dict(
                    row,
                    role="episode_initial_reference",
                    step_id=stage_context.initial["step_id"],
                )
                for row in stage_context.initial.get("images", [])
                if row.get("camera") == "cam_high"
            ]
            input_packet["images"] = [
                *(input_packet.get("images", []) if attach or landmarks else []),
                *reference,
            ]
            if reference:
                input_packet["initial_reference_note"] = (
                    "Reset RGB shows the original target and poses. Match the current candidate to that reference when the task depends on the opening scene."
                )
            attach = attach or bool(reference)
        parts = run.content_items(
            input_packet,
            images=attach or bool(landmarks),
            max_image_edge=policy.image_max_edge,
            reuse_previous_images=image_key is not None
            and not attach
            and not landmarks,
            delivery=policy._evidence_delivery,
            decision_turn=True,
        )
        # Direct turn input bypasses the dynamic-tool/code-mode image wrapper.
        inputs = [dict(type="text", text=parts[0]["text"])]
        inputs.extend(
            dict(type="image", url=p["imageUrl"], detail="original") for p in parts[1:]
        )
        if correction:
            inputs.append(dict(type="text", text=correction))
        presentation = getattr(policy, "event_presentation", None)
        if presentation is not None:
            inputs = presentation.prepare(
                inputs,
                ticket.schema,
                step_id=rollout.tick,
                request_id=ticket.packet["request_id"],
                generation=getattr(policy, "_evidence_epoch", 0),
            )
        tool_reply = (
            decision_tool.enabled(policy)
            and getattr(policy, "_pending_decision_call", None) is not None
        )
        if policy._active_turn_id is not None and not tool_reply:
            raise RuntimeError("Cannot overlap decision turns")

        def commit_view():
            if presentation is not None:
                presentation.commit()
            policy._evidence_delivery.commit()
            policy._instruction_delivery.commit()
            policy._interaction_images.commit()
            if attach:
                policy._last_attached_images = image_key
            policy._view_epoch = getattr(policy, "_evidence_epoch", 0)

        try:
            parameters = dict(
                threadId=policy.thread_id,
                model=run.MODEL,
                effort=run.EFFORT,
                cwd=str(policy.agent_workspace),
                approvalPolicy="never",
                approvalsReviewer="auto_review",
                permissions="rollout_agent",
                runtimeWorkspaceRoots=[str(policy.agent_workspace)],
                input=inputs,
            )
            if presentation is None:
                parameters["outputSchema"] = ticket.schema
            # The compact view carries every native constraint once. Native
            # validate_shape/DecisionTicket.bind below remain mandatory; an
            # unstructured or invalid final cannot reach physical execution.
            if tool_reply:
                policy._tool_view_commit = commit_view
                decision_tool.reply(policy, inputs)
                result = dict(turn=dict(id=policy._active_turn_id))
            else:
                result = _start_decision(policy, parameters, rollout)
        except DecisionContextRetired as error:
            _reset_delivery_context(policy, error.generation)
            if error.usage:
                _usage(
                    policy, dict(tokenUsage=error.usage, turnId=error.event_id), rollout
                )
            _record(
                policy,
                "decision_context_redelivery",
                step_id=rollout.tick,
                retired_event_id=error.event_id,
                context_generation=error.generation,
                ticket_sha256=ticket.identity,
                physical_actions=0,
            )
            continue
        turn_id = result["turn"]["id"]
        stage_context.started(turn_id)
        stage_context.pending = None
        policy._active_turn_id = turn_id
        if not tool_reply:
            commit_view()
            policy._expected_public_view = None
            policy._last_public_view_proof = dict(channel="turn_start_input")
        _record(
            policy,
            "decision_tool_view_sent" if tool_reply else "decision_turn_started",
            turn_id=turn_id,
            step_id=rollout.tick,
            ticket_sha256=ticket.identity,
            image_channel="item/tool/call.result.inputImage"
            if tool_reply
            else "turn/start.input.image",
            images_attached=len(parts) - 1,
            image_identity=image_key,
            historical_images_attached=len(landmarks),
            schema_path=str(schema_path),
        )
        path = policy.workspace / f"decision_{serial:04d}.json"
        serial += 1
        try:
            output = _await_decision(policy, turn_id, rollout)
            validate_shape(output, ticket.schema)
            decision = output["decision"]
            response = ticket.bind(decision, rollout.request)
        except DecisionContextRetired as error:
            _reset_delivery_context(policy, error.generation)
            if error.usage:
                _usage(
                    policy, dict(tokenUsage=error.usage, turnId=error.event_id), rollout
                )
            write_json(
                path,
                dict(
                    status="context_retired_before_execution",
                    turn_id=turn_id,
                    ticket_sha256=ticket.identity,
                    physical_actions=0,
                ),
            )
            _record(
                policy,
                "decision_context_redelivery",
                step_id=rollout.tick,
                retired_event_id=error.event_id,
                context_generation=error.generation,
                ticket_sha256=ticket.identity,
                physical_actions=0,
            )
            continue
        except ConnectionError as error:
            # Completed failed turn, zero physical dispatch. Same observation/thread.
            if policy._active_turn_id is not None:
                raise RuntimeError(
                    "Model retry requires confirmed terminal turn"
                ) from error
            if decision_tool.enabled(policy) and (
                getattr(policy, "_tool_delivery", None) is not None
                or getattr(policy, "_expected_public_view", None) is not None
            ):
                # The previous physical operation is already durably complete.
                # Redeliver only the current unexecuted view after a proved
                # terminal provider fault; never replay that old tool/operation.
                policy._tool_delivery = None
                _reset_delivery_context(policy)
            retries += 1
            from .model_transport import retry_delay as network_retry_delay

            delay = network_retry_delay(retries)
            write_json(
                path,
                dict(
                    status="inference_retry_pending",
                    turn_id=turn_id,
                    ticket_sha256=ticket.identity,
                    physical_before=rollout.tick,
                    physical_after=rollout.tick,
                    physical_actions=0,
                    attempt=retries,
                    error=str(error),
                    delay_seconds=delay,
                ),
            )
            _record(
                policy,
                "decision_network_cooldown"
                if retries >= 3
                else "decision_network_retry",
                step_id=rollout.tick,
                turn_id=turn_id,
                attempt=retries,
                delay_seconds=delay,
                retry_at_utc=datetime.fromtimestamp(
                    time.time() + delay, timezone.utc
                ).isoformat(),
                burst_attempt_limit=3,
                native_turn_terminal=True,
                physical_actions=0,
            )
            time.sleep(delay)
            correction = "The prior model turn ended before host execution. This observation is unchanged; no host operation executed."
            continue
        except InputError as error:
            errors += 1
            correction = str(error)
            write_json(
                path,
                dict(
                    status="rejected_before_execution",
                    error=correction,
                    turn_id=turn_id,
                    ticket_sha256=ticket.identity,
                    physical_actions=0,
                ),
            )
            reject(ticket, error)
            continue
        if decision_tool.enabled(policy):
            decision_tool.require_dispatch_boundary(policy)
        elif policy._active_turn_id is not None:
            raise RuntimeError(
                "Physical execution requires confirmed completed model turn"
            )
        _check_budget(policy)
        receipt = dict(
            status="dispatching",
            turn_id=turn_id,
            ticket_sha256=ticket.identity,
            physical_before=rollout.tick,
            decision=decision,
            bound_response=response,
            active_model_turn=policy._active_turn_id is not None,
            decision_tool_pending_during_execution=decision_tool.enabled(policy),
        )
        if decision_tool.enabled(policy):
            receipt["decision_tool_call_id"] = policy._pending_decision_call["params"][
                "callId"
            ]
            receipt["public_view_proof"] = getattr(
                policy, "_last_public_view_proof", None
            )
        write_json(
            path, receipt
        )  # Durable intent; uncertain dispatch is never replayed.
        ticket.executed = True
        _record(
            policy,
            "host_operation_start",
            mode=response["mode"],
            step_id=rollout.tick,
            active_model_turn=policy._active_turn_id is not None,
            decision_tool_pending_during_execution=decision_tool.enabled(policy),
        )
        before = rollout.tick
        try:
            packet = rollout.act(
                observation_path=ticket.packet["observation_path"], response=response
            )
        except ControllerContractError as error:
            receipt.update(
                status="host_contract_error",
                error=str(error),
                physical_actions=rollout.tick - before,
            )
            write_json(path, receipt)
            _record(
                policy,
                "host_contract_error",
                step_id=rollout.tick,
                physical_actions=rollout.tick - before,
                actor_retry=False,
            )
            raise
        except InputError as error:
            if rollout.tick != before or ticket.packet["request_id"] in getattr(
                rollout.session, "_resolved_request_ids", set()
            ):
                raise RuntimeError(
                    "InputError after possible execution; refusing replay"
                ) from error
            receipt.update(
                status="rejected_before_execution", error=str(error), physical_actions=0
            )
            write_json(path, receipt)
            errors += 1
            correction = (
                str(error) + " No action executed. Correct only these decision fields."
            )
            packet = rollout.request
            reject(ticket, error)
            continue
        except BaseException as error:
            receipt.update(
                status="uncertain_do_not_replay", error_type=type(error).__name__
            )
            write_json(path, receipt)
            raise
        receipt.update(
            status="completed",
            physical_after=rollout.tick,
            physical_actions=rollout.tick - before,
            result_path=str(policy.workspace / f"result_{serial:04d}.json"),
        )
        write_json(receipt["result_path"], packet)
        write_json(path, receipt)
        _record(
            policy,
            "host_operation_completed",
            mode=response["mode"],
            step_id=rollout.tick,
            active_model_turn=policy._active_turn_id is not None,
            decision_tool_pending_during_execution=decision_tool.enabled(policy),
            rejected_decisions=errors,
        )
        save_decision(policy.agent_workspace, ticket.packet, receipt)
        correction, retries = None, 0
        rejected_ticket, rejection_count = None, 0
    if decision_tool.enabled(policy):
        decision_tool.finish_stage(policy, rollout, done=True)
    _record(policy, "episode_completed", step_id=rollout.tick, active_model_turn=False)
