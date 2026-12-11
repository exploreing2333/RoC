"""Native ticket validation, causal delivery and dispatch in one provider turn."""

from collections import deque
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from support import composition
from event_trigger.launcher.event_presentation import EventPresentation
from event_trigger.policy_agent.robodojo.io import ControllerContractError
from event_trigger.policy_agent.robodojo.skill.decision_loop import run_decision_cycle
from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery


def episode(root, fault=None, *, public=False):
    (root / "context").mkdir()
    picture = root / "frame.png"
    Image.new("RGB", (8, 8), "blue").save(picture)
    eef = {
        a: dict(position=[0.0, 0.0, 0.3], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
        for a in ("left", "right")
    }
    packet = dict(
        episode_id="one",
        owner="gpt",
        request_id="r0",
        step_id=0,
        observation_path=str(root / "observation.json"),
        remaining_steps=10,
        system05=dict(
            instance_id="goal-1", current_subtask="Transfer the selected item"
        ),
        current_state=[0.0] * 14,
        current_eef=eef,
        images=[
            dict(camera=c, path=str(picture))
            for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        ],
        allowed_decisions=["eef"],
    )
    target = {a: dict(v, gripper_closed=False) for a, v in eef.items()}
    command = dict(
        mode="eef",
        reason="Approach the selected reachable target.",
        steps=2,
        target=target,
    )

    class Rollout:
        def __init__(self):
            self.tick = 0
            self.phase = "start"
            self.request = deepcopy(packet)
            self.calls = []
            self.result = dict(native_success=False, reason="synthetic_terminal")
            self.session = SimpleNamespace(_resolved_request_ids=set())

        def next_call(self):
            return dict(tool="robodojo_start", task="synthetic")

        def start(self, **kw):
            assert not transport.active
            self.phase = "act"
            return self.request

        def act(self, observation_path, response):
            assert transport.active and transport.waiting
            assert policy._active_turn_id == transport.turn
            assert policy._pending_decision_call is not None
            assert getattr(policy, "_tool_delivery", None) is None
            self.calls.append(deepcopy(response))
            if fault == "uncertain_dispatch":
                self.tick += 1
                raise TimeoutError("ACK receipt lost after possible motion")
            self.tick += response["steps"]
            Image.new("RGB", (8, 8), "red" if self.tick == 2 else "green").save(picture)
            if self.tick == 4:
                self.phase = "done"
                return dict(rollout_finished=True, result=self.result)
            self.request = deepcopy(self.request)
            self.request.update(step_id=self.tick, request_id="r" + str(self.tick))
            return self.request

    class Transport:
        def __init__(self):
            self.active = False
            self.waiting = False
            self.events = deque()
            self.starts = 0
            self.calls = 0
            self.replies = []
            self.fault_used = False
            self.turn = None

        def emit_call(self):
            self.calls += 1
            decision = deepcopy(command)
            request_id = rollout.request["request_id"]
            call_id = "c" + str(self.calls)
            if fault == "bad_bounds" and not self.fault_used:
                decision["steps"] = 6
                self.fault_used = True
            elif fault == "stale" and rollout.tick == 2 and not self.fault_used:
                request_id = "r0"
                self.fault_used = True
            elif fault == "duplicate_call" and self.calls == 2:
                call_id = "c1"
            if fault == "compaction" and rollout.tick == 2 and not self.fault_used:
                self.fault_used = True
                self.events.append(
                    dict(
                        method="item/completed",
                        params=dict(
                            threadId="thread",
                            turnId=self.turn,
                            item=dict(type="contextCompaction"),
                        ),
                    )
                )
            self.waiting = True
            self.call_id = call_id
            self.events.append(
                dict(
                    id=self.calls,
                    method="item/tool/call",
                    params=dict(
                        threadId="thread",
                        turnId=self.turn,
                        callId=call_id,
                        tool="submit_decision",
                        arguments=dict(request_id=request_id, decision=decision),
                    ),
                )
            )

        def request(self, method, params, timeout):
            if method == "turn/interrupt":
                assert params == dict(threadId="thread", turnId=self.turn)
                assert not self.waiting and self.active
                return {}
            assert method == "turn/start" and not self.active
            if fault == "network_after_receipt" and self.starts:
                assert sum(p["type"] == "image" for p in params["input"]) == 3
            self.active = True
            self.starts += 1
            self.turn = "t" + str(self.starts)
            self.emit_call()
            return dict(turn=dict(id=self.turn))

        def reply(self, identifier, result):
            assert self.waiting
            self.waiting = False
            self.replies.append(deepcopy(result))
            text = json.loads(result["contentItems"][0]["text"])
            receipt = dict(
                type="dynamicToolCall",
                id=self.call_id,
                tool="submit_decision",
                status="completed",
                **deepcopy(result),
            )
            if text.get("rollout_finished"):
                self.events.append(
                    dict(
                        method="item/completed",
                        params=dict(threadId="thread", turnId=self.turn, item=receipt),
                    )
                )
                self.events.append(
                    dict(
                        method="turn/completed",
                        params=dict(
                            threadId="thread",
                            turn=dict(id=self.turn, status="completed"),
                        ),
                    )
                )
                return
            if (
                fault == "network_after_dispatch"
                and rollout.tick == 2
                and not self.fault_used
            ):
                self.fault_used = True
                self.events.append(
                    dict(
                        method="turn/completed",
                        params=dict(
                            threadId="thread",
                            turn=dict(
                                id=self.turn,
                                status="failed",
                                error=dict(message="network connection closed"),
                            ),
                        ),
                    )
                )
                return
            if fault == "bad_receipt":
                receipt["contentItems"][0]["text"] = "changed"
            if fault == "network_after_receipt" and not self.fault_used:
                self.fault_used = True
                self.events.append(
                    dict(
                        method="item/completed",
                        params=dict(threadId="thread", turnId=self.turn, item=receipt),
                    )
                )
                self.events.append(
                    dict(
                        method="turn/completed",
                        params=dict(
                            threadId="thread",
                            turn=dict(
                                id=self.turn,
                                status="failed",
                                error=dict(message="network connection closed"),
                            ),
                        ),
                    )
                )
                return
            if public:
                output = [
                    dict(type="input_text", text=c["text"])
                    if c["type"] == "inputText"
                    else dict(type="input_image", image_url=c["imageUrl"])
                    for c in result["contentItems"]
                ]
                kind = "custom_tool_call_output"
                if (
                    fault
                    in ("missing_public_images", "stale_public_text", "reasoning_only")
                    and not self.fault_used
                ):
                    self.fault_used = True
                    if fault == "missing_public_images":
                        output = output[:1]
                    if fault == "stale_public_text":
                        output[0]["text"] = "{}"
                    if fault == "reasoning_only":
                        kind = "reasoning"
                with policy.accounting.archive.open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                type="response_item",
                                timestamp="now",
                                payload=dict(type=kind, output=output),
                            )
                        )
                        + "\n"
                    )
            event = dict(
                method="item/completed",
                params=dict(threadId="thread", turnId=self.turn, item=receipt),
            )
            if fault == "call_before_receipt":
                self.emit_call()
                self.events.append(event)
            else:
                self.events.append(event)
                self.emit_call()

        def next_message(self, timeout):
            value = self.events.popleft()
            if value["method"] == "turn/completed":
                self.active = False
            return value

    rollout = Rollout()
    transport = Transport()
    policy = SimpleNamespace(
        workspace=root,
        agent_workspace=root,
        thread_id="thread",
        transport=transport,
        operation_specs=composition().tool_specs("gpt_only"),
        timeout=5,
        image_max_edge=0,
        _evidence_delivery=EvidenceDelivery(),
        _last_attached_images=None,
        decision_transport="continuous_tool",
        event_presentation=EventPresentation(root / "views", continuous=True),
    )
    if public:
        archive = root / "public.jsonl"
        archive.touch()
        policy.accounting = SimpleNamespace(archive=archive, refresh=lambda: None)
        policy._require_public_tool_delivery = True
    return policy, rollout, transport


@pytest.mark.parametrize(
    "fault", [None, "bad_bounds", "stale", "compaction", "network_after_dispatch"]
)
def test_sequential_native_bound_decisions_preserve_execution_and_recover_only_unexecuted_views(
    tmp_path, monkeypatch, fault
):
    monkeypatch.setattr(
        "event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep", lambda _: None
    )
    policy, rollout, transport = episode(tmp_path, fault)
    run_decision_cycle(policy, rollout)
    assert rollout.tick == 4 and len(rollout.calls) == 2
    assert [r["steps"] for r in rollout.calls] == [2, 2]
    assert [r["request_id"] for r in rollout.calls] == ["r0", "r2"]
    assert transport.starts == (2 if fault == "network_after_dispatch" else 1)
    assert policy._active_turn_id is None and not transport.active
    assert len(transport.replies[-1]["contentItems"]) == 1
    actual = [
        r
        for r in transport.replies
        if not json.loads(r["contentItems"][0]["text"]).get("rollout_finished")
    ]
    assert any(
        sum(c["type"] == "inputImage" for c in r["contentItems"]) == 3 for r in actual
    )
    receipts = [json.loads(p.read_text()) for p in tmp_path.glob("decision_*.json")]
    assert sum(r.get("physical_actions", 0) for r in receipts) == 4
    assert all(
        r.get("decision_tool_pending_during_execution")
        for r in receipts
        if r["status"] == "completed"
    )
    assert (tmp_path / "NOTES.md").read_text().count("<!-- accepted-decision:") == 2


@pytest.mark.parametrize(
    "fault",
    ["uncertain_dispatch", "duplicate_call", "bad_receipt", "call_before_receipt"],
)
def test_uncertain_or_unbound_operations_never_replay(tmp_path, fault):
    policy, rollout, transport = episode(tmp_path, fault)
    with pytest.raises((TimeoutError, ControllerContractError)):
        run_decision_cycle(policy, rollout)
    assert len(rollout.calls) == 1
    assert transport.starts == 1
    assert rollout.tick == (1 if fault == "uncertain_dispatch" else 2)
    if fault == "uncertain_dispatch":
        receipt = json.loads((tmp_path / "decision_0000.json").read_text())
        assert receipt["status"] == "uncertain_do_not_replay"
        assert transport.replies == []


def test_tool_view_preserves_native_schema_and_every_image(tmp_path):
    from test_event_presentation import inputs
    from test_compact_presentation import native_ticket
    from event_trigger.launcher.contract_view import expanded, decode_contract

    data, ticket = native_ticket()
    data["images"] = [dict(camera="cam_high", path="one", attachment_index=1)]
    picture = dict(
        type="image", url="data:image/png;base64,IDENTICAL", detail="original"
    )
    ordinary = EventPresentation(tmp_path / "ordinary")
    continuous = EventPresentation(tmp_path / "continuous", continuous=True)
    a = ordinary.prepare(
        inputs(data, [picture]), ticket.schema, step_id=1, request_id="current"
    )
    b = continuous.prepare(
        inputs(data, [picture]), ticket.schema, step_id=1, request_id="current"
    )
    assert a[1:] == b[1:] == [picture]
    av, bv = json.loads(a[0]["text"]), json.loads(b[0]["text"])
    assert av["input"] == bv["input"]
    assert decode_contract(bv["decision_contract"], bv["types_added"]) == expanded(
        ticket.schema
    )
    assert "submit_decision" in bv["decision_contract"]["submit"]


@pytest.mark.parametrize("terminal_status", ["completed", "interrupted"])
def test_committed_stage_retires_only_after_real_provider_turn_completion(
    tmp_path, terminal_status
):
    from test_stage_context import fixture
    from event_trigger.policy_agent.robodojo.skill.decision_tool import finish_stage

    state, policy, rollout, packet, calls = fixture(tmp_path)
    policy.decision_transport = "continuous_tool"
    policy._active_turn_id = "first-turn"
    policy._pending_decision_call = dict(
        id=7, params=dict(turnId="first-turn", callId="last-call")
    )
    events = deque()
    ordering = []
    request = policy.transport.request

    def reply(identifier, result):
        assert identifier == 7 and policy._active_turn_id == "first-turn"
        assert not state.pending
        ordering.append("reply")
        events.append(
            dict(
                method="item/completed",
                params=dict(
                    threadId=policy.thread_id,
                    turnId="first-turn",
                    item=dict(
                        type="dynamicToolCall",
                        tool="submit_decision",
                        id="last-call",
                        status="completed",
                        **result,
                    ),
                ),
            )
        )
        events.append(
            dict(
                method="turn/completed",
                params=dict(
                    threadId=policy.thread_id,
                    turn=dict(id="first-turn", status=terminal_status),
                ),
            )
        )

    def receive(timeout):
        item = events.popleft()
        if item["method"] == "turn/completed":
            ordering.append("native_terminal")
        return item

    def revert(method, params, timeout):
        if method == "turn/interrupt":
            assert params == dict(threadId=policy.thread_id, turnId="first-turn")
            assert policy._active_turn_id == "first-turn"
            ordering.append("interrupt")
            return {}
        assert policy._active_turn_id is None and not events
        ordering.append("retire")
        return request(method, params, timeout)

    policy.transport = SimpleNamespace(
        reply=reply, next_message=receive, request=revert
    )
    finish_stage(policy, rollout)
    assert state.advance(policy, rollout, packet)
    assert ordering == ["reply", "interrupt", "native_terminal", "retire"]
    assert state.pending["accepted_occurrences"][0]["completed_subtask"] == "Repeat."
    assert policy._usage_offset["totalTokens"] == 320
    assert rollout.tick == 20


def test_continuous_constructor_exposes_only_bound_decision_and_read_only_evidence(
    tmp_path, monkeypatch
):
    from event_trigger.paths import SKILL_ROOT
    from event_trigger.policy_agent.robodojo.skill import run

    monkeypatch.setenv("HYBRID_DECISION_TRANSPORT", "continuous_tool")
    monkeypatch.setattr(run, "SKILL_ROOT", SKILL_ROOT.parent / "unused")
    monkeypatch.setattr(
        run.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout="codex-cli synthetic"),
    )
    calls = []

    class Transport:
        def __init__(self, *a):
            self.process = SimpleNamespace(pid=0)

        def request(self, method, params, timeout):
            calls.append((method, params))
            return (
                dict(
                    model=run.MODEL, reasoningEffort=run.EFFORT, thread=dict(id="same")
                )
                if method == "thread/start"
                else {}
            )

        def notify(self, *a):
            pass

        def close(self):
            pass

    policy = run.CodexPolicy(tmp_path / "agent", "codex", transport_factory=Transport)
    try:
        params = next(p for m, p in calls if m == "thread/start")
        assert [t["name"] for t in params["dynamicTools"]] == [
            "submit_decision",
            "read_evidence",
        ]
        receipt = json.loads((policy.workspace / "worker.json").read_text())
        assert not receipt["completed_turn_before_execution"]
        assert receipt["completed_bound_tool_request_before_execution"]
        assert policy.event_presentation.continuous
    finally:
        policy.close()


@pytest.mark.parametrize(
    "fault", [None, "missing_public_images", "stale_public_text", "reasoning_only"]
)
def test_public_delivery_required_before_next_physical_dispatch(tmp_path, fault):
    policy, rollout, transport = episode(tmp_path, fault, public=True)
    run_decision_cycle(policy, rollout)
    assert rollout.tick == 4 and len(rollout.calls) == 2 and transport.starts == 1
    records = [
        json.loads(p.read_text()) for p in sorted(tmp_path.glob("decision_*.json"))
    ]
    completed = [r for r in records if r["status"] == "completed"]
    assert completed[0]["public_view_proof"]["channel"] == "turn_start_input"
    assert completed[1]["public_view_proof"]["channel"] == "public_tool_output"
    assert len(completed[1]["public_view_proof"]["image_sha256"]) == 3
    rejected = [r for r in records if r["status"] == "rejected_before_execution"]
    assert len(rejected) == int(fault is not None)
    assert all(r["physical_actions"] == 0 for r in rejected)
    assert all("were not forwarded" in r["error"] for r in rejected)


def test_public_proof_cannot_mix_packets_or_count_encoded_text_as_pixels():
    from event_trigger.policy_agent.robodojo.skill.tool_view_proof import _matches, _hash

    view = {
        "input": {"request_id": "current"},
        "decision_contract": {"mode": "approve"},
    }
    image = "data:image/png;base64,exact"
    expected = dict(texts=[view], images=[_hash(image)])
    text = dict(type="input_text", text=json.dumps(view))
    pixel = dict(type="input_image", image_url=image)
    assert _matches([text, pixel], expected)
    assert not _matches([text, dict(type="input_text", text=image)], expected)
    assert not _matches([text, dict(pixel, image_url=image + "wrong")], expected)
    assert not _matches([dict(type="input_text", text="{}"), pixel], expected)
    assert not _matches([text, pixel, pixel], expected)


def test_network_fault_after_tool_receipt_redelivers_unseen_images(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "event_trigger.policy_agent.robodojo.skill.decision_loop.time.sleep", lambda _: None
    )
    policy, rollout, transport = episode(tmp_path, "network_after_receipt", public=True)
    run_decision_cycle(policy, rollout)
    assert transport.starts == 2 and rollout.tick == 4 and len(rollout.calls) == 2
    assert [r["request_id"] for r in rollout.calls] == ["r0", "r2"]
