from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from event_trigger.policy_agent.robodojo.skill.stage_context import StageContext
from event_trigger.policy_agent.robodojo.skill.decision_loop import _usage, TokenBudgetExceeded
from event_trigger.launcher.codex_accounting import CodexAccounting
from test_codex_accounting import provider


def fixture(tmp_path):
    output = tmp_path / "runtime/episode/rollout"
    output.mkdir(parents=True)
    workspace = tmp_path / "audit"
    workspace.mkdir()
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "NOTES.md").write_text(
        "Reusable estimate: local image-right corresponds to positive measured EEF y; uncertain.\n"
        '<!-- accepted-decision:old -->\n```json\n{"obsolete_action":[1,2,3]}\n```\n'
    )
    initial = dict(
        instruction="Repeat the same operation twice.",
        step_id=0,
        request_id="initial",
        system05=dict(
            instance_id="s0_idx0",
            current_subtask="Repeat.",
            approved_completed_subtasks=[],
        ),
        images=[],
        observation_path="initial/observation.json",
    )
    packet = dict(
        initial,
        step_id=20,
        request_id="new",
        system05=dict(
            instance_id="s1_idx1",
            current_subtask="Repeat.",
            approved_completed_subtasks=["Repeat."],
        ),
    )
    commit = dict(
        at_step=20,
        advance=True,
        next_text="Repeat.",
        completed_subtasks=["Repeat."],
        evidence=dict(
            instance_id="s0_idx0",
            entire_subtask_complete=True,
            reason="One observed occurrence is complete; another is pending.",
            requirements=[dict(description="First occurrence.", satisfied=True)],
        ),
    )
    (output / "stage_commits.json").write_text(json.dumps([commit]))
    calls = []

    def request(method, params, timeout):
        calls.append((method, params))
        return dict(
            thread=dict(
                id="same-thread",
                historyMode="paginated",
                turns=[],
                status=dict(type="idle"),
                path="/sessions/same-thread_segment.jsonl",
            )
        )

    policy = SimpleNamespace(
        workspace=workspace,
        agent_workspace=agent,
        thread_id="same-thread",
        timeout=1,
        _active_turn_id=None,
        _raw_usage_total=dict(totalTokens=320, inputTokens=300, outputTokens=20),
        transport=SimpleNamespace(request=request),
    )
    rollout = SimpleNamespace(tick=20, session=SimpleNamespace(output=output))
    state = StageContext(initial)
    state.started("first-turn")
    return state, policy, rollout, packet, calls


def test_only_post_provider_commit_can_retire_same_label_occurrence(tmp_path):
    state, p, r, packet, calls = fixture(tmp_path)
    before = deepcopy(packet)
    assert state.advance(p, r, packet)
    assert packet == before and r.tick == 20
    assert calls == [
        ("thread/revert", dict(threadId="same-thread", beforeTurnId="first-turn"))
    ]
    assert state.pending["accepted_occurrences"][0]["completed_subtask"] == "Repeat."
    assert "uncertain" in state.pending["actor_notes"]
    assert "obsolete_action" not in state.pending["actor_notes"]
    assert p._usage_offset["totalTokens"] == 320 and not p._raw_usage_total
    assert not state.advance(p, r, packet)


@pytest.mark.parametrize(
    "change",
    ["proposal_only", "local_repair", "uncommitted", "active_turn", "bad_receipt"],
)
def test_no_cut_on_uncommitted_stage_or_unconfirmed_turn(tmp_path, change):
    state, p, r, packet, calls = fixture(tmp_path)
    if change == "proposal_only":
        packet["system05"]["instance_id"] = "s0_idx0"
    elif change == "local_repair":
        packet["system05"]["approved_completed_subtasks"] = []
    elif change == "uncommitted":
        (r.session.output / "stage_commits.json").write_text("[]")
    elif change == "active_turn":
        p._active_turn_id = "running"
    else:
        p.transport.request = lambda *a: dict(thread=dict(id="another-thread"))
    if change in ("active_turn", "bad_receipt"):
        with pytest.raises(RuntimeError):
            state.advance(p, r, packet)
    else:
        assert not state.advance(p, r, packet)
    assert not state.pending and r.tick == 20


def test_budget_counter_does_not_restart_after_context_retirement(
    tmp_path, monkeypatch
):
    state, p, r, packet, calls = fixture(tmp_path)
    state.advance(p, r, packet)
    monkeypatch.setenv("CODEX_MAX_TOTAL_TOKENS", "600")
    with pytest.raises(TokenBudgetExceeded):
        _usage(
            p,
            dict(
                tokenUsage=dict(
                    total=dict(totalTokens=310, inputTokens=300, outputTokens=10)
                )
            ),
            r,
        )
    assert p._reported_total_tokens == 630


def test_only_acknowledged_public_carry_forward_is_retained(tmp_path):
    state, p, r, packet, calls = fixture(tmp_path)
    (p.workspace / "decision_0000.json").write_text(
        json.dumps(
            dict(
                status="completed",
                physical_before=17,
                physical_after=20,
                decision=dict(carry_forward="Preserve the staged blue block."),
            )
        )
    )
    (p.workspace / "decision_0001.json").write_text(
        json.dumps(
            dict(
                status="uncertain_do_not_replay",
                decision=dict(carry_forward="Unsupported completion claim."),
            )
        )
    )
    assert state.advance(p, r, packet)
    assert state.pending["carry_forward"]["text"] == "Preserve the staged blue block."
    assert "Unsupported" not in json.dumps(state.pending)


def test_provider_ledger_retains_reset_counters_and_deduplicates_replayed_prefix(
    tmp_path,
):
    sessions = tmp_path / "sessions"
    folder = sessions / "2026/11/04"
    folder.mkdir(parents=True)
    first = folder / "rollout-test-thread.jsonl"
    second = folder / "rollout-test-thread_second.jsonl"
    first.write_text(
        json.dumps(provider("one", 110, 110))
        + "\n"
        + json.dumps(provider("two", 210, 320))
        + "\n"
    )
    root = tmp_path / "run"
    root.mkdir()
    actor = CodexAccounting(root, sessions, "test-thread")
    try:
        assert actor.refresh()["total"]["totalTokens"] == 320
        second.write_text(
            json.dumps(provider("one", 110, 110))
            + "\n"
            + json.dumps(provider("three", 310, 310))
            + "\n"
        )
        actor.follow_segment("/inside-jail/" + second.name)
        assert actor.refresh()["total"]["totalTokens"] == 630
        assert actor.refresh()["total"]["totalTokens"] == 630
    finally:
        actor.close()
    assert (
        json.loads((root / "TOKEN_FINALIZATION.json").read_text())["total_tokens"]
        == 630
    )
    assert len((root / "provider_token_events.jsonl").read_text().splitlines()) == 3


def test_delayed_review_uses_reset_frame_and_preserves_current_goal():
    reset = dict(
        episode_id="ep",
        step_id=0,
        instruction="Match the target",
        images=[dict(camera="cam_high", path="at_reset.png")],
    )
    late = dict(
        episode_id="ep",
        step_id=120,
        images=[dict(camera="cam_high", path="at_grasp.png")],
        system05=dict(committed_idx=1, current_subtask="Pick up the match"),
    )
    state = StageContext(late, reset)
    assert state.initial["images"] == reset["images"] and state.goal == late["system05"]
    with pytest.raises(ValueError):
        StageContext(late)
    with pytest.raises(ValueError):
        StageContext(late, dict(reset, episode_id="previous"))
