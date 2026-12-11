import json

from event_trigger.launcher.codex_accounting import CodexAccounting
from event_trigger.evaluation.control_cost import compare, response_costs


def provider(identity, amount, total):
    usage = dict(
        input_tokens=amount - 2,
        output_tokens=2,
        total_tokens=amount,
        cached_input_tokens=amount - 4,
        reasoning_output_tokens=1,
    )
    cumulative = dict(
        input_tokens=total - 2,
        output_tokens=2,
        total_tokens=total,
        cached_input_tokens=total - 4,
        reasoning_output_tokens=1,
    )
    return dict(
        timestamp="2026-10-28T00:00:00Z",
        type="token_usage_record",
        payload=dict(
            thread_id="test-thread",
            response_id=identity,
            usage=usage,
            thread_token_usage=cumulative,
        ),
    )


def test_last_provider_record_is_retained_before_credentials_are_removed(tmp_path):
    sessions = tmp_path / "credentials/sessions"
    source = sessions / "2026/10/28/rollout-test-thread.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(provider("one", 10, 10)) + "\n")
    root = tmp_path / "run"
    root.mkdir()
    actor = CodexAccounting(root, sessions, "test-thread")
    try:
        actor.refresh()
        actor.refresh()
        tail = json.dumps(provider("two", 20, 30))
        with source.open("a") as f:
            f.write(tail[:20])
        actor.refresh()
        assert len(actor.archive.read_text().splitlines()) == 1
        with source.open("a") as f:
            f.write(tail[20:] + "\n")
    finally:
        actor.close()
    receipt = json.loads((root / "TOKEN_FINALIZATION.json").read_text())
    assert receipt["tokens_finalized"] and receipt["total_tokens"] == 30
    assert len(actor.archive.read_text().splitlines()) == 2


def test_final_response_is_not_counted_as_wait_and_cumulative_usage_is_not_summed(
    tmp_path,
):
    path = tmp_path / "session.jsonl"
    rows = [
        dict(
            type="response_item",
            payload=dict(type="function_call", name="functions.wait"),
        ),
        provider("one", 10, 10),
        provider("two", 20, 30),
        provider("two", 20, 30),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    value = response_costs(path)
    assert value["total_tokens"] == 30 and value["provider_responses"] == 2
    assert value["groups"]["wait_only"]["total_tokens"] == 10
    assert value["groups"]["no_tool"]["total_tokens"] == 20


def test_one_third_target_needs_final_actual_usage_and_native_success(tmp_path):
    current, baseline = tmp_path / "current", tmp_path / "baseline"
    for root, total, success in [(current, 30, True), (baseline, 90, True)]:
        root.mkdir()
        (root / "result.json").write_text(
            json.dumps(dict(native_success=success, reason="native_terminal"))
        )
        (root / "controller_token_usage.json").write_text(
            json.dumps(dict(usage=dict(total_tokens=total)))
        )
        (root / "TOKEN_FINALIZATION.json").write_text(
            json.dumps(dict(tokens_finalized=True))
        )
    assert compare(current, baseline)["acceptance_passed"]
    (current / "result.json").write_text(
        json.dumps(dict(native_success=False, reason="native_terminal"))
    )
    assert not compare(current, baseline)["acceptance_passed"]
    (current / "TOKEN_FINALIZATION.json").write_text(
        json.dumps(dict(tokens_finalized=False))
    )
    assert not compare(current, baseline)["cost_target_met"]


def test_codex_decision_final_is_not_episode_usage_finalization(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "launch_manifest.json").write_text(json.dumps(dict(controller="codex")))
    (root / "result.json").write_text(
        json.dumps(dict(native_success=True, reason="native_terminal"))
    )
    (root / "controller_token_usage.json").write_text(
        json.dumps(
            dict(usage=dict(total_tokens=30), actor_finished_at="2026-10-28T00:00:00Z")
        )
    )
    from event_trigger.evaluation.control_cost import attempt

    assert attempt(root)["completed"]
    assert not attempt(root)["finalized"]
    (root / "TOKEN_FINALIZATION.json").write_text(
        json.dumps(dict(tokens_finalized=True))
    )
    assert attempt(root)["finalized"]
