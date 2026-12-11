from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from event_trigger.launcher.local_channel import LocalChannel, atomic
from event_trigger.launcher.local_actor import bind_actor, submit
from event_trigger.launcher.session_usage import SessionUsage
from event_trigger.launcher.latest import build_plan, load_profile


def payload(images, count):
    return dict(
        threadId="thread",
        input=[dict(type="text", text=json.dumps(dict(images=images)))]
        + [dict(type="image", url="unused-local")] * count,
        outputSchema=dict(type="object"),
    )


@pytest.mark.parametrize(
    "images,count,expected",
    [
        (
            [
                dict(path="a", attachment_index=1),
                dict(path="b", attachment_index=2),
                dict(path="c", attachment_index=3),
            ],
            3,
            3,
        ),
        ([dict(path="a"), dict(path="b"), dict(path="c")], 0, 0),
        ([dict(path="a", attachment_index=1)], 0, 0),
        ([dict(path="historical", attachment_index=1)], 1, 1),
    ],
)
def test_new_images_and_references_require_successful_delivery(
    tmp_path, images, count, expected
):
    channel = LocalChannel(
        tmp_path, SimpleNamespace(tick=63, request=dict(request_id="exact"))
    )
    results = []

    def start():
        try:
            results.append(channel.request("turn/start", payload(images, count), 2))
        except BaseException as error:
            results.append(error)

    worker = threading.Thread(target=start, daemon=True)
    worker.start()
    try:
        for _ in range(100):
            if (tmp_path / "current_event.json").exists() or results:
                break
            time.sleep(0.01)
        assert not results
        event = json.loads((tmp_path / "current_event.json").read_text())
        assert len(event["images"]) == expected
        assert worker.is_alive()
        atomic(event["decision_path"], dict(decision=dict(mode="approve")))
        assert (
            worker.is_alive()
        )  # A prepared decision does not acknowledge image delivery.
        atomic(
            event["delivered_path"],
            dict(event_id=event["event_id"], input_sha256=event["input_sha256"]),
        )
        worker.join(2)
        assert not worker.is_alive()
        assert results[0]["turn"]["id"] == event["event_id"]
        reply = channel.next_message(1)
        assert reply["method"] == "turn/completed"
        assert json.loads(reply["params"]["turn"]["items"][0]["text"]) == dict(
            decision=dict(mode="approve")
        )
        with pytest.raises(RuntimeError, match="No local decision"):
            channel.next_message(1)
    finally:
        atomic(tmp_path / "cancel_requested.json", dict(reason="test cleanup"))
        worker.join(2)


def test_missing_new_descriptor_rejects_without_receipt(tmp_path):
    channel = LocalChannel(
        tmp_path, SimpleNamespace(tick=0, request=dict(request_id="r"))
    )
    with pytest.raises(RuntimeError, match="attachment indexes"):
        channel.request("turn/start", payload([], 1), 1)
    assert not (tmp_path / "current_event.json").exists()


def test_cancel_is_observed_at_local_boundary(tmp_path):
    atomic(tmp_path / "cancel_requested.json", dict(reason="user"))
    channel = LocalChannel(
        tmp_path, SimpleNamespace(tick=10, request=dict(request_id="r"))
    )
    with pytest.raises(KeyboardInterrupt):
        channel.request("turn/start", payload([], 0), 1)
    assert not (tmp_path / "current_event.json").exists()


def test_one_persistent_controller_and_no_duplicate_submission(tmp_path, monkeypatch):
    log = tmp_path / "session.jsonl"
    log.write_text("")
    monkeypatch.setenv("CODEX_THREAD_ID", "agent-one")
    bind_actor(tmp_path, session_log=log)
    bind_actor(tmp_path, session_log=log)
    monkeypatch.setenv("CODEX_THREAD_ID", "agent-two")
    with pytest.raises(ValueError, match="Another persistent agent"):
        bind_actor(tmp_path, session_log=log)
    evidence = tmp_path / "input.json"
    evidence.write_text("{}")
    event = dict(
        event_id="local-0001",
        index=1,
        input_path=str(evidence),
        input_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        decision_path=str(tmp_path / "decision.json"),
        delivered_path=str(tmp_path / "delivered.json"),
    )
    atomic(tmp_path / "current_event.json", event)
    authored = tmp_path / "authored.json"
    atomic(authored, dict(decision=dict(mode="approve")))
    with pytest.raises(ValueError, match="Stale event"):
        submit(tmp_path, "local-0000", authored)
    assert not Path(event["decision_path"]).exists()
    assert submit(tmp_path, event["event_id"], authored) == 1
    with pytest.raises(ValueError, match="already submitted"):
        submit(tmp_path, event["event_id"], authored)


def recovery_event(root, *, submitted=True, delivered=True, retired=False):
    folder = root / "events/local-0003"
    folder.mkdir(parents=True)
    evidence = folder / "input.json"
    evidence.write_text('{"request_id":"exact","candidate_sha256":"current"}')
    fingerprint = hashlib.sha256(evidence.read_bytes()).hexdigest()
    event = dict(
        event_id="local-0003",
        index=3,
        input_sha256=fingerprint,
        input_path=str(evidence),
    )
    atomic(folder / "event.json", event)
    decision = dict(decision=dict(mode="approve", steps=2))
    if submitted:
        atomic(folder / "decision.json", decision)
    if delivered:
        atomic(
            folder / "delivered.json",
            dict(event_id=event["event_id"], input_sha256=fingerprint),
        )
    if retired:
        atomic(
            folder / "retired.json",
            dict(
                event_id=event["event_id"],
                physical_actions=0,
                disposition="not_executed",
            ),
        )
    return folder, decision


def test_resume_wait_only_verifies_receipt_and_waits_beyond_original_index(
    tmp_path, monkeypatch
):
    from event_trigger.launcher import local_actor

    folder, decision = recovery_event(tmp_path)
    before = (folder / "decision.json").read_bytes()
    seen = []
    monkeypatch.setattr(
        local_actor,
        "submit_decision",
        lambda *a, **k: pytest.fail("Recovery resubmitted motion"),
    )
    monkeypatch.setattr(
        local_actor,
        "wait_event",
        lambda root, after: seen.append(after) or {"event": {"index": 4}},
    )
    assert local_actor.resume_wait(tmp_path, "local-0003", decision) == {
        "event": {"index": 4}
    }
    assert seen == [3]
    assert (folder / "decision.json").read_bytes() == before
    receipt = json.loads((tmp_path / "transport_recoveries.jsonl").read_text())
    assert receipt["operation"] == "resume_wait"
    assert receipt["physical_dispatch"] is False
    assert receipt["disposition"] == "submission_recorded_execution_not_inferred"


@pytest.mark.parametrize(
    "submitted,delivered", [(False, False), (True, False), (False, True)]
)
def test_resume_wait_rejects_unconfirmed_receipt_without_writing_decision(
    tmp_path, monkeypatch, submitted, delivered
):
    from event_trigger.launcher import local_actor

    folder, decision = recovery_event(
        tmp_path, submitted=submitted, delivered=delivered
    )
    monkeypatch.setattr(
        local_actor,
        "wait_event",
        lambda *a, **k: pytest.fail("Unconfirmed recovery waited"),
    )
    with pytest.raises(ValueError, match="No confirmed submission receipt"):
        local_actor.resume_wait(tmp_path, "local-0003", decision)
    assert (folder / "decision.json").exists() == submitted
    assert not (tmp_path / "transport_recoveries.jsonl").exists()


def test_resume_wait_rejects_changed_decision_and_does_not_replay(
    tmp_path, monkeypatch
):
    from event_trigger.launcher import local_actor

    folder, decision = recovery_event(tmp_path)
    before = (folder / "decision.json").read_bytes()
    monkeypatch.setattr(
        local_actor,
        "wait_event",
        lambda *a, **k: pytest.fail("Changed recovery waited"),
    )
    with pytest.raises(ValueError, match="differs from recorded submission"):
        local_actor.resume_wait(tmp_path, "local-0003", dict(mode="approve", steps=3))
    assert (folder / "decision.json").read_bytes() == before


def test_resume_wait_accepts_explicit_zero_action_context_retirement(
    tmp_path, monkeypatch
):
    from event_trigger.launcher import local_actor

    folder, decision = recovery_event(
        tmp_path, submitted=False, delivered=False, retired=True
    )
    monkeypatch.setattr(local_actor, "wait_event", lambda root, after: {"after": after})
    assert local_actor.resume_wait(tmp_path, "local-0003", decision) == {"after": 3}
    assert not (folder / "decision.json").exists()
    assert (
        json.loads((tmp_path / "transport_recoveries.jsonl").read_text())["disposition"]
        == "retired_without_execution"
    )


def test_resume_wait_rejects_changed_evidence_without_dispatch(tmp_path, monkeypatch):
    from event_trigger.launcher import local_actor

    folder, decision = recovery_event(tmp_path)
    (folder / "input.json").write_text('{"request_id":"changed"}')
    monkeypatch.setattr(
        local_actor,
        "wait_event",
        lambda *a, **k: pytest.fail("Changed evidence waited"),
    )
    with pytest.raises(ValueError, match="evidence identity changed"):
        local_actor.resume_wait(tmp_path, "local-0003", decision)
    assert not (tmp_path / "transport_recoveries.jsonl").exists()


def test_resume_cli_returns_only_a_later_event_without_resubmitting(
    tmp_path, monkeypatch
):
    folder, decision = recovery_event(tmp_path)
    original = (folder / "decision.json").read_bytes()
    old = json.loads((folder / "event.json").read_text())
    atomic(tmp_path / "current_event.json", old)
    following = tmp_path / "events/local-0004"
    following.mkdir()
    atomic(following / "input.json", dict(request_id="next", images=[]))
    atomic(
        following / "schema.json",
        dict(
            type="object",
            additionalProperties=False,
            required=["decision"],
            properties=dict(
                decision=dict(
                    anyOf=[
                        dict(
                            type="object",
                            additionalProperties=False,
                            properties=dict(mode=dict(type="string", enum=["approve"])),
                            required=["mode"],
                        )
                    ]
                )
            ),
        ),
    )
    next_event = dict(
        event_id="local-0004",
        index=4,
        step_id=2,
        input_path=str(following / "input.json"),
        schema_path=str(following / "schema.json"),
        input_sha256=hashlib.sha256(
            (following / "input.json").read_bytes()
        ).hexdigest(),
        images=[],
        context_generation=0,
    )
    atomic(following / "event.json", next_event)
    publisher = threading.Thread(
        target=lambda: (
            time.sleep(0.05),
            atomic(tmp_path / "current_event.json", next_event),
        )
    )
    log = tmp_path / "session.jsonl"
    log.write_text("")
    monkeypatch.setenv("CODEX_THREAD_ID", "synthetic-resume-actor")
    publisher.start()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "event_trigger.launcher.cli",
                "actor",
                "--run",
                str(tmp_path),
                "--resume-event",
                "local-0003",
                "--resume-decision-json",
                json.dumps(decision),
                "--session-log",
                str(log),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    finally:
        publisher.join(2)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["event"]["index"] == 4
    assert json.loads(result.stdout)["presentation_version"] == "actor_view_v2"
    assert (folder / "decision.json").read_bytes() == original
    assert len(list((tmp_path / "events").glob("*/decision.json"))) == 1
    receipt = json.loads((tmp_path / "transport_recoveries.jsonl").read_text())
    assert receipt["physical_dispatch"] is False
    assert receipt["after_index"] == 3


def usage_row(total, stamp):
    usage = dict(
        input_tokens=total,
        cached_input_tokens=total - 20,
        cache_write_input_tokens=0,
        output_tokens=10,
        reasoning_output_tokens=5,
        total_tokens=total + 10,
    )
    return dict(
        timestamp=stamp,
        type="event_msg",
        payload=dict(
            type="token_count",
            info=dict(total_token_usage=usage, last_token_usage=usage),
        ),
    )


def test_actual_usage_latest_snapshot_not_sum_and_partial_append(tmp_path):
    log = tmp_path / "session.jsonl"
    first, second = usage_row(100, "one"), usage_row(200, "two")
    log.write_text(json.dumps(first) + "\n" + json.dumps(second))
    atomic(tmp_path / "actor_binding.json", dict(session_path=str(log)))
    collector = SessionUsage(tmp_path)
    assert collector.refresh()["total"]["totalTokens"] == 110
    with log.open("a") as stream:
        stream.write("\n")
    assert collector.refresh()["total"]["totalTokens"] == 210
    assert collector.refresh()["total"]["cachedInputTokens"] == 180
    assert SessionUsage(tmp_path).refresh()["total"]["totalTokens"] == 210
    assert len((tmp_path / "token_events.jsonl").read_text().splitlines()) == 2
    report = json.loads((tmp_path / "controller_token_usage.json").read_text())
    assert report["usage"]["total_tokens"] == 210
    assert report["usage"]["reasoning_output_tokens"] == 5


def _simultaneous_usage_reader(root, ready, start):
    collector = SessionUsage(root)
    ready.put(True)
    assert start.wait(10)
    collector.refresh()


def test_separate_process_collectors_do_not_duplicate_actual_generations(tmp_path):
    import multiprocessing

    log = tmp_path / "session.jsonl"
    log.write_text(
        "".join(json.dumps(usage_row(100 + i, str(i))) + "\n" for i in range(20))
    )
    atomic(tmp_path / "actor_binding.json", dict(session_path=str(log)))
    ctx = multiprocessing.get_context("fork")
    ready, start = ctx.Queue(), ctx.Event()
    workers = [
        ctx.Process(target=_simultaneous_usage_reader, args=(tmp_path, ready, start))
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    for _ in workers:
        assert ready.get(timeout=10)
    start.set()
    for worker in workers:
        worker.join(10)
        assert worker.exitcode == 0
    records = [
        json.loads(line)
        for line in (tmp_path / "token_events.jsonl").read_text().splitlines()
    ]
    assert len(records) == 20
    assert len({row["timestamp"] for row in records}) == 20
    assert (
        json.loads((tmp_path / "controller_token_usage.json").read_text())["usage"][
            "total_tokens"
        ]
        == 129
    )


def test_provider_snapshot_includes_compaction_cost_omitted_by_legacy_counter(tmp_path):
    log = tmp_path / "session.jsonl"

    def provider(total, last, identity):
        return dict(
            timestamp=identity,
            type="token_usage_record",
            payload=dict(
                response_id=identity,
                thread_id="actor",
                usage=dict(input_tokens=last - 10, output_tokens=10, total_tokens=last),
                thread_token_usage=dict(
                    input_tokens=total - 20, output_tokens=20, total_tokens=total
                ),
            ),
        )

    rows = [
        provider(110, 110, "normal"),
        usage_row(100, "legacy-normal"),
        provider(200, 90, "automatic-compaction"),
        usage_row(100, "legacy-after-compaction"),
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    atomic(
        tmp_path / "actor_binding.json", dict(thread_id="actor", session_path=str(log))
    )
    assert SessionUsage(tmp_path).refresh()["total"]["totalTokens"] == 200
    assert SessionUsage(tmp_path).refresh()["last"]["totalTokens"] == 90
    report = json.loads((tmp_path / "controller_token_usage.json").read_text())
    assert report["legacy_token_count_usage"]["total_tokens"] == 110
    assert report["measurement"] == (
        "Unique provider response usage across retained same-thread segments; cumulative snapshot fallback"
    )
    records = (tmp_path / "provider_token_events.jsonl").read_text().splitlines()
    assert len(records) == 2
    with log.open("a") as stream:
        stream.write(json.dumps(provider(310, 110, "next-normal")) + "\n")
        stream.write(json.dumps(usage_row(210, "legacy-next")) + "\n")
    assert SessionUsage(tmp_path).refresh()["total"]["totalTokens"] == 310
    assert len((tmp_path / "provider_token_events.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("phase", ["fetch", "submit"])
def test_pending_review_compaction_redelivers_before_any_motion(
    tmp_path, monkeypatch, phase
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from event_trigger.policy_agent.robodojo.io import DecisionContextRetired
    from event_trigger.launcher.local_actor import wait_event, submit_decision

    log = tmp_path / "session.jsonl"
    log.write_text("")
    atomic(
        tmp_path / "actor_binding.json", dict(thread_id="actor", session_path=str(log))
    )
    channel = LocalChannel(
        tmp_path, SimpleNamespace(tick=7, request=dict(request_id="same-candidate"))
    )
    retired = []
    results = []
    fresh = payload([], 0)
    fresh["input"][0]["text"] = json.dumps(
        dict(
            images=[], input_guide="Full authoritative instructions", current_state=[7]
        )
    )
    fresh["outputSchema"] = dict(properties=dict(decision=dict(anyOf=[])))

    def request():
        try:
            channel.request("turn/start", payload([], 0), 10)
        except DecisionContextRetired as error:
            retired.append(error)
        results.append(channel.request("turn/start", fresh, 10))

    worker = threading.Thread(target=request)
    worker.start()
    deadline = time.time() + 5
    while not (tmp_path / "current_event.json").exists() and time.time() < deadline:
        time.sleep(0.01)
    if phase == "submit":
        # Old delivery can already have reached the actor when compaction runs.
        event = json.loads((tmp_path / "current_event.json").read_text())
        assert event["context_generation"] == 0
    log.write_text(
        json.dumps(dict(timestamp="compacted", type="compacted", payload={}))
        + "\n"
        + json.dumps(usage_row(100, "usage"))
        + "\n"
    )
    if phase == "submit":
        assert (
            submit_decision(tmp_path, "local-0000", dict(mode="approve", steps=32)) == 0
        )
    packet = wait_event(tmp_path, after=0 if phase == "submit" else -1)
    assert packet["event"]["event_id"] == "local-0001"
    assert packet["context_generation"] == 1
    assert packet["input"]["input_guide"] == "Full authoritative instructions"
    assert (
        packet["input"]["context_refresh"]["prior_decision_disposition"]
        == "not_executed"
    )
    assert submit_decision(tmp_path, "local-0000", dict(mode="approve", steps=32)) == 0
    assert not (tmp_path / "events/local-0000/decision.json").exists()
    submit_decision(tmp_path, "local-0001", dict(mode="approve", steps=1))
    worker.join(5)
    assert not worker.is_alive()
    assert len(retired) == 1
    assert results[0]["turn"]["id"] == "local-0001"
    assert (tmp_path / "events/local-0000/retired.json").exists()
    assert not (tmp_path / "failure.json").exists()
    assert channel.rollout.tick == 7


def test_native_compaction_marker_is_counted_without_copying_private_history(tmp_path):
    log = tmp_path / "session.jsonl"
    marker = dict(
        timestamp="compacted-once",
        type="compacted",
        payload=dict(message="PRIVATE", replacement_history=["PRIVATE"]),
    )
    log.write_text(json.dumps(usage_row(100, "one")) + "\n" + json.dumps(marker) + "\n")
    atomic(tmp_path / "actor_binding.json", dict(session_path=str(log)))
    collector = SessionUsage(tmp_path)
    assert collector.refresh()["contextCompactionGeneration"] == 1
    assert collector.refresh()["contextCompactionGeneration"] == 1
    assert "PRIVATE" not in (tmp_path / "token_events.jsonl").read_text()
    assert "PRIVATE" not in (tmp_path / "controller_token_usage.json").read_text()


def test_actor_final_without_decision_ends_host_as_infrastructure_error(tmp_path):
    log = tmp_path / "session.jsonl"
    final = dict(
        timestamp="actor-ended",
        type="response_item",
        payload=dict(
            type="message",
            role="assistant",
            phase="final_answer",
            content=[
                dict(type="output_text", text="PUBLIC MESSAGE CONTENT NOT FOR USAGE")
            ],
        ),
    )
    log.write_text(json.dumps(final) + "\n")
    atomic(tmp_path / "actor_binding.json", dict(session_path=str(log)))
    SessionUsage(tmp_path).refresh()
    report = (tmp_path / "controller_token_usage.json").read_text()
    assert json.loads(report)["actor_finished_at"] == "actor-ended"
    assert "PUBLIC MESSAGE CONTENT" not in report
    channel = LocalChannel(
        tmp_path, SimpleNamespace(tick=7, request=dict(request_id="r"))
    )
    with pytest.raises(RuntimeError, match="Controller ended"):
        channel.request("turn/start", payload([], 0), 1)
    assert not (tmp_path / "current_event.json").exists()


def test_presentation_upgrade_records_exact_code_without_rebinding_actor(
    tmp_path, capsys
):
    from event_trigger.launcher.latest import main

    atomic(
        tmp_path / "launch_manifest.json",
        dict(launcher_source=str(tmp_path / "frozen")),
    )
    main(["actor-helper", "--run", str(tmp_path), "--current-helper"])
    script = json.loads(capsys.readouterr().out)["source"]
    receipt = json.loads((tmp_path / "helper_revisions.jsonl").read_text())
    assert Path(receipt["generated_source_path"]).read_text() == script
    assert (
        hashlib.sha256(script.encode()).hexdigest()
        == receipt["generated_source_sha256"]
    )
    assert not (tmp_path / "actor_binding.json").exists()


def test_compaction_retires_received_decision_before_completion(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from event_trigger.policy_agent.robodojo.io import DecisionContextRetired

    channel = LocalChannel(
        tmp_path,
        SimpleNamespace(tick=10, request=dict(request_id="r")),
        usage_provider=lambda: dict(
            total=dict(totalTokens=100), last={}, contextCompactionGeneration=1
        ),
    )
    folder = tmp_path / "event"
    folder.mkdir()
    atomic(folder / "decision.json", dict(decision=dict(mode="approve")))
    channel.pending = folder, dict(event_id="local-1", index=1), dict(threadId="thread")
    with pytest.raises(DecisionContextRetired):
        channel.next_message(1)
    assert channel.pending is None
    assert not channel.messages
    assert json.loads((folder / "retired.json").read_text())["decision_received"]
    assert channel.rollout.tick == 10


def test_default_latest_source_and_external_output(tmp_path):
    from event_trigger.launcher.config import load_config
    from event_trigger.launcher.latest import build_plan as public_plan

    config = load_profile()
    assert load_config() == config
    assert public_plan(load_config(), name="one")["controller"] == "local"
    plan = build_plan(config, name="one")
    from event_trigger.paths import PROJECT_ROOT

    assert Path(plan["framework_root"]) == PROJECT_ROOT
    assert plan["controller"] == "local"
    assert plan["invariants"]["initialization_model_calls"] == 0
    assert not Path(plan["output"]).exists()
    with pytest.raises(ValueError, match="outside both source"):
        build_plan(config, output=PROJECT_ROOT / "runs/should-not-exist")


def test_standard_cli_routes_to_latest_without_legacy_launch():
    from event_trigger.launcher.cli import main

    with patch("event_trigger.launcher.latest.main") as latest:
        main(["plan"])
        latest.assert_called_once_with(["plan"])


def test_packaged_launch_freezes_current_sources_and_uses_standard_host(
    tmp_path, monkeypatch
):
    from event_trigger.launcher import latest

    project, framework, output = (
        tmp_path / "launcher",
        tmp_path / "engine",
        tmp_path / "outputs/episode",
    )
    for folder in (
        project / "src/event_trigger/launcher",
        project / "config/profiles",
        framework / "src/event_trigger",
        framework / "skills/hybrid-policy",
        framework / "licenses",
        framework / "vendor/environment",
    ):
        folder.mkdir(parents=True)
    for name in ("README.md", "AGENTS.md", "pyproject.toml"):
        (project / name).write_text("launcher fixture")
    (project / "config/default.json").write_text("{}")
    (project / "config/profiles/latest.json").write_text("{}")
    (project / "src/event_trigger/launcher/local_host.py").write_text("# packaged host")
    (framework / "src/event_trigger/__init__.py").write_text("# current engine")
    (framework / "src/event_trigger/launcher").mkdir()
    (framework / "src/event_trigger/launcher/local_host.py").write_text(
        "# packaged host"
    )
    (framework / "skills/hybrid-policy/SKILL.md").write_text("current skill")
    (framework / "NOTICE.md").write_text("retain notice")
    (framework / "licenses/upstream.txt").write_text("retain license")
    (framework / "vendor/environment/environment.py").write_text(
        "# bundled runtime fixture"
    )
    deployment = tmp_path / "deployment.json"
    deployment.write_text("{}")
    monkeypatch.setattr(latest, "PROJECT_ROOT", project)
    monkeypatch.setattr(
        latest, "preflight", lambda plan: {"ok": True, "fixture_only": True}
    )
    plan = dict(
        output=str(output),
        framework_root=str(framework),
        deployment_config=str(deployment),
        controller="local",
        python="/python",
        task="fixture",
        seed=1,
        episode_index=0,
    )
    with patch(
        "event_trigger.launcher.latest.subprocess.call", return_value=0
    ) as launch:
        assert latest.run(plan, no_live_video=True) == 0
    command = launch.call_args.args[0]
    assert command[:4] == ["/python", "-u", "-m", "event_trigger.launcher.local_host"]
    assert "--no-live-video" in command
    assert (output / "framework_source/NOTICE.md").read_text() == "retain notice"
    assert (
        output / "framework_source/licenses/upstream.txt"
    ).read_text() == "retain license"
    assert (output / "framework_source/vendor/environment/environment.py").is_file()
    hashes = json.loads((output / "source_snapshot.json").read_text())["files"]
    for relative, digest in hashes.items():
        assert hashlib.sha256((output / relative).read_bytes()).hexdigest() == digest
    assert "codex" not in command
    assert "API" not in json.dumps(command)
    with pytest.raises(FileExistsError):
        latest.freeze(plan)


def test_actor_uses_frozen_channel_before_binding(tmp_path):
    from event_trigger.launcher.latest import main

    frozen = tmp_path / "frozen"
    entry = frozen / "src/event_trigger/launcher/cli.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("")
    atomic(tmp_path / "launch_manifest.json", dict(launcher_source=str(frozen)))
    arguments = ["actor", "--run", str(tmp_path)]
    with patch(
        "event_trigger.launcher.source_tree.subprocess.call", return_value=7
    ) as process:
        with pytest.raises(SystemExit) as stopped:
            main(arguments)
    assert stopped.value.code == 7
    assert process.call_args.args[0][-3:] == arguments
    assert process.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(
        frozen / "src"
    )
    assert not (tmp_path / "actor_binding.json").exists()


def test_atomic_status_supports_concurrent_collector_and_query(tmp_path):
    errors = []
    target = tmp_path / "usage.json"

    def writer(index):
        try:
            for sequence in range(20):
                atomic(target, dict(writer=index, sequence=sequence))
        except Exception as error:
            errors.append(error)

    workers = [threading.Thread(target=writer, args=(index,)) for index in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert not errors
    assert json.loads(target.read_text())["sequence"] == 19
    assert not list(tmp_path.glob(".*.pending"))
