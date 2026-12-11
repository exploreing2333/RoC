"""Full frozen launcher -> local host -> decision -> ACK -> result, without models."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import pytest

from event_trigger.paths import PROJECT_ROOT
from event_trigger.launcher.local_actor import submit_decision, wait_event


@pytest.mark.parametrize("decision_mode", ["delegated_batch"])
@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "recover_unsubmitted",
        "schema_correction",
        "schema_repeated",
        "context_retirement",
        "lost_next_delivery",
    ],
)
def test_background_delegated_startup_checks_real_pages_and_executes_two_exact_prefixes(
    tmp_path, monkeypatch, decision_mode, case
):
    recover_unsubmitted = case == "recover_unsubmitted"
    provider = tmp_path / "synthetic_provider.py"
    provider.write_text("""
import importlib.util
from event_trigger.paths import PROJECT_ROOT
spec=importlib.util.spec_from_file_location('synthetic_support', PROJECT_ROOT/'tests/support.py')
support=importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)
def model(arguments):
    return support.System0Double()
def environment(root, output, seed, task_name, **options):
    value=support.EnvironmentDouble()
    value.task.step_lim=4
    value.setup=lambda:None
    value.close=lambda:None
    return value
""")
    if decision_mode == "delegated_batch":
        provider.write_text(provider.read_text().replace("step_lim=4", "step_lim=8"))
    resources = tmp_path / "model-resources"
    resources.mkdir()
    (resources / "checkpoint.stub").write_text("explicit synthetic interface fixture")
    (resources / "progress.stub").write_text("explicit synthetic interface fixture")
    config = dict(
        python_paths=[str(tmp_path)],
        system0=dict(
            factory="synthetic_provider:model",
            options=dict(
                run_dir=str(resources),
                checkpoint_path=str(resources / "checkpoint.stub"),
                progress_run_config=str(resources / "progress.stub"),
                progress_stride=1,
            ),
        ),
        system05=dict(
            factory="event_trigger.bindings:attached_system05",
            options={},
            language_generation="etg_first",
        ),
        environment=dict(
            factory="synthetic_provider:environment", root=str(tmp_path), options={}
        ),
        agent=dict(
            model="gpt-6.1-sol",
            effort="xhigh",
            max_total_tokens=79000000,
            decision_mode="single" if decision_mode == "single" else "delegated_v2",
            delegation=dict(max_reviews_per_worker=2),
            context_window=dict(mode="full_history", required=False),
        ),
    )
    config_path = tmp_path / "providers.json"
    config_path.write_text(json.dumps(config))
    run = tmp_path / "fresh-run"
    import event_trigger

    source = str(Path(event_trigger.__file__).parent.parent)
    command = [
        sys.executable,
        "-m",
        "event_trigger.launcher.cli",
        "infer",
        "--config",
        str(config_path),
        "--output",
        str(run),
        "--task",
        "synthetic_transfer",
        "--seed",
        "100016",
        "--episode-index",
        "16",
        "--controller",
        "local",
        "--no-live-video",
        "--decision-mode",
        "delegated_v2",
    ]
    with (tmp_path / "host.log").open("w") as log:
        process = subprocess.Popen(
            command, env=dict(os.environ, PYTHONPATH=source), stdout=log, stderr=log
        )
        pump = None
        try:
            deadline = time.monotonic() + 90
            while not (run / "current_event.json").exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise AssertionError((tmp_path / "host.log").read_text()[-6000:])
                time.sleep(0.05)
            event = json.loads((run / "current_event.json").read_text())
            assert event["step_id"] == 0
            assert json.loads((run / "preflight.json").read_text())["ok"]
            assert (run / "framework_source/licenses/policy-agent-MIT.txt").is_file()
            assert not (run / "framework_source/vendor").exists()
            # A campaign runs the frozen launcher, which must itself pass the
            # sealed-package preflight before creating a second episode freeze.
            frozen = run / "framework_source"
            checked = subprocess.run(
                [sys.executable, "-m", "event_trigger.launcher.cli", "doctor"],
                env=dict(os.environ, PYTHONPATH=str(frozen / "src")),
                cwd=frozen,
                capture_output=True,
                text=True,
                timeout=40,
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
            assert json.loads(checked.stdout)["ok"]
            packet = wait_event(run)
            from event_trigger.launcher.presentation import present

            if decision_mode != "single":
                from event_trigger.launcher import delegation

                codex_home = tmp_path / "codex-fixture"
                logs = codex_home / "sessions/2026/10/24"
                logs.mkdir(parents=True)
                monkeypatch.setenv("CODEX_HOME", str(codex_home))
                for identity in ("coordinator-fixture", "worker-fixture"):
                    usage = dict(input_tokens=100, output_tokens=5, total_tokens=105)
                    (logs / ("rollout-" + identity + ".jsonl")).write_text(
                        json.dumps(
                            dict(
                                type="token_usage_record",
                                timestamp="2026-10-24T00:00:00Z",
                                payload=dict(
                                    thread_id=identity,
                                    response_id=identity + "-response",
                                    usage=usage,
                                    thread_token_usage=usage,
                                ),
                            )
                        )
                        + "\n"
                    )
                monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                router_command = [
                    sys.executable,
                    "-m",
                    "event_trigger.launcher.cli",
                    "delegate",
                    "--action",
                    "router-next",
                    "--run",
                    str(run),
                ]
                router_env = dict(os.environ, PYTHONPATH=str(frozen / "src"))
                if case == "normal":
                    first_metadata = subprocess.run(
                        router_command,
                        env=router_env,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=30,
                    )
                    routed = json.loads(first_metadata.stdout)
                    assert routed["routing_sequence"] == 0
                    router_pid = json.loads(
                        (run / "delegation/router/process.json").read_text()
                    )["pid"]
                else:
                    routed = delegation.step(run)
                assert "input" not in routed and "view_images" not in routed
                monkeypatch.setenv("CODEX_THREAD_ID", "worker-fixture")
                compact = delegation.view(run, routed["worker_id"], event["event_id"])
                assert len(compact["view_images"]) == 3
                assert compact["worker_binding"]["thread_id"] == "worker-fixture"
                import base64
                from event_trigger.launcher import bounded_delivery as wire

                def actual_public_delivery(view, drop_last_image=False):
                    identifier = view["event"]["event_id"]
                    wire.prepare(run, identifier, view)
                    packets = json.loads(
                        (
                            run / "delegation/events" / identifier / "transport.json"
                        ).read_text()
                    )["packets"]
                    completed = json.loads(
                        (
                            run / "delegation/events" / identifier / "transport.json"
                        ).read_text()
                    )["complete_packet"]
                    blocks = [
                        dict(
                            type="input_text",
                            text=json.dumps(
                                completed, ensure_ascii=False, separators=(",", ":")
                            ),
                        )
                    ]
                    blocks += [
                        dict(
                            type="input_image",
                            image_url="data:image/png;base64,"
                            + base64.b64encode(
                                Path(image["path"]).read_bytes()
                            ).decode(),
                        )
                        for image in view["view_images"]
                    ]
                    if drop_last_image:
                        blocks.pop()  # A real incomplete public image receipt, not an actor claim.
                    with (logs / "rollout-worker-fixture.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                dict(
                                    timestamp=datetime.now(timezone.utc).isoformat(),
                                    payload=dict(
                                        type="custom_tool_call_output",
                                        call_id=identifier,
                                        output=blocks,
                                    ),
                                )
                            )
                            + "\n"
                        )

                actual_public_delivery(compact)

            else:
                compact = present(run, packet)
            assert compact["presentation_version"] == "actor_view_v2"
            assert "decision_contract" in compact and "decision_schema" not in compact
            schema = json.loads(Path(event["schema_path"]).read_text())
            branches = schema["properties"]["decision"]["anyOf"]
            branches = [
                schema["$defs"][b["$ref"].split("/")[-1]] if "$ref" in b else b
                for b in branches
            ]
            branch = next(
                b for b in branches if b["properties"]["mode"]["enum"] == ["approve"]
            )
            decision = dict(
                mode="approve",
                steps=4,
                reason="Synthetic startup contract check",
                assessment=dict(
                    task_progress=dict(
                        verified_completed=[],
                        currently_attempting="Synthetic approach",
                        remaining=["Observe"],
                    ),
                    current_subgoal="Synthetic approach",
                    execution_status="not_started",
                    execution_evidence="No actual ACK before this decision",
                    expected_next_intent="Execute the published bounded robot prefix",
                    predicted_next_intent="The candidate keeps both arms within its exact four commands",
                    intent_status="aligned",
                    intent_evidence="Synthetic candidate is valid for this explicit fixture",
                ),
            )
            if "final_policy_stage" in branch["properties"]:
                decision["final_policy_stage"] = False
            if "press_arms" in branch["properties"]:
                decision["press_arms"] = []
            if decision_mode != "single":
                delegation.decide(
                    run,
                    routed["worker_id"],
                    event["event_id"],
                    decision,
                    compact["view_sha256"],
                )
                assert not Path(
                    event["decision_path"]
                ).exists()  # Worker staging grants no execution.
                if decision_mode == "delegated_batch":
                    pump_command = [
                        sys.executable,
                        "-m",
                        "event_trigger.launcher.cli",
                        "delegate",
                        "--action",
                        "launch-pump",
                        "--run",
                        str(run),
                        "--worker",
                        routed["worker_id"],
                        "--event",
                        event["event_id"],
                    ]
                    if case != "normal":
                        launched = subprocess.run(
                            pump_command,
                            env=dict(
                                os.environ,
                                CODEX_THREAD_ID="coordinator-fixture",
                                PYTHONPATH=str(frozen / "src"),
                            ),
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=20,
                        )
                        assert json.loads(launched.stdout)["wait_for_worker_final"]
                    signal = delegation.await_next(
                        run, routed["worker_id"], event["event_id"]
                    )
                    assert (
                        not signal["window_done"]
                        and signal["next_event_id"] != event["event_id"]
                    )
                    next_event_id = signal["next_event_id"]
                    if case == "lost_next_delivery":
                        # The submitted prefix already has four native ACKs;
                        # the worker ends before the fresh view is prepared.
                        actual_notes = (run / "episode/agent/NOTES.md").read_bytes()
                        with (logs / "rollout-worker-fixture.jsonl").open(
                            "a"
                        ) as stream:
                            stream.write(
                                json.dumps(
                                    dict(
                                        timestamp=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        type="response_item",
                                        payload=dict(
                                            type="message",
                                            role="assistant",
                                            phase="final_answer",
                                            content=[
                                                dict(
                                                    type="output_text",
                                                    text='{"status":"needs_evidence_recovery"}',
                                                )
                                            ],
                                        ),
                                    )
                                )
                                + "\n"
                            )
                        monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                        interrupted = delegation.collect_pump(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert (
                            interrupted["evidence_recovery"]["kind"]
                            == "fresh_view_unprepared"
                        )
                        assert not (
                            run / "delegation/events" / next_event_id / "prepared.json"
                        ).exists()
                        restored = delegation.recover_evidence(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert (
                            restored["same_conversation"]
                            and not restored["physical_dispatch"]
                        )
                        assert (
                            json.loads((run / "current_event.json").read_text())[
                                "step_id"
                            ]
                            == 4
                        )
                        assert (
                            run / "episode/agent/NOTES.md"
                        ).read_bytes() == actual_notes
                        subprocess.run(
                            pump_command,
                            capture_output=True,
                            text=True,
                            env=dict(
                                os.environ,
                                CODEX_THREAD_ID="coordinator-fixture",
                                PYTHONPATH=str(frozen / "src"),
                            ),
                            check=True,
                            timeout=20,
                        )
                        monkeypatch.setenv("CODEX_THREAD_ID", "worker-fixture")
                    follow = delegation.view(run, routed["worker_id"], next_event_id)
                    actual_public_delivery(follow, drop_last_image=recover_unsubmitted)
                    next_schema = json.loads(
                        (run / "events" / next_event_id / "schema.json").read_text()
                    )
                    next_branches = [
                        next_schema["$defs"][b["$ref"].split("/")[-1]]
                        if "$ref" in b
                        else b
                        for b in next_schema["properties"]["decision"]["anyOf"]
                    ]
                    next_branch = next(
                        b
                        for b in next_branches
                        if b["properties"]["mode"]["enum"] == ["approve"]
                        and "interaction_outcome" not in b["required"]
                    )
                    # A new exact ticket can expose different fields: no old
                    # declaration/approval is carried into the next decision.
                    next_decision = {
                        k: v
                        for k, v in decision.items()
                        if k in next_branch["properties"]
                    }
                    next_decision.update(
                        reason="Synthetic continuation on the freshly replanned candidate",
                        assessment=dict(
                            decision["assessment"],
                            execution_status="uncertain",
                            execution_evidence="Four actual synthetic ACKs were observed; no object outcome is asserted",
                        ),
                    )
                    if case == "context_retirement":
                        # The old delivered view is retired before any judgment.
                        # Its worker final then arrives after the new assignment,
                        # exactly the real post-compaction race.
                        prior_event = next_event_id
                        native_input = Path(
                            run / "events" / prior_event / "input.json"
                        ).read_bytes()
                        actual_notes = (run / "episode/agent/NOTES.md").read_bytes()
                        (run / "context_refresh_requested.json").write_text(
                            json.dumps({"context_generation": 1})
                        )
                        deadline = time.monotonic() + 15
                        while True:
                            fresh = json.loads((run / "current_event.json").read_text())
                            assigned = (
                                run
                                / "delegation/events"
                                / fresh["event_id"]
                                / "assignment.json"
                            )
                            if fresh["event_id"] != prior_event and assigned.exists():
                                break
                            assert process.poll() is None, (
                                tmp_path / "host.log"
                            ).read_text()[-3000:]
                            assert time.monotonic() < deadline
                            time.sleep(0.05)
                        assert (
                            fresh["step_id"] == 4 and fresh["context_generation"] == 1
                        )
                        retired = json.loads(
                            (run / "events" / prior_event / "retired.json").read_text()
                        )
                        assert (
                            retired["physical_actions"] == 0
                            and retired["decision_received"] is False
                        )
                        with (logs / "rollout-worker-fixture.jsonl").open(
                            "a"
                        ) as stream:
                            stream.write(
                                json.dumps(
                                    dict(
                                        timestamp=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        type="response_item",
                                        payload=dict(
                                            type="message",
                                            role="assistant",
                                            phase="final_answer",
                                            content=[
                                                dict(
                                                    type="output_text",
                                                    text='{"status":"window_done"}',
                                                )
                                            ],
                                        ),
                                    )
                                )
                                + "\n"
                            )
                        monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                        pending_context = delegation.collect_pump(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert (
                            pending_context["evidence_recovery"]["kind"]
                            == "context_retired_unprepared"
                        )
                        assert not (
                            run
                            / "delegation/events"
                            / fresh["event_id"]
                            / "prepared.json"
                        ).exists()
                        restored = delegation.recover_evidence(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert (
                            restored["same_conversation"]
                            and not restored["physical_dispatch"]
                        )
                        assert (
                            run / "episode/agent/NOTES.md"
                        ).read_bytes() == actual_notes
                        assert (
                            Path(
                                run / "events" / prior_event / "input.json"
                            ).read_bytes()
                            == native_input
                        )
                        # Resume only its existing pump; do not create a worker,
                        # change scene or reuse the retired approval.
                        subprocess.run(
                            pump_command,
                            capture_output=True,
                            text=True,
                            env=dict(
                                os.environ,
                                CODEX_THREAD_ID="coordinator-fixture",
                                PYTHONPATH=str(frozen / "src"),
                            ),
                            check=True,
                            timeout=20,
                        )
                        monkeypatch.setenv("CODEX_THREAD_ID", "worker-fixture")
                        next_event_id = fresh["event_id"]
                        follow = delegation.view(
                            run, routed["worker_id"], next_event_id
                        )
                        assert follow["input"]["step_id"] == 4
                        assert follow["worker_binding"]["thread_id"] == "worker-fixture"
                        actual_public_delivery(follow)
                    if case in ("schema_correction", "schema_repeated"):
                        actual_notes = (run / "episode/agent/NOTES.md").read_bytes()
                        invalid = dict(next_decision, steps=0)
                        delegation.decide(
                            run,
                            routed["worker_id"],
                            next_event_id,
                            invalid,
                            follow["view_sha256"],
                        )
                        assert not (run / "delegation_failure.json").exists()
                        retry = delegation.await_next(
                            run, routed["worker_id"], next_event_id
                        )
                        assert not retry["window_done"] and not retry["finished"]
                        corrected_event = retry["next_event_id"]
                        correct = delegation.view(
                            run, routed["worker_id"], corrected_event
                        )
                        context = correct["input"]["validation_context"]
                        assert context["rejected_decision"] == invalid
                        assert (
                            context["physical_actions"] == 0
                            and context["physical_step"] == 4
                        )
                        assert (
                            run / "episode/agent/NOTES.md"
                        ).read_bytes() == actual_notes
                        assignment = json.loads(
                            (
                                run
                                / "delegation/events"
                                / corrected_event
                                / "assignment.json"
                            ).read_text()
                        )
                        assert (
                            assignment["reuse_worker"]
                            and assignment["worker_id"] == routed["worker_id"]
                        )
                        assert assignment["correction_of_event_id"] == next_event_id
                        assert (
                            json.loads(
                                (run / "delegation/active_worker.json").read_text()
                            )["reviews"]
                            == 2
                        )
                        next_event_id, follow = corrected_event, correct
                        actual_public_delivery(follow)
                        if case == "schema_repeated":
                            delegation.decide(
                                run,
                                routed["worker_id"],
                                next_event_id,
                                invalid,
                                follow["view_sha256"],
                            )
                            again = delegation.await_next(
                                run, routed["worker_id"], next_event_id
                            )
                            assert not again["window_done"] and not again["finished"]
                            next_event_id = again["next_event_id"]
                            follow = delegation.view(
                                run, routed["worker_id"], next_event_id
                            )
                            assert (
                                follow["input"]["validation_context"][
                                    "physical_actions"
                                ]
                                == 0
                            )
                            assignment = json.loads(
                                (
                                    run
                                    / "delegation/events"
                                    / next_event_id
                                    / "assignment.json"
                                ).read_text()
                            )
                            assert (
                                assignment["reuse_worker"]
                                and assignment["worker_id"] == routed["worker_id"]
                            )
                            assert (
                                json.loads((run / "current_event.json").read_text())[
                                    "step_id"
                                ]
                                == 4
                            )
                            assert (
                                run / "episode/agent/NOTES.md"
                            ).read_bytes() == actual_notes
                            assert not (run / "delegation_failure.json").exists()
                            assert not (run / "failure.json").exists()
                            actual_public_delivery(follow)
                    if recover_unsubmitted:
                        old_sha = follow["view_sha256"]
                        exact_input = Path(
                            run / "events" / next_event_id / "input.json"
                        ).read_bytes()
                        exact_schema = Path(
                            run / "events" / next_event_id / "schema.json"
                        ).read_bytes()
                        actual_notes = (run / "episode/agent/NOTES.md").read_bytes()
                        incomplete = delegation.decide(
                            run,
                            routed["worker_id"],
                            next_event_id,
                            next_decision,
                            old_sha,
                        )
                        assert (
                            incomplete["needs_evidence_recovery"]
                            and not incomplete["physical_dispatch"]
                        )
                        assert (
                            run
                            / "delegation/events"
                            / next_event_id
                            / "delivery_incomplete.json"
                        ).exists()
                        with (logs / "rollout-worker-fixture.jsonl").open(
                            "a"
                        ) as stream:
                            stream.write(
                                json.dumps(
                                    dict(
                                        type="response_item",
                                        timestamp=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        payload=dict(
                                            type="message",
                                            role="assistant",
                                            phase="final_answer",
                                            content=[],
                                        ),
                                    )
                                )
                                + "\n"
                            )
                        monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                        interrupted = delegation.collect_pump(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert (
                            interrupted["needs_evidence_recovery"]
                            and not interrupted["finished"]
                        )
                        assert not (run / "delegation_failure.json").exists()
                        assert process.poll() is None
                        assert (
                            json.loads((run / "current_event.json").read_text())[
                                "step_id"
                            ]
                            == 4
                        )
                        restored = delegation.recover_evidence(
                            run, routed["worker_id"], event["event_id"]
                        )
                        assert restored["physical_dispatch"] is False
                        marker = json.loads(
                            (
                                run
                                / "delegation/events"
                                / next_event_id
                                / "recovery.json"
                            ).read_text()
                        )
                        monkeypatch.setenv("CODEX_THREAD_ID", "worker-fixture")
                        with pytest.raises(delegation.StaleView):
                            delegation.decide(
                                run,
                                routed["worker_id"],
                                next_event_id,
                                next_decision,
                                old_sha,
                            )
                        follow = delegation.view(
                            run,
                            routed["worker_id"],
                            next_event_id,
                            recovery_token=marker["token"],
                        )
                        assert follow["view_sha256"] != old_sha
                        actual_public_delivery(follow)
                        # The fixed read-only API is exercised against this real
                        # frozen host's ACK manifest, with actual transport proof.
                        wire.supplement(
                            run,
                            routed["worker_id"],
                            next_event_id,
                            follow["view_sha256"],
                            dict(kind="history", steps=[1], camera="cam_left_wrist"),
                        )
                        supplement = next(
                            (
                                run
                                / "delegation/events"
                                / next_event_id
                                / "supplements"
                            ).glob("*/transport.json")
                        )
                        extra = json.loads(supplement.read_text())["complete_packet"]
                        assert extra["evidence"]["status"] in ("ok", "reuse")
                        assert extra["evidence"]["motion_dispatched"] is False
                        blocks = [
                            dict(
                                type="input_text",
                                text=json.dumps(
                                    extra, ensure_ascii=False, separators=(",", ":")
                                ),
                            )
                        ]
                        blocks += [
                            dict(
                                type="input_image",
                                image_url="data:image/png;base64,"
                                + base64.b64encode(
                                    Path(item["path"]).read_bytes()
                                ).decode(),
                            )
                            for item in extra["view_images"]
                        ]
                        with (logs / "rollout-worker-fixture.jsonl").open(
                            "a"
                        ) as stream:
                            stream.write(
                                json.dumps(
                                    dict(
                                        timestamp=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        payload=dict(
                                            type="custom_tool_call_output",
                                            call_id="fixed-history-query",
                                            output=blocks,
                                        ),
                                    )
                                )
                                + "\n"
                            )
                        assert (
                            Path(
                                run / "events" / next_event_id / "input.json"
                            ).read_bytes()
                            == exact_input
                        )
                        assert (
                            Path(
                                run / "events" / next_event_id / "schema.json"
                            ).read_bytes()
                            == exact_schema
                        )
                        assert (
                            run / "episode/agent/NOTES.md"
                        ).read_bytes() == actual_notes
                        assert not (
                            run / "delegation/events" / next_event_id / "staged.json"
                        ).exists()
                        subprocess.run(
                            pump_command,
                            env=dict(
                                os.environ,
                                CODEX_THREAD_ID="coordinator-fixture",
                                PYTHONPATH=str(frozen / "src"),
                            ),
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=20,
                        )
                        invalid = dict(
                            next_decision,
                            interaction_outcome=dict(acquired_arms=["left"]),
                        )
                        invalid["assessment"] = dict(
                            next_decision["assessment"], execution_status="recovered"
                        )
                        delegation.decide(
                            run,
                            routed["worker_id"],
                            next_event_id,
                            invalid,
                            follow["view_sha256"],
                        )
                        retry = delegation.await_next(
                            run, routed["worker_id"], next_event_id
                        )
                        assert not retry["window_done"] and not retry["finished"]
                        corrected_event = retry["next_event_id"]
                        correct = delegation.view(
                            run, routed["worker_id"], corrected_event
                        )
                        context = correct["input"]["validation_context"]
                        assert context["rejected_decision"] == invalid
                        assert (
                            context["physical_actions"] == 0
                            and context["physical_step"] == 4
                        )
                        assert (
                            context["decision_status"]
                            == "rejected_before_execution_not_confirmed"
                        )
                        assert (
                            run / "episode/agent/NOTES.md"
                        ).read_bytes() == actual_notes
                        assignment = json.loads(
                            (
                                run
                                / "delegation/events"
                                / corrected_event
                                / "assignment.json"
                            ).read_text()
                        )
                        assert (
                            assignment["reuse_worker"]
                            and assignment["worker_id"] == routed["worker_id"]
                        )
                        assert assignment["correction_of_event_id"] == next_event_id
                        assert (
                            json.loads(
                                (run / "delegation/active_worker.json").read_text()
                            )["reviews"]
                            == 2
                        )
                        next_event_id, follow = corrected_event, correct
                        actual_public_delivery(follow)
                    delegation.decide(
                        run,
                        routed["worker_id"],
                        next_event_id,
                        next_decision,
                        follow["view_sha256"],
                    )
                    ending = delegation.await_next(
                        run, routed["worker_id"], next_event_id
                    )
                    assert ending["window_done"] and ending["finished"]
                    with (logs / "rollout-worker-fixture.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                dict(
                                    type="response_item",
                                    timestamp=datetime.now(timezone.utc).isoformat(),
                                    payload=dict(
                                        type="message",
                                        role="assistant",
                                        phase="final_answer",
                                        content=[],
                                    ),
                                )
                            )
                            + "\n"
                        )
                    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                    if case == "normal":
                        collected = subprocess.run(
                            [
                                *router_command,
                                "--worker",
                                routed["worker_id"],
                                "--event",
                                event["event_id"],
                            ],
                            env=router_env,
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=30,
                        )
                        result_metadata = json.loads(collected.stdout)
                        assert result_metadata["routing_sequence"] == 1
                        assert (
                            json.loads(
                                (run / "delegation/router/process.json").read_text()
                            )["pid"]
                            == router_pid
                        )
                        assert (
                            len(
                                list(
                                    (run / "delegation/router/messages").glob("*.json")
                                )
                            )
                            == 2
                        )
                    else:
                        subprocess.run(
                            pump_command,
                            capture_output=True,
                            text=True,
                            env=dict(
                                os.environ,
                                CODEX_THREAD_ID="coordinator-fixture",
                                PYTHONPATH=str(frozen / "src"),
                            ),
                            check=True,
                            timeout=20,
                        )  # Repeated launch cannot replay motion.
                        result_metadata = delegation.collect_pump(
                            run, routed["worker_id"], event["event_id"]
                        )
                    assert result_metadata["finished"]
                    monkeypatch.setenv("CODEX_THREAD_ID", "worker-fixture")
                else:
                    monkeypatch.setenv("CODEX_THREAD_ID", "coordinator-fixture")
                    delegation.relay(run, event)
            else:
                submit_decision(run, event["event_id"], decision)
            code = process.wait(timeout=90)
            assert code == 0, (tmp_path / "host.log").read_text()[-6000:]
            result = json.loads((run / "result.json").read_text())
            expected_steps = 8 if decision_mode == "delegated_batch" else 4
            assert result["native_actions"] == expected_steps
            assert (
                result["native_success"] is False
            )  # This is no native task success claim.
            assert (
                result["executed_steps_by_source"]["SYSTEM0_POLICY"] == expected_steps
            )
            present(run, dict(finished=True, result=result))
            receipt = json.loads(
                (
                    run / "events" / event["event_id"] / "presentation_ack.json"
                ).read_text()
            )
            assert receipt["decision_binding_unchanged"]
            if decision_mode != "single":
                from event_trigger.launcher.delegated_usage import DelegatedUsage

                usage = DelegatedUsage(run).refresh()
                assert usage["total"]["totalTokens"] == 210
                delivery = json.loads(Path(event["delivered_path"]).read_text())
                assert delivery["evidence_recipient_thread_id"] == "worker-fixture"
        finally:
            if process.poll() is None:
                (run / "cancel_requested.json").write_text("{}")
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
            if pump is not None and pump.poll() is None:
                pump.terminate()
                pump.wait(timeout=10)
