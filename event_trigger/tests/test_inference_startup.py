"""Full frozen launcher -> local host -> decision -> ACK -> result, without models."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from event_trigger.paths import PROJECT_ROOT
from event_trigger.launcher.local_actor import submit_decision, wait_event


def test_frozen_inference_initializes_without_motion_then_executes_exact_prefix(
    tmp_path,
):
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
            decision_mode="delegated",
        ),
    )  # Retired deployment metadata must not select workers.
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
    ]
    with (tmp_path / "host.log").open("w") as log:
        process = subprocess.Popen(
            command, env=dict(os.environ, PYTHONPATH=source), stdout=log, stderr=log
        )
        try:
            deadline = time.monotonic() + 90
            while not (run / "current_event.json").exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise AssertionError((tmp_path / "host.log").read_text()[-6000:])
                time.sleep(0.05)
            event = json.loads((run / "current_event.json").read_text())
            assert event["step_id"] == 0
            assert (
                json.loads((run / "launch_manifest.json").read_text())["decision_mode"]
                == "single"
            )
            assert (
                json.loads((run / "config.json").read_text())["agent"]["decision_mode"]
                == "single"
            )
            assert not (run / "delegation").exists()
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
            submit_decision(run, event["event_id"], decision)
            code = process.wait(timeout=90)
            assert code == 0, (tmp_path / "host.log").read_text()[-6000:]
            result = json.loads((run / "result.json").read_text())
            assert result["native_actions"] == 4
            assert (
                result["native_success"] is False
            )  # This is no native task success claim.
            assert result["executed_steps_by_source"]["SYSTEM0_POLICY"] == 4
            present(run, dict(finished=True, result=result))
            receipt = json.loads(
                (
                    run / "events" / event["event_id"] / "presentation_ack.json"
                ).read_text()
            )
            assert receipt["decision_binding_unchanged"]
        finally:
            if process.poll() is None:
                (run / "cancel_requested.json").write_text("{}")
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
