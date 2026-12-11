"""Stable offline validation: package, active-control baseline, and synthetic checks."""

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .paths import PROJECT_ROOT

SUITES = (
    "test_external_provider_preflight.py",
    "test_removed_specializations.py",
    "test_current_review_images.py",
    "test_trajectory_timing.py",
    "test_continuous_decisions.py",
    "test_compact_approval.py",
    "test_sparse_release_entry.py",
    "test_endpoint_release.py",
    "test_stage_context.py",
    "test_transport_path.py",
    "test_model_transport_recovery.py",
    "test_network_recovery.py",
    "test_direct_waypoint.py",
    "test_completion_withdrawal.py",
    "test_review_coalescing.py",
    "test_decision_json.py",
    "test_release_command_completion.py",
    "test_release_review_deferral.py",
    "test_press_affordance_parity.py",
    "test_press_completion_integrity.py",
    "test_single_comparison.py",
    "test_single_evidence_streams.py",
    "test_review_transaction_efficiency.py",
    "test_reviewed_progress_reference.py",
    "test_structured_evidence_tool.py",
    "test_approved_policy.py",
    "test_interaction_continuity.py",
    "test_release_windows.py",
    "test_grasp_mix.py",
    "test_direct_escalation.py",
    "test_press_takeover.py",
    "test_initial_goal_review.py",
    "test_semantic_consistency.py",
    "test_component_interfaces.py",
    "test_decision_cycle.py",
    "test_token_reporting.py",
    "test_local_campaign.py",
    "test_local_actor_channel.py",
    "test_local_actor_helper.py",
    "test_standalone_contracts.py",
    "test_inference_startup.py",
    "test_compact_presentation.py",
    "test_event_presentation.py",
    "test_codex_accounting.py",
    "test_delegation.py",
    "test_bounded_delegation.py",
    "test_delegated_startup.py",
    "test_evidence_api.py",
    "test_evidence_recovery.py",
    "test_evidence_transport.py",
    "test_correction_transaction.py",
    "test_press_transaction.py",
    "test_press_policy_trust.py",
    "test_press_policy_continuation.py",
    "test_evidence_delivery.py",
    "test_repair_data_contracts.py",
    "test_terminal_outcome_without_candidate.py",
    "test_combined_semantic_review.py",
    "test_review_field_contract.py",
    "test_delegated_integrity_audit.py",
    "test_recorded_replay_evidence.py",
    "test_delegated_admission_router.py",
    "test_worker_bootstrap_contract.py",
    "test_agent_selected_history.py",
    "test_subtask_worker_lifetime.py",
    "test_coordinator_lifecycle.py",
    "test_multiple_public_packets.py",
    "test_context_resume.py",
    "test_observation_comparison.py",
    "test_rgb_edge.py",
    "test_rgb_cameras.py",
    "test_substep_evidence.py",
    "test_snapshot_assets.py",
    "test_helper_binding_recovery.py",
    "test_provider_recovery.py",
    "test_press_conditional.py",
    "test_press_stroke.py",
    "test_press_routine.py",
    "test_press_continuation.py",
    "test_press_recovery.py",
    "test_press_lowpoint.py",
    "test_press_lowpoint_recorded.py",
    "test_context_query_lifecycle.py",
    "test_delivery_capacity_metadata.py",
    "test_execution_segment_delivery.py",
    "test_local_resident.py",
    "test_resident_models.py",
    "test_resident_shutdown.py",
    "test_press_cycles.py",
    "test_press_receipts.py",
    "test_press_review_timing.py",
)


def baseline_parity():
    import hashlib
    from .integrity import package_file

    baseline = json.loads((PROJECT_ROOT / "docs/CONTROL_BASELINE.json").read_text())
    changed = []
    for item in baseline["files"]:
        path = package_file(item["path"])
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            changed.append(item["path"])
    return dict(
        ok=not changed,
        baseline=baseline["baseline"],
        baseline_snapshot_sha256=baseline["baseline_snapshot_sha256"],
        protected_files=len(baseline["files"]),
        native_environment_files=0,
        changed=changed,
        packaging_changes=baseline["packaging_changes"],
    )


def validate(*, config=None, synthetic=True):
    from .integrity import check

    result = dict(
        schema="hybrid.validation.v1",
        ok=False,
        model_inference=False,
        physical_execution=False,
        synthetic_validation_proves_native_success=False,
    )
    failures = []
    try:
        result["package"] = check()
        result["baseline"] = baseline_parity()
        result["environment"] = dict(bundled=False, initialized=False)
        if not result["baseline"]["ok"]:
            failures.append("Control baseline differs")
    except (OSError, ValueError, RuntimeError) as error:
        failures.append(str(error))
    if config:
        prior = None
        previous_path = sys.path[:]
        try:
            from . import bindings

            prior = bindings._settings
            settings = json.loads(Path(config).read_text())
            bindings.configure(settings)
            options = settings["system0"].get("options", {})
            result["external_resources"] = {}
            resource_keys = (
                (
                    "run_dir",
                    "checkpoint_path",
                    "progress_run_config",
                    "monitor_checkpoint",
                )
                if (
                    settings["system0"]["factory"]
                    == "event_trigger.adapters.policy:create_system0"
                )
                else ()
            )
            for key in resource_keys:
                value = options.get(key)
                present = bool(value) and Path(value).expanduser().exists()
                result["external_resources"][key] = present
                if not present:
                    failures.append("Missing external model resource: " + key)
            agent = settings.get("agent", {})
            budget = agent.get("max_total_tokens", 0)
            if type(budget) is not int or budget < 0:
                failures.append("agent.max_total_tokens must be a nonnegative integer")
            result["external_factories"] = {
                name: callable(bindings.factory(settings[name]["factory"]))
                for name in ("system0", "system05", "environment")
            }
            result["external_resource_checks"] = dict(
                builtin_policy=bool(resource_keys),
                custom_provider_resources="provider-owned",
            )
            result["external_models_initialized"] = False
        except (
            OSError,
            ValueError,
            TypeError,
            ImportError,
            KeyError,
            AttributeError,
        ) as error:
            failures.append("External interface configuration: " + str(error))
        finally:
            bindings._settings = prior
            sys.path[:] = previous_path
    if synthetic:
        if importlib.util.find_spec("pytest") is None:
            failures.append(
                "Install the test extra to run synthetic validation: pip install .[test]"
            )
        else:
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            command = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                *[str(PROJECT_ROOT / "tests" / name) for name in SUITES],
            ]
            run = subprocess.run(
                command,
                env=env,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=360,
            )
            output = run.stdout + run.stderr
            result["synthetic_checks"] = dict(
                exit_code=run.returncode,
                summary=output.strip().splitlines()[-1:] or [],
                output=output[-14000:],
                suites=list(SUITES),
            )
            if run.returncode:
                failures.append("Synthetic execution-contract checks failed")
    result.update(ok=not failures, failures=failures)
    return result
