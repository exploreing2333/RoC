import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from event_trigger.paths import PROJECT_ROOT


def test_active_control_and_all_skills_match_extraction_baseline():
    from event_trigger.validation import baseline_parity

    report = baseline_parity()
    assert report["ok"] and report["changed"] == []
    assert report["baseline"] == "event_trigger-1.4.115"
    assert report["protected_files"] >= 112


def test_no_import_of_another_project_and_no_machine_paths_in_core():
    import event_trigger

    for path in Path(event_trigger.__file__).parent.rglob("*.py"):
        text = path.read_text()
        assert not re.search(r"/home/[^/]+/|/root/", text), path
        for node in ast.walk(ast.parse(text)):
            names = (
                [n.name for n in node.names]
                if isinstance(node, ast.Import)
                else (
                    [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module
                    else []
                )
            )
            assert not any(
                n.split(".")[0]
                in ("hybrid_policy", "gpt_hybrid_policy", "hybrid_rollout")
                for n in names
            ), path


def test_current_defaults_pin_real_control_settings_without_model_initialization():
    from event_trigger.launcher.latest import load_profile, build_plan

    config = load_profile()
    assert Path(config["framework_root"]) == PROJECT_ROOT
    settings = json.loads(Path(config["deployment_config"]).read_text())
    assert settings["agent"] == dict(
        model="gpt-6.1-sol", effort="xhigh", max_total_tokens=79000000
    )
    assert settings["system0"]["options"]["progress_stride"] == 1
    assert settings["system05"]["language_generation"] == "etg_first"
    plan = build_plan(config, name="offline-interface-check")
    assert plan["invariants"]["initialization_model_calls"] == 0
    assert config["max_parallel_hosts"] == 2


def test_actor_template_requires_first_real_event_and_uses_own_frozen_command(tmp_path):
    from event_trigger.api import actor_task
    import pytest

    with pytest.raises(ValueError, match="first real review"):
        actor_task(tmp_path)
    (tmp_path / "current_event.json").write_text("{}")
    (tmp_path / "frozen/config").mkdir(parents=True)
    (tmp_path / "frozen/docs").mkdir()
    shutil.copy2(
        PROJECT_ROOT / "config/ACTOR_PROMPT.txt",
        tmp_path / "frozen/config/ACTOR_PROMPT.txt",
    )
    shutil.copy2(
        PROJECT_ROOT / "docs/CONTROL_BASELINE.json",
        tmp_path / "frozen/docs/CONTROL_BASELINE.json",
    )
    (tmp_path / "launch_manifest.json").write_text(
        json.dumps({"framework_source": str(tmp_path / "frozen")})
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"agent": {"model": "gpt-6.1-sol"}})
    )
    value = actor_task(tmp_path)
    assert str(tmp_path) in value["task"]
    assert "event_trigger.launcher.cli" in value["task"]
    assert "max_output_tokens:24000" in value["task"]
    assert "GPT-as-Hybrid-Policy/bin" not in value["task"]


def test_portable_public_inference_api_keeps_explicit_seed_and_index(
    tmp_path, monkeypatch
):
    from event_trigger.api import infer
    from event_trigger.launcher import latest

    seen = []
    monkeypatch.setattr(
        latest, "run", lambda plan, **kwargs: seen.append((plan, kwargs)) or 0
    )
    config = PROJECT_ROOT / "config/providers.example.json"
    assert (
        infer(
            config=config,
            output=tmp_path / "episode",
            task="episode_beta",
            seed=100016,
            episode_index=16,
        )
        == 0
    )
    plan, options = seen[0]
    assert (plan["seed"], plan["episode_index"]) == (100016, 16)
    assert plan["controller"] == "local"
    assert Path(plan["framework_root"]) == PROJECT_ROOT


def test_failed_preflight_never_creates_a_run_or_starts_host(tmp_path, monkeypatch):
    import pytest
    from event_trigger.launcher import latest
    from event_trigger import validation

    monkeypatch.setattr(
        validation,
        "validate",
        lambda **kwargs: dict(ok=False, failures=["bad provider"]),
    )
    frozen = []
    monkeypatch.setattr(latest, "freeze", lambda value: frozen.append(value))
    with pytest.raises(RuntimeError, match="bad provider"):
        latest.run(
            dict(output=str(tmp_path / "not-created"), deployment_config="unused")
        )
    assert frozen == [] and not (tmp_path / "not-created").exists()


def test_external_policy_port_preserves_model_and_pins_current_memory_type(
    tmp_path, monkeypatch
):
    from types import ModuleType, SimpleNamespace
    from event_trigger.adapters.policy import create_system0

    names = ("policy.provider",)
    modules = {name: ModuleType(name) for name in names}
    model = SimpleNamespace(
        init_recent_frames=True,
        init_frame_kv_enabled=True,
        model=type(
            "InitRecentKVPolicy",
            (),
            {"init_frame_kv_config": {"recent_frame_offset": 8}},
        )(),
        event_anchors=type("OnlineInitRecentFrames", (), {})(),
        checkpoint_path="checkpoint.pt",
        run_dir="external-model",
        event_memory_mask_mode="none",
        action_horizon=32,
        replan_steps=32,
        num_inference_steps=10,
    )
    arguments = []
    modules[names[-1]].get_model = lambda args: arguments.append(args) or model
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    receipt = tmp_path / "model.json"
    run = tmp_path / "frozen-run"
    run.mkdir()
    (run / "launch_manifest.json").write_text("{}")
    monkeypatch.setenv("EVENT_TRIGGER_ACTIVE_RUN", str(run))
    value = create_system0(dict(progress_stride=1, provider_receipt_path=str(receipt)))
    assert value is model and arguments == [dict(progress_stride=1)]
    assert (
        json.loads(receipt.read_text())["online_memory_class"]
        == "OnlineInitRecentFrames"
    )
    assert json.loads((run / "loaded_model_receipt.json").read_text()) == json.loads(
        receipt.read_text()
    )
    model.num_inference_steps = 50
    model.progress_stride = 2
    create_system0(dict(progress_stride=1))
    actual = json.loads((run / "loaded_model_receipt.json").read_text())
    assert actual["num_inference_steps"] == 50 and actual["progress_stride"] == 2
    model.model.init_frame_kv_config["recent_frame_offset"] = 4
    import pytest

    with pytest.raises(RuntimeError, match="recent8"):
        create_system0(dict(progress_stride=1))


def test_source_entry_can_select_runtime_without_machine_specific_default(tmp_path):
    result = subprocess.run(
        [str(PROJECT_ROOT / "bin/event-trigger"), "plan", "--name", "portable-entry"],
        env=dict(os.environ, EVENT_TRIGGER_PYTHON=sys.executable),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["python"] == sys.executable
    assert Path(plan["framework_root"]) == PROJECT_ROOT


def test_relocated_core_imports_and_inspects_with_original_projects_blocked(tmp_path):
    import event_trigger

    target = tmp_path / "moved"
    shutil.copytree(
        Path(event_trigger.__file__).parent,
        target / "src/event_trigger",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    code = """
import importlib.abc,json,sys
class DenyOldProjects(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('hybrid_policy','hybrid_rollout','gpt_hybrid_policy'):
            raise ImportError('Old project is unavailable')
sys.meta_path.insert(0,DenyOldProjects())
from event_trigger.runtime import inspect_composition
adapter=inspect_composition()
assert adapter.tool_specs(hybrid_direct=True)
import event_trigger
print(json.dumps({'module':event_trigger.__file__,'schema_ready':True}))
"""
    env = dict(os.environ, PYTHONPATH=str(target / "src"))
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(completed.stdout)
    assert report["schema_ready"] and str(target) in report["module"]
