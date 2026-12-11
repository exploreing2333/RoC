from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from event_trigger.bindings import (
    System0Interface,
    System05Interface,
    configure,
    create_system0,
)
from event_trigger.reporting import tokens


class ComponentInterfaceTests(unittest.TestCase):
    def test_hybrid_constructor_advertises_no_physical_dynamic_tools(self):
        from unittest.mock import patch
        from event_trigger.paths import SKILL_ROOT
        from event_trigger.policy_agent.robodojo.skill import run

        try:
            from .support import composition
        except ImportError:
            from support import composition
        specs = composition().tool_specs(hybrid_direct=True)
        requests = []

        class Transport:
            def __init__(self, argv, workspace):
                self.process = SimpleNamespace(pid=0)

            def request(self, method, params, timeout):
                requests.append((method, params))
                if method == "thread/start":
                    return dict(
                        model=run.MODEL,
                        reasoningEffort=run.EFFORT,
                        thread=dict(id="one"),
                    )
                return {}

            def notify(self, *args):
                pass

            def close(self):
                pass

        with (
            TemporaryDirectory() as directory,
            patch.object(run, "SKILL_ROOT", SKILL_ROOT.parent / "unused"),
            patch.object(run, "tool_specs", return_value=specs),
            patch.object(
                run.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="codex-cli synthetic"),
            ),
        ):
            policy = run.CodexPolicy(
                Path(directory) / "audit",
                "codex",
                method="gpt_only",
                transport_factory=Transport,
            )
            try:
                self.assertTrue(policy.decision_turns)
                thread = next(p for m, p in requests if m == "thread/start")
                from event_trigger.policy_agent.robodojo.skill.evidence_tool import SPEC

                self.assertEqual(thread["dynamicTools"], [SPEC])
                self.assertEqual(
                    [tool["name"] for tool in thread["dynamicTools"]], ["read_evidence"]
                )
                index = json.loads(
                    (policy.agent_workspace / "workspace.json").read_text()
                )
                self.assertEqual(
                    index["decision_schema_path"], "context/decision_schema.json"
                )
                self.assertTrue(
                    (policy.agent_workspace / index["evidence_reader_path"]).is_file()
                )
                self.assertTrue(
                    (policy.agent_workspace / index["robot_reference_path"]).is_file()
                )
            finally:
                policy.close()

    def test_policy_publishes_exact_tool_schema_in_agent_workspace(self):
        from unittest.mock import patch
        from event_trigger.paths import SKILL_ROOT
        from event_trigger.policy_agent.robodojo.skill import run

        class Transport:
            def __init__(self, argv, workspace):
                self.process = SimpleNamespace(pid=0)

            def request(self, method, params, timeout):
                if method == "thread/start":
                    return dict(
                        model=run.MODEL,
                        reasoningEffort=run.EFFORT,
                        thread=dict(id="synthetic-schema-thread"),
                    )
                return {}

            def notify(self, *args):
                pass

            def close(self):
                pass

        with (
            TemporaryDirectory() as directory,
            patch.object(run, "SKILL_ROOT", SKILL_ROOT.parent / "unused"),
            patch.object(
                run.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="codex-cli synthetic"),
            ),
        ):
            policy = run.CodexPolicy(
                Path(directory) / "audit",
                "codex",
                method="gpt_only",
                transport_factory=Transport,
            )
            try:
                index = json.loads(
                    (policy.agent_workspace / "workspace.json").read_text()
                )
                path = policy.agent_workspace / index["tool_schema_path"]
                self.assertEqual(
                    json.loads(path.read_text()),
                    json.loads((policy.workspace / "tools.json").read_text()),
                )
                self.assertIn("context/tool_schema.json", index["context_files"])
            finally:
                policy.close()

    def test_composed_tool_required_fields_are_unique_and_declared(self):
        try:
            from .support import composition
        except ImportError:
            from support import composition

        def inspect(node):
            if isinstance(node, dict):
                required = node.get("required", [])
                self.assertEqual(len(required), len(set(required)))
                if required:
                    self.assertTrue(set(required) <= set(node.get("properties", {})))
                for value in node.values():
                    inspect(value)
            elif isinstance(node, list):
                for value in node:
                    inspect(value)

        for spec in composition().tool_specs(hybrid_direct=True):
            inspect(spec["inputSchema"])

    def test_robot_references_import_without_framework_or_environment(self):
        from event_trigger.paths import AGENT_ROOT
        from event_trigger.robot_references import copy_robot_references

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "references"
            copy_robot_references(AGENT_ROOT, destination)
            script = r"""
import sys,importlib.abc
class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.startswith(('event_trigger','envs','monitor','policy')):
            raise ImportError('External framework/environment access is forbidden')
sys.meta_path.insert(0,BlockFramework())
sys.path.insert(0,sys.argv[1])
if sys.argv[2]=='package':
    from references import kinematics,validation,control,gate_assessment,action_edit_kinematics
else:
    import kinematics,validation,control,gate_assessment,action_edit_kinematics
assert callable(validation.validate_response)
assert callable(gate_assessment.validate_assessment)
assert callable(control.GuardedController)
assert callable(kinematics.ArmFK)
pose=action_edit_kinematics.pose(action_edit_kinematics.transform([0,0,0],[1,0,0,0]))
assert pose['position']==[0.0,0.0,0.0]
assert pose['quaternion_wxyz']==[1.0,0.0,0.0,0.0]
print('ROBOT_REFERENCE_IMPORTS_OK')
"""
            for mode, path in [("package", destination.parent), ("flat", destination)]:
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", script, str(path), mode],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                self.assertIn("ROBOT_REFERENCE_IMPORTS_OK", result.stdout)

    def test_isolation_runtime_layout_uses_configured_interpreter(self):
        import sysconfig
        from event_trigger.policy_agent.robot_control.isolation import (
            interpreter_layout,
        )

        layout = interpreter_layout(Path(sys.executable))
        self.assertEqual(
            layout["version"], f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        self.assertEqual(Path(layout["stdlib"]), Path(sysconfig.get_path("stdlib")))
        self.assertTrue(
            any((Path(site) / "numpy").is_dir() for site in layout["site_packages"])
        )

    def test_runtime_layout_finds_dependencies_exposed_by_path_configuration(self):
        import venv
        from event_trigger.policy_agent.robot_control.isolation import (
            interpreter_layout,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            venv.EnvBuilder(with_pip=False, symlinks=True).create(runtime)
            dependencies = root / "dependencies"
            (dependencies / "numpy").mkdir(parents=True)
            (dependencies / "numpy/__init__.py").write_text("")
            site = (
                runtime
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            (site / "dependencies.pth").write_text(str(dependencies) + "\n")
            layout = interpreter_layout(runtime / "bin/python")
            self.assertIn(str(dependencies), layout["site_packages"])
            self.assertEqual(Path(layout["prefix"]), runtime)
            self.assertNotEqual(layout["prefix"], layout["base_prefix"])

    def test_hook_assignments_reach_the_exact_backend_object(self):
        calls = []
        backend = SimpleNamespace(
            pending_actions=deque([1, 2]),
            step_count=7,
            _record_observation=lambda value: calls.append(("original", value)),
        )

        def step(value):
            backend._record_observation(value)
            backend.step_count += 1

        backend.step = step
        proxy = System0Interface(backend)
        self.assertIs(proxy.pending_actions, backend.pending_actions)
        original = proxy._record_observation
        proxy._record_observation = lambda value: calls.append(("replacement", value))
        proxy.step("own observation")
        proxy._record_observation = original
        proxy.step("next observation")
        self.assertEqual(
            calls,
            [("replacement", "own observation"), ("original", "next observation")],
        )
        self.assertEqual((proxy.step_count, backend.step_count), (9, 9))
        proxy.step_count = 6
        self.assertEqual(backend.step_count, 6)

    def test_system05_alias_changes_only_the_component_method_name(self):
        calls = []
        pending = dict(
            proposal_id="opaque-generated-id", candidate_subtask="Generated goal"
        )
        raw = SimpleNamespace(
            pending_transition=pending,
            enable_transactional_monitor=lambda: calls.append("enable"),
        )
        wrapped = System05Interface(raw)
        wrapped.enable_transactional_system05()
        self.assertEqual(calls, ["enable"])
        self.assertIs(wrapped.pending_transition, pending)
        model = SimpleNamespace(conditioner=raw)
        model_proxy = System0Interface(model)
        self.assertIs(model_proxy.conditioner._backend, raw)
        replacement = SimpleNamespace(pending_transition=None)
        model_proxy.conditioner = System05Interface(replacement)
        self.assertIs(model.conditioner, replacement)

    def test_different_model_cadence_is_rejected_before_initialization(self):
        config = {
            name: dict(factory="unavailable_module:create")
            for name in ("system0", "system05", "environment")
        }
        config["system0"]["options"] = dict(replan_steps=16)
        configure(config)
        with self.assertRaisesRegex(ValueError, "replan_steps"):
            create_system0(dict(replan_steps=32))

    def test_explicit_denoise_50_and_stride_2_reach_the_same_provider(self):
        from unittest.mock import patch
        from support import System0Double

        provider = System0Double()
        provider.progress_stride = 2
        provider.conditioner.enable_etg_language_gate = lambda: dict(
            mode="etg_first", numeric_stride=2, scheduled_language=False
        )
        provider.sync_progress_source_history = lambda *args, **kwargs: None
        config = {
            name: dict(factory=name + ":create")
            for name in ("system0", "system05", "environment")
        }
        config["system0"]["options"] = dict(num_inference_steps=50, progress_stride=2)
        configure(config)
        received = []

        def lookup(locator):
            if locator == "system0:create":
                return lambda arguments: received.append(arguments) or provider
            return lambda *, system0, options: system0.conditioner

        with patch("event_trigger.bindings.factory", side_effect=lookup):
            model = create_system0(dict(num_inference_steps=10, replan_steps=32))
        self.assertIs(model._backend, provider)
        self.assertEqual(received[0]["num_inference_steps"], 50)
        self.assertEqual(received[0]["progress_stride"], 2)
        self.assertEqual(received[0]["replan_steps"], 32)

    def test_invalid_denoise_is_rejected_before_loading_models(self):
        from unittest.mock import patch

        for value in (0, 24, 49, "50", True, None):
            for configured in (False, True):
                with self.subTest(value=value, configured=configured):
                    config = {
                        name: dict(factory="unavailable_module:create")
                        for name in ("system0", "system05", "environment")
                    }
                    config["system0"]["options"] = (
                        dict(num_inference_steps=value) if configured else {}
                    )
                    configure(config)
                    arguments = {} if configured else dict(num_inference_steps=value)
                    with patch("event_trigger.bindings.factory") as factory:
                        with self.assertRaisesRegex(ValueError, "num_inference_steps"):
                            create_system0(arguments)
                        factory.assert_not_called()

    def bind_test_provider(self, provider, **options):
        from unittest.mock import patch

        config = {
            name: dict(factory=name + ":create")
            for name in ("system0", "system05", "environment")
        }
        config["system0"]["options"] = options
        configure(config)

        def lookup(locator):
            if locator == "system0:create":
                return lambda arguments: provider
            return lambda *, system0, options: system0.conditioner

        with patch("event_trigger.bindings.factory", side_effect=lookup):
            return create_system0({})

    def test_default_binding_activates_etg_gate_on_the_shared_provider(self):
        from unittest.mock import Mock
        from support import System0Double

        provider = System0Double()
        receipt = dict(mode="etg_first", numeric_stride=1, scheduled_language=False)
        provider.conditioner.enable_etg_language_gate = Mock(return_value=receipt)
        model = self.bind_test_provider(provider)
        self.assertIs(model.conditioner._backend, provider.conditioner)
        provider.conditioner.enable_etg_language_gate.assert_called_once_with()
        self.assertEqual(model.conditioner.language_generation_receipt, receipt)
        self.assertEqual(provider.progress_submissions, [])
        self.assertEqual(provider.conditioner.memory_calls, [])

    def test_binding_rejects_unconfirmed_protocol_and_closes_worker(self):
        from unittest.mock import Mock
        from support import System0Double

        provider = System0Double()
        provider.conditioner.enable_etg_language_gate = Mock(return_value={})
        provider.conditioner.close = Mock()
        with self.assertRaisesRegex(RuntimeError, "did not confirm ETG-first"):
            self.bind_test_provider(provider)
        provider.conditioner.close.assert_called_once_with()

    def test_stride_two_requires_matching_model_worker_and_history_sync(self):
        from unittest.mock import Mock
        from support import System0Double

        provider = System0Double()
        provider.progress_stride = 2
        provider.sync_progress_source_history = Mock()
        receipt = dict(mode="etg_first", numeric_stride=2, scheduled_language=False)
        provider.conditioner.enable_etg_language_gate = Mock(return_value=receipt)
        model = self.bind_test_provider(provider, progress_stride=2)
        self.assertEqual(model.conditioner.language_generation_receipt, receipt)
        provider.sync_progress_source_history.assert_not_called()
        provider.conditioner.enable_etg_language_gate.return_value["numeric_stride"] = 1
        with self.assertRaisesRegex(RuntimeError, "did not confirm ETG-first"):
            self.bind_test_provider(provider, progress_stride=2)
        del provider.sync_progress_source_history
        with self.assertRaisesRegex(TypeError, "sync_progress_source_history"):
            self.bind_test_provider(provider, progress_stride=2)

    def test_unsupported_stride_is_rejected_before_model_loading(self):
        for value in (0, 3, 2.0, True):
            with self.subTest(value=value):
                configure(
                    {
                        name: dict(factory="unavailable_module:create")
                        for name in ("system0", "system05", "environment")
                    }
                )
                with self.assertRaisesRegex(ValueError, "progress_stride"):
                    create_system0(dict(progress_stride=value))

    def test_periodic_language_override_is_rejected_before_model_loading(self):
        config = {
            name: dict(factory="unavailable_module:create")
            for name in ("system0", "system05", "environment")
        }
        config["system05"]["language_generation"] = "cadence8"
        with self.assertRaisesRegex(
            ValueError, "language_generation must be etg_first"
        ):
            configure(config)

    def test_token_accounting_uses_latest_total_without_double_counting_cache(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root / "private").mkdir()
            file = root / "private/token_usage.json"

            def write(total, input, cached, output, reasoning):
                file.write_text(
                    json.dumps(
                        dict(
                            usage=dict(
                                total=dict(
                                    totalTokens=total,
                                    inputTokens=input,
                                    cachedInputTokens=cached,
                                    outputTokens=output,
                                    reasoningOutputTokens=reasoning,
                                )
                            )
                        )
                    )
                )

            write(120, 100, 70, 20, 8)
            first = tokens(root)
            write(170, 140, 90, 30, 10)
            later = tokens(root)
            self.assertEqual(first["total_tokens"], 120)
            self.assertEqual(later["total_tokens"], 170)
            self.assertEqual(later["non_cached_input_tokens"], 50)
            self.assertEqual(later["reasoning_output_tokens"], 10)

    def test_complete_launcher_prepares_current_prompt_without_model_or_network(self):
        # A separate process preserves the production composition's one-time
        # registration. Everything produced here is temporary synthetic setup.
        script = r"""
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from event_trigger import bindings
from event_trigger.paths import SKILL_ROOT
from event_trigger.runtime import compose
from event_trigger.engine import episode_tools as adapter
def fake_jail(root,python,codex):
    (root/'episode').mkdir(parents=True)
    return {'isolation':'synthetic-bootstrap-check'}
class Worker:
    def __init__(self,workspace,codex,*,method,**kwargs):
        self.workspace=workspace;workspace.mkdir(parents=True)
        self.image_max_edge=0
        (workspace/'worker.json').write_text(json.dumps({'thread_id':'synthetic-no-network'}))
        skill=adapter.framework.SKILL_ROOT.parent/'hybrid-policy'
        self.agent=adapter.framework.prepare_workspace(workspace,skill,method=method)
        context=(self.agent/'context/eef_control.md').read_text()
        assert '1..5 real native ACKs' in context
        assert (self.agent/'context/skills/robot-direct-control/SKILL.md').is_file()
        assert (self.agent/'context/skills/robot-direct-control/references/control/SKILL.md').is_file()
        assert not (self.agent/'context/direct_policy.md').exists()
        assert (self.agent/'context/skills/robot-grasp-mix/gate.md').is_file()
        assert 'system05' in (self.agent/'workspace.json').read_text() or 'policy_history' in (self.agent/'workspace.json').read_text()
    def run(self,rollout):
        assert rollout.phase=='start' and rollout.session.owner=='system0'
        assert rollout.session.model is None
        assert rollout.session.require_initial_joint_return
        assert rollout.session.system0_review_prefix==32
    def close(self):pass
with TemporaryDirectory() as name:
    root=Path(name);auth=root/'synthetic-auth.json';auth.write_text('{}')
    bindings.configure({n:{'factory':'not_loaded:create'} for n in ('system0','system05','environment')})
    sys.argv=['launch','--role-file',str(SKILL_ROOT/'SKILL.md'),
        '--output',str(root/'episode'),'--jail',str(root/'runtime'),'--seed','7','--episode-index','7',
        '--task','synthetic_task','--model','gpt-6.1-sol','--effort','xhigh','--auth-file',str(auth)]
    with patch.object(adapter,'build_jail',fake_jail),patch.object(adapter.framework,'CodexPolicy',Worker):
        compose()
    manifest=json.loads((root/'episode/launch_manifest.json').read_text())
    assert manifest['model']=='gpt-6.1-sol' and manifest['hybrid_direct']
    assert manifest['protocol_profile']=='interaction-mix'
    assert manifest['history_format']=='shared executed episode experience'
    workspace=json.loads((root/'runtime/episode/agent/workspace.json').read_text())
    assert workspace['history_path'].endswith('/original_policy_history.json')
    assert workspace['episode_experience_path'].endswith('/experience/manifest.json')
    assert not (root/'episode/failure.json').exists()
print('CURRENT_LAUNCHER_BOOTSTRAP_OK')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertIn("CURRENT_LAUNCHER_BOOTSTRAP_OK", result.stdout)
