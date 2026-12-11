"""Persistent Codex app-server conversation and causal evidence delivery."""


def tool_specs(method="gpt_only"):
    from event_trigger.engine.episode_tools import tool_specs as specs

    return specs(method)


def prepare_workspace(audit, skill_root, *, method="gpt_only"):
    """Create an inspectable episode workspace for the configured policy client."""
    import shutil
    import sys

    agent = Path(audit) / "agent"
    agent.mkdir()
    (agent / "scratch").mkdir()
    shutil.copytree(Path(skill_root) / "context", agent / "context")
    shutil.copy2(Path(skill_root) / "SKILL.md", agent / "SKILL.md")
    from .working_memory import NOTES_HEADER

    (agent / "NOTES.md").write_text(NOTES_HEADER)
    write_json(
        agent / "workspace.json",
        dict(
            controller_output=str(Path(audit).parent),
            python_executable=sys.executable,
            notes_path=str(agent / "NOTES.md"),
            history_path=str(Path(audit).parent / "original_policy_history.json"),
            episode_experience_path=str(
                Path(audit).parent / "experience/manifest.json"
            ),
            context_files={},
            prior_episodes_available=False,
        ),
    )
    return agent


"Add three rollout services to a full, persistent Codex policy agent."
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from ..io import InputError, write_json
from ..prompt_context import CONTEXT_VERSION
from ..settings import MODEL, EFFORT, PROVIDER, DEFAULT_CODEX_IMAGE_MAX_EDGE
from .transport import StdioAppServer
from .image_preview import image_max_edge, prepare_image
from .network_recovery import NETWORK_CONTINUE_DELAYS

SKILL_ROOT = Path(__file__).parent
CONTROLLER_VERSION = "completed_decision_host_execution_v2"
NATIVE_WORK_ITEMS = frozenset(
    (
        "commandExecution",
        "fileChange",
        "imageView",
        "webSearch",
        "mcpToolCall",
        "collabAgentToolCall",
    )
)


def toml_value(value):
    """Codex -c values are TOML; JSON objects/quoted dotted keys are not equivalent."""
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                (json.dumps(k) + " = " + toml_value(v) for (k, v) in value.items())
            )
            + "}"
        )
    return json.dumps(value)


def agent_config(audit, agent):
    from .model_transport import config as transport_config

    credentials = (
        Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
    )
    network = (
        transport_config(credentials)
        if PROVIDER == "openai"
        else dict(model_provider=PROVIDER)
    )
    return dict(
        model=MODEL,
        model_reasoning_effort=EFFORT,
        **network,
        sqlite_home=str(
            Path(
                os.environ.get(
                    "ROLLOUT_CODEX_STATE_DIR", os.environ.get("CODEX_HOME", str(audit))
                )
            )
            / "runtime_db"
        ),
        log_dir=str(
            Path(
                os.environ.get(
                    "ROLLOUT_CODEX_STATE_DIR", os.environ.get("CODEX_HOME", str(audit))
                )
            )
            / "runtime_logs"
        ),
        default_permissions="rollout_agent",
        **{
            "features.shell_tool": True,
            "features.view_image": True,
            "shell_environment_policy.inherit": "all",
            "permissions.rollout_agent.extends": ":workspace",
            "permissions.rollout_agent.filesystem": {
                str(audit.parent): "read",
                str(agent): "write",
            },
        },
    )


def content_items(
    packet,
    *,
    images,
    max_image_edge=DEFAULT_CODEX_IMAGE_MAX_EDGE,
    reuse_previous_images=False,
    delivery=None,
    decision_turn=False,
):
    visible_packet = packet
    attachments = []
    if images:
        visible_packet = dict(packet, images=[])
        for item in packet.get("images", []):
            (descriptor, payload) = prepare_image(item, max_image_edge)
            data = base64.b64encode(payload).decode("ascii")
            camera = item.get("source_camera", item.get("camera"))
            ack = item.get("step_id", item.get("after_step_id"))
            if (
                ack is None
                and (not item.get("source_camera"))
                and (camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"))
            ):
                ack = packet.get("step_id")
            label = dict(
                camera=camera,
                relative_ack=ack - packet["step_id"]
                if ack is not None and "step_id" in packet
                else None,
                role=item.get(
                    "role",
                    "current_rgb"
                    if ack == packet.get("step_id") and ack is not None
                    else "reference",
                ),
                path=item["path"],
            )
            labeled = {
                k: label.get(k) for k in ("camera", "relative_ack", "role", "path")
            }
            labeled["attachment_index"] = len(visible_packet["images"]) + 1
            for key in ("actual_acks", "historical_reference"):
                if key in item:
                    labeled[key] = item[key]
            if descriptor.get("codex_preview") is not None:
                labeled["codex_preview"] = descriptor["codex_preview"]
            visible_packet["images"].append(labeled)
            attachments.append(
                dict(type="inputImage", imageUrl="data:image/png;base64," + data)
            )
    from event_trigger.engine.first_command_input import model_view

    visible_packet = model_view(visible_packet)
    if decision_turn:
        visible_packet.pop("next_call", None)
    if reuse_previous_images:
        visible_packet = dict(
            visible_packet,
            image_delivery="Same current RGB and physical step as the previous attachment in this conversation; images[].path identifies each unchanged view.",
        )
    if delivery is not None:
        evidence_path = None
        if packet.get("observation_path"):
            evidence_path = str(
                Path(packet["observation_path"]).with_name("agent_evidence.json")
            )
            write_json(evidence_path, visible_packet)
        visible_packet = delivery.prepare(visible_packet, evidence_path=evidence_path)
    return [
        dict(type="inputText", text=json.dumps(visible_packet, separators=(",", ":"))),
        *attachments,
    ]


def image_delivery_key(packet):
    """Identity of current RGB content at an actual physical observation."""
    if packet.get("rollout_finished") or not packet.get("images"):
        return None
    return (
        packet.get("step_id"),
        tuple(
            (
                (
                    item.get("camera"),
                    hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest(),
                )
                for item in packet["images"]
            )
        ),
    )


class CodexPolicy:
    def __init__(
        self,
        workspace,
        codex,
        *,
        timeout=900,
        network_stall_timeout=None,
        transport_factory=StdioAppServer,
        method="gpt_only",
    ):
        self.method = "gpt_only"
        if method != self.method:
            raise ValueError("Only the persistent hybrid decision loop is supported")
        direct = True
        skill_root = SKILL_ROOT.parent / "hybrid-policy"
        self.image_max_edge = image_max_edge(
            os.environ.get("CODEX_IMAGE_MAX_EDGE", str(DEFAULT_CODEX_IMAGE_MAX_EDGE))
        )
        self.workspace = Path(workspace)
        self.decision_transport = os.environ.get(
            "HYBRID_DECISION_TRANSPORT", "completed_turn"
        )
        if self.decision_transport not in ("completed_turn", "continuous_tool"):
            raise ValueError("Unknown decision transport")
        self._require_public_tool_delivery = (
            self.decision_transport == "continuous_tool"
        )
        self.controller_version = (
            "continuous_bound_decision_tool_v2"
            if self.decision_transport == "continuous_tool"
            else CONTROLLER_VERSION
        )
        self.workspace.mkdir(parents=True, exist_ok=False)
        write_json(
            self.workspace.parent / "controller_protocol.json",
            dict(
                controller_version=self.controller_version,
                decision_transport=self.decision_transport,
                context_version=CONTEXT_VERSION,
                recoverable_input_error_limit=None,
                validation_unchanged=True,
                same_thread=True,
                simulator_reset_on_input_error=False,
                action_replay_on_input_error=False,
            ),
        )
        self.agent_workspace = prepare_workspace(
            self.workspace, skill_root, method=self.method
        )
        from event_trigger.launcher.event_presentation import EventPresentation

        self.event_presentation = EventPresentation(
            self.agent_workspace / "context/event_delivery",
            path_root=self.agent_workspace.parent,
            continuous=self.decision_transport == "continuous_tool",
        )
        self.operation_specs = tool_specs(self.method)
        self.decision_turns = any(
            (
                "keep_system0"
                in spec.get("inputSchema", {})
                .get("properties", {})
                .get("response", {})
                .get("properties", {})
                .get("mode", {})
                .get("enum", [])
                for spec in self.operation_specs
            )
        )
        self._last_attached_images = None
        from .evidence_delivery import EvidenceDelivery

        self._evidence_delivery = EvidenceDelivery()
        self.timeout = timeout
        self.network_stall_timeout = network_stall_timeout
        skill = (skill_root / "SKILL.md").read_text()
        gate = ""
        context = (skill_root / "context/teacher_context.md").read_text()
        self.prompt = (
            skill
            + ""
            + "\n\n"
            + context
            + "\n\nAgent working directory: "
            + str(self.agent_workspace)
            + "\nResolve context/ and workspace.json relative to that directory.\n"
        )
        if self.decision_transport == "continuous_tool":
            from .decision_tool import GUIDE

            self.prompt += "\nActive interface: continuous_tool. " + GUIDE + "\n"
        self.prompt_sha256 = hashlib.sha256(self.prompt.encode()).hexdigest()
        (self.workspace / "SKILL.md").write_text(skill)
        (self.workspace / "PROMPT.md").write_text(self.prompt)
        specs = self.operation_specs
        from .evidence_tool import SPEC as evidence_spec

        active_specs = [evidence_spec] if self.decision_turns else specs
        if self.decision_transport == "continuous_tool":
            from .decision_tool import SPEC

            active_specs = [SPEC, evidence_spec]
        write_json(self.workspace / "tools.json", active_specs)
        write_json(self.agent_workspace / "context/tool_schema.json", active_specs)
        index_path = self.agent_workspace / "workspace.json"
        index = json.loads(index_path.read_text())
        index["tool_schema_path"] = "context/tool_schema.json"
        index["evidence_reader_path"] = "context/read_evidence.py"
        index["robot_reference_path"] = "context/robot_tool_reference.json"
        if self.decision_turns:
            index["decision_schema_path"] = "context/decision_schema.json"
            index["execution_lifecycle"] = (
                "Finish one structured decision; host executes while this thread is idle"
            )
            index["actor_presentation"] = "actor_view_v2"
            index["waiting_owner"] = "host; no model wait/poll turn between events"
            if self.decision_transport == "continuous_tool":
                index["execution_lifecycle"] = (
                    "Submit one bound decision tool; generation pauses while the host executes and returns the next actual event. Finish only at a committed stage boundary or native terminal."
                )
            index["decision_transport"] = self.decision_transport
        index.setdefault("context_files", {})["context/tool_schema.json"] = (
            hashlib.sha256(
                (self.agent_workspace / "context/tool_schema.json").read_bytes()
            ).hexdigest()
        )
        write_json(index_path, index)
        version = subprocess.run(
            [codex, "--version"], capture_output=True, text=True, check=True
        ).stdout.strip()
        config = agent_config(self.workspace, self.agent_workspace)
        self.model_provider = config.get("model_provider", PROVIDER)
        argv = [codex, "app-server", "--stdio", "--strict-config"]
        for key, value in config.items():
            argv += ["-c", key + "=" + toml_value(value)]
        write_json(self.workspace / "launch.json", dict(argv=argv, config=config))
        self.transport = transport_factory(argv, self.workspace)
        try:
            self.transport.request(
                "initialize",
                dict(
                    clientInfo=dict(name="hybrid-policy-agent", version="1"),
                    capabilities=dict(experimentalApi=True),
                ),
                timeout,
            )
            self.transport.notify("initialized", {})
            response = self.transport.request(
                "thread/start",
                dict(
                    cwd=str(self.agent_workspace),
                    model=MODEL,
                    modelProvider=self.model_provider,
                    config=dict(model_reasoning_effort=EFFORT),
                    developerInstructions=self.prompt,
                    dynamicTools=active_specs,
                    ephemeral=False,
                    allowProviderModelFallback=False,
                    approvalPolicy="never",
                    approvalsReviewer="auto_review",
                    permissions="rollout_agent",
                    runtimeWorkspaceRoots=[str(self.agent_workspace)],
                ),
                timeout,
            )
            if (
                response.get("model") != MODEL
                or response.get("reasoningEffort") != EFFORT
            ):
                raise RuntimeError(
                    f"Codex model/effort differs from the required {MODEL}/{EFFORT}: {response.get('model')}/{response.get('reasoningEffort')}"
                )
            self.thread_id = response["thread"]["id"]
            write_json(
                self.workspace / "worker.json",
                dict(
                    model=MODEL,
                    model_provider=self.model_provider,
                    controller_version=self.controller_version,
                    evaluation_method=self.method,
                    reasoning_effort=EFFORT,
                    context_version=CONTEXT_VERSION,
                    codex_version=version,
                    thread_id=self.thread_id,
                    pid=self.transport.process.pid,
                    prompt_sha256=self.prompt_sha256,
                    no_action_replay=True,
                    context_policy="same_thread_committed_stage_working_memory",
                    history_retirement="thread/revert after confirmed semantic commit",
                    tools=[s["name"] for s in active_specs],
                    host_operations=[s["name"] for s in specs],
                    completed_turn_before_execution=self.decision_turns,
                    service_tools_are_additive=not self.decision_turns,
                    agent_workspace=str(self.agent_workspace),
                    native_tools="Codex defaults; shell and image viewing explicitly enabled",
                    network_recovery=dict(
                        revision="same_thread_host_retry_v3",
                        backoff_seconds=[10, 20, 60, 120, 240, 300],
                        burst_attempt_limit=3,
                        retry_limit=None,
                        retry_owner="host",
                        native_request_retries=0,
                        native_stream_retries=0,
                        event_timeout="silent active generation is probed; explicit network retries are interrupted and require confirmed terminal receipt",
                        restart_simulator=False,
                        new_thread=False,
                        replay_actions=False,
                        active_turn_timeout_action="probe_same_turn",
                    ),
                    codex_image_max_edge=self.image_max_edge,
                    policy_images_resized=False,
                    baseline_full_conversation_available=False,
                ),
            )
            if self.decision_transport == "continuous_tool":
                path = self.workspace / "worker.json"
                value = json.loads(path.read_text())
                value.update(
                    decision_transport=self.decision_transport,
                    completed_turn_before_execution=False,
                    completed_bound_tool_request_before_execution=True,
                    decision_tool_pending_during_execution=True,
                    public_tool_view_required=True,
                )
                write_json(path, value)
        except BaseException:
            self.close()
            raise

    def run(self, rollout):
        from .decision_loop import run_decision_cycle

        return run_decision_cycle(self, rollout)

    def close(self):
        self.transport.close()
