"""Cross-package transactions with synthetic neural outputs and local transport."""

from collections import deque
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from event_trigger.bindings import System0Interface, attached_system05
from event_trigger.interfaces import check_system05
from monitor.client import MonitorClient, _append_source_frames, _serialize_condition
from monitor.conditioner import FrozenMonitorConditioner
from policy.action_ensembler import ActionEnsembler
from policy.memory import OnlineInitRecentFrames
from policy.provider import MonitoredPolicy


@pytest.fixture
def monitor_pair():
    core = FrozenMonitorConditioner.__new__(FrozenMonitorConditioner)
    torch.nn.Module.__init__(core)
    core.model = torch.nn.Linear(1, 1)
    core.numeric_stride, core.planner_query_stride = 1, 8
    core.frame_sampling = "taskstart1_transition4_subtask3"
    core.planner_protocol = "cortex_progress_planner"
    core.progress_target_space = "local"
    core.event_instance_memory = False
    core.monitor_etg_decode_gate, core.monitor_transactional_mode = True, False
    core.hidden_dim = core.num_layers = 1
    core.tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text.encode()))
    core.reset()
    core.advance = False

    def heads(sample, device):
        return torch.zeros(1, 10), torch.tensor(
            [[0.0, 5.0]] if core.advance else [[5.0, 0.0]]
        )

    def generate(sample, device):
        current = core.planner_states[0].current_subtask
        payload = {
            "current_subtask": "Second operation" if current else "First operation",
            "memory_update": current,
        }
        return (*heads(sample, device), json.dumps(payload), payload, None, True)

    core._monitor_forward_heads, core._monitor_generate = heads, generate
    client = MonitorClient.__new__(MonitorClient)
    torch.nn.Module.__init__(client)
    client._lock = threading.RLock()
    client._last_sent_frame = -1
    client._last_pending_transition = None
    client.runtime_receipt = {}
    history = []

    def request(message):
        operation = message["op"]
        if operation == "enable_etg_language_gate":
            return {"language_generation": core.enable_etg_language_gate()}
        if operation == "enable_transactional_monitor":
            core.enable_monitor_transactional_mode()
            return {}
        if operation == "forward":
            _append_source_frames(history, message)
            condition = core(
                tasks=[message["instruction"]],
                frames=[history],
                states=[()],
                history_indices=[torch.arange(len(history))],
                source_task_names=[message["source_task_name"]],
            )
        elif operation == "commit_transition":
            condition = core.commit_monitor_transition(
                proposal_id=message["proposal_id"],
                task=message["instruction"],
                source_task_name=message["source_task_name"],
                frame_history=history,
            )
        else:
            raise AssertionError(f"Unexpected operation: {operation}")
        return {
            "condition": _serialize_condition(condition),
            "pending_transition": core.monitor_pending_transition(),
            "source_history": core._monitor_source_receipt(),
        }

    client._request = request
    return core, client


@pytest.mark.parametrize("episode", ["episode_alpha", "unseen_identifier"])
def test_monitor_proposal_commits_through_controller_and_invalidates_policy(
    monitor_pair, episode
):
    core, client = monitor_pair
    raw = MonitoredPolicy.__new__(MonitoredPolicy)
    raw.conditioner = client
    raw.task_name, raw.episode_index = episode, 0
    raw._progress_futures, raw._progress_gate_limits = {}, {}
    raw._event_images = {}
    raw.event_anchors = OnlineInitRecentFrames()
    raw.action_ensembler = ActionEnsembler()
    raw.action_ensembler.add_actions(np.ones((32, 14)), 0)
    raw.pending_actions = deque(np.ones((32, 14)))
    raw._action_committed_idx = raw._ensemble_committed_idx = 0
    raw._deferred_progress_committed_idx = None
    controller = System0Interface(raw)
    check_system05(controller.conditioner)
    assert attached_system05(system0=raw, options={}) is client
    assert controller.conditioner.enable_etg_language_gate()["mode"] == "etg_first"
    controller.enable_transactional_subtask_commit()

    frames = []
    for step in range(11):
        raw.step_count = step
        frames.append(np.full((4, 4, 3), step, dtype=np.uint8))
        raw.event_anchors.observe(step, frames[-1])
        core.advance = step == 10
        condition = client(
            tasks=["Follow the supplied instruction"],
            frames=[frames],
            states=[()],
            history_indices=[torch.arange(step + 1)],
            source_task_names=[episode],
        )
        raw._apply_progress_gate(condition, env_step=step)

    proposal = controller.pending_subtask_transition()
    assert proposal is not None and condition.planner_committed_idx == 0
    assert len(raw.pending_actions) == 32
    assert raw.event_anchors.subtask_start == 0
    with pytest.raises(ValueError, match="Stale"):
        controller.commit_pending_subtask_transition(
            proposal_id="stale", instruction="Follow the supplied instruction"
        )
    assert len(raw.pending_actions) == 32

    committed = controller.commit_pending_subtask_transition(
        proposal_id=proposal["proposal_id"],
        instruction="Follow the supplied instruction",
    )
    assert committed.planner_committed_idx == 1
    assert committed.execution_history == ("First operation",)
    assert not raw.pending_actions and not raw.action_ensembler.action_cache
    assert controller.pending_subtask_transition() is None
    assert core.planner_states[0].last_frame == 10
    raw._apply_progress_gate(committed, env_step=10, semantic_commit=True)
    assert raw.event_anchors.subtask_start == 10
    assert raw._action_committed_idx is None
    with pytest.raises(RuntimeError, match="No Monitor"):
        controller.commit_pending_subtask_transition(
            proposal_id=proposal["proposal_id"],
            instruction="Follow the supplied instruction",
        )
