from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from monitor.conditioner import FrozenMonitorConditioner
from monitor.configs.experiment_configs import LossConfig
from monitor.dataset import c51_targets, ProgressDataset
from monitor.temporal import taskstart1_transition4_subtask3_layout
from monitor.trainers.subtask_rbm_trainer import SubtaskRBMTrainer


def monitor_double():
    monitor = FrozenMonitorConditioner.__new__(FrozenMonitorConditioner)
    torch.nn.Module.__init__(monitor)
    monitor.model = torch.nn.Linear(1, 1)
    monitor.numeric_stride = 1
    monitor.planner_query_stride = 8
    monitor.frame_sampling = "taskstart1_transition4_subtask3"
    monitor.planner_protocol = "cortex_progress_planner"
    monitor.progress_target_space = "local"
    monitor.event_instance_memory = False
    monitor.monitor_etg_decode_gate = True
    monitor.monitor_transactional_mode = False
    monitor.hidden_dim = monitor.num_layers = 1
    monitor.tokenizer = SimpleNamespace(
        encode=lambda text, **kw: [ord(c) for c in text]
    )
    monitor.reset()
    monitor.enable_monitor_transactional_mode()
    monitor.advance = False
    monitor.decode_calls = 0

    def heads(sample, device):
        return torch.zeros(1, 10), torch.tensor(
            [[0.0, 5.0]] if monitor.advance else [[5.0, 0.0]]
        )

    def generate(sample, device):
        monitor.decode_calls += 1
        current = monitor.planner_states[0].current_subtask
        payload = {
            "current_subtask": "Continue the next operation."
            if current
            else "Perform the first operation.",
            "memory_update": current,
        }
        progress, gate = heads(sample, device)
        return progress, gate, json.dumps(payload), payload, None, True

    monitor._monitor_forward_heads = heads
    monitor._monitor_generate = generate
    return monitor


@pytest.mark.parametrize("source", ["episode_alpha", "unseen_identifier"])
def test_gate_proposes_and_commits_once_without_advancing_source_clock(source):
    monitor = monitor_double()
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)]

    def forward():
        return monitor._forward_monitor(
            task="Follow the supplied instruction.",
            source_task_name=source,
            frame_history=frames,
            query_frame=len(frames) - 1,
        )

    initial = forward()
    assert initial.planner_committed_idx == 0 and monitor.decode_calls == 1
    frames.append(frames[0].copy())
    assert not forward().language_invoked
    assert monitor.decode_calls == 1
    monitor.advance = True
    frames.append(frames[0].copy())
    proposed = forward()
    pending = monitor.monitor_pending_transition()
    assert proposed.state_event == "transition_proposed" and pending is not None
    assert monitor.planner_states[0].committed_idx == 0
    frames.append(frames[0].copy())
    assert forward().state_event == "pending_transition_hold"
    assert monitor.decode_calls == 2
    with pytest.raises(ValueError, match="Stale"):
        monitor.commit_monitor_transition(
            proposal_id="stale",
            task="goal",
            source_task_name=source,
            frame_history=frames,
        )
    result = monitor.commit_monitor_transition(
        proposal_id=pending["proposal_id"],
        task="goal",
        source_task_name=source,
        frame_history=frames,
    )
    assert result.planner_committed_idx == 1 and len(result.execution_history) == 1
    assert monitor.planner_states[0].last_frame == 3 and monitor.decode_calls == 2
    assert monitor.monitor_pending_transition() is None
    with pytest.raises(RuntimeError, match="No Monitor"):
        monitor.commit_monitor_transition(
            proposal_id=pending["proposal_id"],
            task="goal",
            source_task_name=source,
            frame_history=frames,
        )


@pytest.mark.parametrize(
    "frame,start,history",
    [(0, 0, []), (7, 0, []), (30, 24, [4, 8, 16]), (100, 90, [2, 20, 45, 70])],
)
def test_temporal_layout_is_causal_and_preserves_current(frame, start, history):
    indices, valid, progress_valid = taskstart1_transition4_subtask3_layout(
        frame, start, history, preserve_fixed_first_with_masked_padding=True
    )
    assert len(indices) == len(valid) == 8
    assert all(0 <= index <= frame for index in indices)
    assert indices[0] == 0 and indices[-1] == frame
    assert any(progress_valid)


def test_c51_projection_and_jsonl_data_contract(tmp_path):
    from PIL import Image

    values = torch.tensor([0.0, 0.5, 1.0])
    targets = c51_targets(values)
    torch.testing.assert_close(targets.sum(-1), torch.ones(3))
    torch.testing.assert_close(targets @ torch.linspace(0, 1, 10), values)
    with pytest.raises(ValueError):
        c51_targets([1.2])
    Image.new("RGB", (4, 4)).save(tmp_path / "frame.png")
    row = {
        "trajectory": {"frame_paths": ["frame.png"], "target_progress": [0.5]},
        "sample_role": "cortex_initial",
    }
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    sample = ProgressDataset(manifest)[0]
    assert sample.trajectory.frames.shape == (1, 4, 4, 3)
    assert sample.trajectory.target_progress.shape == (1, 10)


def test_joint_objective_routes_gradients_to_active_rows():
    trainer = object.__new__(SubtaskRBMTrainer)
    trainer.config = SimpleNamespace(
        data=SimpleNamespace(balanced_groups=False),
        loss=LossConfig(
            progress_loss_type="discrete",
            progress_discrete_bins=10,
            subtask_etg_decision_loss_weight=1.0,
            subtask_internal_transition_language_fraction=0.24,
            subtask_late_keep_loss_multiplier=1.25,
        ),
    )
    progress = torch.zeros(4, 1, 10, requires_grad=True)
    gate = torch.zeros(4, 2, requires_grad=True)
    language = torch.ones(4, 2, requires_grad=True)
    output = SimpleNamespace(
        progress_logits=progress, etg_decision_logits=gate, lm_token_loss_map=language
    )
    batch = dict(
        planner_protocol_id=torch.full((4,), 6),
        target_progress=c51_targets([0.0, 0.8, 1.0, 1.0]).unsqueeze(1),
        padding_mask=torch.ones(4, 1),
        target_progress_mask=torch.ones(4),
        predict_last_frame_mask=torch.ones(4, 1),
        sample_role_id=torch.tensor([67, 68, 69, 70]),
        target_done=torch.tensor([False, False, True, True]),
        target_task_done=torch.tensor([False, False, False, True]),
        event_supervision_weight=torch.ones(4),
        instruction_token_mask=torch.ones(4, 3),
    )
    loss = trainer.compute_loss(
        lambda **kw: output, dict(progress_inputs=batch, num_progress=4)
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert progress.grad.abs().sum(-1).gt(0).all()
    assert gate.grad[0].eq(0).all() and gate.grad[1:].abs().sum(-1).gt(0).all()
    assert language.grad[1].eq(0).all() and language.grad[[0, 2, 3]].gt(0).all()
