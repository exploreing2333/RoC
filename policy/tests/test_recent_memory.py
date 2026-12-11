import torch
from policy.memory import OnlineInitRecentFrames


def encode(frame):
    return torch.full((1, 4, 1, 2, 2), float(frame))


def test_exact_recent_frame_never_crosses_subtask_init_survives():
    memory = OnlineInitRecentFrames()
    for t in range(35):
        memory.observe(t, t)
        if t in (0, 12, 32):
            # Same caption with a new committed subtask index is still a boundary.
            memory.consume(t, [1], current_step=t, subtask="press", subtask_id=t)
        z, valid, steps = memory.model_inputs(encode)
        start = 0 if t < 12 else 12 if t < 32 else 32
        expected = t - 8 if t - 8 >= start else -1
        assert steps == [0, expected]
        assert valid.tolist() == [[True, expected >= 0]]
        assert z[:, :, 0].eq(0).all()
        assert z[:, :, 1].eq(expected if expected >= 0 else 0).all()
        assert len(memory.frames) <= 10
        assert len(memory.latents) <= 10
    memory.reset()
    assert memory.current_step == -1 and not memory.frames


def test_delayed_subtask_update_uses_its_source_boundary():
    memory = OnlineInitRecentFrames()
    for t in range(13):
        memory.observe(t, t)
        if t == 0:
            memory.consume(0, [1], current_step=t, subtask="first", subtask_id=0)
    memory.consume(8, [2], current_step=12, subtask="second", subtask_id=1)
    assert memory.model_inputs(encode)[2] == [0, -1]
    for t in range(13, 17):
        memory.observe(t, t)
    assert memory.model_inputs(encode)[2] == [0, 8]


def test_recent_memory_uses_the_same_mosaic_transform_as_current_rgb():
    from types import SimpleNamespace
    from policy.provider import MonitoredPolicy

    policy = MonitoredPolicy.__new__(MonitoredPolicy)
    policy.init_frame_anchor_only, policy.init_recent_frames = False, True
    policy.device, policy.dtype = "cpu", torch.float32
    calls = []
    expected = torch.randn(1, 3, 16, 16)

    def transform(frames):
        calls.append(frames)
        return expected

    def wrong_transform(frames):
        raise AssertionError(
            "Init+recent must use the original current-image camera mosaic."
        )

    policy._preprocess_vae_frames = transform
    policy._event_mosaic = wrong_transform
    policy.model = SimpleNamespace(
        _encode_input_image_latents_tensor=lambda **kw: kw["input_image"]
    )
    cameras = {"frame": 12}
    actual = policy._encode_event_frame(cameras)
    assert torch.equal(actual, expected) and calls == [[cameras]]


def test_terminal_drain_accepts_last_observation_without_inventing_a_frame():
    memory = OnlineInitRecentFrames()
    for t in range(10):
        memory.observe(t, t)
    memory.consume(0, [1], current_step=9, subtask="first", subtask_id=0)
    memory.consume(9, [2], current_step=10, subtask="second", subtask_id=1)
    assert memory.current_step == 9 and memory.subtask_start == 9
    assert memory.model_inputs(encode)[2] == [0, -1]


def test_strict_replan_keeps_actions_and_updates_subtask_memory_boundary():
    from collections import deque
    from concurrent.futures import Future
    from types import SimpleNamespace
    import pytest
    from policy.provider import MonitoredPolicy

    policy = MonitoredPolicy.__new__(MonitoredPolicy)
    policy.strict_replan_chunks = True
    policy.init_recent_frames = True
    policy.event_anchors = OnlineInitRecentFrames()
    policy._event_images = {}
    for t in range(13):
        policy.event_anchors.observe(t, t)
    policy.event_anchors.consume(0, [1], current_step=12, subtask="first", subtask_id=0)
    policy.pending_actions = deque(range(20))
    policy._action_committed_idx = 0
    policy._deferred_progress_committed_idx = None
    policy.step_count, policy.episode_index = 12, 0
    future = Future()
    new_condition = SimpleNamespace(
        planner_committed_idx=1,
        subtask_token_ids=torch.tensor([2]),
        current_subtask="second",
    )
    future.set_result(new_condition)
    policy._progress_futures = {8: future}
    policy._progress_gate_limits = {}
    assert policy._collect_completed_progress() is False
    assert list(policy.pending_actions) == list(range(20))
    assert policy._latest_progress_condition is new_condition
    assert policy.event_anchors.subtask_start == 8
    assert policy.event_anchors.model_inputs(encode)[2] == [0, -1]
    assert not policy._progress_futures
    policy.inference_count, policy.replan_steps = 1, 32
    with pytest.raises(RuntimeError, match="strict replan boundary"):
        policy._infer_action_chunk("", new_condition, None)
