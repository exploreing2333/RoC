import json

import pytest

from event_trigger.launcher.trajectory_timing import analyze, merge, subtract, duration, partition


def test_overlapping_nested_and_adjacent_intervals_are_counted_once():
    assert merge([(2, 5), (1, 3), (5, 8)]) == [[1, 8]]
    assert subtract([(0, 10)], [(2, 3), (4, 7)]) == [[0, 2], [3, 4], [7, 10]]
    value = partition([0, 10], dict(action=[(2, 7)], nested=[(3, 5)], other=[(6, 9)]))
    assert value == dict(
        action=5, nested=0, other=2, model_transport_and_unclassified_s=3
    )
    assert sum(value.values()) == 10


def event(ms, method, kind=None, identifier="a", tool=None):
    return dict(
        emittedAtMs=ms,
        method=method,
        params=dict(turnId="one", item=dict(type=kind, id=identifier, tool=tool)),
    )


def write(path, values):
    path.write_text("".join(json.dumps(v) + "\n" for v in values))
    return path


def test_continuous_turn_fault_does_not_subtract_prior_successful_execution(tmp_path):
    rpc = write(
        tmp_path / "rpc",
        [
            event(0, "turn/started"),
            event(2000, "item/started", "dynamicToolCall", tool="submit_decision"),
            event(8000, "item/completed", "dynamicToolCall", tool="submit_decision"),
            event(20000, "turn/started"),
            event(30000, "turn/completed"),
        ],
    )
    host = write(
        tmp_path / "host",
        [
            dict(
                event="decision_network_reconnecting", timestamp="1970-01-01T00:00:12Z"
            ),
            dict(event="decision_network_retry", timestamp="1970-01-01T00:00:13Z"),
            dict(event="decision_turn_started", timestamp="1970-01-01T00:00:20Z"),
        ],
    )
    value = analyze(
        rpc, host_events=host, result=dict(wall_seconds=30, native_success=True)
    )
    assert value["components"]["action_and_policy_service_s"] == 6
    assert value["components"]["observed_network_recovery_s"] == 8
    assert value["wall_minus_observed_recovery_s"] == 22
    assert value["net_queue_free_s"] is None
    assert sum(value["components"].values()) == 30


def test_fault_overlap_cannot_remove_useful_tool_time(tmp_path):
    rpc = write(
        tmp_path / "rpc",
        [
            event(0, "turn/started"),
            event(1000, "item/started", "dynamicToolCall", tool="submit_decision"),
            event(10000, "item/completed", "dynamicToolCall", tool="submit_decision"),
            event(15000, "turn/started"),
            event(20000, "turn/completed"),
        ],
    )
    host = write(
        tmp_path / "host",
        [dict(event="decision_network_retry", timestamp="1970-01-01T00:00:05Z")],
    )
    value = analyze(rpc, host_events=host, result=dict(wall_seconds=20))
    assert value["components"]["observed_network_recovery_s"] == 5
    assert value["components"]["action_and_policy_service_s"] == 9
    assert value["wall_minus_observed_recovery_s"] == 15


def test_incomplete_tools_and_open_recovery_do_not_become_complete_metrics(tmp_path):
    rpc = write(
        tmp_path / "rpc",
        [
            event(0, "turn/started"),
            event(1000, "item/started", "dynamicToolCall", tool="submit_decision"),
        ],
    )
    host = write(
        tmp_path / "host",
        [dict(event="decision_network_retry", timestamp="1970-01-01T00:00:05Z")],
    )
    value = analyze(rpc, host_events=host)
    assert not value["complete"] and value["open_recovery_intervals"] == 1
    assert value["counts"]["incomplete_tools"] == 1
    assert value["wall_minus_observed_recovery_s"] is None


def test_only_public_wait_calls_count_and_partial_last_line_is_ignored(tmp_path):
    rpc = write(
        tmp_path / "rpc", [event(0, "turn/started"), event(1000, "turn/completed")]
    )
    assert analyze(rpc)["counts"]["code_mode_wait_calls"] is None
    session = write(
        tmp_path / "session",
        [
            dict(type="response_item", payload=dict(type="reasoning", name="wait")),
            dict(type="response_item", payload=dict(type="function_call", name="wait")),
        ],
    )
    with session.open("a") as f:
        f.write('{"type":"response_item"')
    assert analyze(rpc, session_path=session)["counts"]["code_mode_wait_calls"] == 1


def test_clock_window_clips_nested_services_and_zero_time_start(tmp_path):
    rpc = write(
        tmp_path / "rpc", [event(1000, "turn/started"), event(10000, "turn/completed")]
    )
    host = write(
        tmp_path / "host",
        [
            dict(event="host_initialize_start", timestamp="1970-01-01T00:00:00Z"),
            dict(event="host_initialize_completed", timestamp="1970-01-01T00:00:02Z"),
            dict(event="episode_completed", timestamp="1970-01-01T00:00:09Z"),
        ],
    )
    value = analyze(rpc, host_events=host)
    assert value["observed_span_s"] == 9
    assert value["components"]["initialization_s"] == 2


def test_post_terminal_narration_and_network_failure_are_outside_episode(tmp_path):
    end = event(9000, "item/completed", "dynamicToolCall", tool="robodojo_execute")
    end["params"]["item"]["contentItems"] = [
        dict(type="inputText", text=json.dumps(dict(rollout_finished=True)))
    ]
    rpc = write(
        tmp_path / "rpc",
        [
            event(0, "turn/started"),
            event(1000, "item/started", "dynamicToolCall", "init", "robodojo_start"),
            event(2000, "item/completed", "dynamicToolCall", "init", "robodojo_start"),
            event(5000, "item/started", "dynamicToolCall", tool="robodojo_execute"),
            end,
            dict(
                emittedAtMs=12000,
                method="error",
                params=dict(error=dict(message="Reconnecting... network")),
            ),
            event(20000, "turn/completed"),
        ],
    )
    value = analyze(rpc, result=dict(wall_seconds=8, native_success=True))
    assert value["observed_span_s"] == 8
    assert value["counts"]["explicit_faults"] == 0
    assert value["wall_minus_observed_recovery_s"] == 8
    assert sum(value["components"].values()) == 8


def test_feedback_lag_requires_exact_current_text_and_ordered_images(tmp_path):
    view = json.dumps(
        dict(input={"request_id": "now"}, decision_contract={"mode": "approve"})
    )
    end = event(5000, "item/completed", "dynamicToolCall", tool="submit_decision")
    end["params"]["item"]["contentItems"] = [
        dict(type="inputText", text=view),
        dict(type="inputImage", imageUrl="data:image/png;base64,EXACT"),
    ]
    rpc = write(
        tmp_path / "rpc",
        [
            event(0, "turn/started"),
            event(1000, "item/started", "dynamicToolCall", tool="submit_decision"),
            end,
            event(20000, "turn/completed"),
        ],
    )

    def output(second, url):
        return dict(
            type="response_item",
            timestamp=f"1970-01-01T00:00:{second:02d}Z",
            payload=dict(
                type="custom_tool_call_output",
                output=[
                    dict(type="input_text", text=view),
                    dict(type="input_image", image_url=url),
                ],
            ),
        )

    session = write(
        tmp_path / "session",
        [output(6, "WRONG"), output(12, "data:image/png;base64,EXACT")],
    )
    value = analyze(rpc, session_path=session)
    assert value["feedback_delivery"]["matched_views"] == 1
    assert value["feedback_delivery"]["total_lag_s"] == 7
