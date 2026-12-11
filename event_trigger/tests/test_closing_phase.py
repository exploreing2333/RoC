"""Synthetic command histories only; no robot, scene, model or rollout."""

from dataclasses import asdict

import numpy as np
import pytest

from event_trigger.engine.closing_phase import (
    CLOSING_COMPARISON_TOLERANCE,
    CLOSING_DROP_THRESHOLD,
    MAX_SCAN_ACTIONS,
    scan,
    update_observed,
)

CONTEXT = ("system0", 3, "s2_idx1", 1, "Move the tool")


def command(left, right=1.0, *, dtype=np.float32):
    action = np.zeros(14, dtype=dtype)
    action[[6, 13]] = left, right
    return action


def observed(*openings, context=CONTEXT):
    state = None
    for values in openings:
        state = update_observed(state, np.asarray(values, dtype=np.float32), context)
    return state


def test_stale_open_peak_cannot_turn_closed_hand_jitter_into_closing_trend():
    state = observed((1.0, 1.0), (0.1, 1.0))
    assert state.arms[0].peak == pytest.approx(0.1)
    for serial in (4, 5, 6):
        assert scan(state, [command(0.0999)], serial, ()) == []
    for opening in (0.0999, 0.0998, 0.0997):
        state = update_observed(state, (opening, 1.0), CONTEXT)
        assert scan(state, [command(opening - 0.0001)], 7, ()) == []


def test_consumed_onset_does_not_accumulate_later_observed_jitter():
    state = observed((1.0, 1.0), (0.99, 1.0), (0.98, 1.0))
    assert not state.arms[0].beginning
    for opening in (0.975, 0.97, 0.965, 0.96):
        state = update_observed(state, (opening, 1.0), CONTEXT)
        assert scan(state, [command(opening - 0.0001)], 8, ()) == []


def test_small_observed_beginning_accumulates_with_imminent_decline():
    state = observed((1.0, 1.0), (0.995, 1.0), (0.99, 1.0), (0.985, 1.0))
    rows = scan(state, [command(0.98)], 9, ())
    assert len(rows) == 1
    assert rows[0] == dict(
        arm="left",
        action_offset=0,
        command_peak=1.0,
        command_after=float(np.float32(0.98)),
        cumulative_drop=1.0 - float(np.float32(0.98)),
        key=[9, "left", "closing_trend"],
    )
    assert rows[0]["cumulative_drop"] == pytest.approx(0.02, abs=1e-7)
    assert state.arms[0].beginning
    assert scan(state, [command(0.985), command(0.99)], 9, ()) == []


def test_unchanged_observations_preserve_unconsumed_small_drop():
    state = observed((1.0, 1.0), (0.99, 1.0))
    for _ in range(5):
        updated = update_observed(state, (np.float32(0.99), 1.0), CONTEXT)
        assert updated == state
        state = updated
    assert scan(state, [command(0.98)], 10, ())[0]["command_peak"] == 1.0


def test_small_reversals_preserve_net_observed_onset_drop():
    state = observed((1.0, 1.0), (0.99, 1.0), (0.995, 1.0), (0.989, 1.0))
    assert scan(state, [command(0.98)], 11, ())[0]["command_peak"] == 1.0


def test_observed_onset_is_consumed_even_when_no_candidate_was_scanned():
    state = observed((1.0, 1.0), (0.99, 1.0), (0.98, 1.0), (0.1, 1.0))
    assert scan(state, [command(0.0999)], 12, ()) == []


def test_fresh_meaningful_chunk_narrowing_is_allowed_after_consumed_onset():
    state = observed((1.0, 1.0), (0.1, 1.0))
    rows = scan(state, [command(0.09), command(0.08)], 13, ())
    assert len(rows) == 1
    assert rows[0]["action_offset"] == 1
    assert rows[0]["command_peak"] == pytest.approx(0.1)
    assert rows[0]["cumulative_drop"] == pytest.approx(0.02, abs=1e-7)


@pytest.mark.parametrize("reopened", [0.12, 0.15, 0.6])
def test_meaningful_observed_reopen_rearms_accumulated_narrowing(reopened):
    state = observed((1.0, 1.0), (0.1, 1.0), (reopened, 1.0), (reopened - 0.01, 1.0))
    assert state.arms[0].beginning
    rows = scan(state, [command(reopened - 0.02)], 14, ())
    assert len(rows) == 1
    assert rows[0]["command_peak"] == pytest.approx(reopened)
    assert rows[0]["cumulative_drop"] == pytest.approx(0.02, abs=1e-7)


def test_small_observed_reopens_accumulate_from_cycle_trough():
    state = observed(
        (1.0, 1.0), (0.1, 1.0), (0.05, 1.0), (0.06, 1.0), (0.07, 1.0), (0.06, 1.0)
    )
    rows = scan(state, [command(0.05)], 15, ())
    assert rows[0]["command_peak"] == pytest.approx(0.07)
    assert rows[0]["cumulative_drop"] == pytest.approx(0.02, abs=1e-7)


def test_subthreshold_reopen_does_not_revive_cross_observation_accumulation():
    state = observed((1.0, 1.0), (0.1, 1.0), (0.119, 1.0), (0.109, 1.0))
    assert not state.arms[0].beginning
    assert scan(state, [command(0.099)], 16, ()) == []


def test_future_candidate_opening_establishes_only_a_local_scan_peak():
    state = observed((1.0, 1.0), (0.1, 1.0))
    before = asdict(state)
    actions = [command(0.13), command(0.12), command(0.11)]
    original = [action.copy() for action in actions]
    rows = scan(state, actions, 17, ())
    assert rows[0]["action_offset"] == 2
    assert rows[0]["command_peak"] == pytest.approx(0.13)
    assert asdict(state) == before
    for action, expected in zip(actions, original):
        np.testing.assert_array_equal(action, expected)
    state = update_observed(state, (np.float32(0.1), 1.0), CONTEXT)
    assert asdict(state) == before
    assert scan(state, [command(0.0999)], 18, ()) == []


def test_candidate_peak_and_suppressed_cue_cannot_contaminate_observed_onset():
    state = observed((0.7, 1.0), (0.69, 1.0))
    before = asdict(state)
    assert (
        scan(state, [command(1.0), command(0.9)], 19, {(19, "left", "closing_trend")})
        == []
    )
    assert asdict(state) == before
    assert scan(state, [command(0.68)], 20, ())[0]["command_peak"] == pytest.approx(0.7)


def test_arm_cycles_are_independent():
    state = observed((1.0, 1.0), (0.1, 0.99))
    rows = scan(state, [command(0.0999, 0.98)], 21, ())
    assert [row["arm"] for row in rows] == ["right"]
    state = update_observed(state, (0.12, 0.1), CONTEXT)
    state = update_observed(state, (0.11, 0.1), CONTEXT)
    rows = scan(state, [command(0.1, 0.0999)], 22, ())
    assert [row["arm"] for row in rows] == ["left"]
    assert rows[0]["command_peak"] == pytest.approx(0.12)


@pytest.mark.parametrize(
    "field,replacement",
    [
        (0, "gpt"),
        (1, 4),
        (2, "s3_idx1"),
        (3, 2),
        (4, "Move another tool"),
    ],
)
def test_owner_and_goal_identity_changes_reset_both_arms(field, replacement):
    state = observed((1.0, 1.0), (0.99, 0.99))
    assert len(scan(state, [command(0.98, 0.98)], 23, ())) == 2
    context = list(CONTEXT)
    context[field] = replacement
    reset = update_observed(state, (0.99, 0.99), tuple(context))
    assert reset.context == tuple(context)
    assert scan(reset, [command(0.98, 0.98)], 23, ()) == []
    assert len(scan(reset, [command(0.97, 0.97)], 23, ())) == 2


def test_scope_reset_clears_consumed_cycle_for_a_fresh_observed_beginning():
    state = observed((1.0, 1.0), (0.1, 0.1))
    assert all(not arm.beginning for arm in state.arms)
    context = ("system0", 4, "s3_idx2", 2, "Move the tool")
    reset = update_observed(state, (0.1, 0.1), context)
    reset = update_observed(reset, (0.09, 0.09), context)
    rows = scan(reset, [command(0.08, 0.08)], 33, ())
    assert [row["arm"] for row in rows] == ["left", "right"]
    assert all(row["command_peak"] == pytest.approx(0.1) for row in rows)


def test_each_observed_physical_step_is_ingested_once_and_scope_reset_wins():
    state = update_observed(None, (1.0, 1.0), CONTEXT, physical_step=40)
    state = update_observed(state, (0.99, 1.0), CONTEXT, physical_step=41)
    duplicate = update_observed(state, (1.0, 1.0), CONTEXT, physical_step=41)
    assert duplicate is state
    assert scan(duplicate, [command(0.98)], 24, ())[0]["command_peak"] == 1.0
    consumed = update_observed(state, (0.1, 1.0), CONTEXT, physical_step=42)
    assert scan(consumed, [command(0.0999)], 25, ()) == []
    reset = update_observed(
        state, (0.99, 1.0), ("new_owner_and_goal",), physical_step=41
    )
    assert scan(reset, [command(0.98)], 24, ()) == []
    with pytest.raises(ValueError, match="cannot decrease"):
        update_observed(consumed, (1.0, 1.0), CONTEXT, physical_step=41)


def test_observed_update_returns_new_state_without_modifying_previous_history():
    state = observed((1.0, 1.0))
    before = asdict(state)
    updated = update_observed(state, (0.99, 0.1), CONTEXT)
    assert updated != state
    assert asdict(state) == before
    assert updated.arms[0].beginning
    assert not updated.arms[1].beginning


@pytest.mark.parametrize(
    "drop,expected",
    [
        (0.02, True),
        (0.02 - CLOSING_COMPARISON_TOLERANCE / 2, True),
        (0.02 - 2 * CLOSING_COMPARISON_TOLERANCE, False),
    ],
)
def test_meaningful_threshold_uses_float32_epsilon(drop, expected):
    state = observed((1.0, 1.0))
    rows = scan(state, [command(1.0 - drop, dtype=np.float64)], 26, ())
    assert bool(rows) is expected
    assert CLOSING_DROP_THRESHOLD == 0.02
    assert CLOSING_COMPARISON_TOLERANCE == float(np.finfo(np.float32).eps)


def test_observed_float32_threshold_consumes_peak_before_subsequent_jitter():
    state = observed((1.0, 1.0), (0.98, 1.0))
    assert not state.arms[0].beginning
    assert scan(state, [command(0.9799)], 27, ()) == []


def test_cue_requires_actual_within_chunk_decrease_not_holding_or_opening():
    state = observed((1.0, 1.0), (0.1, 1.0))
    assert (
        scan(state, [command(0.1), command(0.7), command(0.7), command(0.8)], 28, ())
        == []
    )
    assert scan(state, [], 28, ()) == []
    # Reach the .02 comparison boundary within float32 epsilon, but decrease
    # by less than 1e-9. That numerical change still cannot create a cue.
    current = 1.0 - (0.02 - CLOSING_COMPARISON_TOLERANCE - 5e-10)
    state = update_observed(None, (1.0, 1.0), CONTEXT)
    state = update_observed(state, (current, 1.0), CONTEXT)
    assert state.arms[0].beginning
    assert scan(state, [command(current - 6e-10, dtype=np.float64)], 28, ()) == []
    assert len(scan(state, [command(current - 2e-9, dtype=np.float64)], 28, ())) == 1


def test_scan_is_bounded_by_32_and_callers_native_horizon():
    state = observed((1.0, 1.0))
    actions = [command(1.0) for _ in range(MAX_SCAN_ACTIONS)] + [command(0.9)]
    assert scan(state, actions, 29, ()) == []
    actions[MAX_SCAN_ACTIONS - 1] = command(0.9)
    assert scan(state, actions, 29, ())[0]["action_offset"] == 31
    assert scan(state, actions[:31], 29, ()) == []

    def bounded_queue():
        yield from [command(1.0) for _ in range(MAX_SCAN_ACTIONS)]
        raise AssertionError("The scan consumed a command beyond its bound")

    assert scan(state, bounded_queue(), 29, ()) == []


def test_approved_keys_preserve_exact_chunk_arm_kind_and_existing_row_fields():
    state = observed((1.0, 1.0))
    actions = [command(0.99, 0.97), command(0.98, 0.96), command(0.8, 0.8)]
    rows = scan(state, actions, 30, {(30, "left", "closing_trend")})
    assert [row["arm"] for row in rows] == ["right"]
    assert rows[0]["action_offset"] == 0
    assert rows[0]["key"] == [30, "right", "closing_trend"]
    assert set(rows[0]) == {
        "arm",
        "action_offset",
        "command_peak",
        "command_after",
        "cumulative_drop",
        "key",
    }
    stale_or_other = {(29, "left", "closing_trend"), (30, "right", "descent")}
    rows = scan(state, actions, 30, stale_or_other)
    assert [row["arm"] for row in rows] == ["left", "right"]
    assert [row["action_offset"] for row in rows] == [1, 0]
    assert scan(state, actions, 30, stale_or_other) == rows


def test_opening_commands_are_clipped_to_native_normalized_range():
    state = update_observed(None, (1.2, -0.2), CONTEXT)
    rows = scan(state, [command(0.98, -0.3)], 31, ())
    assert [row["arm"] for row in rows] == ["left"]
    assert rows[0]["command_peak"] == 1.0
    assert state.arms[1].opening == 0.0


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_observed_and_candidate_openings_are_rejected(invalid):
    with pytest.raises(ValueError, match="finite"):
        update_observed(None, (invalid, 1.0), CONTEXT)
    state = observed((1.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        scan(state, [command(invalid)], 32, ())
