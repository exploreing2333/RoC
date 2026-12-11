"""Evidence references cannot turn future commits or old claims into facts."""

import json

from event_trigger.engine.press_reference import latest_reference, attach


def fixture():
    packet = dict(
        step_id=40,
        system05=dict(committed_idx=3, current_subtask="press"),
        press_review={},
        mixed_control=dict(press_stroke=dict(arm="left")),
    )
    commits = [
        dict(
            advance=True,
            at_step=end,
            from_committed_idx=i,
            to_committed_idx=i + 1,
            completed_subtasks=[label],
            evidence={},
        )
        for i, end, label in [
            (0, 10, "press"),
            (1, 20, "move"),
            (2, 30, "press"),
            (3, 40, "press"),
        ]
    ]
    rows = [
        dict(
            after_step_id=ack,
            after_eef={
                "left": dict(
                    position=[0.1, 0.2, z], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0]
                )
            },
        )
        for ack, z in [
            (5, 0.1),
            (15, 0.1),
            (25, 0.9),
            (29, 0.95),
            (35, 0.96),
            (40, 0.01),
        ]
    ]
    return packet, rows, commits


def test_one_past_matching_occurrence_excludes_same_ack_current_commit_and_unrelated_motion():
    packet, rows, commits = fixture()
    result = latest_reference(packet, rows, commits)
    assert result["stage_index"] == 2
    assert result["actual_ack_range"] == [21, 30]
    assert result["low_ack"] == 25 and result["low_eef"]["position"][2] == 0.9
    assert result["basis"] == "actor_claimed_completion"
    assert "verified" not in result
    commits[2]["evidence"] = dict(
        completion_basis="policy_trusted", effect_status="unverified"
    )
    assert (
        latest_reference(packet, rows, commits)["basis"] == "policy_trusted_unverified"
    )


def test_missing_or_other_stage_evidence_does_not_add_a_reference():
    packet, rows, commits = fixture()
    packet["system05"]["current_subtask"] = "other"
    assert latest_reference(packet, rows, commits) is None
    packet["system05"]["current_subtask"] = "press"
    assert latest_reference(packet, [], commits) is None
    packet["mixed_control"] = {}
    assert latest_reference(packet, rows, commits) is None


def test_native_and_public_views_share_reference_without_mutating_history(tmp_path):
    from copy import deepcopy
    from event_trigger.engine.actor_observation import actor_observation

    packet, rows, commits = fixture()
    (tmp_path / "stage_commits.json").write_text(json.dumps(commits))
    packet.update(
        images=[],
        episode_experience=dict(
            manifest_path=str(tmp_path / "experience/manifest.json")
        ),
        supervisor_history_path="public-history",
    )
    attach(packet, rows)
    before = deepcopy(packet)
    public = actor_observation(
        packet,
        policy_history=[],
        transitions=rows,
        delivered_segments=0,
        full_observation_path="public-observation",
    )
    assert public["press_review"]["comparison_reference"]["low_ack"] == 25
    assert public["press_review"] == packet["press_review"]
    assert packet == before
    public["press_review"]["comparison_reference"]["low_eef"]["position"][2] = -1
    assert rows[2]["after_eef"]["left"]["position"][2] == 0.9
    # It is passive: packets without a press review do not acquire one.
    packet.pop("press_review")
    attach(packet, rows)
    assert "press_review" not in packet


def test_loading_context_places_actual_preparation_beside_exact_unexecuted_intent():
    from event_trigger.engine.press_reference import loading_context

    packet, rows, _ = fixture()
    packet["mixed_control"].update(
        entry_step_id=20, press_stroke=dict(arm="left", acks=[25, 29, 35])
    )
    packet["system0_proposal"] = dict(
        proposal_id="current-only",
        eef_trajectory=[
            {
                "left": dict(position=[0.1, 0.2, z]),
                "right": dict(position=[0.3, 0.4, 1.0]),
            }
            for z in (0.95, 0.92, 0.94)
        ],
    )
    before = json.dumps(packet, sort_keys=True)
    result = loading_context(packet, rows)
    assert result["actual_landmarks_mm"] == [
        [25, 100.0, 200.0, 900.0],
        [29, 100.0, 200.0, 950.0],
        [35, 100.0, 200.0, 960.0],
    ]
    assert result["unexecuted_candidate_lows"]["left"] == dict(
        command=2, position_mm=[100.0, 200.0, 920.0]
    )
    assert result["proposal_id"] == "current-only"
    assert "success" not in result and "contact" not in result
    assert json.dumps(packet, sort_keys=True) == before
    packet["current_eef"] = {
        "left": dict(position=[0.1, 0.2, 0.96]),
        "right": dict(position=[0.3, 0.4, 1.0]),
    }
    packet["system0_proposal"] = dict(
        proposal_id="current-only",
        candidate_motion_columns=[
            f"{arm}_native_EEF_delta_um_{axis}"
            for arm in ("left", "right")
            for axis in "xyz"
        ],
        candidate_full_motion_table=[
            [0, 0, -10000, 0, 0, 0],
            [0, 0, -40000, 0, 0, 0],
            [0, 0, -20000, 0, 0, 0],
        ],
    )
    assert loading_context(packet, rows) == result
    packet.pop("system0_proposal")
    assert loading_context(packet, rows) is None


def test_signed_motion_comparison_separates_candidate_progress_from_reference_depth():
    from copy import deepcopy
    from event_trigger.engine.press_reference import reference_motion

    packet = dict(
        step_id=50,
        current_eef={
            "left": dict(
                position=[0.1, 0.2, 0.96], quaternion_wxyz=[2.0, 0.0, 0.0, 0.0]
            )
        },
        press_review=dict(
            loading_context=dict(
                unexecuted_candidate_lows={
                    "left": dict(position_mm=[100.0, 200.0, 970.0])
                }
            )
        ),
    )
    ref = dict(
        arm="left",
        low_ack=10,
        basis="policy_trusted_unverified",
        low_eef=dict(position=[0.1, 0.2, 0.90], quaternion_wxyz=[-1.0, 0.0, 0.0, 0.0]),
    )
    before = deepcopy((packet, ref))
    result = reference_motion(packet, ref)
    assert result["current_to_reference_along_load_mm"] == 60.0
    assert result["candidate_to_reference_along_load_mm"] == 70.0
    assert result["candidate_extra_loading_from_current_mm"] == -10.0
    assert result["current_lateral_from_reference_mm"] == 0.0
    assert result["current_orientation_from_reference_deg"] == 0.0
    assert (packet, ref) == before  # No receipt, target, verdict or mutation.


def test_motion_comparison_rotates_with_declared_loading_axis_and_keeps_lateral_motion():
    from event_trigger.engine.press_reference import reference_motion

    packet = dict(
        step_id=50,
        current_eef={"left": dict(position=[0.90, 0.2, 0.3])},
        press_review=dict(
            loading_directions={"left": [1.0, 0.0, 0.0]},
            loading_context=dict(
                unexecuted_candidate_lows={
                    "left": dict(position_mm=[920.0, 203.0, 304.0])
                }
            ),
        ),
    )
    ref = dict(arm="left", low_ack=10, low_eef=dict(position=[1.0, 0.2, 0.3]))
    result = reference_motion(packet, ref)
    assert result["current_to_reference_along_load_mm"] == 100.0
    assert result["candidate_to_reference_along_load_mm"] == 80.0
    assert result["candidate_extra_loading_from_current_mm"] == 20.0
    assert result["candidate_lateral_from_reference_mm"] == 5.0
    assert "current_orientation_from_reference_deg" not in result
    ref["low_ack"] = 50
    assert reference_motion(packet, ref) is None
    ref["low_ack"] = 51
    assert reference_motion(packet, ref) is None
    ref["low_ack"] = 10
    packet["current_eef"]["left"]["position"][0] = float("nan")
    assert reference_motion(packet, ref) is None
    packet.pop("current_eef")
    assert reference_motion(packet, ref) is None


def test_attached_differences_retain_unverified_provenance_and_all_action_permissions(
    tmp_path,
):
    from copy import deepcopy

    packet, rows, commits = fixture()
    commits[2]["evidence"] = dict(
        completion_basis="policy_trusted", effect_status="unverified"
    )
    (tmp_path / "stage_commits.json").write_text(json.dumps(commits))
    packet["episode_experience"] = dict(
        manifest_path=str(tmp_path / "experience/manifest.json")
    )
    packet.update(
        allowed_decisions=["approve", "eef"],
        current_eef={"left": dict(position=[0.1, 0.2, 0.96])},
    )
    packet["mixed_control"].update(
        entry_step_id=20, press_stroke=dict(arm="left", acks=[25, 29, 35])
    )
    packet["system0_proposal"] = dict(
        proposal_id="only-current",
        eef_trajectory=[{"left": dict(position=[0.1, 0.2, z])} for z in [0.97, 0.98]],
    )
    original = deepcopy((packet, rows, commits))
    attach(packet, rows)
    ref = packet["press_review"]["comparison_reference"]
    assert ref["basis"] == "policy_trusted_unverified"
    assert ref["motion_comparison"]["candidate_extra_loading_from_current_mm"] == -10.0
    assert "confirmed_press" not in packet["press_review"]
    assert rows == original[1] and commits == original[2]
    packet["press_review"] = original[0]["press_review"]
    assert packet == original[0]  # Presentation additions are the only changes.
