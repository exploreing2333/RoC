from copy import deepcopy
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def model_view(packet):
    """Canonical model projection across contact, direct and semantic stages."""
    source = deepcopy(packet)
    if source.get("initial_goal_review"):
        # The initial decision approves the goal, never a motion prefix.
        # Raw candidates remain linked from full_observation_path.
        source.pop("system0_proposal", None)
    result = contact_view(source)
    proposal = result.get("system0_proposal")
    if (
        isinstance(proposal, dict)
        and proposal.get("injected_condition") is not None
        and (proposal.get("injected_condition") == result.get("system05"))
    ):
        proposal.pop("injected_condition", None)
        proposal["condition_ref"] = "#/system05"
    experience = result.get("episode_experience") or {}
    if experience.get("policy_history_path") is not None and experience.get(
        "policy_history_path"
    ) == result.get("history_path"):
        experience.pop("policy_history_path", None)
        experience["policy_history_ref"] = "#/history_path"
    history = result.get("same_episode_history")
    if isinstance(history, dict):
        history.pop("instruction", None)
        if history.get("policy_history_path") is not None and history.get(
            "policy_history_path"
        ) == result.get("history_path"):
            history.pop("policy_history_path", None)
            history["policy_history_ref"] = "#/history_path"
        if history.get("rgb_action_eef_manifest_path") is not None and history.get(
            "rgb_action_eef_manifest_path"
        ) == experience.get("manifest_path"):
            history.pop("rgb_action_eef_manifest_path", None)
            history["experience_ref"] = "#/episode_experience"
    previous = result.get("previous_result")
    if (
        isinstance(previous, dict)
        and previous.get("after_eef") is not None
        and (previous.get("after_eef") == result.get("current_eef"))
    ):
        previous.pop("after_eef", None)
        previous["after_eef_ref"] = "#/current_eef"
    event = result.get("supervisor_event") or {}
    replan = event.get("prefix_replan") or {}
    for key in ("system05_before", "system05_after"):
        if replan.get(key) is not None and replan[key] == result.get("system05"):
            replan.pop(key)
            replan[key + "_ref"] = "#/system05"
    route = result.get("skill_route")
    if isinstance(route, dict):
        result["skill_route"] = {
            k: route[k]
            for k in (
                "stage",
                "skill",
                "skill_path",
                "input_index_path",
                "instructions_on_entry",
            )
            if k in route
        }
    return result


def contact_view(packet):
    proposal = packet.get("system0_proposal")
    if not isinstance(proposal, dict) or not any(
        (k in proposal for k in ("actions_qpos", "eef_trajectory"))
    ):
        return packet
    result = deepcopy(packet)
    proposal = result["system0_proposal"]
    proposal.pop("actions_qpos", None)
    if proposal.get("eef_trajectory") and result.get("current_eef"):
        from .candidate_motion import candidate_motion_table

        fields = (
            ["native_EEF_delta_um_" + axis for axis in "xyz"]
            + ["nominal_center_delta_um_" + axis for axis in "xyz"]
            + ["rotation_delta_world_rotvec_mdeg_" + axis for axis in "xyz"]
            + ["opening_command_ppm"]
        )
        proposal["candidate_motion_columns"] = ["action", "queue_index"] + [
            arm + "_" + field for arm in ("left", "right") for field in fields
        ]
        proposal["candidate_motion_units"] = dict(
            translation="integer micrometres: 1000 um = 1 mm",
            rotation="integer millidegrees: 1000 mdeg = 1 degree",
            opening="integer parts per million: 0 closed, 1000000 open",
            encoding="Exact fixed-point conversion of displayed own-motion values; no precision is discarded. Native execution and edit/EEF target units are unchanged.",
        )
        # The previous table already rounded mm/degrees to 3 decimals and
        # opening to 6. Integer units preserve every one of those values while
        # avoiding repeated signs/decimal separators in 640 candidate numbers.
        proposal["candidate_full_motion_table"] = [
            [
                row["action"],
                row["queue_index"],
                *[
                    int(round(value * (1000000 if i == 9 else 1000)))
                    for arm in ("left", "right")
                    for i, value in enumerate(row["arms"][arm])
                ],
            ]
            for row in candidate_motion_table(
                proposal.pop("eef_trajectory"), result["current_eef"]
            )
        ]
    return result
