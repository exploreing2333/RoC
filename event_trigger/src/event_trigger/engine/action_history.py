from copy import deepcopy


def original_response(response):
    result = deepcopy(response)
    if not isinstance(result, dict) or result.get("mode") != "eef":
        return result
    commands = result.get("gripper_commands")
    if not isinstance(commands, dict):
        return result
    target = result.get("target") or {}
    if not all(
        (
            a in target and commands.get(a) in ("open", "close")
            for a in ("left", "right")
        )
    ):
        return result
    for arm in ("left", "right"):
        target[arm]["gripper_closed"] = commands[arm] == "close"
    result.pop("gripper_commands")
    return result


def original_record(record):
    result = deepcopy(record)
    if isinstance(result, dict) and "response" in result:
        result["response"] = original_response(result["response"])
    return result


def original_history(records, through_step):
    return [original_record(r) for r in records if r["end_tick"] <= through_step]


def original_packet(packet, history_path):
    result = deepcopy(packet)
    if result.get("previous_result") is not None:
        result["previous_result"] = original_record(result["previous_result"])
    if "new_execution_segments" in result:
        result["new_execution_segments"] = [
            original_record(r) for r in result["new_execution_segments"]
        ]
    result["history_path"] = str(history_path)
    result["episode_experience"]["policy_history_path"] = str(history_path)
    if isinstance(result.get("same_episode_history"), dict):
        result["same_episode_history"]["policy_history_path"] = str(history_path)
    return result


def validate_original_eef_response(response):
    """Before conversion/execution only; reject rather than guess a command."""
    if not isinstance(response, dict) or response.get("mode") != "eef":
        return
    targets = response.get("target")
    if not isinstance(targets, dict):
        raise ValueError("eef requires explicit left/right target poses")
    for arm in ("left", "right"):
        pose = targets.get(arm)
        if not isinstance(pose, dict) or type(pose.get("gripper_closed")) is not bool:
            raise ValueError(
                f"target.{arm}.gripper_closed must be an explicit boolean; no action executed. Preserve your intended open/closed command when reusing a pose."
            )
