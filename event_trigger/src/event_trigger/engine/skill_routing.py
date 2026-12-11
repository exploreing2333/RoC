from copy import deepcopy
import hashlib
import json
from pathlib import Path

SKILLS = {
    "event_review": "robot-event-review",
    "grasp_mix": "robot-grasp-mix",
    "direct": "robot-direct-control",
    "handoff": "robot-subtask-handoff",
    "successor_review": "robot-subtask-handoff",
}


def stage_for(packet):
    if packet.get("rollout_finished"):
        return "terminal"
    owner = packet.get("owner")
    if owner == "gpt":
        if packet.get("task_completion_review") is not None:
            return "handoff"
        if packet.get("successor_after_completion") is not None:
            return "successor_review"
        previous = packet.get("previous_result") or {}
        if (
            previous.get("source_detail") == "return_initial_joints"
            or previous.get("source") == "GPT_RETURN_INITIAL_JOINTS"
        ):
            return "handoff"
        return "direct"
    if owner == "system0":
        if packet.get("mixed_control"):
            return "grasp_mix"
        return "event_review"
    raise ValueError("Unknown control owner: " + str(owner))


def digest_packet(packet):
    return hashlib.sha256(
        json.dumps(packet, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def route(
    packet, agent, previous_stage=None, input_index_path=None, delivered_skills=None
):
    stage = stage_for(packet)
    if stage == "terminal":
        return (packet, dict(stage=stage, native_outcome_only=True))
    base = {
        k: v for (k, v) in packet.items() if k not in ("skill_route", "input_guide")
    }
    result = deepcopy(base)
    agent = Path(agent)
    skill = SKILLS[stage]
    path = agent / "context/skills" / skill / "SKILL.md"
    if not path.is_file():
        raise ValueError("Missing routed skill: " + str(path))
    text = path.read_text()
    stage_changed = stage != previous_stage
    include_guide = (
        stage_changed if delivered_skills is None else skill not in delivered_skills
    )
    metadata = dict(
        stage=stage,
        skill=skill,
        skill_path=str(path),
        skill_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        episode_id=base["episode_id"],
        request_id=base["request_id"],
        step_id=base["step_id"],
        owner=base["owner"],
        same_conversation=True,
        stage_changed=stage_changed,
        instructions_on_entry=include_guide,
        instructions_available_by_path=True,
        observation_preserved=True,
        input_index_path=str(input_index_path) if input_index_path else None,
    )
    result["skill_route"] = metadata
    if include_guide:
        result["input_guide"] = text
    restored = {
        k: v for (k, v) in result.items() if k not in ("skill_route", "input_guide")
    }
    if restored != base:
        raise ValueError("Skill routing changed observation evidence")
    receipt = dict(
        metadata,
        base_keys=sorted(base),
        base_packet_sha256=digest_packet(base),
        delivered_image_count=len(base.get("images", [])),
        added_guide_characters=len(text) if include_guide else 0,
    )
    return (result, receipt)
