"""Deliver authoritative shared/active instructions once per context window."""

from copy import deepcopy
from pathlib import Path
from event_trigger.press_guidance import LOADING_GUIDE, source as press_guidance_source


SHARED = (
    "context/skills/robot-hybrid-router/references/input-contract.md",
    "context/eef_control.md",
)
METHOD = {
    "robot-grasp-mix": "context/skills/robot-grasp-mix/SKILL.md",
    "robot-event-review": "context/skills/robot-event-review/SKILL.md",
    "robot-direct-control": "context/skills/robot-direct-control/references/control/SKILL.md",
    "robot-subtask-handoff": "context/skills/robot-subtask-handoff/SKILL.md",
}
CONDITIONAL = (LOADING_GUIDE,)


def needs_loading_interface(packet):
    """The committed monitor subtask and existing interaction metadata share routing."""
    return press_guidance_source(packet) is not None


def current_frame_review(packet):
    """Select one action cue using public route and event metadata."""
    skill = (packet.get("skill_route") or {}).get("skill")
    if skill not in METHOD or packet.get("rollout_finished"):
        return None
    modes = packet.get("allowed_decisions", ())
    event = packet.get("supervisor_event") or {}
    submission = event.get(
        "type"
    ) == "SUBTASK_SUBMISSION_REVIEW" or "SUBTASK_SUBMISSION_REVIEW" in event.get(
        "combined_trigger_reasons", ()
    )
    handoff = (
        submission
        or skill == "robot-subtask-handoff"
        or bool(packet.get("successor_after_completion"))
    )
    if packet.get("task_completion_review") or (
        handoff and "verify_completion" in modes
    ):
        return (
            "Judge whole-task completion from current RGB and recorded outcomes. "
            "Only if a missing fact could change that decision, inspect the relevant earlier view once. "
            "For a requested reference pose, compare position and orientation using the reference and current views. "
            "Correct visible unfinished work, then give the finishing motion to the original policy."
        )
    return (
        _action_review(packet, skill, event, handoff)
        + " Skip historical lookup for this action."
    )


def _action_review(packet, skill, event, handoff):
    if "accept_policy_transition" in packet.get("allowed_decisions", ()):
        return (
            "If current RGB cannot show an earlier transient contact and the proposed successor fits the "
            "instruction, choose accept_policy_transition now. Record the effect as unverified. "
            "Intervene for visible unfinished work, an observed miss, or a conflicting successor."
        )
    if (packet.get("finish_routing") or {}).get("policy_finishes"):
        if "resume_system0" in packet.get("allowed_decisions", ()):
            return "Correct the remaining mismatch, then resume_system0 as soon as the original policy can finish the current goal."
        return "Approve aligned policy motion. Correct a likely mismatch now, then let the original policy perform the finishing motion."
    if (packet.get("press_review") or {}).get("low_point"):
        return "At the low point apply the supplied loading guide to the current frame and exact candidate."
    if handoff:
        return "Decide the handoff from current RGB, task order and this occurrence receipt. Correct visible unfinished work now."
    if packet.get("owner") == "gpt" and skill == "robot-direct-control":
        return "Execute the next recovery move for the committed goal. At completion, check the outstanding requirements against actual evidence."
    if event.get("type") in ("PROGRESS_DECLINE_REVIEW", "PROGRESS_STAGNATION_REVIEW"):
        return "Check the current target and immediate motion. Continue a useful candidate or correct a likely mismatch. Accept an offered successor only when this occurrence is resolved."
    if packet.get("pending_transition") and "accept_transition" in packet.get(
        "allowed_decisions", ()
    ):
        return "Judge the next motion against the unfinished work. If this occurrence is resolved, check the offered successor against the task order."
    if skill == "robot-grasp-mix":
        return "Judge the current target, grip and next motion. Correct a likely miss now or release the useful prefix."
    return "Judge the current view and next motion. Continue or correct on the first actionable cue."


class InstructionDelivery:
    """A transport failure cannot mark an instruction as delivered.

    File bodies remain authoritative, without recursive reference expansion,
    full schema dumps, history injection or extra model turns. Compaction starts
    a fresh delivery window in the existing conversation.
    """

    def __init__(self):
        self.sent = set()
        self.pending = None

    def prepare(self, packet, workspace):
        route = packet.get("skill_route") or {}
        skill = route.get("skill")
        if skill not in METHOD:
            self.pending = None
            return packet
        root = Path(workspace)
        shared, method = SHARED, METHOD[skill]
        if packet.get("initial_goal_review"):
            shared = SHARED[:1]
            method = "context/skills/robot-event-review/initial-goal.md"
        elif packet.get("owner") == "system0":
            shared += ("context/skills/robot-grasp-mix/gate.md",)
        methods = [method]
        if packet.get("task_completion_review"):
            methods.append(METHOD["robot-subtask-handoff"])
            methods.append(
                METHOD["robot-grasp-mix"]
                if packet.get("owner") == "system0"
                else METHOD["robot-direct-control"]
            )
        if packet.get("pending_transition") or packet.get("successor_after_completion"):
            methods.append(METHOD["robot-subtask-handoff"])
        if needs_loading_interface(packet):
            methods.extend(CONDITIONAL)
        sources = [
            (relative, root / relative)
            for relative in dict.fromkeys((*shared, *methods))
        ]
        for _, path in sources:
            if not path.is_file():
                raise ValueError("Missing authoritative instruction: " + str(path))
        fresh = [
            (relative, path) for relative, path in sources if relative not in self.sent
        ]
        result = deepcopy(packet)
        # The selected method replaces the navigation wrapper; one rule body.
        result.pop("input_guide", None)
        cue = current_frame_review(packet)
        if cue:
            result["current_frame_review"] = cue + " Use delivered scale."
        if fresh:
            sections = [
                "Read these supplied shared/active instructions. Their file paths are lookup locations, not required additional reads. Use the current view for routine decisions. Consult a missing field only to submit the chosen operation."
            ]
            sections.extend(
                "Source: " + str(path) + "\n" + path.read_text() for _, path in fresh
            )
            result["input_guide"] = "\n\n".join(sections)
        result["skill_route"]["instructions_on_entry"] = bool(fresh)
        self.pending = self.sent | {relative for relative, _ in fresh}
        return result

    def commit(self):
        if self.pending is not None:
            self.sent = self.pending
            self.pending = None
