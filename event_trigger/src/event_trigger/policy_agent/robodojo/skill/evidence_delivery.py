"""Causal references for evidence already delivered in this conversation."""

from copy import deepcopy
import hashlib
import json

FIELDS = (
    "finish_routing",
    "recovery_context",
    "instruction",
    "system05",
    "current_state",
    "current_eef",
    "mixed_control",
    "interaction_control_mode",
    "operation_review",
    "measured_finger_joints_m",
    "system0_proposal",
    "previous_result",
    "new_execution_segments",
    "eef_control_feedback",
    "same_episode_history",
    "takeover",
    "initial_joint_handoff",
    "supervisor_event",
    "control_contract",
    "robot_tool_geometry",
    "episode_experience",
    "system0",
    "input_guide",
    "failure_contract",
    "evidence_access",
    "history_path",
    "notes_path",
    "supervisor_history_path",
    "allowed_decisions",
    "skill_route",
    "pending_transition",
    "successor_after_completion",
    "task_completion_review",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class EvidenceDelivery:
    """Commit references only after the transport accepted the corresponding reply.

    The latest observation file contains the complete evidence. References name
    an earlier input and JSON pointer; they grant no motion approval. Each client
    owns its own cache, and a changed episode clears it.
    """

    def __init__(self, prefix="input"):
        self.prefix = prefix
        self.episode = None
        self.sent = {}
        self.serial = 0
        self.pending = None

    def prepare(self, packet, *, evidence_path=None):
        if not packet.get("episode_id") or not packet.get("observation_path"):
            self.pending = None
            return packet
        episode = packet["episode_id"]
        cache = self.sent if episode == self.episode else {}
        serial = self.serial + 1 if episode == self.episode else 1
        input_id = f"{self.prefix}-{serial}"
        staged = {}
        result = deepcopy(packet)
        references = 0

        def project(value, pointer, *, root=False):
            nonlocal references
            encoded = json.dumps(value, separators=(",", ":"))
            key = (pointer, digest(value))
            reusable = value is not None and (root or len(encoded) >= 64)
            if reusable and key in cache:
                references += 1
                return dict(evidence_ref=cache[key])
            if reusable:
                staged[key] = input_id + "#" + pointer
            if isinstance(value, dict):
                return {
                    k: project(
                        v, pointer + "/" + k.replace("~", "~0").replace("/", "~1")
                    )
                    for (k, v) in value.items()
                }
            return deepcopy(value)

        for field in FIELDS:
            if field in result:
                result[field] = project(result[field], "/" + field, root=True)
        result["evidence_delivery"] = dict(
            input_id=input_id,
            complete_current_evidence_path=evidence_path or packet["observation_path"],
            reused_blocks=references,
        )
        self.pending = (episode, serial, cache | staged)
        return result

    def commit(self):
        if self.pending is not None:
            (self.episode, self.serial, self.sent) = self.pending
            self.pending = None
