MAX_DIRECT_STEPS = 5
MAX_WAYPOINT_STEPS = 32
CONTRACT = (
    "GPT chooses 1..5 real native ACKs per direct EEF call, or until_target=true "
    "with a 1..32-ACK budget toward one fixed target or explicit transport_waypoints; "
    "all path legs share that budget; stop on measured arrival "
    "or execution failure, bounded by the remaining native horizon"
)
PREVIOUS_CONTRACT = "GPT chooses execution length within the remaining native horizon"


def limit_packet(packet):
    if packet.get("rollout_finished"):
        return packet
    remaining = packet["remaining_steps"]
    if type(remaining) is not int or remaining < 0:
        raise ValueError("Invalid remaining native horizon")
    packet["eef_execution_limit"] = min(
        MAX_WAYPOINT_STEPS if packet.get("owner") == "gpt" else MAX_DIRECT_STEPS,
        remaining,
    )
    if "control_contract" in packet:
        packet["control_contract"]["direct"] = CONTRACT
    return packet


def validate_steps(steps, remaining, until_target=False):
    if type(remaining) is not int or remaining < 0:
        raise ValueError("Invalid remaining native horizon")
    if type(until_target) is not bool:
        raise ValueError("until_target must be boolean")
    cap = min(MAX_WAYPOINT_STEPS if until_target else MAX_DIRECT_STEPS, remaining)
    if type(steps) is not int or not 1 <= steps <= cap:
        raise ValueError(f"Direct control requires 1..{cap} real ACKs per call")


def limited_session(base):

    class DirectStepSession(base):
        def publish(self, reason):
            packet = limit_packet(super().publish(reason))
            self.packet = packet
            self._rewrite_packet(packet)
            return packet

        def run_gpt_eef(self, response):
            remaining = int(self.task.step_lim - self.task.take_action_cnt)
            validate_steps(
                response.get("steps"), remaining, response.get("until_target", False)
            )
            if "transport_waypoints" in response or "release_at_target" in response:
                from .transport_path import validate_path

                resolved = self._resolve_gripper_commands(response)
                targets = validate_path(
                    resolved,
                    self.packet,
                    self._eef_summary(),
                    self._grippers(),
                    self.owner,
                )
                from .direct_release import validate

                validate(resolved, targets, self._grippers(), self.owner)
            self.packet["eef_execution_limit"] = min(MAX_WAYPOINT_STEPS, remaining)
            return super().run_gpt_eef(response)

    return DirectStepSession


def prepare_context(original, role_file, skill_root):
    receipts = original(role_file, skill_root)
    context = skill_root / "context/eef_control.md"
    text = context.read_text()
    if PREVIOUS_CONTRACT not in text:
        raise ValueError("Expected the direct execution contract")
    context.write_text(text.replace(PREVIOUS_CONTRACT, CONTRACT))
    return receipts
