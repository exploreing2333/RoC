from .action_edit_kinematics import edited_targets
from .validation import validate_response

ARMS = ("left", "right")


def validate_dual_response(response, request):
    if response.get("mode") in ("eef", "edit"):
        field = "target" if response["mode"] == "eef" else "edit"
        if set(response.get(field, {})) != set(ARMS):
            raise ValueError(f"{field} requires explicit left and right arms")
        for arm in ARMS:
            local = dict(response, **{field: response[field][arm]})
            local_request = dict(
                request,
                current_eef=request["current_eef"][arm],
                policy_eef_trajectory=[
                    p[arm] for p in request["policy_eef_trajectory"]
                ],
            )
            validate_response(local, local_request)
    else:
        validate_response(response, request)


class RoboDojoTools:
    def correction_targets(self, response):
        if response["mode"] == "eef":
            return [response["target"]] * response["steps"]
        targets = {}
        for arm in ARMS:
            trajectory = [p[arm] for p in self.fk["trajectory"]]
            targets[arm] = edited_targets(
                trajectory, response["steps"], response["edit"][arm]
            )
            if response["edit"][arm]["gripper"] == "keep":
                for target, original in zip(targets[arm], trajectory):
                    target["gripper_opening"] = original["gripper_opening"]
        return [
            {arm: targets[arm][i] for arm in ARMS} for i in range(response["steps"])
        ]
