"""Explicit endpoint opening, after measured Direct target arrival only."""

from copy import deepcopy


def schema():
    return dict(
        type="object",
        additionalProperties=False,
        required=["arms", "steps"],
        properties=dict(
            arms=dict(
                type="array",
                minItems=1,
                maxItems=2,
                items=dict(type="string", enum=["left", "right"]),
            ),
            steps=dict(type="integer", minimum=1, maximum=5),
        ),
        description="Direct until_target only: after measured arrival at the final target, "
        "hold that pose and open only these hands for these actual ACKs, sharing the "
        "same total steps budget. No opening if arrival fails or remaining budget is "
        "insufficient. Use when current evidence justifies placement without another "
        "pre-opening observation; execution is not verified object release/support.",
    )


def validate(response, targets, grippers, owner):
    release = response.get("release_at_target")
    if release is None:
        return None
    from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape

    validate_shape(release, schema())
    if (
        owner != "gpt"
        or response.get("until_target") is not True
        or release["steps"] >= response["steps"]
        or len(set(release["arms"])) != len(release["arms"])
    ):
        raise ValueError(
            "Endpoint release requires exclusive Direct until_target and room in its ACK budget"
        )
    for arm in release["arms"]:
        if grippers[0 if arm == "left" else 1] >= 0.5 or any(
            not target[arm]["gripper_closed"]
            or target[arm].get("gripper_opening", 0.0) >= 0.5
            for target in targets
        ):
            raise ValueError(
                "Endpoint release preserves selected closed hands throughout the preceding path"
            )
    target = deepcopy(targets[-1])
    for arm in release["arms"]:
        target[arm].update(gripper_closed=False, gripper_opening=1.0)
    return dict(
        target=target,
        requested_steps=release["steps"],
        arms=list(release["arms"]),
        executed_steps=0,
        started=False,
        completed=False,
        object_success_inferred=False,
    )
