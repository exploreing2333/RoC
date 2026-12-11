"""Typed, read-only access to actual ACK evidence in the current episode."""

import hashlib
from functools import lru_cache
import importlib.util
import json
from pathlib import Path

from event_trigger.paths import SKILL_ROOT

FIELDS = [
    "before_step_id",
    "after_step_id",
    "source",
    "executed_action",
    "before_eef",
    "after_eef",
    "before_state",
    "after_state",
    "before_images",
    "after_images",
]
SELECTION = dict(
    type="object",
    additionalProperties=False,
    properties=dict(
        steps=dict(type="array", minItems=1, items=dict(type="integer", minimum=0)),
        acks=dict(
            type="array",
            minItems=1,
            items=dict(
                type="array",
                minItems=2,
                maxItems=2,
                items=dict(type="integer", minimum=0),
            ),
        ),
        index=dict(type="boolean"),
        arm=dict(type="string", enum=["left", "right"]),
        fields=dict(type="array", minItems=1, items=dict(type="string", enum=FIELDS)),
        camera=dict(
            type="string", enum=["cam_high", "cam_left_wrist", "cam_right_wrist"]
        ),
        stream=dict(type="string", enum=["ack", "detail", "substeps"]),
        normalized_crop=dict(
            type="array",
            minItems=4,
            maxItems=4,
            description="Normalized corners [left, top, right, bottom].",
            items=dict(type="number", minimum=0, maximum=1),
        ),
        ticks=dict(type="array", minItems=1, items=dict(type="integer", minimum=0)),
        tick_range=dict(
            type="array", minItems=2, maxItems=2, items=dict(type="integer", minimum=0)
        ),
        compare=dict(
            type="object",
            additionalProperties=False,
            required=["reference", "points"],
            properties=dict(
                reference=dict(
                    type="object",
                    additionalProperties=False,
                    required=["ack"],
                    properties=dict(
                        ack=dict(type="integer", minimum=0),
                        tick=dict(type="integer", minimum=1),
                    ),
                ),
                points=dict(
                    type="array",
                    minItems=4,
                    maxItems=4,
                    items=dict(type="number", minimum=0, maximum=1),
                ),
                anchor_points=dict(
                    type="array",
                    minItems=4,
                    maxItems=4,
                    items=dict(type="number", minimum=0, maximum=1),
                ),
                samples=dict(type="boolean"),
            ),
        ),
        grasp_compare=dict(
            type="object",
            additionalProperties=False,
            required=["reference_ack", "target_region", "closing_point"],
            properties=dict(
                reference_ack=dict(type="integer", minimum=0),
                target_region=dict(
                    type="array",
                    minItems=4,
                    maxItems=4,
                    items=dict(type="number", minimum=0, maximum=1),
                ),
                closing_point=dict(
                    type="array",
                    minItems=2,
                    maxItems=2,
                    items=dict(type="number", minimum=0, maximum=1),
                ),
            ),
        ),
        images=dict(type="boolean"),
        crop=dict(
            type="array",
            minItems=4,
            maxItems=4,
            items=dict(type="integer", minimum=0),
            description="Pixel corners [left, top, right, bottom] with right > left and bottom > top.",
        ),
        scale=dict(type="integer", enum=[1, 2, 3, 4]),
        stride=dict(type="integer", minimum=1),
    ),
)
SPEC = dict(
    name="read_evidence",
    description=(
        "Read actual current-episode ACK history for a missing fact that changes the next action "
        "or required completion. Use already delivered evidence when it resolves that choice. "
        "Ordinary motion and nonterminal handoffs use current RGB and recorded facts. "
        "At whole-task completion, consult an earlier view only for a missing fact that changes the verdict. "
        "For an indispensable lookup, "
        "select steps or inclusive ACK ranges and the relevant camera or fields. "
        "Optional detail, crops and substeps resolve specific missing visual facts. "
        "The input schema lists selection and comparison fields. Return is JSON "
        "{records,image_paths}. Display requested images in the same exec: "
        "const d=JSON.parse(await tools.read_evidence(args)); text(d.records); "
        "for(const path of d.image_paths) image((await tools.view_image({path})).image_url); "
        "Run the read and display in the same exec. Reuse returned paths after display errors. "
        "Read failures appear in records with status=error and actionable details. "
        "A failed query is not visual evidence about the target."
    ),
    inputSchema=dict(
        type="object",
        additionalProperties=False,
        required=["selections"],
        properties=dict(selections=dict(type="array", minItems=1, items=SELECTION)),
    ),
)


@lru_cache(maxsize=1)
def reader():
    spec = importlib.util.spec_from_file_location(
        "hybrid_evidence_reader", SKILL_ROOT / "context/read_evidence.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect(arguments, records, *, step, directory, context=None):
    from .decision_contract import validate_shape

    validate_shape(arguments, SPEC["inputSchema"])
    api = reader()
    rows = [r for r in records if r["after_step_id"] <= step]
    outputs, paths = [], []
    for selection in arguments["selections"]:
        selection = dict(selection)
        if selection.get("index") and selection.get("stream") == "substeps":
            selection.pop("index")
            selection["images"] = False
        if selection.get("index"):
            if set(selection) - {"index", "arm"}:
                raise ValueError("index accepts only an optional arm")
            outputs.append(api.history_index(rows, arm=selection.get("arm")))
            continue
        if not selection.get("steps") and not selection.get("acks"):
            raise ValueError("Select actual steps or inclusive acks ranges")
        if any(i > step for i in selection.get("steps", [])) or any(
            lo > hi or hi > step for lo, hi in selection.get("acks", [])
        ):
            raise ValueError(
                "ACK selection must be ordered and no later than the current actual ACK"
            )
        camera = selection.get("camera")
        selected = api.transitions(
            rows,
            steps=selection.get("steps"),
            ranges=selection.get("acks"),
            stride=selection.get("stride"),
            arm=selection.get("arm"),
            camera=camera,
            fields=["after_step_id", "after_images"]
            if camera
            else selection.get("fields"),
        )
        if camera:
            if not selected:
                raise ValueError("No recorded RGB at the selected ACKs")
            key = hashlib.sha256(
                json.dumps(selection, sort_keys=True).encode()
            ).hexdigest()
            if "grasp_compare" in selection:
                if context is None:
                    raise ValueError(
                        "Grasp comparison requires a bound current episode"
                    )
                from .grasp_comparison import collect as compare_grasp

                chosen = {r["after_step_id"] for r in selected}
                value, selected_paths = compare_grasp(
                    selection,
                    [r for r in rows if r["after_step_id"] in chosen],
                    context=context,
                    key=str(step) + "_" + key,
                )
                outputs.append(value)
                paths.extend(selected_paths)
                continue
            if "compare" in selection:
                if context is None:
                    raise ValueError("Comparison requires a bound current episode")
                from .evidence_comparison import collect as compare

                value, selected_paths = compare(
                    selection, selected, context=context, key=str(step) + "_" + key
                )
                if selection.get("fields"):
                    value["acknowledged_operations"] = api.transitions(
                        rows,
                        steps=selection.get("steps"),
                        ranges=selection.get("acks"),
                        arm=selection.get("arm"),
                        fields=selection["fields"],
                    )
                outputs.append(value)
                paths.extend(selected_paths)
                continue
            if any(
                k in selection
                for k in ("stream", "normalized_crop", "ticks", "tick_range", "images")
            ):
                if context is None:
                    raise ValueError(
                        "Actual stream access requires a bound current episode"
                    )
                from .evidence_streams import collect as read_stream

                value, selected_paths = read_stream(
                    selection, selected, context=context, key=str(step) + "_" + key
                )
                outputs.append(value)
                paths.extend(selected_paths)
                continue
            path = Path(directory) / (str(step) + "_" + key + ".png")
            value = api.image_strip(
                selected,
                path,
                camera=camera,
                crop=selection.get("crop"),
                scale=selection.get("scale", 1),
            )
            if selection.get("fields"):
                value["acknowledged_operations"] = api.transitions(
                    rows,
                    steps=selection.get("steps"),
                    ranges=selection.get("acks"),
                    stride=selection.get("stride"),
                    arm=selection.get("arm"),
                    fields=selection["fields"],
                )
            paths.append(path)
            outputs.append(value)
        else:
            if (
                any(
                    k in selection
                    for k in (
                        "crop",
                        "scale",
                        "stream",
                        "normalized_crop",
                        "ticks",
                        "tick_range",
                        "compare",
                        "grasp_compare",
                    )
                )
                or selection.get("images") is True
            ):
                raise ValueError("RGB selection options require camera")
            outputs.append(selected)
    content = [
        dict(
            type="inputText",
            text=json.dumps(
                dict(records=outputs, image_paths=[str(p) for p in paths]),
                separators=(",", ":"),
            ),
        )
    ]
    return dict(success=True, contentItems=content), paths


def collect_partial(arguments, records, *, step, directory, context=None):
    """Keep ordered successful evidence when an independent selection fails."""
    from .decision_contract import validate_shape

    validate_shape(arguments, SPEC["inputSchema"])
    outputs, paths, failures = [], [], []
    for index, selection in enumerate(arguments["selections"]):
        try:
            result, selected_paths = collect(
                dict(selections=[selection]),
                records,
                step=step,
                directory=directory,
                context=context,
            )
            outputs.extend(json.loads(result["contentItems"][0]["text"])["records"])
            paths.extend(selected_paths)
        except (ValueError, TypeError, KeyError, OSError) as error:
            failure = dict(
                status="error",
                selection_index=index,
                error=str(error),
                error_code=getattr(error, "code", type(error).__name__),
                details=getattr(error, "details", {}),
            )
            outputs.append(failure)
            failures.append(failure)
    data = dict(records=outputs, image_paths=[str(p) for p in paths])
    if failures:
        data["error"] = failures[0]["error"]
    return dict(
        success=not failures,
        contentItems=[
            dict(type="inputText", text=json.dumps(data, separators=(",", ":")))
        ],
    ), paths


def respond(policy, rollout, event):
    """Return metadata only. Materialization is not model-visible delivery."""
    paths = []
    try:
        context = None
        if hasattr(rollout.session, "output"):
            # The tools layer publishes the actor request and its bound full
            # observation path. The session's internal packet predates that
            # publication and intentionally has no full_observation_path.
            packet = getattr(rollout, "request", None)
            if (
                not isinstance(packet, dict)
                or packet.get("step_id") != rollout.tick
                or packet.get("request_id") != rollout.session.request_id
                or packet.get("episode_id") != rollout.session.packet.get("episode_id")
            ):
                raise ValueError(
                    "Evidence request no longer matches the current native review"
                )
            context = (rollout.session.output, packet)
        result, paths = collect_partial(
            event["params"]["arguments"],
            rollout.session._experience,
            step=rollout.tick,
            directory=policy.agent_workspace / "scratch/evidence",
            context=context,
        )
    except (ValueError, TypeError, KeyError, OSError) as error:
        failure = dict(
            status="error",
            error=str(error),
            error_code=getattr(error, "code", type(error).__name__),
            details=getattr(error, "details", {}),
        )
        result = dict(
            success=False,
            contentItems=[
                dict(
                    type="inputText",
                    text=json.dumps(
                        dict(error=str(error), records=[failure], image_paths=[])
                    ),
                )
            ],
        )
    policy.transport.reply(event["id"], result)
    for path in paths:
        # Remember the actor's selected region, not an assertion that it saw it.
        policy._interaction_images.record_region(path)
    return dict(success=result["success"], images=len(paths), physical_actions=0)


def commit_delivery(policy, item):
    # A nested tool receipt proves delivery to the code isolate only. The host
    # commits image visibility solely for its own successfully attached images.
    return False
