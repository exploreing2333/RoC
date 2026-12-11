"""Fixed, read-only evidence requests for one exact pending worker review.

Only image strips, measurement records and their source sidecars are generated. Native tickets,
delivery caches, decisions, semantic state and motion queues are never written.
Ordinary query failures remain data; broken host/recipient bindings remain fatal.
"""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from event_trigger.paths import PROJECT_ROOT
from .contract_view import compile_contract, digest, GUIDE
from .bounded_delivery import DeliveryIncomplete, ContextRetired


CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MAX_DATA_BYTES = 72000


class EvidenceBindingError(ValueError):
    """The exact pending native review/recipient changed; do not repair/replay."""


class _QueryError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.details = code, details


def describe():
    """Small stable schema; callers never need a reader path or CLI grammar."""
    from .review_fields import FIELDS
    from .history_access import FIELDS as HISTORY_FIELDS

    return dict(
        protocol="fixed_evidence_v1",
        call="helper(null,request)",
        cameras=list(CAMERAS),
        selection="steps:ACK[] or range:[first,last] inclusive; camera or cameras; optional arm:left|right, crop:[x0,y0,x1,y1] pixels or normalized_crop:[0..1]*4, scale:integer1..4",
        history_fields=list(HISTORY_FIELDS),
        current_fields=list(FIELDS),
        requests=dict(
            history="selection; stream:ack(default)|detail; images:boolean(default true); fields:history_fields[]",
            substeps="selection; ticks|tick_range(optional; default all recorded); images:false returns tick bounds",
            compare_observations="steps|range,camera,stream:ack|detail|substeps,reference:{ack} or {ack,tick},points:[x0,y0,x1,y1] normalized edge interiors; optional anchor_points:parallel fixed-edge pair,ticks|tick_range; samples:false(default summary+record_id)|true(all); images:false(default)|true(annotated reference)",
            batch="requests:independent requests[]; no nested batch",
            history_index="optional arm:left|right",
            robot_reference="part:summary(default)|anatomy; optional links:[fl_link7|fl_link8|fr_link7|fr_link8],images:boolean",
            instructions="section:history|current_phase|contract",
            record="record_id:supplied ID; execution_segments_* optionally segment_range:[first,last] zero-based inclusive",
            fields="fields:1..6 distinct current_fields names",
        ),
        rules="Closed objects, no paths/commands/future ACKs. Input_guide covers causal evidence/reuse/capacity; no sampling/quotas. "
        "Errors preserve review; optional absence permits no stop. fields:present/not_applicable/missing; instructions:rules only.",
    )


def _encoded(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _inside(root, path, *, binding=False):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        if binding:
            raise EvidenceBindingError("Host binding points outside this episode")
        raise _QueryError(
            "cross_episode_path", "Evidence must remain inside this episode"
        )
    return path


def _load(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _binding(root, worker_id, event_id, view_sha256):
    root = Path(root).resolve()
    thread = os.environ.get("CODEX_THREAD_ID", "")
    if (
        not re.fullmatch(r"worker-[0-9]{4,}", str(worker_id))
        or not re.fullmatch(r"local-[0-9]{4,}", str(event_id))
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", thread)
    ):
        raise EvidenceBindingError(
            "Actual worker, event and CODEX_THREAD_ID are required"
        )
    folder = root / "delegation/events" / event_id
    native = root / "events" / event_id
    try:
        for name in (
            "result.json",
            "failure.json",
            "operator_cancelled.json",
            "delegation_failure.json",
            "cancel_requested.json",
        ):
            if (root / name).exists():
                raise EvidenceBindingError(
                    "Attempt has ended; evidence cannot reopen it"
                )
        paths = [
            root / "current_event.json",
            native / "event.json",
            folder / "assignment.json",
            folder / "prepared.json",
            folder / "view.json",
            root / "delegation/agents" / thread / "actor_binding.json",
            root / "delegation/active_worker.json",
            native / "schema.json",
            native / "presentation_receipt.json",
        ]
        for path in paths:
            _inside(root, path, binding=True)
        current, event, assignment, prepared, view, actor, active, schema, receipt = (
            map(_load, paths)
        )
        if current != event or event["event_id"] != event_id:
            raise EvidenceBindingError("Current native event changed")
        if (
            (native / "retired.json").exists()
            or (folder / "staged.json").exists()
            or prepared.get("recovery_pending")
        ):
            raise EvidenceBindingError(
                "Review is retired or already staged; never replay it"
            )
        if (
            assignment["event_id"] != event_id
            or prepared["event_id"] != event_id
            or assignment["input_sha256"] != event["input_sha256"]
            or assignment["worker_id"] != worker_id
            or prepared["worker_id"] != worker_id
            or prepared["thread_id"] != thread
            or actor["thread_id"] != thread
            or actor["role"] != "decision_worker"
            or actor["worker_id"] != worker_id
            or active["worker_id"] != worker_id
            or active.get("thread_id") != thread
        ):
            raise EvidenceBindingError(
                "Evidence request does not belong to the actual active worker"
            )
        source = _inside(root, event["input_path"], binding=True)
        schema_path = _inside(root, event["schema_path"], binding=True)
        decision_path = _inside(root, event["decision_path"], binding=True)
        if (
            source != (native / "input.json").resolve()
            or schema_path != (native / "schema.json").resolve()
            or decision_path != (native / "decision.json").resolve()
            or decision_path.exists()
        ):
            raise EvidenceBindingError(
                "Native ticket path changed or was already submitted"
            )
        if (
            _sha(source) != event["input_sha256"]
            or prepared["input_sha256"] != event["input_sha256"]
            or prepared["view_sha256"] != view_sha256
            or _sha(folder / "view.json") != view_sha256
            or receipt["native_input_sha256"] != event["input_sha256"]
            or receipt["native_schema_sha256"] != digest(schema)
        ):
            raise EvidenceBindingError(
                "Immutable input, schema or prepared view changed"
            )
        if type(event["step_id"]) is not int or event["step_id"] < 0:
            raise EvidenceBindingError("Native ACK boundary is invalid")
        epoch = prepared.get("native_compactions", 0)
        generation = event.get("context_generation", 0)
        if (
            type(epoch) is not int
            or epoch < 0
            or type(generation) is not int
            or generation < 0
        ):
            raise EvidenceBindingError("Native context generation is invalid")
        snapshot = root / "delegation/agents" / thread / "controller_token_usage.json"
        if (
            snapshot.exists()
            and _load(snapshot).get("context_compaction_generation", 0) != epoch
        ):
            raise ContextRetired(
                "Worker context changed before submission; refresh the same bound current review"
            )
        return dict(
            root=root,
            folder=folder,
            event=event,
            prepared=prepared,
            view=view,
            schema=schema,
            thread=thread,
            worker=worker_id,
            generation=generation,
            epoch=epoch,
        )
    except (EvidenceBindingError, DeliveryIncomplete):
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise EvidenceBindingError(
            "Incomplete or invalid host evidence binding"
        ) from error


def _closed(value, allowed, required):
    if (
        not isinstance(value, dict)
        or set(value) - set(allowed)
        or set(required) - set(value)
    ):
        raise _QueryError(
            "invalid_request",
            "Use the closed fixed evidence request schema",
            schema=describe(),
        )


def _selection(value, maximum):
    _closed(
        value,
        ("steps", "camera", "arm", "crop", "normalized_crop", "scale"),
        ("steps", "camera"),
    )
    steps = value["steps"]
    if (
        not isinstance(steps, list)
        or not steps
        or any(type(i) is not int or i < 1 for i in steps)
        or len(set(steps)) != len(steps)
    ):
        raise _QueryError(
            "invalid_ack", "Select distinct executed ACKs >=1; ACK0 is the initial view"
        )
    if any(i > maximum for i in steps):
        raise _QueryError(
            "future_ack",
            "Only already acknowledged steps may be queried",
            through_ack=maximum,
        )
    if value["camera"] not in CAMERAS or value.get("arm") not in (
        None,
        "left",
        "right",
    ):
        raise _QueryError(
            "invalid_camera_or_arm",
            "Use a named native RGB camera and optional left/right arm",
        )
    out = dict(value, steps=sorted(steps))
    if out.get("arm") is None:
        out.pop("arm", None)
    if "crop" in value:
        crop = value["crop"]
        if (
            not isinstance(crop, list)
            or len(crop) != 4
            or any(type(i) is not int for i in crop)
            or not 0 <= crop[0] < crop[2]
            or not 0 <= crop[1] < crop[3]
        ):
            raise _QueryError(
                "invalid_crop", "Crop must be [x0,y0,x1,y1] inside the actual image"
            )
    if "normalized_crop" in value:
        import math

        crop = value["normalized_crop"]
        if (
            "crop" in value
            or not isinstance(crop, list)
            or len(crop) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in crop)
            or not 0 <= crop[0] < crop[2] <= 1
            or not 0 <= crop[1] < crop[3] <= 1
        ):
            raise _QueryError(
                "invalid_crop", "Choose a pixel crop or one normalized crop in [0,1]"
            )
    if "scale" in value and (
        type(value["scale"]) is not int or not 1 <= value["scale"] <= 4
    ):
        raise _QueryError("invalid_scale", "Scale is an integer from 1 to 4")
    return out


def _normalize(request, maximum):
    if not isinstance(request, dict):
        raise _QueryError(
            "invalid_request",
            "A fixed evidence request must be an object",
            schema=describe(),
        )
    kind = request.get("kind")
    if kind == "robot_reference":
        from .robot_reference import normalize

        return normalize(request)
    if kind == "batch":
        _closed(request, ("kind", "requests"), ("kind", "requests"))
        children = request["requests"]
        if (
            not isinstance(children, list)
            or not children
            or any(
                not isinstance(c, dict) or c.get("kind") == "batch" for c in children
            )
        ):
            raise _QueryError(
                "invalid_batch",
                "Choose independent requests; nested batches are not supported",
            )
        return dict(kind="batch", requests=[_normalize(c, maximum) for c in children])
    if kind == "compare_observations":
        from .observation_compare import normalize

        return normalize(request, maximum)
    if kind == "substeps":
        from .substep_history import normalize

        return normalize(request, maximum)
    if kind == "history":
        if (
            any(
                name in request
                for name in (
                    "range",
                    "cameras",
                    "fields",
                    "images",
                    "stream",
                    "normalized_crop",
                )
            )
            or isinstance(request.get("steps"), list)
            and len(request["steps"]) > 6
        ):
            from .history_access import normalize

            return normalize(request, maximum)
        if "queries" in request:
            _closed(request, ("kind", "queries"), ("kind", "queries"))
            selections = request["queries"]
            if not isinstance(selections, list) or not selections:
                raise _QueryError(
                    "invalid_batch", "History selections must be nonempty"
                )
        else:
            _closed(
                request,
                ("kind", "steps", "camera", "arm", "crop", "scale"),
                ("kind", "steps", "camera"),
            )
            selections = [{k: v for k, v in request.items() if k != "kind"}]
        queries = [_selection(v, maximum) for v in selections]
        return dict(
            kind=kind,
            queries=queries,
            **(
                dict(flexible=True)
                if len(queries) > 3
                or any(
                    len(v["steps"]) > 6
                    or v.get("crop")
                    or v.get("normalized_crop")
                    or v.get("scale", 1) != 1
                    for v in queries
                )
                else {}
            ),
        )
    if kind == "history_index":
        _closed(request, ("kind", "arm"), ("kind",))
        if request.get("arm") not in (None, "left", "right"):
            raise _QueryError("invalid_camera_or_arm", "Use an optional left/right arm")
        return dict(request)
    if kind == "instructions":
        _closed(request, ("kind", "section"), ("kind", "section"))
        if request["section"] not in ("history", "current_phase", "contract"):
            raise _QueryError(
                "invalid_section",
                "Instructions section is history, current_phase or contract",
            )
        return dict(request)
    if kind == "record":
        _closed(request, ("kind", "record_id", "segment_range"), ("kind", "record_id"))
        if not isinstance(request["record_id"], str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", request["record_id"]
        ):
            raise _QueryError(
                "invalid_record_id", "Use one exact supplied record id, never a path"
            )
        if "segment_range" in request:
            selected = request["segment_range"]
            if (
                not request["record_id"].startswith("execution_segments_")
                or not isinstance(selected, list)
                or len(selected) != 2
                or any(type(i) is not int for i in selected)
                or not 0 <= selected[0] <= selected[1]
            ):
                raise _QueryError(
                    "invalid_segment_range",
                    "Use a zero-based inclusive range for an execution segment record",
                )
        return dict(request)
    if kind == "fields":
        from .review_fields import FIELDS

        _closed(request, ("kind", "fields"), ("kind", "fields"))
        names = request["fields"]
        if (
            not isinstance(names, list)
            or not 1 <= len(names) <= 6
            or any(not isinstance(name, str) or name not in FIELDS for name in names)
            or len(set(names)) != len(names)
        ):
            raise _QueryError(
                "invalid_fields",
                "Select 1..6 distinct names from the closed current-field list",
                allowed_fields=list(FIELDS),
            )
        return dict(kind="fields", fields=list(names))
    raise _QueryError(
        "invalid_kind", "Use an advertised read-only evidence kind", schema=describe()
    )


def _operations(rows, selection):
    result = []
    for row in rows:
        value = {
            k: deepcopy(row[k])
            for k in (
                "before_step_id",
                "after_step_id",
                "source",
                "executed_action",
                "before_eef",
                "after_eef",
            )
            if k in row
        }
        arm = selection.get("arm")
        if arm:
            for key in ("before_eef", "after_eef"):
                if key in value:
                    value[key] = {arm: value[key][arm]}
            if "executed_action" in value:
                offset = 0 if arm == "left" else 7
                value["executed_action"] = value["executed_action"][offset : offset + 7]
        result.append(value)
    return result


def _history(bound, request, request_id):
    if request.get("flexible"):
        from .history_access import read

        return read(bound, request, request_id)
    root, maximum = bound["root"], bound["event"]["step_id"]
    manifest = _inside(root, root / "episode/rollout/experience/manifest.json")
    reader = _inside(
        root, root / "episode/agent/context/read_evidence.py", binding=True
    )
    reference = PROJECT_ROOT / "skills/hybrid-policy/context/read_evidence.py"
    if (
        not reader.is_file()
        or not reference.is_file()
        or _sha(reader) != _sha(reference)
    ):
        raise EvidenceBindingError(
            "The protected episode evidence reader is missing or changed"
        )
    history = _load(manifest)
    if not isinstance(history, dict) or not isinstance(
        history.get("transitions"), list
    ):
        raise _QueryError(
            "history_unavailable", "The native ACK manifest is unavailable"
        )
    native_input = _load(bound["event"]["input_path"])
    if (
        history.get("episode_id")
        and native_input.get("episode_id")
        and history["episode_id"] != native_input["episode_id"]
    ):
        raise _QueryError(
            "cross_episode_history", "History belongs to a different episode"
        )
    directory = _inside(
        root,
        root
        / "delegation/workers"
        / bound["worker"]
        / "evidence"
        / ("context_" + str(bound["generation"]) + "_" + str(bound["epoch"])),
    )
    directory.mkdir(parents=True, exist_ok=True)
    destination = _inside(root, directory / request_id)
    destination.mkdir(exist_ok=True)
    batches, selected_rows = [], []
    for n, selection in enumerate(request["queries"]):
        selected = [
            row
            for row in history["transitions"]
            if row.get("after_step_id") in selection["steps"]
        ]
        if [row.get("after_step_id") for row in selected] != selection["steps"]:
            raise _QueryError(
                "ack_not_recorded", "One or more requested ACKs are absent or unordered"
            )
        for row in selected:
            images = [
                i
                for i in row.get("after_images", [])
                if i.get("camera") == selection["camera"]
            ]
            if len(images) != 1 or not _inside(root, images[0]["path"]).is_file():
                raise _QueryError(
                    "image_unavailable",
                    "Requested ACK has no unique native camera image",
                )
        selected_rows.append(selected)
        batches.append(
            dict(selection, strip=str(destination / ("selection_" + str(n) + ".png")))
        )
    argv = [sys.executable, str(reader), str(manifest), "--batch", _encoded(batches)]
    try:
        process = subprocess.run(
            argv,
            cwd=directory,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise _QueryError(
            "reader_unavailable",
            "Read-only reader did not complete; current review is preserved",
            error_type=type(error).__name__,
        ) from error
    if process.returncode:
        raise _QueryError(
            "reader_failed",
            "Read-only history query failed; no decision was staged",
            exit_code=process.returncode,
            stdout_chars=len(process.stdout),
            stderr_tail=process.stderr[-800:],
        )
    if len(process.stdout.encode()) > 1000000:
        raise _QueryError(
            "reader_output_too_large", "Reader returned an oversized result"
        )
    try:
        outputs = json.loads(process.stdout)
    except ValueError as error:
        raise _QueryError(
            "reader_invalid_json",
            "Reader did not return its fixed JSON result",
            stdout_chars=len(process.stdout),
        ) from error
    if not isinstance(outputs, list) or len(outputs) != len(batches):
        raise _QueryError(
            "reader_invalid_result",
            "Reader batch result does not match the selection count",
        )
    results, views, seen = [], [], set()
    for n, output in enumerate(outputs):
        if not isinstance(output, dict):
            raise _QueryError(
                "reader_invalid_result", "Reader selection result must be an object"
            )
        if "reuse_batch_result" in output:
            index = output["reuse_batch_result"]
            if type(index) is not int or not 0 <= index < n:
                raise _QueryError(
                    "reader_invalid_result", "Invalid duplicate-selection receipt"
                )
            status = "reuse"
        else:
            if "image_path" not in output:
                raise _QueryError(
                    "reader_invalid_result", "Reader omitted its image/reuse receipt"
                )
            image = output.get("image_path")
            if image is None:
                status = "reuse"
            elif not isinstance(image, str):
                raise _QueryError(
                    "reader_invalid_result", "Reader image_path must be a path or null"
                )
            else:
                path = _inside(directory, image)
                if not path.is_file() or path.stat().st_size == 0:
                    raise _QueryError(
                        "reader_image_missing",
                        "Reader-reported image was not generated",
                    )
                status = "ok"
                if path not in seen:
                    views.append(
                        dict(
                            path=str(path),
                            camera=request["queries"][n]["camera"],
                            role="requested_history_rgb",
                            sha256=_sha(path),
                        )
                    )
                    seen.add(path)
        results.append(
            dict(
                selection=request["queries"][n],
                status=status,
                reader=output,
                acknowledged_operations=_operations(
                    selected_rows[n], request["queries"][n]
                ),
            )
        )
    return (
        dict(
            selections=results,
            through_ack=maximum,
            meaning="Actual robot operations and RGB; ACKs do not establish object outcomes.",
        ),
        views,
        directory,
    )


def _instructions(bound, section):
    if section == "history":
        return dict(
            call='await eval(load("worker_helper"))(null, REQUEST);',
            example=dict(
                kind="history",
                steps=[max(1, bound["event"]["step_id"])],
                camera="cam_left_wrist",
                arm="left",
            ),
            batch_example=dict(
                kind="history",
                queries=[
                    dict(steps=[max(1, bound["event"]["step_id"])], camera="cam_high")
                ],
            ),
            substeps_example=dict(
                kind="substeps",
                steps=[max(1, bound["event"]["step_id"])],
                camera="cam_high",
                images=False,
            ),
            limits="Choose exact steps or an inclusive range, any native cameras, fields and optional crop/scale yourself. "
            "No fixed frame-count quota, forced grouping or automatic sampling. Use cameras/range for flexible access; images:false reads actions alone. "
            "The optional history_index request provides navigation without RGB. Oversized output returns its estimate for your own adjustment. "
            "The helper views only actual returned images. "
            "For rapid effects, ACK endpoints may miss an intervening load/rebound. Recorded substeps supplies actual intermediate RGB, selectable by ACK/tick/camera/crop. "
            "Substep views use native raster RGB; original ACK views keep their original ray tracing. "
            "A reuse/null-image result is normal; never guess a strip filename.",
            through_ack=bound["event"]["step_id"],
            history_available=bound["event"]["step_id"] > 0,
        )
    if section == "contract":
        try:
            contract, types, _ = compile_contract(bound["schema"])
        except (KeyError, TypeError, ValueError) as error:
            raise EvidenceBindingError(
                "The current native decision contract cannot be compiled"
            ) from error
        return dict(
            decision_contract=contract,
            types_added=types,
            presentation_guide=GUIDE,
            native_schema_sha256=digest(bound["schema"]),
            native_constraints_equal=True,
        )
    from event_trigger.policy_agent.robodojo.skill.instruction_delivery import InstructionDelivery

    packet = deepcopy(bound["view"]["input"])
    cache_path = (
        bound["root"]
        / "delegation/workers"
        / bound["worker"]
        / "presentation/delivery_cache.json"
    )
    standing = {}
    if cache_path.exists():
        cache = _load(cache_path)
        if cache.get("generation") != bound["generation"]:
            raise EvidenceBindingError(
                "Instruction cache belongs to another native context"
            )
        standing.update(cache.get("committed", {}).get("standing", {}))
        pending = cache.get("pending") or {}
        if pending.get("event_id") == bound["event"]["event_id"]:
            standing.update(pending.get("state_after", {}).get("standing", {}))
    standing.update(bound["view"].get("standing_context", {}))
    packet.update(standing)
    delivery = InstructionDelivery()  # Empty local sent set; no cache commit.
    if (packet.get("skill_route") or {}).get("skill") not in {
        "robot-grasp-mix",
        "robot-event-review",
        "robot-direct-control",
        "robot-subtask-handoff",
    }:
        raise EvidenceBindingError("Current authoritative phase route is missing")
    try:
        recovered = delivery.prepare(packet, bound["root"] / "episode/agent")
    except (OSError, ValueError, KeyError) as error:
        raise EvidenceBindingError(
            "Current authoritative phase instructions are unavailable"
        ) from error
    return dict(
        input_guide=recovered["input_guide"],
        skill_route=recovered["skill_route"],
        sources=sorted(delivery.pending or []),
        cache_committed=False,
    )


def _record(bound, record_id, segment_range=None):
    if record_id.startswith("execution_segments_"):
        from .execution_segment_view import record

        try:
            rows = bound["view"]["input"]["new_execution_segments"]
            if any(
                type(row.get("end_tick")) is not int
                or row["end_tick"] > bound["event"]["step_id"]
                for row in rows
            ):
                raise _QueryError(
                    "future_or_invalid_record",
                    "Only already acknowledged segment records are available",
                )
            return record(bound["view"], record_id, segment_range)
        except _QueryError:
            raise
        except (KeyError, ValueError) as error:
            raise _QueryError("invalid_segment_record", str(error)) from error
    path = _inside(
        bound["root"], bound["root"] / "delegation/memory" / (record_id + ".json")
    )
    if not path.is_file():
        raise _QueryError(
            "record_unavailable", "That supplied public record is unavailable"
        )
    if path.stat().st_size > MAX_DATA_BYTES:
        raise _QueryError(
            "response_too_large", "That record exceeds the bounded evidence response"
        )
    row = _load(path)
    interval = row.get("acknowledged_operation", {}) if isinstance(row, dict) else {}
    end = interval.get("end_step")
    if isinstance(row, dict) and row.get("record_type") == "committed_subtask":
        if record_id != "stage_" + str(row.get("stage_instance")):
            raise _QueryError(
                "invalid_record_id", "Committed stage record identity differs"
            )
        end = row.get("at_ack")
    if isinstance(row, dict) and row.get("record_type") == "observation_comparison":
        if row.get("record_id") != record_id:
            raise _QueryError("invalid_record_id", "Comparison record identity differs")
        end = row.get("at_ack")
    if type(end) is not int or end < 0 or end > bound["event"]["step_id"]:
        raise _QueryError(
            "future_or_invalid_record",
            "Only already acknowledged public records are available",
        )
    return dict(
        record_id=record_id,
        record=row,
        meaning="A public same-episode record, not object truth. "
        "Current System0.5 remains the authoritative committed semantic state.",
    )


def _dispatch(bound, normalized, request_id):
    directory = None
    status = "ok"
    if normalized["kind"] == "robot_reference":
        from .robot_reference import read

        data, images, directory = read(bound, normalized)
        return data, images, directory, status
    if normalized["kind"] == "batch":
        results, images, directory, seen = [], [], None, {}
        for index, child in enumerate(normalized["requests"]):
            key = _encoded(child)
            if key in seen:
                results.append(
                    dict(
                        kind=child["kind"], status="reuse", reuse_batch_result=seen[key]
                    )
                )
                continue
            seen[key] = index
            try:
                data, views, folder, child_status = _dispatch(
                    bound, child, request_id + "_" + str(index)
                )
                if folder is not None:
                    directory = folder
                images.extend(views)
                results.append(dict(kind=child["kind"], status=child_status, data=data))
            except _QueryError as error:
                results.append(
                    dict(
                        kind=child["kind"],
                        status="error",
                        error=dict(
                            code=error.code, message=str(error), **error.details
                        ),
                    )
                )
            except EvidenceBindingError:
                raise
            except (OSError, ValueError, KeyError, TypeError) as error:
                results.append(
                    dict(
                        kind=child["kind"],
                        status="error",
                        error=dict(
                            code="evidence_unavailable", error_type=type(error).__name__
                        ),
                    )
                )
        images = list({im["sha256"]: im for im in images}.values())
        return dict(results=results), images, directory, "ok"
    if normalized["kind"] == "compare_observations":
        from .observation_compare import read

        data, images, directory = read(bound, normalized, request_id)
        return data, images, directory, status
    if normalized["kind"] == "history":
        data, images, directory = _history(bound, normalized, request_id)
        if all(x["status"] == "reuse" for x in data["selections"]):
            status = "reuse"
    elif normalized["kind"] == "substeps":
        from .substep_history import read

        data, images, directory = read(bound, normalized, request_id)
        if all(x["status"] == "reuse" for x in data["selections"]):
            status = "reuse"
    elif normalized["kind"] == "history_index":
        import importlib.util

        path = PROJECT_ROOT / "skills/hybrid-policy/context/read_evidence.py"
        spec = importlib.util.spec_from_file_location("_protected_history_index", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from event_trigger.history_io import read_transitions

        manifest = _inside(
            bound["root"], bound["root"] / "episode/rollout/experience/manifest.json"
        )
        rows = [
            row
            for row in read_transitions(manifest)
            if row["after_step_id"] <= bound["event"]["step_id"]
        ]
        data, images = module.history_index(rows, arm=normalized.get("arm")), []
        from .substep_history import coverage

        data["substep_rgb"] = coverage(bound["root"])
        detail = _inside(
            bound["root"], bound["root"] / "episode/rollout/actor_rgb/status.json"
        )
        data["detail_rgb"] = dict(
            recorded=detail.exists(),
            query="history stream:detail",
            **(
                {
                    k: v
                    for k, v in _load(detail).items()
                    if k
                    in (
                        "recording",
                        "recorded_observations",
                        "capture_seconds",
                        "cadence",
                    )
                }
                if detail.exists()
                else {}
            ),
        )
    elif normalized["kind"] == "instructions":
        data, images = _instructions(bound, normalized["section"]), []
    elif normalized["kind"] == "fields":
        from .review_fields import field

        data, images = (
            dict(
                fields={
                    name: field(bound["view"], name) for name in normalized["fields"]
                },
                source="exact_hash_bound_current_view",
                meaning="not_applicable is a complete current answer, not missing transport. "
                "A missing required field must never be invented.",
            ),
            [],
        )
    else:
        data, images = (
            _record(bound, normalized["record_id"], normalized.get("segment_range")),
            [],
        )
    return data, images, directory, status


def query(root, worker_id, event_id, view_sha256, request):
    """Return bounded evidence or a recoverable query error, never a decision."""
    bound = _binding(root, worker_id, event_id, view_sha256)
    started = perf_counter()
    from .delegated_budget import require_admission

    require_admission(root, "evidence_query", role="decision_worker")
    try:
        identity = _encoded(request)
    except (TypeError, ValueError):
        identity = type(request).__name__
    request_id = (
        "evidence-"
        + hashlib.sha256(
            (event_id + view_sha256 + worker_id + identity).encode()
        ).hexdigest()[:24]
    )
    evidence = dict(
        protocol="fixed_evidence_v1",
        request_id=request_id,
        event_id=event_id,
        native_request_id=bound["event"]["request_id"],
        input_sha256=bound["event"]["input_sha256"],
        view_sha256=view_sha256,
        worker_id=worker_id,
        thread_id=bound["thread"],
        context_generation=bound["generation"],
        native_compactions=bound["epoch"],
        read_only=True,
        context_preserved=True,
        review_preserved=True,
        motion_dispatched=False,
        decision_staged=False,
        status="ok",
    )
    try:
        normalized = _normalize(request, bound["event"]["step_id"])
        data, images, directory, status = _dispatch(bound, normalized, request_id)
        evidence["status"] = status
        if directory is not None:
            evidence["recipient_evidence_directory"] = str(directory)
        if len(_encoded(data).encode()) > MAX_DATA_BYTES:
            raise _QueryError(
                "response_too_large",
                "Selected evidence exceeds tool capacity; choose the necessary detail yourself. No partial data returned",
                estimated_text_bytes=len(_encoded(data).encode()),
                capacity_text_bytes=MAX_DATA_BYTES,
            )
        response = dict(evidence=evidence, data=data, view_images=images)
        from PIL import Image
        from .history_access import MAX_PIXELS

        pixels = 0
        for item in images:
            with Image.open(item["path"]) as im:
                pixels += im.width * im.height
        text_bytes = len(_encoded(response).encode())
        if pixels > MAX_PIXELS or text_bytes > MAX_DATA_BYTES:
            raise _QueryError(
                "response_too_large",
                "Complete evidence packet exceeds physical capacity; select detail yourself. No partial delivery.",
                estimated_pixels=pixels,
                capacity_pixels=MAX_PIXELS,
                estimated_text_bytes=text_bytes,
                capacity_text_bytes=MAX_DATA_BYTES,
            )
    except EvidenceBindingError:
        raise
    except _QueryError as error:
        response = dict(
            evidence=dict(
                evidence,
                status="error",
                error=dict(code=error.code, message=str(error), **error.details),
            ),
            data=None,
            view_images=[],
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        response = dict(
            evidence=dict(
                evidence,
                status="error",
                error=dict(
                    code="evidence_unavailable",
                    message="Read-only evidence could not be prepared; current review is preserved",
                    error_type=type(error).__name__,
                ),
            ),
            data=None,
            view_images=[],
        )
    _binding(
        root, worker_id, event_id, view_sha256
    )  # Never return data for a concurrently changed ticket.
    # Disk-only cost telemetry; never another prompt, inference or control gate.
    try:
        path = _inside(
            bound["root"],
            bound["root"]
            / "delegation/workers"
            / worker_id
            / "evidence/query_costs.jsonl",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        metric = dict(
            request_id=request_id,
            event_id=event_id,
            kind=request.get("kind") if isinstance(request, dict) else None,
            status=response["evidence"]["status"],
            compute_seconds=round(perf_counter() - started, 6),
            response_bytes=len(_encoded(response).encode()),
            image_count=len(response["view_images"]),
        )
        with path.open("a") as stream:
            stream.write(_encoded(metric) + "\n")
    except OSError:
        pass
    return response
