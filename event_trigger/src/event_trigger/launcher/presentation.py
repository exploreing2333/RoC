"""Read-only actor presentation; native requests, tickets and execution stay intact."""

from copy import deepcopy
import fcntl
import json
from pathlib import Path

from .local_channel import atomic
from .contract_view import (
    compile_contract,
    decode_contract,
    digest,
    GUIDE as CONTRACT_GUIDE,
)
from .motion_view import (
    encode as encode_motion,
    decode as decode_motion,
    mechanics,
    GUIDE as MOTION_GUIDE,
)

VERSION = "actor_view_v2"
STANDING = (
    "control_contract",
    "evidence_access",
    "failure_contract",
    "input_guide",
    "history_path",
    "notes_path",
    "supervisor_history_path",
    "episode_experience",
    "skill_route",
)
ORDER = (
    "instruction",
    "system05",
    "previous_result",
    "new_execution_segments",
    "images",
    "current_state",
    "current_eef",
    "measured_finger_joints_m",
    "robot_tool_geometry",
    "system0_proposal",
    "mixed_control",
    "supervisor_event",
    "pending_transition",
    "successor_after_completion",
)


def protocol_guide():
    return (
        "input is the complete current snapshot; absent dynamic fields stay absent. "
        "presentation_ref is an exact JSON pointer to a value in this same input packet; "
        "resolve it in place (including forward references), without another read. "
        "current_review.guidance_ref uses already delivered standing_context guidance. "
        "standing_context updates named constants; earlier evidence refs are already resolved. Full sources remain on disk. "
        + CONTRACT_GUIDE
        + " "
        + MOTION_GUIDE
    )


def encoded_size(value):
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


def read(path):
    return json.loads(path.read_text())


def _commit(root, cache):
    pending = cache.get("pending")
    if not pending:
        return cache
    folder = root / "events" / pending["event_id"]
    receipt = folder / "delivered.json"
    if not receipt.exists():
        return cache
    delivered = read(receipt)
    event = read(folder / "event.json")
    if (
        delivered.get("event_id") != pending["event_id"]
        or delivered.get("input_sha256") != event["input_sha256"]
        or event.get("context_generation", 0) != cache["generation"]
    ):
        raise ValueError("Presentation acknowledgment does not match its exact event")
    record = dict(
        event_id=pending["event_id"],
        context_generation=cache["generation"],
        acknowledged_text_and_all_images=True,
        decision_binding_unchanged=True,
    )
    atomic(folder / "presentation_ack.json", record)
    return dict(generation=cache["generation"], committed=pending["state_after"])


def _resolve_input(root, event, packet, directory):
    """Resolve only acknowledged earlier public evidence in this context/episode."""
    generation = event.get("context_generation", 0)
    memory = {}

    def source(identifier):
        if identifier in memory:
            return memory[identifier]
        if not identifier or "/" in identifier or "\\" in identifier:
            raise ValueError("Invalid public evidence identity")
        saved = directory / (identifier + ".json")
        if saved.exists():
            item = read(saved)
            old = read(root / "events" / item["event_id"] / "event.json")
        else:
            matches = []
            for path in (root / "events").glob("*/event.json"):
                old = read(path)
                if (
                    old["index"] >= event["index"]
                    or old.get("context_generation", 0) != generation
                ):
                    continue
                data = read(Path(old["input_path"]))
                if data.get("evidence_delivery", {}).get("input_id") == identifier:
                    matches.append((old, data))
            if len(matches) != 1:
                raise ValueError(
                    "Missing or ambiguous earlier public evidence: " + identifier
                )
            old, data = matches[0]
            item = dict(event_id=old["event_id"], input=resolve(data, (identifier,)))
            atomic(saved, item)
        if (
            old["index"] >= event["index"]
            or old.get("context_generation", 0) != generation
            or not (root / "events" / old["event_id"] / "delivered.json").is_file()
        ):
            raise ValueError(
                "Evidence reference was not delivered earlier in this context"
            )
        memory[identifier] = item["input"]
        return item["input"]

    def resolve(value, trail=()):
        if isinstance(value, list):
            return [resolve(item, trail) for item in value]
        if not isinstance(value, dict):
            return deepcopy(value)
        if set(value) == {"evidence_ref"}:
            reference = value["evidence_ref"]
            if reference in trail:
                raise ValueError("Cyclic public evidence reference")
            identifier, pointer = reference.split("#", 1)
            result = source(identifier)
            if pointer and not pointer.startswith("/"):
                raise ValueError("Invalid public evidence pointer")
            for key in pointer.split("/")[1:]:
                key = key.replace("~1", "/").replace("~0", "~")
                result = result[int(key)] if isinstance(result, list) else result[key]
            return resolve(result, (*trail, reference))
        return {key: resolve(item, trail) for key, item in value.items()}

    result = resolve(packet)
    identifier = packet.get("evidence_delivery", {}).get("input_id")
    if identifier:
        atomic(
            directory / (identifier + ".json"),
            dict(event_id=event["event_id"], input=result),
        )
    return result


def present(root, packet, *, recipient=None):
    root = Path(root).resolve()
    if recipient is not None:
        from .delegation import worker_directory

        directory = worker_directory(root, recipient) / "presentation"
    else:
        directory = root / "presentation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "presentation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_path = directory / "delivery_cache.json"
        cache = read(cache_path) if cache_path.exists() else {}
        if cache:
            cache = _commit(root, cache)
        if packet.get("finished"):
            if cache:
                atomic(cache_path, cache)
            return packet
        event = read(root / "events" / packet["event"]["event_id"] / "event.json")
        generation = packet.get("context_generation", 0)
        if event.get("context_generation", 0) != generation:
            raise ValueError("Presentation context differs from the immutable event")
        if cache.get("generation") != generation:
            cache = dict(
                generation=generation,
                committed=dict(types={}, standing={}, motions={}, protocol=False),
            )
        before = deepcopy(cache["committed"])
        after = deepcopy(before)
        context = directory / ("context_" + str(generation))
        context.mkdir(exist_ok=True)
        resolved = _resolve_input(root, event, packet["input"], context)
        contract, types, native = compile_contract(packet["decision_schema"])
        added = {
            key: value for key, value in types.items() if key not in before["types"]
        }
        for key, value in types.items():
            if key in before["types"] and before["types"][key] != value:
                raise ValueError("Immutable presentation type changed")
        after["types"].update(types)
        if decode_contract(contract, after["types"]) != native:
            raise ValueError(
                "Actor contract differs from the native ticket constraints"
            )
        visible = deepcopy(resolved)
        standing = {}
        present_standing = [key for key in STANDING if key in visible]
        for key in present_standing:
            value = visible.pop(key)
            if key not in before["standing"] or before["standing"][key] != value:
                standing[key] = value
            after["standing"][key] = value
        proposal = visible.get("system0_proposal")
        motion_key = None
        header = None
        if isinstance(proposal, dict) and "candidate_full_motion_table" in proposal:
            header = {
                key: deepcopy(proposal[key])
                for key in ("candidate_motion_columns", "candidate_motion_units")
                if key in proposal
            }
            try:
                motion = encode_motion(
                    proposal["candidate_full_motion_table"],
                    header["candidate_motion_columns"],
                )
            except (ValueError, KeyError):
                motion = None  # Unknown layouts retain their complete native table.
            if motion is not None:
                motion_key = digest(
                    dict(header=header, table=proposal["candidate_full_motion_table"])
                )
                after["motions"][motion_key] = dict(header=header, motion=motion)
                proposal.pop("candidate_full_motion_table")
                for key in header:
                    proposal.pop(key)
                if motion_key in before["motions"]:
                    proposal["motion"] = dict(
                        data_id=motion_key, unchanged_geometry=True
                    )
                else:
                    proposal["motion"] = dict(data_id=motion_key, **motion)
                    proposal["mechanics"] = mechanics(
                        motion, visible.get("current_state")
                    )
                    if before["standing"].get("candidate_motion_columns") != header.get(
                        "candidate_motion_columns"
                    ):
                        standing["candidate_motion_columns"] = header.get(
                            "candidate_motion_columns"
                        )
                    after["standing"]["candidate_motion_columns"] = header.get(
                        "candidate_motion_columns"
                    )
                    if before["standing"].get("candidate_motion_units") != header.get(
                        "candidate_motion_units"
                    ):
                        standing["candidate_motion_units"] = header.get(
                            "candidate_motion_units"
                        )
                    after["standing"]["candidate_motion_units"] = header.get(
                        "candidate_motion_units"
                    )
        # Current state is a complete snapshot, not a patch to an old event.
        visible = {key: visible[key] for key in (*ORDER, *visible) if key in visible}
        from .receipt_presentation import (
            compact as compact_receipts,
            expand as expand_receipts,
        )

        visible = compact_receipts(visible)
        reconstructed = expand_receipts(visible)
        for key in present_standing:
            reconstructed[key] = after["standing"][key]
        if motion_key is not None:
            p = reconstructed["system0_proposal"]
            p.pop("motion")
            p.pop("mechanics", None)
            p.update(header)
            p["candidate_full_motion_table"] = decode_motion(
                after["motions"][motion_key]["motion"]
            )
        if reconstructed != resolved:
            raise ValueError("Presentation omitted or changed current public evidence")
        result = {
            key: value
            for key, value in packet.items()
            if key not in ("input", "decision_schema", "decision_contracts")
        }
        result.update(input=visible, decision_contract=contract)
        from .review_fields import press_history_preference

        preference = press_history_preference(resolved)
        if preference:
            if before["standing"].get("press_history_preference") != preference:
                standing["press_history_preference"] = dict(preference)
            after["standing"]["press_history_preference"] = dict(preference)
            result["current_review"] = dict(
                evidence_preference=preference["evidence_preference"],
                evidence_preference_source=preference["evidence_preference_source"],
                guidance_ref="standing_context.press_history_preference",
            )
        if standing:
            result["standing_context"] = standing
        if added:
            result["types_added"] = added
        if not before["protocol"]:
            result["presentation_guide"] = protocol_guide()
        after["protocol"] = True
        result["presentation_version"] = VERSION
        receipt = dict(
            version=VERSION,
            event_id=event["event_id"],
            context_generation=generation,
            native_input_sha256=event["input_sha256"],
            native_schema_sha256=digest(packet["decision_schema"]),
            expanded_schema_sha256=digest(native),
            native_constraints_equal=True,
            complete_current_evidence_equal=True,
            candidate_commands_equal=True,
            current_candidate_commands=(
                after["motions"][motion_key]["motion"]["count"]
                if motion_key is not None
                else len(proposal["candidate_full_motion_table"])
                if isinstance(proposal, dict)
                and isinstance(proposal.get("candidate_full_motion_table"), list)
                else None
            ),
            types_added=len(added),
            standing_fields_added=list(standing),
            prior_references_resolved=True,
            model_history_pruned=False,
            native_schema_characters=encoded_size(packet["decision_schema"]),
            compact_contract_characters=encoded_size(contract) + encoded_size(added),
            native_projected_input_characters=encoded_size(packet["input"]),
            resolved_input_characters=encoded_size(resolved),
            compact_input_characters=encoded_size(visible),
            compact_text_characters=encoded_size(
                {
                    key: result[key]
                    for key in (
                        "input",
                        "decision_contract",
                        "standing_context",
                        "types_added",
                        "presentation_guide",
                    )
                    if key in result
                }
            ),
            image_count=len(packet.get("view_images", [])),
            control_engine_changed=False,
        )
        folder = root / "events" / event["event_id"]
        atomic(folder / "presentation.json", result)
        atomic(folder / "presentation_receipt.json", receipt)
        atomic(
            cache_path,
            dict(
                generation=generation,
                committed=cache["committed"],
                pending=dict(event_id=event["event_id"], state_after=after),
            ),
        )
        return result
