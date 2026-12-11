"""Lossless bounded pages and proof from actual public tool outputs, never reasoning."""

import base64
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path

from .local_channel import atomic

PAGE_CHARS = 16000
MAX_TEXT_CHARS = 80000
MAX_TEXT_BYTES = 100000


class DeliveryIncomplete(ValueError):
    """A confirmed missing public receipt can request a bounded read-only refresh."""


class ContextRetired(DeliveryIncomplete):
    """Confirmed pre-submission compaction; distinct from broken transport."""


class DeliveryCapacityExceeded(ValueError):
    """The complete model-visible packet exceeds the physical output envelope."""

    def __init__(self, packet):
        serialized = encoded(packet)
        self.receipt = dict(
            delivery_capacity_exceeded=True,
            physical_dispatch=False,
            event_id=packet["delivery"]["event_id"],
            view_sha256=packet["delivery"]["view_sha256"],
            text_chars=len(serialized),
            text_bytes=len(serialized.encode()),
            max_text_chars=MAX_TEXT_CHARS,
            max_text_bytes=MAX_TEXT_BYTES,
        )
        super().__init__(
            "Complete delivery exceeds verified transport envelope: "
            f"{self.receipt['text_chars']} chars / {self.receipt['text_bytes']} bytes"
        )


def check_capacity(packet):
    serialized = encoded(packet)
    if len(serialized) > MAX_TEXT_CHARS or len(serialized.encode()) > MAX_TEXT_BYTES:
        raise DeliveryCapacityExceeded(packet)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def equal(first, second):
    if isinstance(first, bool) or isinstance(second, bool):
        return type(first) is type(second) and first == second
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        return first == second  # JSON has one number type; JS emits 0.0 as 0.
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            equal(first[k], second[k]) for k in first
        )
    if isinstance(first, list):
        return len(first) == len(second) and all(
            equal(a, b) for a, b in zip(first, second)
        )
    return first == second


def verify_image_hashes(actual, expected):
    if actual == expected:
        return
    if len(actual) < len(expected):
        remaining = iter(expected)
        if all(
            any(wanted == candidate for candidate in remaining) for wanted in actual
        ):
            raise DeliveryIncomplete(
                "Public image transport omitted exact evidence images; no judgment may be staged"
            )
    raise ValueError("Public image bytes differ from the exact prepared evidence")


def packet_images(blocks):
    """Bind each public text packet to its following images in the same output.

    A single exec/wait may return multiple complete helper results. Their RGB
    remains ordered after its own JSON, rather than belonging to every packet.
    Never borrow images across a text boundary or discard an extra image.
    """
    packet, images = None, []
    for block in blocks:
        if block.get("type") == "input_text":
            if packet is not None:
                yield packet, images
            packet, images = block, []
        elif block.get("type") == "input_image" and packet is not None:
            images.append(block)
    if packet is not None:
        yield packet, images


def atoms(value, path=()):
    if len(encoded(value)) <= PAGE_CHARS - 5000:
        yield dict(path=list(path), value=value)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from atoms(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from atoms(item, (*path, index))
    elif isinstance(value, str):
        # Split JSON-encoded string content, including literal escapes, losslessly.
        content = encoded(value)
        for offset in range(0, len(content), 5000):
            yield dict(
                path=list(path),
                string_json=content[offset : offset + 5000],
                offset=offset,
                total=len(content),
            )
    else:
        raise ValueError("Oversized indivisible public value")


def pages(visible, event_id, view_sha, image_metadata):
    groups, group = [], []
    for item in atoms(visible):
        if group and len(encoded(dict(values=group + [item]))) > PAGE_CHARS - 4000:
            groups.append(group)
            group = []
        group.append(item)
    if group:
        groups.append(group)
    if (
        len(encoded(dict(values=groups[-1], view_images=image_metadata)))
        > PAGE_CHARS - 1000
    ):
        groups.append([])
    result = []
    for index, values in enumerate(groups):
        item = dict(
            delivery=dict(
                protocol="bounded_view_v1",
                event_id=event_id,
                view_sha256=view_sha,
                part=index + 1,
                parts=len(groups),
                ready=index == len(groups) - 1,
            ),
            values=values,
        )
        if item["delivery"]["ready"]:
            item["view_images"] = image_metadata
        if len(encoded(item)) > PAGE_CHARS:
            raise ValueError("Transport page exceeds the fixed output envelope")
        result.append(item)
    # Internal page wrappers never enter model context. Bound the one complete
    # reconstructed packet that the helper actually emits, including metadata.
    check_capacity(
        dict(
            visible,
            delivery=dict(result[-1]["delivery"], complete=True),
            view_images=model_images(visible, image_metadata),
        )
    )
    return result


def model_images(visible, images):
    """Keep exact tool paths internally; model metadata reuses its path alias."""
    encoding = visible.get("path_encoding")
    if not encoding or "event" not in visible:
        return images
    base = encoding["base"] + "/"
    result = []
    descriptors = visible.get("input", {}).get("images", [])
    for item in images:
        value = (
            dict(item, path="@run/" + item["path"][len(base) :])
            if item.get("path", "").startswith(base)
            else dict(item)
        )
        match = None
        if set(value) == {"path", "camera", "role"}:
            for index, descriptor in enumerate(descriptors):
                if isinstance(descriptor, dict) and value == dict(
                    path=(descriptor.get("codex_preview") or {}).get(
                        "path", descriptor.get("path")
                    ),
                    camera=descriptor.get("camera"),
                    role=descriptor.get("role"),
                ):
                    match = index
                    break
        result.append(dict(input_image=match) if match is not None else value)
    return result


def expand_model_images(visible, images):
    """Reconstruct metadata only; actual image bytes retain independent proof."""
    result = []
    for item in images:
        if set(item) != {"input_image"}:
            result.append(dict(item))
            continue
        index = item["input_image"]
        descriptors = visible.get("input", {}).get("images", [])
        if type(index) is not int or not 0 <= index < len(descriptors):
            raise ValueError("Invalid same-packet image descriptor index")
        source = descriptors[index]
        result.append(
            dict(
                path=(source.get("codex_preview") or {}).get(
                    "path", source.get("path")
                ),
                camera=source.get("camera"),
                role=source.get("role"),
            )
        )
    return result


def complete_instruction_guides(view):
    """Duplicate reminders may be omitted only beside exact packaged rule text."""
    from event_trigger.paths import PROJECT_ROOT

    required = (
        "context/eef_control.md",
        "context/skills/robot-hybrid-router/references/input-contract.md",
        "context/skills/robot-grasp-mix/gate.md",
        "context/skills/robot-grasp-mix/SKILL.md",
        "context/skills/robot-subtask-handoff/SKILL.md",
    )
    native_path = view.get("event", {}).get("input_path")
    if not native_path or Path(native_path).parent.parent.name != "events":
        return False
    workspace = Path(native_path).parents[2] / "episode/agent"
    guide = view.get("standing_context", {}).get("input_guide", "")
    if not isinstance(guide, str):
        return False
    sections = list(re.finditer(r"(?m)^Source: ([^\r\n]+)\n", guide))
    found = set()
    for index, section in enumerate(sections):
        path = Path(section[1])
        name = next((name for name in required if path == workspace / name), None)
        if name is None or name in found:
            continue
        body = guide[
            section.end() : sections[index + 1].start()
            if index + 1 < len(sections)
            else len(guide)
        ]
        try:
            expected = (PROJECT_ROOT / "skills/hybrid-policy" / name).read_text()
        except OSError:
            return False
        if not expected or body not in (expected, expected + "\n\n"):
            return False
        found.add(name)
    return found == set(required)


def visible(view):
    from .evidence_api import describe

    out = dict(
        event={key: view["event"][key] for key in ("event_id", "index")},
        current_review=view.get("current_review", {}),
    )
    if view.get("presentation_guide"):
        from .delegation import WORKER_INPUT_POLICY, WORKER_NAVIGATION_POLICY

        # Only the actual complete current packet can replace duplicate policy
        # reminders with navigation. A path/reference or prior view is insufficient.
        complete_guides = complete_instruction_guides(view)
        out["worker_policy"] = (
            WORKER_NAVIGATION_POLICY if complete_guides else WORKER_INPUT_POLICY
        )
        if complete_guides:
            out["worker_policy_basis"] = (
                "Five complete inline guides match packaged resource bytes; lifecycle is in the fixed bootstrap."
            )
        # The presentation cache is committed only after proved delivery and
        # resets on compaction. Reuse that boundary for this stable interface.
        out["evidence_api"] = describe()
    from copy import deepcopy
    from .stage_summary_view import compact as compact_stages, expand as expand_stages

    out["input"] = deepcopy(view["input"])
    if "new_execution_segments" in out["input"]:
        from .execution_segment_view import summary

        out["input"]["new_execution_segments"] = summary(view)
    memory = out["input"].get("acknowledged_working_memory")
    if isinstance(memory, dict) and "completed_subtask_keys" in memory:
        original = memory["completed_subtask_keys"]
        memory["completed_subtask_keys"] = compact_stages(original)
        if expand_stages(memory["completed_subtask_keys"]) != original:
            raise ValueError(
                "Public stage occurrence metadata changed during presentation"
            )
    out["decision_contract"] = view["decision_contract"]
    for field in (
        "types_added",
        "presentation_guide",
        "review_guidance",
        "reused_images",
    ):
        if view.get(field):
            out[field] = view[field]
    if view.get("standing_context"):
        out["standing_context"] = view["standing_context"]
    native_path = view["event"].get("input_path")
    if native_path and Path(native_path).parent.parent.name == "events":
        from .path_presentation import compact

        out = compact(out, Path(native_path).parents[2])
        if any(
            set(item) == {"input_image"}
            for item in model_images(out, view.get("view_images", []))
        ):
            out["image_metadata_guide"] = (
                "view_images.input_image indexes this packet input.images; codex_preview.path overrides path for transport."
            )
    return out


def prepare(root, event_id, view):
    folder = Path(root) / "delegation/events" / event_id
    prepared = json.loads((folder / "prepared.json").read_text())
    try:
        packets = pages(
            visible(view), event_id, prepared["view_sha256"], view["view_images"]
        )
    except DeliveryCapacityExceeded as error:
        atomic(folder / "delivery_capacity_failure.json", error.receipt)
        raise
    body = visible(view)
    complete = dict(
        body,
        delivery=dict(packets[-1]["delivery"], complete=True),
        view_images=model_images(body, view["view_images"]),
    )
    check_capacity(complete)
    atomic(
        folder / "transport.json",
        dict(
            packets=packets,
            page_hashes=[digest(p) for p in packets],
            complete_packet=complete,
        ),
    )
    prepared["transport_protocol"] = "bounded_view_v1"
    atomic(folder / "prepared.json", prepared)
    return packets[0]


def page(root, event_id, number, thread_id, supplement_id=None):
    root = Path(root)
    current = json.loads((root / "current_event.json").read_text())
    folder = root / "delegation/events" / event_id
    prepared = json.loads((folder / "prepared.json").read_text())
    if (
        current["event_id"] != event_id
        or prepared["thread_id"] != thread_id
        or (folder / "staged.json").exists()
    ):
        raise ValueError("Page belongs to a different, stale or already-staged review")
    if supplement_id:
        import re

        if not re.fullmatch("[0-9a-f]{32}", supplement_id):
            raise ValueError("Invalid bound supplement identity")
        wire = json.loads(
            (folder / "supplements" / supplement_id / "transport.json").read_text()
        )
        if wire["source_view_sha256"] != prepared["view_sha256"]:
            raise ValueError("Supplement belongs to a retired source view")
    else:
        wire = json.loads((folder / "transport.json").read_text())
    packets = wire["packets"]
    if type(number) is not int or not 1 <= number <= len(packets):
        raise ValueError("Invalid transport page")
    return packets[number - 1]


def supplement(root, worker_id, event_id, view_sha256, request):
    from .evidence_api import query, describe, _binding

    root = Path(root)
    folder = root / "delegation/events" / event_id
    bound = _binding(root, worker_id, event_id, view_sha256)
    # Do not spend query rounds searching fields in a truncated initial view.
    verify(root, event_id, bound["prepared"], include_supplements=False)
    from .delegated_budget import require_admission

    require_admission(root, "evidence_delivery", role="decision_worker")
    # Successful earlier read-only delivery, rather than strip preparation,
    # commits source-image reuse for this recipient/context only.
    _verify_supplements(root, event_id, bound["prepared"], require_all=False)
    revision = ""
    if isinstance(request, dict) and request.get("kind") in (
        "history",
        "substeps",
        "compare_observations",
        "batch",
    ):
        receipts = (
            root
            / "delegation/workers"
            / worker_id
            / "evidence"
            / ("context_" + str(bound["generation"]) + "_" + str(bound["epoch"]))
            / "context/image_receipts.json"
        )
        if receipts.is_file():
            revision = hashlib.sha256(receipts.read_bytes()).hexdigest()
    identifier = hashlib.sha256(
        (
            view_sha256
            + revision
            + json.dumps(
                request, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
        ).encode()
    ).hexdigest()[:32]
    target = folder / "supplements" / identifier / "transport.json"
    if target.exists():
        return page(
            root,
            event_id,
            1,
            __import__("os").environ.get("CODEX_THREAD_ID"),
            identifier,
        )
    result = query(root, worker_id, event_id, view_sha256, request)
    images = result.pop("view_images", [])
    body = dict(result)  # The current worker already has the proved stable API.
    from .path_presentation import compact

    body = compact(body, root.resolve())
    packets = pages(body, event_id, view_sha256, images)
    for item in packets:
        item["delivery"]["supplement_id"] = identifier
    complete = dict(
        body, delivery=dict(packets[-1]["delivery"], complete=True), view_images=images
    )
    check_capacity(complete)
    image_proofs = []
    for item in images:
        path = Path(item["path"])
        proof = dict(
            path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
        sidecar = path.with_suffix(path.suffix + ".sources.json")
        if sidecar.is_file():
            proof["source_sidecar_sha256"] = hashlib.sha256(
                sidecar.read_bytes()
            ).hexdigest()
            proof["source_images"] = [
                dict(
                    camera=source["camera"],
                    path=source["path"],
                    sha256=hashlib.sha256(
                        Path(source["path"]).read_bytes()
                    ).hexdigest(),
                )
                for source in json.loads(sidecar.read_text()).get("source_images", [])
            ]
        image_proofs.append(proof)
    atomic(
        target,
        dict(
            packets=packets,
            complete_packet=complete,
            source_view_sha256=view_sha256,
            images=image_proofs,
            created_at=datetime.now().astimezone().isoformat(),
        ),
    )
    return packets[0]


def _commit_supplement_images(root, event_id, prepared, wire):
    """Commit only exact proved strips and actual same-episode source frames."""
    root = Path(root).resolve()
    from .path_presentation import expand

    complete = expand(wire["complete_packet"])
    evidence = complete.get("evidence", {})
    directory = evidence.get("recipient_evidence_directory")
    if not directory or not wire["images"]:
        return
    native = json.loads((root / "events" / event_id / "input.json").read_text())
    generation = evidence.get("context_generation")
    epoch = evidence.get("native_compactions")
    expected = (
        root
        / "delegation/workers"
        / prepared["worker_id"]
        / "evidence"
        / ("context_" + str(generation) + "_" + str(epoch))
    ).resolve()
    if (
        Path(directory).resolve() != expected
        or not expected.is_relative_to(root)
        or evidence.get("worker_id") != prepared["worker_id"]
        or evidence.get("thread_id") != prepared["thread_id"]
        or evidence.get("view_sha256") != prepared["view_sha256"]
    ):
        raise ValueError(
            "Supplement image receipt does not belong to this recipient/context"
        )
    manifest = json.loads(
        (root / "episode/rollout/experience/manifest.json").read_text()
    )
    episode = native.get("episode_id") or manifest.get("episode_id")
    if not episode or (
        native.get("episode_id")
        and manifest.get("episode_id")
        and native["episode_id"] != manifest["episode_id"]
    ):
        raise ValueError(
            "Supplement image receipt episode differs from native evidence"
        )
    available = {}
    for row in manifest["transitions"]:
        if row["after_step_id"] > native["step_id"]:
            continue
        for item in row.get("after_images", []):
            path = Path(item["path"]).resolve()
            if path.is_relative_to(root) and path.is_file():
                available[(item["camera"], str(path))] = item
    fresh = set()
    representations = set()
    for item in wire["images"]:
        path = Path(item["path"]).resolve()
        if (
            not path.is_relative_to(expected)
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise ValueError("Proved strip changed before source-image receipt commit")
        representations.add(item["sha256"])
        sidecar = path.with_suffix(path.suffix + ".sources.json")
        if not sidecar.is_file():
            continue  # Cropped strips do not deliver a complete source frame.
        if (
            not item.get("source_sidecar_sha256")
            or hashlib.sha256(sidecar.read_bytes()).hexdigest()
            != item["source_sidecar_sha256"]
        ):
            raise ValueError("Prepared strip source receipt changed before commit")
        sources = json.loads(sidecar.read_text())
        if sources.get("image_sha256") != item["sha256"]:
            raise ValueError("Strip source sidecar does not match its proved image")
        if [
            (source["camera"], source["path"])
            for source in sources.get("source_images", [])
        ] != [
            (source["camera"], source["path"])
            for source in item.get("source_images", [])
        ]:
            raise ValueError("Prepared source image identities changed")
        for source in item.get("source_images", []):
            key = (source["camera"], str(Path(source["path"]).resolve()))
            if key not in available:
                # Optional detail streams have their own immutable capture index.
                from .observation_sources import detail_source, decode

                candidate = Path(key[1])
                match = re.fullmatch(r"ack_(\d{6,})", candidate.parent.name)
                actual_acks = {
                    row["after_step_id"]
                    for row in manifest["transitions"]
                    if row["after_step_id"] <= native["step_id"]
                }
                if not match or int(match[1]) not in actual_acks:
                    raise ValueError(
                        "Strip source is not an actual acknowledged image of this episode"
                    )
                detail = detail_source(
                    dict(
                        root=root,
                        event=dict(
                            input_path=str(root / "events" / event_id / "input.json")
                        ),
                    ),
                    int(match[1]),
                    key[0],
                )
                if detail["path"] != key[1]:
                    raise ValueError("Detail source is not the recorded actual image")
                decode(detail)
            actual = hashlib.sha256(Path(key[1]).read_bytes()).hexdigest()
            if actual != source["sha256"]:
                raise ValueError("Actual source RGB changed after strip preparation")
            fresh.add((key[0], actual))
    if not fresh and not representations:
        return
    from .recipient_images import commit, key

    reference = dict(
        event_id=event_id,
        view_sha256=prepared["view_sha256"],
        supplement_id=wire["packets"][0]["delivery"]["supplement_id"],
    )
    commit(
        root,
        prepared["worker_id"],
        generation,
        epoch,
        episode,
        images=fresh,
        representations=representations,
        references={key(camera, digest): reference for camera, digest in fresh},
    )


def _main_image_scope(root, event_id, prepared):
    if not prepared.get("worker_id"):
        return None  # Legacy transport-only fixtures have no worker scope.
    event = json.loads((root / "events" / event_id / "event.json").read_text())
    packet = json.loads(Path(event["input_path"]).read_text())
    return (
        prepared["worker_id"],
        event.get("context_generation", 0),
        prepared.get("native_compactions", 0),
        packet.get("episode_id"),
    )


def _verify_supplements(root, event_id, prepared, *, require_all=True):
    proofs = []
    for path in sorted(
        (Path(root) / "delegation/events" / event_id / "supplements").glob(
            "*/transport.json"
        )
    ):
        wire = json.loads(path.read_text())
        if wire["source_view_sha256"] != prepared["view_sha256"]:
            continue
        binding = json.loads(
            (
                Path(root)
                / "delegation/agents"
                / prepared["thread_id"]
                / "actor_binding.json"
            ).read_text()
        )
        found = None
        after = datetime.fromisoformat(wire["created_at"])
        for line in Path(binding["session_path"]).open():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            payload = row.get("payload", {})
            if (
                payload.get("type")
                not in ("custom_tool_call_output", "function_call_output")
                or datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
                < after
            ):
                continue
            blocks = payload.get("output", [])
            if not isinstance(blocks, list):
                continue
            for block, image_blocks in packet_images(blocks):
                try:
                    value = json.loads(block.get("text", ""))
                except ValueError:
                    continue
                if (
                    not isinstance(value, dict)
                    or value.get("delivery", {}).get("supplement_id")
                    != path.parent.name
                ):
                    continue
                if not equal(value, wire["complete_packet"]):
                    raise ValueError(
                        "Actual supplement differs from its exact read-only result"
                    )
                hashes = [
                    hashlib.sha256(
                        base64.b64decode(i["image_url"].split(",", 1)[1])
                    ).hexdigest()
                    for i in image_blocks
                ]
                verify_image_hashes(hashes, [i["sha256"] for i in wire["images"]])
                found = dict(
                    request_id=path.parent.name,
                    call_id=payload.get("call_id"),
                    timestamp=row["timestamp"],
                )
        if found is None:
            if require_all:
                raise DeliveryIncomplete(
                    "Read-only evidence is prepared but its public transport is incomplete"
                )
            continue
        _commit_supplement_images(root, event_id, prepared, wire)
        proofs.append(found)
    return proofs


def verify(root, event_id, prepared, *, include_supplements=True):
    """Require every exact page and image in the actual recipient's public log."""
    root = Path(root)
    folder = root / "delegation/events" / event_id
    wire = json.loads((folder / "transport.json").read_text())
    binding = json.loads(
        (
            root / "delegation/agents" / prepared["thread_id"] / "actor_binding.json"
        ).read_text()
    )
    after = datetime.fromisoformat(prepared["prepared_at"].replace("Z", "+00:00"))
    found = {}
    for line in Path(binding["session_path"]).open():
        try:
            row = json.loads(line)
            payload = row.get("payload", {})
            if payload.get("type") not in (
                "custom_tool_call_output",
                "function_call_output",
            ):
                continue
            if datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) < after:
                continue
            blocks = payload.get("output", [])
            if not isinstance(blocks, list):
                continue
            for block, image_blocks in packet_images(blocks):
                try:
                    value = json.loads(block.get("text", ""))
                except ValueError:
                    continue
                receipt = value.get("delivery", {}) if isinstance(value, dict) else {}
                # Supplemental evidence shares the native ticket/view hash but
                # has its own exact payload and public-delivery verifier.
                if receipt.get("supplement_id"):
                    continue
                part = receipt.get("part", 0)
                if (
                    receipt.get("event_id") != event_id
                    or receipt.get("view_sha256") != prepared["view_sha256"]
                    or type(part) is not int
                    or not 1 <= part <= len(wire["packets"])
                ):
                    continue
                if receipt.get("complete"):
                    if not equal(value, wire.get("complete_packet")):
                        raise ValueError(
                            "Complete model-visible view differs from exact prepared evidence"
                        )
                    images = [
                        hashlib.sha256(
                            base64.b64decode(item["image_url"].split(",", 1)[1])
                        ).hexdigest()
                        for item in image_blocks
                    ]
                    verify_image_hashes(
                        images, [x["sha256"] for x in prepared["images"]]
                    )
                    found.update(
                        {
                            p: dict(
                                call_id=payload.get("call_id"),
                                timestamp=row["timestamp"],
                            )
                            for p in range(1, len(wire["packets"]) + 1)
                        }
                    )
                    continue
                if not equal(value, wire["packets"][part - 1]):
                    raise ValueError(
                        "Model-visible page differs from the prepared exact view"
                    )
                if receipt["ready"]:
                    images = []
                    for image in image_blocks:
                        url = image.get("image_url", "")
                        if not url.startswith("data:"):
                            raise ValueError("Missing actual image transport bytes")
                        images.append(
                            hashlib.sha256(
                                base64.b64decode(url.split(",", 1)[1])
                            ).hexdigest()
                        )
                    verify_image_hashes(
                        images, [x["sha256"] for x in prepared["images"]]
                    )
                found[part] = dict(
                    call_id=payload.get("call_id"), timestamp=row["timestamp"]
                )
        except json.JSONDecodeError:
            continue  # A concurrent unfinished trailing JSONL record is not a receipt.
    if set(found) != set(range(1, len(wire["packets"]) + 1)):
        raise DeliveryIncomplete(
            "Incomplete real text/image delivery; request the bound read-only evidence refresh"
        )
    scope = _main_image_scope(root, event_id, prepared)
    if scope:
        from .recipient_images import commit, key, verify_reuse

        verify_reuse(root, *scope, prepared.get("reused_images", []))
        images = {
            (item["camera"], item["sha256"])
            for item in prepared["images"]
            if item.get("camera") in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        }
        reference = dict(event_id=event_id, view_sha256=prepared["view_sha256"])
        if images:
            commit(
                root,
                *scope,
                images=images,
                references={
                    key(camera, digest): reference for camera, digest in images
                },
            )
    result = dict(
        protocol="bounded_view_v1",
        view_sha256=prepared["view_sha256"],
        event_id=event_id,
        thread_id=prepared["thread_id"],
        pages=[dict(part=part, **found[part]) for part in sorted(found)],
        supplements=_verify_supplements(root, event_id, prepared)
        if include_supplements
        else [],
    )
    index = (
        wire.get("complete_packet", {}).get("input", {}).get("new_execution_segments")
    )
    if isinstance(index, dict) and index.get("details_not_inlined") is True:
        result["main_details_not_inlined"] = ["input.new_execution_segments"]
    return result
