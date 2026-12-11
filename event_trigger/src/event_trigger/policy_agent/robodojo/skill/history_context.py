"""Retain recent API history and stable older anchors with addressable archives.

The app-server thread and complete local records are retained. This boundary
does not dispatch actions, summarize observations or invoke another model.
"""

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .instruction_delivery import InstructionDelivery, SHARED, METHOD, CONDITIONAL


class HistoryContextError(ValueError):
    pass


def _packet(block):
    if not isinstance(block, dict) or block.get("type") not in ("input_text", "text"):
        return None
    try:
        value = json.loads(block.get("text", ""))
    except (ValueError, TypeError):
        return None
    required = {"episode_id", "request_id", "step_id", "owner", "evidence_delivery"}
    return value if isinstance(value, dict) and required <= value.keys() else None


def _pointer(value, path):
    if not path.startswith("/"):
        raise HistoryContextError("Evidence reference needs an absolute JSON pointer")
    for key in path.split("/")[1:]:
        key = key.replace("~1", "/").replace("~0", "~")
        try:
            value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise HistoryContextError(
                "Unresolvable current evidence reference"
            ) from error
    return value


class EpisodeHistoryContext:
    def __init__(self, episode, *, recent_steps=128, older_stride=128, prune_every=512):
        if any(
            type(v) is not int or v < 1
            for v in (recent_steps, older_stride, prune_every)
        ):
            raise ValueError(
                "History intervals must be positive physical control-step counts"
            )
        self.episode = Path(episode).resolve()
        self.archive = self.episode / "context_history"
        self.pending_window = None
        self.render_epoch = None
        self.rendered = {}
        self.pending_render = None
        self.recent_steps, self.older_stride, self.prune_every = (
            recent_steps,
            older_stride,
            prune_every,
        )

    def _within_episode(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.episode.parent):
            raise HistoryContextError("Context reference escaped this episode")
        return path

    def _save(self, relative, value):
        path = self.archive / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        temporary = path.with_suffix(path.suffix + ".pending")
        temporary.write_text(encoded + "\n")
        temporary.replace(path)
        return str(path)

    def _public_item(self, value):
        """Archive public content; never expose hidden reasoning or image blobs."""
        if isinstance(value, list):
            return [self._public_item(item) for item in value]
        if not isinstance(value, dict):
            return value
        if value.get("type") == "reasoning":
            raise HistoryContextError("Hidden reasoning is not public history")
        if value.get("type") in ("input_image", "image_url", "image"):
            url = value.get("image_url", value.get("url"))
            if isinstance(url, dict):
                url = url.get("url")
            if isinstance(url, str) and url.startswith("data:image/"):
                try:
                    header, data = url.split(",", 1)
                    mime, encoding = header[5:].split(";", 1)
                    if encoding != "base64":
                        raise ValueError("Unsupported image encoding")
                    suffix = {
                        "image/png": ".png",
                        "image/jpeg": ".jpg",
                        "image/webp": ".webp",
                        "image/gif": ".gif",
                    }[mime]
                    raw = base64.b64decode(data, validate=True)
                except (ValueError, KeyError) as error:
                    raise HistoryContextError("Malformed archived image") from error
                digest = hashlib.sha256(raw).hexdigest()
                path = self.archive / "images" / (digest + suffix)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(path.suffix + ".pending")
                    temporary.write_bytes(raw)
                    temporary.replace(path)
                return dict(type="saved_image", path=str(path), sha256=digest)
        return {key: self._public_item(item) for key, item in value.items()}

    def project(self, payload, *, current):
        """Keep the exact current host request and its entire active tool chain."""
        if payload.get("previous_response_id") is not None:
            raise HistoryContextError(
                "Server-held history cannot be replaced by a local projection"
            )
        inputs = payload.get("input")
        if not isinstance(inputs, list) or not all(isinstance(v, dict) for v in inputs):
            raise HistoryContextError(
                "History projection needs explicit conversation items"
            )
        definitions, packets = {}, []
        for index, item in enumerate(inputs):
            if item.get("role") != "user" or not isinstance(item.get("content"), list):
                continue
            for block_index, block in enumerate(item["content"]):
                packet = _packet(block)
                if packet is None:
                    continue
                input_id = packet["evidence_delivery"].get("input_id")
                if not isinstance(input_id, str):
                    raise HistoryContextError("Current evidence has no input identity")
                definitions.setdefault(input_id, []).append((index, packet))
                packets.append((index, block_index, packet))
        if not packets:
            raise HistoryContextError("No bound framework request in API input")
        boundary, block_index, packet = packets[-1]
        if not isinstance(current, dict) or any(
            packet.get(k) != current.get(k)
            for k in ("episode_id", "request_id", "step_id")
        ):
            raise HistoryContextError(
                "API context does not match the current episode request"
            )
        if any(p["episode_id"] != packet["episode_id"] for _, _, p in packets):
            raise HistoryContextError("Conversation contains another episode")
        # Within a physical-step interval, keep the same old-history cutoff.
        # Do not rewrite an early, still small conversation merely to add a
        # history annotation. The first cut occurs at prune_every.
        floor = (
            packet["step_id"] // self.prune_every * self.prune_every - self.recent_steps
        )
        if floor < 0:
            self.pending_window = None
            self.pending_render = None
            return deepcopy(payload), dict(
                mode="recent_sampled",
                applied=False,
                recent_steps=self.recent_steps,
                older_stride=self.older_stride,
                prune_every=self.prune_every,
                archived_public_items=0,
                current_request_id=packet["request_id"],
                current_step_id=packet["step_id"],
                extra_model_calls=0,
            )
        epoch = packet["step_id"] // self.prune_every
        rendered = dict(self.rendered) if self.render_epoch == epoch else {}
        entry = (packet.get("mixed_control") or {}).get("entry_step_id")
        if type(entry) is int:
            floor = min(floor, entry)
        keep, buckets, stages = {packets[0][0], boundary}, set(), set()
        for index, _, previous in packets:
            step = previous["step_id"]
            bucket = step // self.older_stride
            stage = (previous.get("system05") or {}).get("committed_idx")
            # Preserve original instruction introductions, rather than injecting
            # their bodies again on each new request after an old group retires.
            if (
                step >= floor
                or bucket not in buckets
                or isinstance(previous.get("input_guide"), str)
                or (stage is not None and stage not in stages)
            ):
                keep.add(index)
            buckets.add(bucket)
            if stage is not None:
                stages.add(stage)

        def resolve(value, origin, trail=(), *, all_refs=True):
            if isinstance(value, list):
                return [resolve(v, origin, trail, all_refs=all_refs) for v in value]
            if not isinstance(value, dict):
                return value
            if set(value) == {"evidence_ref"}:
                reference = value["evidence_ref"]
                if not isinstance(reference, str) or "#" not in reference:
                    raise HistoryContextError("Malformed evidence reference")
                identity, pointer = reference.split("#", 1)
                candidates = [
                    (i, p) for i, p in definitions.get(identity, []) if i <= origin
                ]
                if not candidates:
                    raise HistoryContextError(
                        "Current evidence refers to unavailable history"
                    )
                index, source = candidates[-1]
                key = index, pointer
                if key in trail:
                    raise HistoryContextError("Cyclic evidence reference")
                if not all_refs and index in keep:
                    return deepcopy(value)
                return resolve(
                    _pointer(source, pointer), index, (*trail, key), all_refs=all_refs
                )
            return {
                k: resolve(v, origin, trail, all_refs=all_refs)
                for k, v in value.items()
            }

        resolved = resolve(packet, boundary)
        # Preserve semantic-stage anchors even when their original state used
        # an evidence reference. Resolve references only from this episode.
        semantic_stages = set()
        for index, _, old in packets:
            state = resolve(old.get("system05") or {}, index)
            stage = state.get("instance_id", state.get("committed_idx"))
            if stage is not None and stage not in semantic_stages:
                keep.add(index)
                semantic_stages.add(stage)
        mixed = resolved.get("mixed_control") or {}
        protected = [
            v
            for v in [
                mixed.get("entry_step_id"),
                *((mixed.get("press_stroke") or {}).get("acks") or []),
            ]
            if type(v) is int
        ]
        if protected:
            floor = min(floor, *protected)
            keep.update(index for index, _, old in packets if old["step_id"] >= floor)
        takeover = resolved.get("takeover") or {}
        if type(takeover.get("started_step")) is int:
            keep.update(
                index
                for index, _, old in packets
                if old["step_id"] >= takeover["started_step"]
            )
        access = resolved.get("evidence_access") or {}
        reader = self._within_episode(access.get("reader_path", ""))
        workspace = reader.parent.parent
        # Reuse the same authoritative routing, with fresh delivery for this
        # projected context. No old rule body or evidence_ref is required.
        instructions = InstructionDelivery()
        candidates = (
            *SHARED,
            *METHOD.values(),
            *CONDITIONAL,
            "context/skills/robot-grasp-mix/gate.md",
            "context/skills/robot-event-review/initial-goal.md",
        )
        for index, _, previous in packets[:-1]:
            if index in keep and previous.get("input_guide"):
                body = resolve(previous["input_guide"], index)
                if isinstance(body, str):
                    instructions.sent.update(
                        p
                        for p in candidates
                        if "Source: " + str(workspace / p) + "\n" in body
                    )
        resolved = instructions.prepare(resolved, workspace)
        resolved["evidence_delivery"] = dict(
            input_id=packet["evidence_delivery"]["input_id"],
            complete_current_evidence_path=packet["evidence_delivery"].get(
                "complete_current_evidence_path"
            ),
            reused_blocks=0,
            references_materialized=True,
        )

        retired, prefix = [], deepcopy(inputs[: packets[0][0]])
        for number, (index, text_index, previous) in enumerate(packets[:-1]):
            end = packets[number + 1][0]
            group = deepcopy(inputs[index:end])
            if index in keep:
                identity = previous["evidence_delivery"]["input_id"]
                if identity in rendered:
                    group[0] = deepcopy(rendered[identity])
                else:
                    projected = resolve(previous, index, all_refs=False)
                    if projected != previous:
                        group[0]["content"][text_index]["text"] = json.dumps(
                            projected, separators=(",", ":")
                        )
                    rendered[identity] = deepcopy(group[0])
                prefix.extend(group)
                continue
            group[0]["content"][text_index]["text"] = json.dumps(
                resolve(previous, index), separators=(",", ":")
            )
            group_entries = []
            for item in group:
                if (
                    item.get("role") in ("system", "developer")
                    or item.get("type") == "additional_tools"
                ):
                    prefix.append(item)
                    continue
                if item.get("type") == "reasoning" or (
                    item.get("role") == "assistant"
                    and item.get("phase") not in (None, "commentary", "final_answer")
                ):
                    continue
                public = self._public_item(item)
                digest = hashlib.sha256(
                    json.dumps(public, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                path = self.archive / "items" / (digest + ".json")
                if not path.exists():
                    self._save(Path("items") / (digest + ".json"), dict(item=public))
                record = dict(
                    index=len(retired),
                    type=item.get("type", "message"),
                    role=item.get("role"),
                    path=str(path),
                )
                retired.append(record)
                group_entries.append(record)
            group_path = self._save(
                Path("groups")
                / (
                    hashlib.sha256(
                        (
                            previous["request_id"]
                            + ":"
                            + previous["evidence_delivery"]["input_id"]
                        ).encode()
                    ).hexdigest()
                    + ".json"
                ),
                dict(
                    episode_id=packet["episode_id"],
                    step_id=previous["step_id"],
                    entries=group_entries,
                ),
            )
            prefix.append(
                dict(
                    role="user",
                    content=[
                        dict(
                            type="input_text",
                            text=json.dumps(
                                dict(
                                    archived_history=dict(
                                        step_id=previous["step_id"], path=group_path
                                    )
                                ),
                                separators=(",", ":"),
                            ),
                        )
                    ],
                )
            )
        index_path = self._save(
            "index.json",
            dict(
                episode_id=packet["episode_id"],
                before_request_id=packet["request_id"],
                entries=retired,
                meaning="Public model-input/output records; presence is not an execution ACK or verified outcome. "
                "NOTES and actual action history retain their original authority.",
            ),
        )
        resolved["history_context"] = dict(
            mode="recent_sampled",
            index_path=index_path,
            instruction="Recent history and stable older anchors are retained; omitted public messages, decisions and RGB are archived by address. "
            "Read only missing same-episode evidence in one batch. "
            "The current request and active tool results are supplied directly.",
        )
        active = deepcopy(inputs[boundary:])
        original_blocks = active[0]["content"]
        image_types = ("input_image", "image_url", "image")
        original_images = [b for b in original_blocks if b.get("type") in image_types]
        descriptors = resolved.get("images", [])
        cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist")
        actual = {
            d["camera"]: d
            for d in current.get("images", [])
            if d.get("camera") in cameras
        }
        if set(actual) != set(cameras):
            raise HistoryContextError(
                "A projected decision needs all three current camera views"
            )
        images, labels, used = [], [], set()

        def retain(descriptor, *, restore=False):
            index = descriptor.get("attachment_index")
            if type(index) is int and 1 <= index <= len(original_images):
                block = original_images[index - 1]
                used.add(index)
            elif restore:
                source = self._within_episode(descriptor["path"])
                block = dict(
                    type="input_image",
                    image_url="data:image/png;base64,"
                    + base64.b64encode(source.read_bytes()).decode(),
                    detail="original",
                )
            else:
                return
            images.append(block)
            labels.append(dict(descriptor, attachment_index=len(images)))

        for camera in cameras:
            source = actual[camera]
            descriptor = next(
                (
                    d
                    for d in descriptors
                    if d.get("camera") == camera
                    and d.get("path") == source["path"]
                    and d.get("relative_ack") in (None, 0)
                ),
                None,
            )
            retain(
                dict(descriptor or source, role="current_rgb", relative_ack=0),
                restore=True,
            )
        for descriptor in descriptors:
            index = descriptor.get("attachment_index")
            if type(index) is int and index not in used:
                retain(descriptor)
        if any(i not in used for i in range(1, len(original_images) + 1)):
            raise HistoryContextError("A current image has no causal descriptor")
        resolved["images"] = labels
        resolved.pop("image_delivery", None)
        active[0]["content"] = [
            b for b in original_blocks if b.get("type") not in image_types
        ]
        text_index = sum(
            b.get("type") not in image_types for b in original_blocks[:block_index]
        )
        active[0]["content"][text_index]["text"] = json.dumps(
            resolved, separators=(",", ":")
        )
        active[0]["content"].extend(images)
        identity = packet["evidence_delivery"]["input_id"]
        if identity in rendered:
            active[0] = deepcopy(rendered[identity])
        else:
            rendered[identity] = deepcopy(active[0])
        visible = []
        visible_descriptors = [
            d
            for item in [*prefix, *active]
            for block in item.get("content", [])
            if isinstance(block, dict)
            for saved in [_packet(block)]
            if saved is not None
            for d in saved.get("images", [])
        ]
        for descriptor in visible_descriptors:
            camera = descriptor.get("source_camera", descriptor.get("camera"))
            if camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                source = self._within_episode(descriptor["path"])
                visible.append(
                    (camera, hashlib.sha256(source.read_bytes()).hexdigest())
                )
        calls = set()
        for item in active[1:]:
            if item.get("type") in ("function_call", "custom_tool_call"):
                calls.add(item.get("call_id"))
            elif item.get("type") in (
                "function_call_output",
                "custom_tool_call_output",
            ):
                if item.get("call_id") not in calls:
                    raise HistoryContextError(
                        "Projection would orphan an active tool result"
                    )
        result = dict(payload, input=[*prefix, *active])
        self.pending_window = (
            workspace / "context",
            dict(
                episode_id=packet["episode_id"],
                generation=packet["request_id"]
                + ":"
                + packet["evidence_delivery"]["input_id"],
                images=sorted(set(visible)),
            ),
        )
        self.pending_render = (epoch, rendered)
        return result, dict(
            mode="recent_sampled",
            applied=True,
            source_items=len(inputs),
            forwarded_items=len(result["input"]),
            archived_public_items=len(retired),
            recent_steps=self.recent_steps,
            older_stride=self.older_stride,
            prune_every=self.prune_every,
            recent_floor=floor,
            retained_control_turns=len(keep),
            archive_index_path=index_path,
            current_request_id=packet["request_id"],
            current_step_id=packet["step_id"],
            active_tool_chain_preserved=True,
            extra_model_calls=0,
        )

    def commit(self, forwarded_payload=None):
        """A confirmed response.created starts the projected delivery window."""
        if self.pending_window is None:
            return
        directory, window = self.pending_window
        if forwarded_payload is not None:
            digests = set()

            def inspect(value):
                if isinstance(value, list):
                    for item in value:
                        inspect(item)
                elif isinstance(value, dict):
                    url = value.get("image_url", value.get("url"))
                    if isinstance(url, dict):
                        url = url.get("url")
                    if isinstance(url, str) and url.startswith("data:image/"):
                        try:
                            digests.add(
                                hashlib.sha256(
                                    base64.b64decode(
                                        url.split(",", 1)[1], validate=True
                                    )
                                ).hexdigest()
                            )
                        except ValueError as error:
                            raise HistoryContextError(
                                "Malformed forwarded image"
                            ) from error
                    for item in value.values():
                        inspect(item)

            inspect(forwarded_payload.get("input", []))
            window["images"] = [key for key in window["images"] if key[1] in digests]
            receipt_path = directory / "image_receipts.json"
            receipt = (
                json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
            )
            if receipt.get("episode_id") == window["episode_id"]:
                views = {
                    digest: keys
                    for digest, keys in receipt.get("view_sources", {}).items()
                    if digest in digests
                }
                if views:
                    window["view_sources"] = views
                    window["images"] = sorted(
                        {tuple(key) for key in window["images"]}
                        | {tuple(key) for keys in views.values() for key in keys}
                    )
            window["generation"] += (
                ":"
                + hashlib.sha256(
                    json.dumps(
                        [window["images"], window.get("view_sources", {})],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:16]
            )
        path = directory / "api_context_window.json"
        previous = json.loads(path.read_text()) if path.is_file() else {}
        if previous.get("generation") != window["generation"]:
            directory.mkdir(parents=True, exist_ok=True)
            for name in ("api_context_window.json", "image_receipts.json"):
                target = directory / name
                temporary = target.with_suffix(".pending")
                temporary.write_text(json.dumps(window, separators=(",", ":")) + "\n")
                temporary.replace(target)
        self.pending_window = None
        self.render_epoch, self.rendered = self.pending_render
        self.pending_render = None
