"""Bounded actual motion landmarks, never contact or task-state predictions."""

from pathlib import Path
import hashlib
import json


class InteractionImages:
    """Deliver one fixed-camera comparison in the existing decision turn.

    The current three cameras remain authoritative. At most four historical
    images show before/low/after in the fixed camera and the acting wrist low point.
    A lower resting pose must not displace an earlier completed stroke. Pixel
    content is referenced by its existing history path rather than sent again.
    Cache state is committed only after transport accepts the turn.
    """

    def __init__(self, receipt_path=None):
        self.sent = set()
        self.pending = None
        self.episode = None
        self.receipt_path = receipt_path
        self.available = {}
        self.available_acks = {}
        self.context_generation = None
        self.view_sources = {}
        self.regions = {}
        self.region_goal = None

    def _sync_context(self):
        if self.receipt_path is None:
            return False
        path = Path(self.receipt_path).with_name("api_context_window.json")
        if not path.is_file():
            return False
        window = json.loads(path.read_text())
        if window.get("generation") == self.context_generation:
            return False
        self.context_generation = window["generation"]
        self.episode = window["episode_id"]
        self.sent = {tuple(item) for item in window["images"]}
        self.view_sources = window.get("view_sources", {})
        return True

    def _save_receipts(self):
        if self.receipt_path is not None:
            from ..io import write_json

            value = dict(episode_id=self.episode, images=sorted(self.sent))
            if self.context_generation is not None:
                value["generation"] = self.context_generation
            if self.view_sources:
                value["view_sources"] = self.view_sources
            write_json(self.receipt_path, value)

    def reset(self, *, preserve_regions=False):
        self.sent.clear()
        self.pending = self.episode = None
        self.available.clear()
        self.available_acks.clear()
        self.context_generation = None
        self.view_sources.clear()
        # Context retirement invalidates delivery receipts, not the actor's
        # existing crop choices. Keys include episode and semantic label; a
        # crop is only a view preference, never a target/success assertion.
        if not preserve_regions:
            self.regions.clear()
        self.region_goal = None
        if self.receipt_path is not None:
            Path(self.receipt_path).with_name("api_context_window.json").unlink(
                missing_ok=True
            )
        self._save_receipts()

    @staticmethod
    def identity(item):
        return (
            item["camera"],
            hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest(),
        )

    def prepare(self, packet, records, *, current_attached, include_landmarks=True):
        self._sync_context()
        episode = packet.get("episode_id")
        self.region_goal = (
            episode,
            (packet.get("system05") or {}).get("current_subtask"),
        )
        known = set(self.sent) if episode == self.episode else set()
        self.available = {
            str(Path(item["path"]).resolve()): item
            for row in records
            if row["after_step_id"] <= packet["step_id"]
            for item in [*row.get("before_images", []), *row["after_images"]]
        }
        self.available_acks = {
            str(Path(item["path"]).resolve()): row[f"{side}_step_id"]
            for row in records
            if row["after_step_id"] <= packet["step_id"]
            for side in ("before", "after")
            if type(row.get(f"{side}_step_id")) is int
            for item in row.get(f"{side}_images", [])
        }
        staged = set(known)
        if current_attached:
            staged.update(self.identity(item) for item in packet.get("images", []))
        if not include_landmarks:
            # Current camera receipts still describe exactly what was delivered.
            self.pending = (episode, staged, staged - known)
            return []
        scope = packet.get("mixed_control") or {}
        direct_stroke = (packet.get("press_review") or {}).get("stroke")
        if not scope and direct_stroke:
            scope = dict(
                entry_step_id=min(direct_stroke["acks"]), press_stroke=direct_stroke
            )
        from event_trigger.interaction_intent import press_outcome_arms

        press_intent = press_outcome_arms(scope)
        rows = [
            row
            for row in records
            if scope.get("entry_step_id", packet["step_id"])
            < row["after_step_id"]
            <= packet["step_id"]
        ]
        candidates = []
        cached_press = (packet.get("press_review") or {}).get("confirmed_press")
        if (
            (press_intent or scope.get("press_stroke"))
            and rows
            and not (cached_press and cached_press["retreated"])
        ):
            from event_trigger.engine.press_evidence import select_stroke, stroke_from_summary

            if scope.get("press_stroke"):
                stroke = stroke_from_summary(
                    records,
                    scope["entry_step_id"],
                    packet["step_id"],
                    scope["press_stroke"],
                )
            else:
                # Older replay packets lack the host-selected numeric landmarks.
                from event_trigger.engine.interaction_geometry import directions

                stroke = select_stroke(
                    records,
                    scope["entry_step_id"],
                    packet["step_id"],
                    press_intent,
                    directions(packet),
                )
            if stroke:
                before, low, after = stroke["samples"]
                # Compare the same stationary view across the transient. Wrist
                # motion changes apparent cap size/occlusion; its low view is
                # complementary contact geometry, not a displacement reference.
                selected = [
                    (before, "fixed_before"),
                    (low, "fixed_low"),
                    (after, "fixed_after"),
                    (low, "wrist_low"),
                ]
                if (scope.get("press_stroke") or {}).get(
                    "reference"
                ) == "current_pre_ascent_low":
                    selected = [
                        (before, "fixed_before"),
                        (low, "fixed_low"),
                        (low, "wrist_low"),
                    ]
                for sample, role in selected:
                    camera = (
                        "cam_high"
                        if role.startswith("fixed_")
                        else f"cam_{stroke['arm']}_wrist"
                    )
                    candidates.extend(
                        dict(
                            item,
                            step_id=sample["ack"],
                            role=role,
                            landmark_arm=stroke["arm"],
                        )
                        for item in sample["images"]
                        if item["camera"] == camera
                    )
                candidates = self._region_comparison(
                    candidates, stroke, records, packet
                )
        images = []
        for item in candidates:
            key = self.identity(item)
            if key in staged:
                continue
            images.append(item)
            staged.add(key)
            if len(images) == 4:
                break
        self.pending = (episode, staged, staged - known)
        return images

    def _region_comparison(self, candidates, stroke, records, packet=None):
        """Show the actual stroke entry with the low point in the same fixed view."""
        before, low, after = stroke["samples"]
        review = ((packet or {}).get("press_review") or {}).get("low_point") or {}
        entry = next(
            (
                item["start_ack"]
                for item in review.get("occurrences", [])
                if item.get("arm") == stroke["arm"]
                and item.get("low_ack") == low["ack"]
                and type(item.get("start_ack")) is int
                and 0 <= item["start_ack"] < before["ack"] <= low["ack"]
            ),
            None,
        )
        entry_row = next(
            (r for r in records if entry is not None and r["after_step_id"] == entry),
            None,
        )
        if entry is not None and entry_row is None:
            following = next(
                (r for r in records if r.get("before_step_id") == entry), None
            )
            if following:
                entry_row = dict(
                    after_step_id=entry, after_images=following.get("before_images", [])
                )
        entry_image = next(
            (
                im
                for im in (entry_row or {}).get("after_images", [])
                if im["camera"] == "cam_high"
            ),
            None,
        )
        if entry_image:
            candidates = [
                dict(
                    entry_image,
                    role="fixed_stroke_start",
                    step_id=entry,
                    landmark_arm=stroke["arm"],
                ),
                *candidates,
            ]
        if self.receipt_path is None or not self.region_goal[1]:
            return candidates
        region = self.regions.get((*self.region_goal, "cam_high"))
        if region is None:
            return candidates
        rows = [
            row
            for row in records
            if before["ack"] <= row["after_step_id"] <= after["ack"]
        ]
        if not rows:
            return candidates
        # A nearby motion landmark may already be loaded, and the first small
        # retreat need not expose the cap. Retain the actor-selected earlier
        # reference and the current actual endpoint in the same comparison.
        reference_acks = {
            region.get("reference_ack"),
            packet.get("step_id") if packet else None,
        }
        prior = (
            (packet.get("press_review") or {}).get("comparison_reference")
            if packet
            else None
        )
        if (
            prior
            and prior.get("arm") == stroke["arm"]
            and type(prior.get("low_ack")) is int
            and prior["low_ack"] < before["ack"]
            and type(prior.get("stage_index")) is int
            and type((packet.get("system05") or {}).get("committed_idx")) is int
            and prior["stage_index"] < packet["system05"]["committed_idx"]
        ):
            reference_acks.add(prior["low_ack"])
        else:
            prior = None
        maximum = packet["step_id"] if packet else after["ack"]
        selected = {row["after_step_id"]: row for row in rows}
        if entry_image:
            selected[entry] = entry_row
        selected.update(
            {
                row["after_step_id"]: row
                for row in records
                if row["after_step_id"] in reference_acks
                and row["after_step_id"] <= maximum
            }
        )
        rows = [selected[ack] for ack in sorted(selected)]
        try:
            from PIL import Image
            from .evidence_tool import reader

            for row in rows:
                source = next(
                    i for i in row["after_images"] if i["camera"] == "cam_high"
                )
                with Image.open(source["path"]) as frame:
                    if list(frame.size) != region["size"]:
                        return candidates
            path = (
                Path(self.receipt_path).parent
                / "press_regions"
                / (
                    f"{before['ack']}_{low['ack']}_{after['ack']}_"
                    + hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()[
                        :12
                    ]
                    + ".png"
                )
            )
            result = None
            # Preserve the selected ACK interval and approximate display size,
            # using actual detail rather than enlarging ordinary sensor pixels.
            if packet and packet.get("full_observation_path"):
                try:
                    from .evidence_streams import bound_context
                    from event_trigger.launcher.observation_sources import detail_source, decode

                    output = Path(packet["full_observation_path"]).parent.parent.parent
                    bound = bound_context(output, packet)
                    detail_rows = []
                    for row in rows:
                        source = detail_source(bound, row["after_step_id"], "cam_high")
                        frame, source = decode(source)
                        detail_rows.append(
                            dict(
                                after_step_id=row["after_step_id"],
                                after_images=[source],
                            )
                        )
                    width, height = frame.size
                    crop = [
                        round(
                            region["crop"][i]
                            * (
                                width / region["size"][0]
                                if i % 2 == 0
                                else height / region["size"][1]
                            )
                        )
                        for i in range(4)
                    ]
                    scale = max(
                        1, min(4, round(region["scale"] * region["size"][0] / width))
                    )
                    result = reader().image_strip(
                        detail_rows, path, camera="cam_high", crop=crop, scale=scale
                    )
                    result["stream"] = "detail"
                except (ValueError, OSError, KeyError):
                    result = None
            if result is None:
                result = reader().image_strip(
                    rows,
                    path,
                    camera="cam_high",
                    crop=region["crop"],
                    scale=region["scale"],
                )
                result["stream"] = "ack"
            strip = dict(
                path=result["image_path"],
                camera="cam_high",
                step_id=low["ack"],
                role=(
                    "actor_selected_region_before_low"
                    if low["ack"] == after["ack"]
                    else "actor_selected_region_before_low_after"
                ),
                landmark_arm=stroke["arm"],
                stream=result["stream"],
            )
            strip["actual_acks"] = sorted(selected)
            if prior and prior["low_ack"] in selected:
                strip["historical_reference"] = dict(
                    ack=prior["low_ack"],
                    basis=prior.get("basis"),
                    meaning="Earlier same-label own-motion RGB; not current state or success truth.",
                )
            return [strip, *(c for c in candidates if c["role"] == "wrist_low")]
        except (ValueError, OSError, KeyError, StopIteration):
            # A stale crop/optional rendering failure must not remove the
            # original views, end the task, or imply that the effect is known.
            return candidates

    def commit(self):
        if self.pending is not None:
            episode, staged, fresh = self.pending
            changed = self._sync_context()
            self.sent = (
                self.sent | fresh if changed and self.episode == episode else staged
            )
            self.episode = episode
            self.pending = None
            self._save_receipts()

    def record_region(self, path):
        """Reuse an explicit crop selection without marking any pixels seen."""
        self.record_view(path, selection_only=True)

    def record_view(self, path, *, selection_only=False):
        """A completed native image-view receipt may also deliver an actual frame."""
        self._sync_context()
        path = Path(path)
        if not path.is_file():
            return
        item = self.available.get(str(path.resolve()))
        items = [item] if item is not None else []
        sidecar = path.with_suffix(path.suffix + ".sources.json")
        if not items and sidecar.is_file():
            try:
                receipt = json.loads(sidecar.read_text())
                if (
                    receipt.get("image_sha256")
                    == hashlib.sha256(path.read_bytes()).hexdigest()
                ):
                    for source in receipt.get("source_images", []):
                        known = self.available.get(str(Path(source["path"]).resolve()))
                        if known is not None and known["camera"] == source.get(
                            "camera"
                        ):
                            items.append(known)
                    if receipt.get("crop") is not None:
                        if (
                            items
                            and len(items) == len(receipt.get("source_images", []))
                            and self.region_goal
                            and self.region_goal[1]
                            and receipt.get("camera") == "cam_high"
                        ):
                            from PIL import Image

                            with Image.open(items[0]["path"]) as source:
                                width, height = source.size
                            crop = receipt["crop"]
                            scale = receipt.get("scale", 1)
                            if (
                                isinstance(crop, list)
                                and len(crop) == 4
                                and all(type(x) is int for x in crop)
                                and 0 <= crop[0] < crop[2] <= width
                                and 0 <= crop[1] < crop[3] <= height
                                and type(scale) is int
                                and 1 <= scale <= 4
                            ):
                                self.regions[(*self.region_goal, "cam_high")] = dict(
                                    crop=crop,
                                    scale=scale,
                                    size=[width, height],
                                    reference_ack=min(
                                        self.available_acks[
                                            str(Path(item["path"]).resolve())
                                        ]
                                        for item in items
                                    ),
                                )
                        # Seeing a crop never proves delivery of the full frame.
                        items = []
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                # Optional actor-workspace navigation metadata grants no action
                # authority. A malformed record cannot end the physical task.
                items = []
        if items and not selection_only:
            keys = [self.identity(item) for item in items]
            self.sent.update(keys)
            self.view_sources[hashlib.sha256(path.read_bytes()).hexdigest()] = keys
            self._save_receipts()
