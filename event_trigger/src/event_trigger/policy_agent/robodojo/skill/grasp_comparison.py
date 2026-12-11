"""Optional local RGB alignment measurement, never a contact/success oracle.

A selected target patch is matched between actual wrist frames. The actor supplies
an observed closing locus in the reference image. No projection into world space,
calibration, simulator object state, control decisions or new review events.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def measure(frames, poses, *, target_region, closing_point):
    import cv2

    box = np.asarray(target_region, dtype=float)
    if not (
        box.shape == (4,)
        and np.all(np.isfinite(box))
        and np.all((box >= 0) & (box <= 1))
        and box[0] < box[2]
        and box[1] < box[3]
    ):
        raise ValueError(
            "target_region must be an ordered normalized visible target patch"
        )
    point = np.asarray(closing_point, dtype=float)
    if (
        point.shape != (2,)
        or not np.all(np.isfinite(point))
        or np.any((point < 0) | (point > 1))
    ):
        raise ValueError("closing_point must be a normalized observed closing locus")
    h, w = frames[0].shape[:2]
    x0, y0, x1, y1 = np.rint(box * [w, h, w, h]).astype(int)
    x1, y1 = min(x1, w), min(y1, h)
    gray = lambda im: cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY).astype(
        np.float32
    )
    template = gray(frames[0])[y0:y1, x0:x1]
    if min(template.shape) < 6 or template.std() < 4:
        return [
            dict(status="unknown", reason="Selected patch lacks resolved texture")
            for _ in frames
        ]
    q0 = np.asarray(poses[0]["quaternion_wxyz"], dtype=float)
    p0 = np.asarray(poses[0]["position"], dtype=float)
    anchor = point * [w, h]
    previous = (x0, y0)
    result = []
    radius = max(8, int(0.12 * min(w, h)))
    for index, (im, pose) in enumerate(zip(frames, poses)):
        q = np.asarray(pose["quaternion_wxyz"], dtype=float)
        cosine = np.clip(
            abs(np.dot(q0, q)) / (np.linalg.norm(q0) * np.linalg.norm(q)), 0, 1
        )
        angle = float(2 * np.arccos(cosine))
        if im.shape[:2] != (h, w) or angle > np.deg2rad(5):
            result.append(
                dict(
                    status="unknown",
                    reason="View size or wrist orientation changed; select a new reference",
                )
            )
            previous = None
            continue
        if previous is None:
            result.append(
                dict(status="unknown", reason="Tracking lost; no silent reacquisition")
            )
            continue
        if index:
            x, y = previous
            lo_x, lo_y = max(0, x - radius), max(0, y - radius)
            hi_x, hi_y = (
                min(w, x + template.shape[1] + radius),
                min(h, y + template.shape[0] + radius),
            )
            search = gray(im)[lo_y:hi_y, lo_x:hi_x]
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(scores)
            # Repeated texture and close competing locations are not a resolved
            # correspondence. Always compare to the original patch to avoid drift.
            others = scores.copy()
            lx, ly = loc
            r = max(3, min(template.shape) // 3)
            others[max(0, ly - r) : ly + r + 1, max(0, lx - r) : lx + r + 1] = -1
            margin = score - float(others.max())
            if not np.isfinite(score) or score < 0.90 or margin < 0.06:
                result.append(
                    dict(
                        status="unknown",
                        reason="Occluded, changed or ambiguous target patch",
                        correlation=round(score, 4),
                    )
                )
                previous = None
                continue
            previous = (lo_x + lx, lo_y + ly)
        else:
            score, margin = 1.0, None
        center = np.asarray(previous) + [template.shape[1] / 2, template.shape[0] / 2]
        delta = center - anchor
        result.append(
            dict(
                status="measured",
                offset_px=np.round(delta, 2).tolist(),
                distance_px=round(float(np.linalg.norm(delta)), 2),
                correlation=round(score, 4),
                eef_delta_m=np.round(np.asarray(pose["position"]) - p0, 6).tolist(),
            )
        )
    return result


def collect(selection, rows, *, context, key):
    from PIL import Image
    from .evidence_streams import bound_context
    from event_trigger.launcher.evidence_api import _inside

    output, packet = context
    bound = bound_context(output, packet)
    camera = selection["camera"]
    arm = {"cam_left_wrist": "left", "cam_right_wrist": "right"}.get(camera)
    if arm is None or selection.get("stream", "ack") != "ack":
        raise ValueError("grasp_compare uses actual ACK wrist RGB only")
    if any(
        k in selection
        for k in ("compare", "crop", "normalized_crop", "ticks", "tick_range", "stride")
    ):
        raise ValueError(
            "grasp_compare measures full selected ACK frames; do not combine sampling/crop/edge options"
        )
    options = selection["grasp_compare"]
    reference = options["reference_ack"]
    if not rows or rows[0]["after_step_id"] != reference:
        raise ValueError(
            "Select the reference as the first ACK, followed by actual comparison ACKs"
        )
    paths, frames, poses = [], [], []
    for row in rows:
        image = next(im for im in row["after_images"] if im["camera"] == camera)
        path = _inside(bound["root"], image["path"])
        paths.append(path)
        with Image.open(path) as im:
            frames.append(np.asarray(im.convert("RGB")))
        poses.append(row["after_eef"][arm])
    values = measure(
        frames,
        poses,
        target_region=options["target_region"],
        closing_point=options["closing_point"],
    )
    samples = []
    for row, path, value in zip(rows, paths, values):
        samples.append(
            dict(
                ack=row["after_step_id"],
                **value,
                image_path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                gripper_command=row.get("after_state", [None] * 14)[
                    6 if arm == "left" else 13
                ],
            )
        )
    destination = Path(output) / "evidence_measurements" / ("grasp_" + key + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = dict(camera=camera, selection=options, samples=samples)
    destination.write_text(json.dumps(record, indent=2) + "\n")
    last = samples[-1]
    summary = dict(
        kind="local_grasp_rgb_alignment",
        camera=camera,
        reference_ack=reference,
        last={k: v for k, v in last.items() if k not in ("image_path", "sha256")},
        unavailable_acks=[s["ack"] for s in samples if s["status"] != "measured"],
        record_path=str(destination),
        scope="Image-plane offset from an actor-selected closing locus, not depth, object pose, contact or retention. Target motion and perspective can change it; reselect after object/view change.",
    )
    if samples[0]["status"] == last["status"] == "measured":
        summary["distance_change_px"] = round(
            last["distance_px"] - samples[0]["distance_px"], 2
        )
    return summary, paths if selection.get("images", False) else []
