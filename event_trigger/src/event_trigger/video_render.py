"""Render a read-only three-camera ACK snapshot with actual control labels."""

import argparse
import collections
import json
import shutil
import subprocess
import textwrap
from pathlib import Path
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

DECISION_COLORS = {
    "allow": "#ffc857",
    "correction": "#68ddb0",
    "takeover": "#ff6b5a",
    "semantic": "#b59cff",
    "stop": "#ff6961",
}
DECISION_PRIORITY = {
    "allow": 0,
    "semantic": 1,
    "correction": 2,
    "takeover": 3,
    "stop": 4,
}


def _decision_kind(decision):
    if decision in ("takeover", "takeover_current_subtask"):
        return "takeover"
    if decision in ("stop", "stop_incomplete"):
        return "stop"
    if decision in (
        "repair_semantics",
        "complete_subtask",
        "handoff",
        "retry_successor",
        "correct_successor",
        "accept_transition",
        "accept_policy_transition",
        "verify_completion",
        "semantic_repair_no_takeover",
        "complete_stage_query_system05",
        "reject_and_requery_system05_successor",
        "complete_subtask_and_handoff",
    ):
        return "semantic"
    if decision in ("edit", "eef"):
        return "correction"
    return "allow"


def decision_markers(live, through):
    """Locate nonphysical GPT decisions at the observation before any ACK they released."""
    markers = {}

    def add(step, kind, source):
        if type(step) is not int or not 0 <= step <= through:
            return
        row = markers.setdefault(
            step, dict(step=step, kind=kind, sources=set(), grasp_judgments=0)
        )
        if DECISION_PRIORITY[kind] > DECISION_PRIORITY[row["kind"]]:
            row["kind"] = kind
        row["sources"].add(source)

    reviews_path = live / "reviews.json"
    if reviews_path.is_file():
        for row in json.loads(reviews_path.read_text()):
            decision = row.get("decision", "")
            if decision.startswith("gpt_direct_") or decision in (
                "return_initial_joints",
            ):
                continue  # GPT direct ownership is shown by the action-source bar.
            add(row.get("at_step"), _decision_kind(decision), "event_review")
    grasp_path = live / "grasp_action_reviews.jsonl"
    if grasp_path.is_file():
        for line in grasp_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A concurrently appended final line is not yet a decision.
            step = row.get("physical_before_step_id", row.get("recorded_at_step_id"))
            mode = (row.get("response") or {}).get("mode", "")
            kind = _decision_kind(mode)
            add(step, kind, "grasp_review")
            if step in markers:
                markers[step]["grasp_judgments"] += 1
    return [
        dict(row, sources=sorted(row["sources"]))
        for step, row in sorted(markers.items())
    ]


def _bar_x(step, through, left, right):
    return left + round((right - left) * step / max(1, through))


def executed_intents(live, through):
    """Show already recorded intent only on the ACKs it actually authorized."""
    path = live / "original_policy_history.json"
    if not path.is_file():
        return {}
    intents = {}
    for row in json.loads(path.read_text()):
        if row.get("source") not in (
            "GPT_ACTION",
            "GPT_SYSTEM0_EDIT",
            "GPT_RETURN_INITIAL_JOINTS",
            "RULE_EEF",
        ):
            continue
        response = row.get("response") or {}
        text = (response.get("assessment") or {}).get(
            "current_subgoal"
        ) or response.get("reason")
        if not text:
            continue
        for step in range(row["start_tick"] + 1, min(row["end_tick"], through) + 1):
            intents[step] = text
    return intents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--through-step", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional unique output inside this run preview directory",
    )
    args = parser.parse_args()
    public = args.run.resolve()
    settings_path = public / "preview/video_settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
    fps = settings.get("fps", 25)
    if type(fps) is not int or fps < 1:
        raise ValueError("Preview fps must be a positive integer")
    metadata = json.loads((public / "launch_manifest.json").read_text())
    live = Path(metadata["native_output"])
    if not live.is_dir():
        live = public / "episode"
    from event_trigger.history_io import read_transitions

    available = read_transitions(live / "experience/manifest.json")
    through = (
        args.through_step
        if args.through_step is not None
        else available[-1]["after_step_id"]
    )
    transitions = [t for t in available if t["after_step_id"] <= through]
    if [t["after_step_id"] for t in transitions] != list(range(1, through + 1)):
        raise RuntimeError("Snapshot must contain complete contiguous actual ACKs")
    steps = {}
    for line in (live / "combined_steps.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        steps[row["step_id"]] = row
    if any((t["after_step_id"] not in steps for t in transitions)):
        raise RuntimeError(
            "Actual step labels are incomplete; retry after writer flush"
        )
    run_manifest = json.loads((live / "combined_manifest.json").read_text())
    markers = decision_markers(live, through)
    marker_by_step = {row["step"]: row for row in markers}
    intents = executed_intents(live, through)
    cancelled = (public / "operator_cancelled.json").is_file()
    target = public / "preview"
    target.mkdir(parents=True, exist_ok=True)
    output = (
        args.output.resolve()
        if args.output
        else target / f"through_step{through}_source_annotated.mp4"
    )
    output.resolve().relative_to(target.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(output.stem + ".tmp.mp4")
    rows = [(0, "INITIAL", transitions[0]["before_images"], 0.0)]
    elapsed = 0.0
    for transition in transitions:
        elapsed += transition["simulation_duration_s"]
        rows.append(
            (
                transition["after_step_id"],
                transition["source"],
                transition["after_images"],
                elapsed,
            )
        )
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 20)
    cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    colors = {
        "SYSTEM0_POLICY": "#3291ff",
        "RULE_EEF": "#63d6e8",
        "GPT_ACTION": "#e655be",
        "GPT_RETURN_INITIAL_JOINTS": "#77dd99",
    }
    # The complete timeline is identical in every frame of this snapshot.
    # Paint it once; only the current ACK cursor changes between frames.
    left, right, bar_y = 18, 1902, 666
    timeline_top = 640
    timeline = Image.new("RGB", (1920, 42), "#17212b")
    timeline_draw = ImageDraw.Draw(timeline)
    timeline_y = bar_y - timeline_top
    timeline_draw.line((left, timeline_y, right, timeline_y), fill="#637587", width=10)
    for transition in transitions:
        end = transition["after_step_id"]
        timeline_draw.line(
            (
                _bar_x(end - 1, through, left, right),
                timeline_y,
                _bar_x(end, through, left, right),
                timeline_y,
            ),
            fill="#49cf7b"
            if transition["source"] == "GPT_ACTION"
            and steps[end].get("owner") == "system0"
            else colors.get(transition["source"], "#bbc7d1"),
            width=8,
        )
    for event in markers:
        x = _bar_x(event["step"], through, left, right)
        timeline_draw.line(
            (x, timeline_y - 15, x, timeline_y + 15),
            fill=DECISION_COLORS[event["kind"]],
            width=5,
        )
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x750",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(temporary),
    ]
    log_path = target / f"through_step{through}_render.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for step, source, images, simulation_time in rows:
                frame = Image.new("RGB", (1920, 750), "#17212b")
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (14, 8),
                    f"{public.name} | snapshot through ACK {through}",
                    fill="white",
                    font=font,
                )
                marker = marker_by_step.get(step)
                row = steps.get(step, {})
                mixed_active = source == "GPT_ACTION" and row.get("owner") == "system0"
                direct_active = source == "GPT_RETURN_INITIAL_JOINTS" or (
                    source == "GPT_ACTION" and not mixed_active
                )
                active = (
                    "GPT JUDGMENT"
                    if marker
                    else "GPT LOCAL CORRECTION"
                    if mixed_active
                    else "GPT DIRECT ACTIVE"
                    if direct_active
                    else "NO GPT JUDGMENT"
                )
                if source == "RULE_EEF" and not marker:
                    active = "RULE SUPPLEMENT / NO GPT"
                badge_color = (
                    DECISION_COLORS[marker["kind"]]
                    if marker
                    else "#49cf7b"
                    if mixed_active
                    else colors.get(source, "#667889")
                )
                draw.rounded_rectangle((1530, 9, 1906, 42), radius=8, fill=badge_color)
                draw.text((1540, 12), active, fill="#17212b", font=small)
                row = steps.get(step, {})
                subtask = row.get("subtask") or {}
                progress = subtask.get("local_progress")
                progress_text = f"{progress:.3f}" if progress is not None else "N/A"
                draw.text(
                    (14, 38),
                    f"ACK {step} | {source} | recorded sim {simulation_time:.2f}s | System05 index {subtask.get('committed_idx', 'N/A')} | progress {progress_text}",
                    fill=colors.get(source, "white"),
                    font=font,
                )
                committed = "System0.5 committed: " + subtask.get(
                    "current_subtask", "Initial observed RGB"
                )
                draw.text(
                    (14, 68),
                    textwrap.shorten(committed, width=150),
                    fill="white",
                    font=small,
                )
                intent = intents.get(step)
                if intent:
                    draw.text(
                        (14, 94),
                        textwrap.shorten(
                            (
                                "Rule motion: "
                                if source == "RULE_EEF"
                                else "GPT action intent: "
                            )
                            + intent,
                            width=150,
                        ),
                        fill=colors.get(source, "white"),
                        font=small,
                    )
                indexed = {item["camera"]: item["path"] for item in images}
                for index, camera in enumerate(cameras):
                    with Image.open(indexed[camera]) as im:
                        im = im.convert("RGB").resize(
                            (640, 480), Image.Resampling.NEAREST
                        )
                        frame.paste(im, (640 * index, 128))
                    draw.text(
                        (640 * index + 10, 136),
                        camera,
                        fill="#ffdc6e",
                        stroke_width=1,
                        stroke_fill="#000000",
                        font=font,
                    )
                if marker:
                    details = f"{marker['kind'].upper()} decision at ACK {step}"
                    if marker["grasp_judgments"]:
                        details += f" | {marker['grasp_judgments']} grasp judgment(s)"
                else:
                    details = (
                        "GPT mixed correction under System0 ownership"
                        if mixed_active
                        else "GPT controls this ACK after takeover"
                        if direct_active
                        else "No intervention judgment at this ACK"
                    )
                    if source == "RULE_EEF":
                        details = "Configured press supplement; robot ACK and tracking only, no actuation verdict"
                draw.text((14, 615), details, fill=badge_color, font=small)
                frame.paste(timeline, (0, timeline_top))
                cursor = _bar_x(step, through, left, right)
                draw.ellipse(
                    (cursor - 8, bar_y - 8, cursor + 8, bar_y + 8),
                    fill="white",
                    outline="#17212b",
                    width=2,
                )
                draw.text(
                    (14, 683),
                    "Blue System0  |  Pink GPT direct  |  Yellow review/allow  |  Green correction  |  Red takeover  |  Purple semantic",
                    fill="white",
                    font=small,
                )
                status = (
                    "validation stopped by user; native outcome not reported"
                    if cancelled
                    else "partial snapshot; final native outcome pending"
                )
                draw.text(
                    (14, 706),
                    f"Actual RGB only | {fps}fps ACK replay | " + status,
                    fill="#bbc7d1",
                    font=small,
                )
                process.stdin.write(frame.tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg failed; inspect " + str(log_path))
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        # MP4 contains the encoded sample count. Decode the whole video only
        # when the container cannot supply it, retaining the same receipt shape.
        probe = json.loads(
            subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_frames,avg_frame_rate:format=duration",
                    "-of",
                    "json",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        stream = probe["streams"][0]
        frames = stream.pop("nb_frames", None)
        if frames is not None and str(frames).isdigit():
            stream["nb_read_frames"] = str(frames)
        else:
            probe = json.loads(
                subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-count_frames",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height,nb_read_frames,avg_frame_rate:format=duration",
                        "-of",
                        "json",
                        str(temporary),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
    else:
        frame_count, duration = imageio_ffmpeg.count_frames_and_secs(str(temporary))
        probe = {
            "streams": [
                {
                    "width": 1920,
                    "height": 750,
                    "nb_read_frames": str(frame_count),
                    "avg_frame_rate": f"{fps}/1",
                }
            ],
            "format": {"duration": str(duration)},
        }
    if int(probe["streams"][0]["nb_read_frames"]) != len(rows):
        raise RuntimeError("Rendered frame count does not match actual observations")
    temporary.replace(output)
    receipt = dict(
        path=str(output),
        run=public.name,
        task=run_manifest["task"],
        seed=run_manifest["seed"],
        through_step=through,
        frames=len(rows),
        fps=fps,
        preview=True,
        actor_input=False,
        no_future_frames=True,
        final_outcome_pending=not cancelled and not (public / "result.json").is_file(),
        operator_cancelled=cancelled,
        recorded_simulation_seconds=elapsed,
        by_source=dict(collections.Counter((t["source"] for t in transitions))),
        intervention_decision_markers=markers,
        progress_bar_shows_current_judgment=True,
        ffprobe=probe,
    )
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
