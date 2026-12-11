"""Offline presentation of recorded reviews, candidate prefixes and measured motion.

This renderer reads public records only. It performs no inference, simulation,
pixel detection or camera calibration. World-frame diagrams are illustrative
projections of recorded robot vectors, never arrows registered to camera pixels.
"""

import bisect
import collections
import html
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

BG = "#09111D"
PANEL = "#111E2D"
INK = "#EBF2FA"
MUTED = "#91A4BB"
COLORS = dict(
    policy="#74ABFF",
    rule="#63D6E8",
    allow="#F2C66D",
    correction="#50DFBD",
    semantic="#B69AFF",
    takeover="#FF8379",
    stop="#FF8379",
)
SEMANTIC = {
    "accept_transition",
    "accept_policy_transition",
    "handoff",
    "correct_successor",
    "repair_semantics",
    "complete_subtask",
    "complete_stage_query_system05",
    "verify_completion",
    "semantic_repair_no_takeover",
    "retry_successor",
}


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def kind(mode, owner="system0"):
    if mode in ("takeover", "takeover_current_subtask"):
        return "takeover"
    if mode in ("edit", "eef"):
        return "correction" if owner == "system0" else "takeover"
    if mode in SEMANTIC:
        return "semantic"
    if mode in ("stop", "stop_incomplete"):
        return "stop"
    return "allow"


def delta_mm(before, after):
    return [1000 * (b - a) for a, b in zip(before, after)]


def rotation_deg(a, b):
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2 * math.acos(min(1.0, max(0.0, dot))))


def event_record(packet, response, execution, candidate=None):
    """Bind displayed intent to this request/candidate; execution stays separate."""
    start = packet["step_id"]
    request = packet["request_id"]
    if execution and execution.get("response", {}).get("request_id") != request:
        raise ValueError("Presentation execution request does not match review")
    proposal = packet.get("system0_proposal") or {}
    candidate = candidate or {}
    expected_id = proposal.get("proposal_id")
    if candidate and (
        candidate.get("source_native_step") != start
        or candidate.get("proposal_id") != expected_id
        or candidate.get("action_sha256") != proposal.get("action_sha256")
    ):
        raise ValueError("Presentation candidate does not match exact current request")
    bound_id = (execution or {}).get("response", {}).get("proposal_id")
    if bound_id and bound_id != expected_id:
        raise ValueError("Presentation approval is bound to another candidate")
    mode = response.get("mode", "")
    owner = packet.get("owner", "system0")
    selected = response.get("steps")
    if type(selected) is not int:
        selected = None  # Semantic-only approval never implies a physical prefix.
    count = proposal.get("execution_limit")
    if type(count) is not int:
        count = None
    if selected is not None and count is not None and selected > count:
        raise ValueError("Selected presentation prefix exceeds the valid candidate")
    end = (execution or {}).get("end_tick", start)
    executed = (execution or {}).get("executed_steps", 0)
    if end - start != executed:
        raise ValueError("Recorded presentation ACK interval is inconsistent")
    current = packet.get("current_eef") or {}
    paths = {}
    for arm in ("left", "right"):
        paths[arm] = [[0.0, 0.0, 0.0]] + [
            [1000 * v for v in row[arm]["delta_position_from_current_m"]]
            for row in candidate.get("eef_trajectory", [])
            if arm in row and "delta_position_from_current_m" in row[arm]
        ]
    vectors = {}
    for arm, target in (response.get("target") or {}).items():
        if arm not in current:
            continue
        vectors[arm] = dict(
            delta_mm=delta_mm(current[arm]["position"], target["position"]),
            rotation_deg=rotation_deg(
                current[arm]["quaternion_wxyz"], target["quaternion_wxyz"]
            ),
            gripper_closed=target["gripper_closed"],
        )
    for arm, edit in (response.get("edit") or {}).items():
        offset = [1000 * v for v in edit["delta_position"]]
        endpoint = paths.get(arm, [])
        if selected is None or len(endpoint) <= selected:
            continue  # A correction offset alone is not an absolute EEF trajectory.
        vectors[arm] = dict(
            delta_mm=[a + b for a, b in zip(endpoint[selected], offset)],
            edit_offset_mm=offset,
            rotation_deg=math.degrees(
                math.sqrt(sum(v * v for v in edit["delta_rotation_vector"]))
            ),
            gripper=edit["gripper"],
            relative_to="candidate_pose",
        )
    return dict(
        request_id=request,
        event_id=packet.get("_event_id"),
        step=start,
        mode=mode,
        kind=kind(mode, owner),
        owner=owner,
        trigger=(packet.get("supervisor_event") or {}).get("type", "EVENT_REVIEW"),
        interaction_arms=list((packet.get("mixed_control") or {}).get("goals") or {}),
        reason=response.get("reason", ""),
        assessment=response.get("assessment") or {},
        stage=(packet.get("system05") or {}).get("current_subtask", ""),
        candidate_id=expected_id,
        candidate_commands=count,
        candidate_sha256=proposal.get("action_sha256"),
        selected_commands=selected,
        end_step=end,
        executed_commands=executed,
        unapproved_candidate_commands=(
            max(0, count - selected)
            if count is not None
            and selected is not None
            and mode in ("approve", "keep_system0")
            else count
            if count is not None and mode in ("eef", "takeover")
            else None
        ),
        paths_mm=paths,
        vectors=vectors,
        before_eef=current,
        decision_path=packet.get("_decision_path"),
    )


def load_story(public, through=None):
    """Build a factual presentation model without reading any private files."""
    public = Path(public).resolve()
    launch = read(public / "launch_manifest.json")
    live = Path(launch["native_output"])
    if not live.is_dir():
        live = public / "episode/rollout"
    live.resolve().relative_to(public)
    from .history_io import read_transitions

    transitions = read_transitions(live / "experience/manifest.json")
    through = transitions[-1]["after_step_id"] if through is None else through
    transitions = [t for t in transitions if t["after_step_id"] <= through]
    if not transitions or [t["after_step_id"] for t in transitions] != list(
        range(1, through + 1)
    ):
        raise ValueError("Presentation requires contiguous actual ACKs")
    labels = {}
    for line in (live / "combined_steps.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        labels[row["step_id"]] = row
    if any(t["after_step_id"] not in labels for t in transitions):
        raise ValueError("Presentation is waiting for actual step labels to flush")
    history = read(
        live / "policy_history.json", read(live / "original_policy_history.json", [])
    )
    executions = {r.get("response", {}).get("request_id"): r for r in history}
    reviews = {r.get("request_id"): r for r in read(live / "reviews.json", [])}
    packets = []
    for folder in sorted((public / "events").glob("local-*")):
        if (folder / "retired.json").exists():
            continue
        packet, decision = read(folder / "input.json"), read(folder / "decision.json")
        if packet and decision:
            packet.update(
                _event_id=folder.name, _decision_path=str(folder / "decision.json")
            )
            packets.append((packet, decision.get("decision", decision)))
    # Native/API recordings also have public observation and accepted command history.
    present = {p["request_id"] for p, _ in packets}
    for request, execution in executions.items():
        if not request or request in present:
            continue
        response = execution.get("response") or {}
        paths = (response.get("evidence") or {}).get("observation_paths") or []
        if not paths:
            continue
        observation = Path(paths[0]).parent
        packet = read(observation / "observation_full.json", {})
        if packet.get("request_id") != request:
            continue
        packets.append((packet, response))
    events = []
    for packet, response in packets:
        request, step = packet["request_id"], packet["step_id"]
        execution = executions.get(request)
        # An authored or delivered decision alone does not establish acceptance.
        if step > through or (execution is None and request not in reviews):
            continue
        proposal = packet.get("system0_proposal") or {}
        path = proposal.get("proposal_path")
        candidate = {}
        if path:
            path = Path(path).resolve()
            path.relative_to(public)
            candidate = read(path, {})
        if execution:
            interval = transitions[step : min(execution["end_tick"], through)]
            if any(t["source"] != execution["source"] for t in interval):
                raise ValueError(
                    "Displayed execution source does not match actual ACKs"
                )
        events.append(event_record(packet, response, execution, candidate))
    events.sort(key=lambda e: (e["step"], e.get("event_id") or ""))
    elapsed, rows = (
        0.0,
        [
            dict(
                step=0,
                source="INITIAL",
                images=transitions[0]["before_images"],
                seconds=0.0,
            )
        ],
    )
    for t in transitions:
        elapsed += t["simulation_duration_s"]
        rows.append(
            dict(
                step=t["after_step_id"],
                source=t["source"],
                images=t["after_images"],
                seconds=elapsed,
            )
        )
    result = read(public / "result.json", {})
    terminal_step = result.get("native_actions")
    return dict(
        public=public,
        live=live,
        through=through,
        rows=rows,
        labels=labels,
        transitions=transitions,
        events=events,
        result=result,
        terminal_step=terminal_step,
        native_success=result.get("native_success"),
    )


def acknowledged(event, step):
    return max(0, min(step, event["end_step"]) - event["step"])


def actual_vector(story, event, step, arm):
    end = min(step, event["end_step"])
    if end <= event["step"] or arm not in event["before_eef"]:
        return [0.0, 0.0, 0.0]
    eef = story["transitions"][end - 1].get("after_eef") or {}
    if arm not in eef:
        return None
    return delta_mm(event["before_eef"][arm]["position"], eef[arm]["position"])


def _font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", size
    )


class Painter:
    """Consistent visual grammar for policy, review, correction and actual motion."""

    def __init__(self, story):
        self.story = story
        self.starts = [e["step"] for e in story["events"]]
        self.fonts = {n: _font(n) for n in (14, 16, 18, 20, 22, 26, 30, 36, 44)}
        self.latin = {
            n: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", n)
            for n in self.fonts
        }
        self.width_cache, self.wrap_cache = {}, {}
        self.base = Image.new("RGB", (1920, 1080), BG)
        d = ImageDraw.Draw(self.base)
        self.text(d, (32, 24), "HYBRID POLICY", 36, INK)
        self.text(d, (352, 37), "Event-driven robot collaboration", 20, MUTED)
        self.text(
            d, (1490, 37), story["public"].name.replace("episode_", ""), 20, MUTED
        )
        d.line((32, 86, 1888, 86), fill="#28374A", width=1)
        for box in [
            (32, 178, 992, 898),
            (1016, 178, 1416, 478),
            (1016, 536, 1416, 836),
            (1440, 146, 1888, 898),
        ]:
            d.rounded_rectangle(box, radius=16, fill=PANEL)
        self.text(d, (32, 150), "Main view / Scene and both arms", 18, MUTED)
        self.text(d, (1016, 150), "Left wrist / Contact detail", 18, MUTED)
        self.text(d, (1016, 508), "Right wrist / Contact detail", 18, MUTED)
        self.text(
            d, (1016, 853), "All views are recorded actual observations", 16, MUTED
        )
        self.text(
            d,
            (32, 1028),
            "Blue: policy | Gold: review / approve | Green: correction | Purple: semantic commit | Red: full-stage takeover",
            18,
            MUTED,
        )
        self.text(
            d,
            (32, 1054),
            "Candidate = proposed robot motion. Direction diagrams use world coordinates, not camera-pixel projection.",
            14,
            MUTED,
        )

    def text(self, draw, xy, value, size=20, color=INK):
        x, y = xy
        for text, latin in self.runs(str(value)):
            font = self.latin[size] if latin else self.fonts[size]
            draw.text((x, y), text, fill=color, font=font)
            x += font.getlength(text)

    @staticmethod
    def runs(value):
        previous, chunk = None, ""
        for char in value:
            latin = ord(char) < 0x2E80
            if previous is not None and latin != previous:
                yield chunk, previous
                chunk = ""
            chunk += char
            previous = latin
        if chunk:
            yield chunk, previous

    def width(self, value, size):
        key = str(value), size
        if key not in self.width_cache:
            self.width_cache[key] = sum(
                (self.latin[size] if latin else self.fonts[size]).getlength(text)
                for text, latin in self.runs(str(value))
            )
        return self.width_cache[key]

    def wrap(self, draw, xy, value, width, size=18, lines=3, color=MUTED):
        key = str(value), width, size
        if key not in self.wrap_cache:
            line, output = "", []
            for char in str(value).replace("\n", " "):
                if self.width(line + char, size) > width:
                    output.append(line)
                    line = ""
                line += char
            if line:
                output.append(line)
            self.wrap_cache[key] = output
        output = self.wrap_cache[key]
        if len(output) > lines:
            output = output[:lines]
            output[-1] = output[-1][:-2] + "…"
        for i, line in enumerate(output):
            self.text(draw, (xy[0], xy[1] + i * (size + 7)), line, size, color)

    def arrow(self, draw, start, end, color, width=4, dashed=False):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length < 2:
            return
        if dashed:
            for i in range(0, int(length), 12):
                a, b = i / length, min(1, (i + 6) / length)
                draw.line(
                    (
                        start[0] + a * dx,
                        start[1] + a * dy,
                        start[0] + b * dx,
                        start[1] + b * dy,
                    ),
                    fill=color,
                    width=width,
                )
        else:
            draw.line((*start, *end), fill=color, width=width)
        ux, uy = dx / length, dy / length
        draw.polygon(
            [
                end,
                (end[0] - 12 * ux + 5 * uy, end[1] - 12 * uy - 5 * ux),
                (end[0] - 12 * ux - 5 * uy, end[1] - 12 * uy + 5 * ux),
            ],
            fill=color,
        )

    def cells(self, draw, y, count, selected, done, color):
        count = min(32, count or 0)
        for i in range(count):
            x = 1464 + i * 12.4
            chosen = selected is not None and i < selected
            fill = color if i < done else "#314857" if chosen else "#1D2938"
            draw.rounded_rectangle(
                (x, y, x + 9.4, y + 22),
                radius=2,
                fill=fill,
                outline=color if chosen else "#3C4757",
                width=1,
            )
            if not chosen:
                draw.line((x + 1, y + 18, x + 8, y + 5), fill="#626B79", width=1)

    def diagram(self, draw, event, step):
        vectors, paths = event["vectors"], event["paths_mm"]
        arms = list(vectors) or event.get("interaction_arms") or ["left", "right"]
        arm = max(
            arms,
            key=lambda a: sum(
                v * v
                for v in vectors.get(a, {}).get(
                    "delta_mm", paths.get(a, [[0, 0, 0]])[-1]
                )
            ),
        )
        target = vectors.get(arm, {}).get("delta_mm")
        path = paths.get(arm) or [[0.0, 0.0, 0.0]]
        actual = actual_vector(self.story, event, step, arm)

        def project(v):
            return (0.86 * v[0] - 0.72 * v[1], 0.34 * v[0] + 0.42 * v[1] - v[2])

        points = path + ([target] if target else []) + ([actual] if actual else [])
        scale = 78 / max(10, max(math.hypot(*project(v)) for v in points))
        origin = (1656, 612)

        def screen(v):
            x, y = project(v)
            return origin[0] + scale * x, origin[1] + scale * y

        self.text(
            draw,
            (1464, 493),
            ("Left arm" if arm == "left" else "Right arm")
            + " / Proposed and measured motion",
            18,
        )
        for vector, label in [([26, 0, 0], "X"), ([0, 26, 0], "Y"), ([0, 0, 26], "Z")]:
            end = (origin[0] + project(vector)[0], origin[1] + project(vector)[1])
            self.arrow(draw, origin, end, "#52657A", 1)
            self.text(draw, (end[0] + 4, end[1] - 7), label, 14, MUTED)
        # A candidate is a plan; the dashed path never claims future execution.
        if len(path) > 1:
            draw.line([screen(p) for p in path], fill="#536174", width=2)
        if event["kind"] == "correction" and len(path) > 1:
            self.arrow(draw, origin, screen(path[-1]), COLORS["allow"], 3, dashed=True)
        elif event["selected_commands"]:
            selected = min(event["selected_commands"], len(path) - 1)
            for a, b in zip(path[:selected], path[1 : selected + 1]):
                draw.line((*screen(a), *screen(b)), fill=COLORS["allow"], width=4)
            if selected:
                self.arrow(
                    draw,
                    screen(path[max(0, selected - 1)]),
                    screen(path[selected]),
                    COLORS["allow"],
                    4,
                )
            if selected and selected < len(path) - 1:
                x, y = screen(path[selected])
                draw.line((x - 6, y - 6, x + 6, y + 6), fill=COLORS["allow"], width=3)
                draw.line((x - 6, y + 6, x + 6, y - 6), fill=COLORS["allow"], width=3)
        if target:
            self.arrow(draw, origin, screen(target), COLORS[event["kind"]], 5)
        if actual and any(abs(v) > 0.05 for v in actual):
            self.arrow(draw, origin, screen(actual), INK, 3)
        draw.ellipse(
            (origin[0] - 4, origin[1] - 4, origin[0] + 4, origin[1] + 4), fill=INK
        )
        if target:
            dominant = max(range(3), key=lambda i: abs(target[i]))
            self.text(
                draw,
                (1464, 724),
                "Target  "
                + "  ".join(f"{a}{v:+.1f}" for a, v in zip("XYZ", target))
                + " mm",
                16,
                COLORS[event["kind"]],
            )
            magnitude = target[dominant]
            direction = (
                ("Press down ↓" if magnitude < 0 else "Lift ↑")
                if dominant == 2
                else (
                    "XYZ"[dominant] + (" positive" if magnitude >= 0 else " negative")
                )
            )
            self.text(
                draw,
                (1464, 534),
                direction + f" {abs(magnitude):.1f} mm",
                26,
                COLORS[event["kind"]],
            )
        elif event["selected_commands"] and len(path) > 1:
            endpoint = path[min(event["selected_commands"], len(path) - 1)]
            axis = max(range(3), key=lambda i: abs(endpoint[i]))
            direction = (
                ("Descend ↓" if endpoint[axis] < 0 else "Lift ↑")
                if axis == 2
                else "XYZ"[axis] + (" positive" if endpoint[axis] >= 0 else " negative")
            )
            self.text(
                draw,
                (1464, 534),
                direction + f" {abs(endpoint[axis]):.1f} mm",
                26,
                COLORS["allow"],
            )
            self.text(
                draw,
                (1464, 724),
                "Approved prefix: FK motion intent",
                16,
                COLORS["allow"],
            )
        if actual and acknowledged(event, step):
            self.text(
                draw,
                (1464, 749),
                "Measured  "
                + "  ".join(f"{a}{v:+.1f}" for a, v in zip("XYZ", actual))
                + " mm",
                16,
                INK,
            )
        if target:
            vector = vectors[arm]
            gripper = (
                "closed"
                if vector.get("gripper_closed") is True
                else "open"
                if vector.get("gripper_closed") is False
                else vector.get("gripper", "unchanged")
            )
            remaining = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(target, actual or [0, 0, 0]))
            )
            caption = f"Rotation {vector['rotation_deg']:.1f}° / Gripper {gripper}"
            if acknowledged(event, step) and "edit_offset_mm" not in vector:
                caption += f" / To target {remaining:.1f}mm"
            self.text(draw, (1464, 774), caption, 14, MUTED)
        self.text(
            draw,
            (1464, 696),
            "Dashed: candidate | Color: target | White: measured",
            14,
            MUTED,
        )

    def frame(self, step, event_index=None, reviewing=False):
        frame = self.base.copy()
        d = ImageDraw.Draw(frame)
        row = self.story["rows"][step]
        index = (
            bisect.bisect_right(self.starts, step) - 1
            if event_index is None
            else event_index
        )
        event = self.story["events"][index] if index >= 0 else None
        label = self.story["labels"].get(step, {})
        stage = (label.get("subtask") or {}).get("current_subtask") or (
            event or {}
        ).get("stage", "Initial scene")
        self.wrap(d, (32, 104), "Current subtask / " + stage, 1350, 22, 1, INK)
        self.text(
            d, (1464, 105), f"ACK {step:04d} / {self.story['through']:04d}", 22, MUTED
        )
        images = {i["camera"]: i["path"] for i in row["images"]}
        for name, box in [
            ("cam_high", (32, 178, 960, 720)),
            ("cam_left_wrist", (1016, 178, 400, 300)),
            ("cam_right_wrist", (1016, 536, 400, 300)),
        ]:
            with Image.open(images[name]) as im:
                frame.paste(
                    im.convert("RGB").resize(box[2:], Image.Resampling.LANCZOS), box[:2]
                )
        owner = label.get("owner", (event or {}).get("owner", "system0"))
        source = row["source"]
        color = (
            COLORS["rule"]
            if source == "RULE_EEF"
            else COLORS["policy"]
            if source == "SYSTEM0_POLICY"
            else COLORS["correction"]
            if owner == "system0"
            else COLORS["takeover"]
        )
        if reviewing and event:
            color = COLORS[event["kind"]]
        badge = (
            "GPT review / Scene paused"
            if reviewing
            else "GPT local action / Policy retains ownership"
            if source.startswith("GPT") and owner == "system0"
            else "GPT full-stage control"
            if owner != "system0"
            else "Policy execution"
        )
        if source == "RULE_EEF" and not reviewing:
            badge = "Rule supplement / No GPT review"
        d.rounded_rectangle(
            (48, 850, 48 + min(800, self.width(badge, 20) + 36), 884), radius=8, fill=BG
        )
        self.text(d, (66, 856), badge, 20, color)
        autonomous = (
            event is not None
            and source == "SYSTEM0_POLICY"
            and not reviewing
            and step > event["end_step"]
        )
        if source == "RULE_EEF" and not reviewing:
            self.text(d, (1464, 169), "Status / Operator rule", 16, MUTED)
            self.text(d, (1464, 219), "Press supplement", 30, COLORS["rule"])
            self.wrap(
                d,
                (1464, 283),
                "One bounded rule motion. No GPT approval or correction turn at this ACK.",
                392,
                22,
                4,
            )
            self.wrap(
                d,
                (1464, 466),
                "Actual robot motion and tracking are recorded. Button success is judged separately from historical RGB.",
                392,
                20,
                5,
            )
            event = None
        if autonomous:
            self.text(d, (1464, 169), "Status / No new review", 16, MUTED)
            self.text(d, (1464, 219), "Policy execution", 30, COLORS["policy"])
            self.text(d, (1464, 283), "No GPT judgment at this ACK", 22, INK)
            self.wrap(
                d,
                (1464, 340),
                "The policy may generate and execute new chunks until an actual supervision event.",
                392,
                20,
                3,
            )
            self.text(d, (1464, 466), f"Last review / ACK {event['step']}", 18, MUTED)
            self.text(d, (1464, 501), event["mode"], 18, MUTED)
            self.wrap(
                d,
                (1464, 580),
                "Supervision events: new acquisition, declared press, and independent semantic or progress events.",
                392,
                18,
                5,
            )
            if step == self.story["terminal_step"]:
                self.text(
                    d,
                    (1464, 864),
                    "Native success / End here"
                    if self.story["native_success"]
                    else "Native terminal / Unsuccessful",
                    18,
                    COLORS["correction"],
                )
            event = None
        if event:
            color = COLORS[event["kind"]]
            title = {
                "allow": "Approve prefix",
                "correction": "Local correction",
                "semantic": "Semantic / stage review",
                "takeover": "Full-stage takeover",
                "stop": "Stop review",
            }[event["kind"]]
            context = (
                "GPT review at this ACK"
                if reviewing
                else "Execute prior approval / No new review"
                if step > event["step"]
                else "Review completed at this ACK"
            )
            self.text(d, (1464, 169), context, 16, MUTED)
            self.text(d, (1464, 205), title, 30, color)
            selected, count = event["selected_commands"], event["candidate_commands"]
            done = acknowledged(event, step)
            if selected is not None:
                denominator = (
                    count
                    if event["kind"] == "allow" and count is not None
                    else "5 maximum"
                )
                self.text(d, (1464, 257), f"{selected} / {denominator}", 44, color)
                self.text(
                    d,
                    (1464, 313),
                    (
                        "Prefix steps / Current valid candidate"
                        if event["kind"] == "allow"
                        else "Correction steps / ACK limit"
                    ),
                    16,
                    MUTED,
                )
                if count is not None:
                    self.cells(
                        d,
                        350,
                        count,
                        selected if event["kind"] == "allow" else 0,
                        done if event["kind"] == "allow" else 0,
                        color,
                    )
                    suffix = event["unapproved_candidate_commands"]
                    caption = (
                        f"Candidate commands {selected + 1}–{count} unapproved"
                        if suffix and event["kind"] == "allow"
                        else "Entire valid candidate approved this time"
                        if event["kind"] == "allow"
                        else f"Original candidate: {count} commands discarded / Use correction target"
                    )
                    self.text(d, (1464, 386), caption, 16, MUTED)
                self.text(
                    d,
                    (1464, 419),
                    f"Acknowledged execution: {done} / {selected} steps",
                    22,
                    INK,
                )
                if event["kind"] == "correction":
                    self.cells(d, 453, selected, selected, done, color)
                else:
                    self.text(
                        d,
                        (1464, 453),
                        "Approval binds only this candidate; replan afterward",
                        14,
                        MUTED,
                    )
                self.diagram(d, event, step)
            else:
                self.text(
                    d,
                    (1464, 270),
                    "Delegate policy continuation"
                    if event["kind"] == "allow"
                    else "0 robot actions",
                    26,
                    color,
                )
                explanation = (
                    "No fixed prefix selected; policy continues to the next actual event for GPT review."
                    if event["kind"] == "allow"
                    else "Review the subtask and actual outcomes; semantic approval implicitly authorizes no robot motion."
                )
                self.wrap(d, (1464, 320), explanation, 390, 20, 4)
            assessment = event["assessment"]
            evidence = assessment.get("expected_next_intent") or event["reason"]
            self.wrap(d, (1464, 802), evidence, 394, 16, 2, MUTED)
            if step == self.story["terminal_step"]:
                terminal = (
                    "Native success / End here"
                    if self.story["native_success"]
                    else "Native terminal / Unsuccessful"
                )
                self.text(
                    d,
                    (1464, 864),
                    terminal,
                    18,
                    COLORS["correction"]
                    if self.story["native_success"]
                    else COLORS["stop"],
                )
        # Whole-episode context is a record index, not an assertion of future state.
        left, right, y = 32, 1888, 977
        d.line((left, y, right, y), fill="#2D3C50", width=10)
        for t in self.story["transitions"]:
            end = t["after_step_id"]
            owner = self.story["labels"][end].get("owner", "system0")
            c = (
                COLORS["rule"]
                if t["source"] == "RULE_EEF"
                else COLORS["policy"]
                if t["source"] == "SYSTEM0_POLICY"
                else COLORS["correction"]
                if owner == "system0"
                else COLORS["takeover"]
            )
            d.line(
                (
                    left + (right - left) * (end - 1) / self.story["through"],
                    y,
                    left + (right - left) * end / self.story["through"],
                    y,
                ),
                fill=c,
                width=8,
            )
        for e in self.story["events"]:
            x = left + (right - left) * e["step"] / self.story["through"]
            d.line((x, y - 14, x, y + 14), fill=COLORS[e["kind"]], width=3)
        cursor = left + (right - left) * step / self.story["through"]
        d.ellipse((cursor - 7, y - 7, cursor + 7, y + 7), fill=INK)
        self.text(
            d,
            (32, 921),
            f"Action timeline / Recorded simulation: {row['seconds']:.2f} s",
            20,
            INK,
        )
        self.text(d, (1270, 921), "Reading pauses add no physical actions", 18, MUTED)
        return frame


def _hold_frames(event, fps):
    if event["kind"] in ("correction", "takeover"):
        return round(3.2 * fps)
    if event["kind"] == "semantic":
        return round(1.7 * fps)
    short = event["unapproved_candidate_commands"]
    return round((1.2 if short else 0.45) * fps)


def render(public, through=None, output=None):
    renderer_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    story = load_story(public, through)
    target = story["public"] / "preview/presentation"
    output = Path(output).resolve() if output else target / "presentation.mp4"
    output.relative_to(story["public"] / "preview")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    fps, painter = 25, Painter(story)
    temporary = output.with_suffix(".tmp.mp4")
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
        "1920x1080",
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
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(temporary),
    ]
    events_by_step = collections.defaultdict(list)
    for i, event in enumerate(story["events"]):
        events_by_step[event["step"]].append((i, event))
    frame_count, observations = 0, []
    with output.with_suffix(".render.log").open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for row in story["rows"]:
                step = row["step"]
                observations.append(dict(step=step, video_frame=frame_count))
                if step in events_by_step:
                    for i, event in events_by_step[step]:
                        event["video_seconds"] = frame_count / fps
                        event["hold_frames"] = _hold_frames(event, fps)
                        frame = painter.frame(step, i, reviewing=True)
                        payload = frame.tobytes()
                        for _ in range(event["hold_frames"]):
                            process.stdin.write(payload)
                        frame_count += event["hold_frames"]
                frame = painter.frame(step)
                process.stdin.write(frame.tobytes())
                frame_count += 1
                if row["source"] in (
                    "GPT_ACTION",
                    "GPT_SYSTEM0_EDIT",
                    "GPT_RETURN_INITIAL_JOINTS",
                ):
                    payload = frame.tobytes()
                    for _ in range(12):
                        process.stdin.write(payload)
                    frame_count += 12
                if step == story["through"]:
                    payload = frame.tobytes()
                    for _ in range(2 * fps):
                        process.stdin.write(payload)
                    frame_count += 2 * fps
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Presentation encoder failed; inspect render log")
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe = json.loads(
            subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=nb_frames,width,height:format=duration",
                    "-of",
                    "json",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        encoded = int(probe["streams"][0]["nb_frames"])
    else:
        encoded, _ = imageio_ffmpeg.count_frames_and_secs(str(temporary))
        probe = dict(frames=encoded)
    if encoded != frame_count:
        raise RuntimeError("Presentation frame accounting mismatch")
    temporary.replace(output)
    interesting = [e for e in story["events"] if e["kind"] == "correction"]
    highlight = (
        interesting[-1]
        if interesting
        else max(story["events"], key=lambda e: e["unapproved_candidate_commands"] or 0)
    )
    highlight_start = max(0, highlight["video_seconds"] - 2)
    highlight_path = output.with_name(output.stem + "_highlight.mp4")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(highlight_start),
            "-i",
            str(output),
            "-t",
            str(min(12.0, frame_count / fps - highlight_start)),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            "-y",
            str(highlight_path),
        ],
        check=True,
    )
    poster = output.with_suffix(".png")
    painter.frame(
        highlight["step"], story["events"].index(highlight), reviewing=True
    ).save(poster)
    receipt = dict(
        schema="hybrid.video_presentation.v1",
        path=str(output),
        highlight_path=str(highlight_path),
        run=str(story["public"]),
        actor_input=False,
        renderer_sha256=renderer_sha256,
        source_observations=story["through"] + 1,
        source_ack_range=[0, story["through"]],
        source_ack_fps=25,
        encoded_frames=frame_count,
        presentation_fps=fps,
        repeated_observations_for_reading=frame_count - (story["through"] + 1),
        observation_frame_map=observations,
        events=story["events"],
        calibration_used=False,
        future_simulation_used=False,
        model_calls=0,
        direction_reference="world/native_eef, schematic projection only",
        native_outcome=story["result"]
        if story["terminal_step"] is not None
        and story["terminal_step"] <= story["through"]
        else None,
        ffprobe=probe,
    )
    output.with_suffix(".json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    )
    write_viewer(output, receipt, poster)
    return {
        k: v
        for k, v in receipt.items()
        if k not in ("events", "observation_frame_map", "native_outcome")
    }


def write_viewer(output, receipt, poster):
    cards = []
    for i, event in enumerate(receipt["events"]):
        amount = (
            (str(event["selected_commands"]) + " steps")
            if event["selected_commands"] is not None
            else "Semantic review"
        )
        cards.append(
            '<button class="event" data-time="'
            + str(event["video_seconds"])
            + '" style="--accent:'
            + COLORS[event["kind"]]
            + '"><span>'
            + f"{i + 1:02d} / ACK {event['step']:04d}"
            + "</span><b>"
            + html.escape(event["mode"])
            + " · "
            + amount
            + "</b><small>"
            + html.escape(event["reason"])
            + "</small></button>"
        )
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hybrid Policy · Decisions and actions</title><style>
:root{color-scheme:dark;font:16px/1.6 system-ui,sans-serif;background:#09111d;color:#ebf2fa}*{box-sizing:border-box}body{margin:0}main{max-width:1540px;margin:auto;padding:42px 32px}header{display:flex;justify-content:space-between;align-items:center}h1{font-size:34px;letter-spacing:-1px;margin:0}p{color:#91a4bb}video{width:100%;background:#111e2d;border-radius:16px;border:1px solid #28374a;box-shadow:0 24px 70px #0005}nav{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}button,a.pill{font:inherit;border:1px solid #33465d;background:#111e2d;color:inherit;border-radius:10px;padding:10px 18px;cursor:pointer;text-decoration:none}button:hover,a.pill:hover{border-color:#74abff}.note{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:24px 0}.note>div{border-top:2px solid #33465d;padding-top:16px}.note b{font-size:18px}.note p{font-size:14px}.events{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.event{text-align:left;border-left:3px solid var(--accent);padding:16px;min-height:120px}.event span{display:block;font-size:12px;color:#91a4bb}.event b{display:block;color:var(--accent);margin:5px 0}.event small{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;color:#91a4bb;font-size:12px}footer{color:#91a4bb;font-size:13px;margin-top:32px}@media(max-width:800px){main{padding:20px 12px}.note,.events{grid-template-columns:1fr}h1{font-size:25px}}
</style><main><header><div><h1>See every intervention</h1><p>The policy produces continuous actions; GPT reviews, approves and corrects at events.</p></div><span>HYBRID / POLICY</span></header>
<video id="video" controls preload="metadata" poster="__POSTER__"><source src="__VIDEO__" type="video/mp4"></video>
<nav><button data-time="0">Play from start</button><button id="correction">Jump to correction</button><a class="pill" href="__HIGHLIGHT__">Correction clip</a><a class="pill" href="__JSON__">Complete presentation record</a></nav>
<div class="note"><div><b style="color:#f2c66d">1. Approval: show the authorized prefix</b><p>Each cell is a valid candidate command. Colored borders mark the approved prefix; hatching marks the unapproved suffix. These are proposals. The white counter increases only with actual ACKs.</p></div><div><b style="color:#50dfbd">2. Correction: show the change</b><p>Dashed paths show candidate intent, green arrows correction targets, and white arrows measured motion. World-coordinate diagrams are not precise camera projections.</p></div><div><b style="color:#b69aff">3. Semantics: explain the stage</b><p>Subtasks and action sources are displayed separately. Local correction preserves policy ownership; full-stage takeover is marked only when it occurs. Native results determine success.</p></div></div>
<h2>Browse decisions</h2><p>Click to seek to a review. Reading pauses repeat the same recorded observation without adding simulated motion.</p><div class="events">__CARDS__</div>
<footer>Offline presentation / Three original RGB views and public decisions/ACKs / No model calls, physics steps or private reasoning. Target motion, measured motion and task success are labeled separately.</footer></main><script>
var video=document.getElementById('video');document.querySelectorAll('[data-time]').forEach(function(b){b.onclick=function(){video.currentTime=Number(b.dataset.time);video.play();video.scrollIntoView({behavior:'smooth',block:'center'});};});document.getElementById('correction').onclick=function(){video.currentTime=__CORRECTION__;video.play();};
</script></html>"""
    corrections = [
        e["video_seconds"] for e in receipt["events"] if e["kind"] == "correction"
    ]
    replacements = {
        "__POSTER__": poster.name,
        "__VIDEO__": output.name,
        "__HIGHLIGHT__": Path(receipt["highlight_path"]).name,
        "__JSON__": output.with_suffix(".json").name,
        "__CARDS__": "".join(cards),
        "__CORRECTION__": str(corrections[-1] if corrections else 0),
    }
    for key, value in replacements.items():
        page = page.replace(key, value)
    output.with_suffix(".html").write_text(page)
