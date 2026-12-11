"""Public event timing for matched trajectories, with explicit unmeasured gaps.

No model reasoning text or inferred server queue duration is used. Nested tool
intervals are unioned, not added. Retry subtraction starts at an observed fault,
never at the start of a continuous turn which may already contain useful work.
"""

from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path


def seconds(value):
    if isinstance(value, (int, float)):
        return float(value) / 1000  # App-server emittedAtMs.
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def merge(spans, window=None):
    values = []
    for start, end in spans:
        if window:
            start, end = max(start, window[0]), min(end, window[1])
        if end > start:
            values.append((start, end))
    result = []
    for start, end in sorted(values):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def subtract(spans, excluded):
    result = []
    for start, end in merge(spans):
        cursor = start
        for left, right in merge(excluded):
            if right <= cursor or left >= end:
                continue
            if left > cursor:
                result.append([cursor, left])
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            result.append([cursor, end])
    return result


def duration(spans):
    return sum(end - start for start, end in merge(spans))


def partition(window, groups):
    """Ordered groups get exclusive time; overlapping subtools are not counted twice."""
    occupied, result = [], {}
    for name, spans in groups.items():
        selected = subtract(merge(spans, window), occupied)
        result[name] = duration(selected)
        occupied = merge([*occupied, *selected])
    result["model_transport_and_unclassified_s"] = duration(
        subtract([window], occupied)
    )
    return result


def rows(path):
    if path is None or not Path(path).is_file():
        return
    with Path(path).open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            try:
                yield json.loads(line)
            except ValueError:
                continue


def view_keys(blocks, *, native=False):
    """Identity of a full prepared public view and its ordered pixel attachments."""
    if not isinstance(blocks, list):
        return []
    image_type, image_key = (
        ("inputImage", "imageUrl") if native else ("input_image", "image_url")
    )
    images = tuple(
        hashlib.sha256(b[image_key].encode()).hexdigest()
        for b in blocks
        if isinstance(b, dict)
        and b.get("type") == image_type
        and isinstance(b.get(image_key), str)
    )
    result = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") not in (
            ("inputText",) if native else ("input_text", "text")
        ):
            continue
        try:
            value = json.loads(block.get("text", ""))
        except ValueError:
            continue
        if isinstance(value, dict) and {"input", "decision_contract"} <= value.keys():
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
            result.append((hashlib.sha256(encoded).hexdigest(), images))
    return result


def analyze(rpc_path, *, host_events=None, session_path=None, result=None):
    groups = {
        k: []
        for k in (
            "initialization_s",
            "action_and_policy_service_s",
            "evidence_service_s",
            "other_local_tools_s",
        )
    }
    starts, endpoints, faults, resumes = {}, [], [], []
    expected_views, delivery_lags = {}, []
    sent_views = 0
    native_start, native_end = None, None
    counts = dict(
        dynamic_tools=0,
        evidence_calls=0,
        code_mode_wait_calls=0,
        incomplete_tools=0,
        explicit_faults=0,
    )
    if session_path is None or not Path(session_path).is_file():
        counts["code_mode_wait_calls"] = None
    for row in rows(rpc_path):
        stamp = row.get("emittedAtMs")
        if stamp is None:
            continue
        stamp = seconds(stamp)
        method, params = row.get("method"), row.get("params", {})
        if method in ("turn/started", "turn/completed"):
            endpoints.append(stamp)
            if method == "turn/started":
                resumes.append(stamp)
        # Only an explicit transport-retry notification is a known fault.
        # Host events below are authoritative for the modern controller.
        if host_events is None and method == "error":
            error = params.get("error", {})
            message = (
                error.get("message", "") if isinstance(error, dict) else str(error)
            )
            if any(
                s in message.lower()
                for s in ("network", "stream disconnected", "reconnecting")
            ):
                faults.append(stamp)
        if method not in ("item/started", "item/completed"):
            continue
        item = params.get("item", {})
        kind = item.get("type")
        if kind not in ("dynamicToolCall", "commandExecution", "imageView"):
            continue
        key = (params.get("turnId"), item.get("id"))
        if method == "item/started":
            starts[key] = (stamp, kind, item.get("tool"))
            if item.get("tool") == "robodojo_start":
                native_start = stamp
            continue
        started = starts.pop(key, None)
        if started is None:
            continue
        start, kind, tool = started
        group = (
            "initialization_s"
            if tool == "robodojo_start"
            else "action_and_policy_service_s"
            if tool in ("robodojo_execute", "pi05_infer", "submit_decision")
            else "evidence_service_s"
            if tool == "read_evidence"
            else "other_local_tools_s"
        )
        groups[group].append((start, stamp))
        endpoints.extend((start, stamp))
        counts["dynamic_tools"] += int(kind == "dynamicToolCall")
        counts["evidence_calls"] += int(tool == "read_evidence")
        if tool == "submit_decision":
            for view in view_keys(item.get("contentItems"), native=True):
                expected_views.setdefault(view, []).append(stamp)
                sent_views += 1
        if kind == "dynamicToolCall":
            for block in item.get("contentItems") or []:
                if block.get("type") != "inputText":
                    continue
                try:
                    packet = json.loads(block.get("text", ""))
                except ValueError:
                    continue
                if isinstance(packet, dict) and packet.get("rollout_finished") is True:
                    native_end = stamp
    counts["incomplete_tools"] = len(starts)
    pending = {}
    for row in rows(host_events):
        if not row.get("timestamp"):
            continue
        stamp, event = seconds(row["timestamp"]), row.get("event")
        endpoints.append(stamp)
        if event in ("host_initialize_start", "host_operation_start"):
            pending[event] = stamp
            if event == "host_initialize_start":
                native_start = stamp
        elif event in ("host_initialize_completed", "host_operation_completed"):
            key = event.replace("_completed", "_start")
            start = pending.pop(key, None)
            if start is not None:
                group = (
                    "initialization_s"
                    if key == "host_initialize_start"
                    else "action_and_policy_service_s"
                )
                groups[group].append((start, stamp))
        elif event in (
            "decision_network_reconnecting",
            "decision_network_retry",
            "decision_network_cooldown",
        ):
            faults.append(stamp)
        elif event == "decision_turn_started":
            resumes.append(stamp)
        elif event == "episode_completed":
            if native_end is None:
                native_end = stamp
    # Inspect only public call metadata, never reasoning content.
    for row in rows(session_path):
        payload = row.get("payload", {})
        if (
            row.get("type") == "response_item"
            and payload.get("type") in ("function_call", "custom_tool_call")
            and payload.get("name") in ("wait", "functions.wait")
        ):
            counts["code_mode_wait_calls"] += 1
        if row.get("type") == "response_item" and payload.get("type") in (
            "function_call_output",
            "custom_tool_call_output",
        ):
            for key in view_keys(payload.get("output")):
                candidates = expected_views.get(key, [])
                stamp = seconds(row["timestamp"])
                if candidates and candidates[0] <= stamp:
                    delivery_lags.append(stamp - candidates.pop(0))
    if not endpoints:
        return dict(available=False, reason="No timestamped public execution events")
    window = [
        native_start if native_start is not None else min(endpoints),
        native_end if native_end is not None else max(endpoints),
    ]
    recovery, unresolved = [], []
    relevant_faults = sorted(f for f in set(faults) if window[0] <= f <= window[1])
    for fault in relevant_faults:
        end = next((r for r in sorted(set(resumes)) if fault < r <= window[1]), None)
        if end is None:
            unresolved.append(fault)
        else:
            recovery.append((fault, end))
    local = merge([span for values in groups.values() for span in values], window)
    # Useful physical work is never subtracted even if a remote fault overlaps it.
    known_recovery = subtract(merge(recovery, window), local)
    components = partition(
        window, dict(**groups, observed_network_recovery_s=known_recovery)
    )
    reported = (result or {}).get("wall_seconds")
    counts["explicit_faults"] = len(relevant_faults)
    return dict(
        available=True,
        complete=bool(result),
        reported_wall_s=reported,
        observed_span_s=window[1] - window[0],
        window_utc=[
            datetime.fromtimestamp(t, timezone.utc).isoformat() for t in window
        ],
        components=components,
        counts=counts,
        feedback_delivery=dict(
            sent_views=sent_views,
            matched_views=len(delivery_lags),
            total_lag_s=sum(delivery_lags),
            max_lag_s=max(delivery_lags, default=None),
            scope="Native tool completion to exact full text and ordered images in public model output; overlaps other timing components.",
        ),
        wall_minus_observed_recovery_s=(
            max(0, reported - duration(known_recovery))
            if reported is not None and not unresolved
            else None
        ),
        open_recovery_intervals=len(unresolved),
        recovery_boundary_unresolved=bool(unresolved),
        native_success=(result or {}).get("native_success"),
        net_queue_free_s=None,
        limitations=[
            "Provider queue, normal network and time before an explicit fault are not separately observable.",
            "The residual includes model work and transport; it is not pure model inference time.",
            "The observed event window can differ from the native reported wall-time scope.",
            "Post-terminal narration/network faults are excluded when a native terminal tool receipt is available.",
            "Local service intervals include policy/Monitor inference, rendering and host work, not only robot physics.",
        ],
    )
