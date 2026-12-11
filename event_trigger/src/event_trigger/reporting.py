"""Read-only video publication and cumulative GPT usage accounting."""

import json
import csv
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def tokens(episode):
    snapshot = read(Path(episode) / "private/token_usage.json", {})
    total = snapshot.get("usage", {}).get("total")
    if not total:
        return dict(
            available=False,
            scope="This episode conversation; API usage not yet reported",
        )
    if total["totalTokens"] != total["inputTokens"] + total["outputTokens"]:
        raise ValueError("Reported token totals are inconsistent")
    return dict(
        available=True,
        total_tokens=total["totalTokens"],
        input_tokens=total["inputTokens"],
        cached_input_tokens=total["cachedInputTokens"],
        non_cached_input_tokens=total["inputTokens"] - total["cachedInputTokens"],
        output_tokens=total["outputTokens"],
        reasoning_output_tokens=total["reasoningOutputTokens"],
        scope="Latest cumulative GPT episode usage; excludes local models and restored earlier conversation costs",
        accounting="Cached input is within input; reasoning output is within output; do not add twice",
    )


def batch_tokens(batch):
    """One latest cumulative snapshot per episode; unfinished costs stay separate."""
    batch = Path(batch).resolve()
    cohort = read(batch / "SEEDS.json", [])
    if not cohort:
        raise ValueError("A batch requires a nonempty SEEDS.json cohort")
    registry = read(batch / "CAMPAIGN_STATE.json", {}).get("episodes", {})
    policy = read(batch / "TOKEN_ACCOUNTING.json", {})
    excluded = {int(seed) for seed in policy.get("network_rerun_seeds", [])}
    fields = (
        "total_tokens",
        "input_tokens",
        "cached_input_tokens",
        "non_cached_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
    )
    rows = []
    for item in cohort:
        seed, index = item["seed"], item["episode_index"]
        episode = batch / "runs" / f"episode_s{seed}_e{index}"
        state = registry.get(str(seed), {})
        result = read(episode / "result.json", {})
        canceled = state.get("status") in (
            "cancel_requested",
            "canceled",
            "not_started",
        )
        incomplete = (
            state.get("status") == "incomplete"
            or result.get("reason") == "host_exception_incomplete"
        )
        completed = (
            bool(result)
            and type(result.get("native_success")) is bool
            and not canceled
            and not incomplete
        )
        # Registry records distinguish a genuine native failure from a canceled
        # process that wrote a partial false result during cleanup.
        if state:
            completed = (
                state.get("status") == "finished"
                and type(state.get("native_success")) is bool
            )
        usage = tokens(episode)
        rows.append(
            dict(
                seed=seed,
                episode_index=index,
                run=str(episode),
                status=state.get("status", "finished" if completed else "pending"),
                completed=completed,
                included_in_mean=completed
                and usage["available"]
                and seed not in excluded,
                mean_exclusion_reason="network_rerun" if seed in excluded else None,
                native_success=state.get("native_success", result.get("native_success"))
                if completed
                else None,
                usage_available=usage["available"],
                **{key: usage.get(key) for key in fields},
            )
        )
    included = [row for row in rows if row["included_in_mean"]]
    reported = [row for row in rows if row["usage_available"]]
    return dict(
        schema="hybrid.batch_token_usage.v1",
        episodes=rows,
        episode_count=len(rows),
        completed_episodes=sum(row["completed"] for row in rows),
        completed_episodes_with_usage=sum(
            row["completed"] and row["usage_available"] for row in rows
        ),
        mean_episode_count=len(included),
        network_rerun_seeds_excluded_from_mean=sorted(excluded),
        completed_episodes_missing_usage=sum(
            row["completed"] and not row["usage_available"] for row in rows
        ),
        completed_usage_totals={
            key: sum(row[key] for row in included) for key in fields
        },
        mean_tokens_per_completed_trajectory={
            key: sum(row[key] for row in included) / len(included) if included else None
            for key in fields
        },
        latest_reported_usage_totals={
            key: sum(row[key] for row in reported) for key in fields
        },
        accounting="One latest cumulative snapshot per episode; cached input is within input and reasoning output is within output. Completed mean excludes pending, canceled, infrastructure-incomplete, missing-usage and explicitly marked network-rerun seeds from both numerator and denominator. Latest reported totals include their spent tokens.",
        scope="GPT conversations only; excludes local System0/System0.5 compute",
    )


def publish_batch_tokens(batch, *, watch=False, interval=15):
    """Publish per-trajectory costs and the completed-trajectory mean as JSON/CSV."""
    batch = Path(batch).resolve()
    if interval <= 0:
        raise ValueError("Token refresh interval must be positive")
    while True:
        report = batch_tokens(batch)
        atomic(batch / "TOKEN_USAGE.json", report)
        target = batch / "TOKEN_USAGE.csv"
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["episodes"][0]))
            writer.writeheader()
            writer.writerows(report["episodes"])
        temporary.replace(target)
        if not watch or (batch / "RESULT.json").is_file():
            return report
        time.sleep(min(interval, 30))


def video(
    episode, *, watch=False, interval=15, through_step=None, output=None, style="source"
):
    public = Path(episode).resolve()
    if interval <= 0:
        raise ValueError("Video refresh interval must be positive")
    if style == "presentation":
        if watch:
            raise ValueError(
                "Presentation exports are snapshots; use source style for live watching"
            )
        from .video_presentation import render

        report = render(public, through=through_step, output=output)
        print(json.dumps(report, ensure_ascii=False))
        return report
    if style != "source":
        raise ValueError("Unknown video style: " + style)
    if not watch:
        from .video_render import main

        old = sys.argv
        sys.argv = [old[0], "--run", str(public)]
        if through_step is not None:
            sys.argv += ["--through-step", str(through_step)]
        if output is not None:
            sys.argv += ["--output", str(Path(output).resolve())]
        try:
            return main()
        finally:
            sys.argv = old
    while not (public / "launch_manifest.json").exists():
        time.sleep(min(interval, 30))
    current = public / "preview/current"
    versions = public / "preview/live_video"
    current.mkdir(parents=True, exist_ok=True)
    versions.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (versions / "watcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stable = current / "rollout_so_far.mp4"
    metadata = stable.with_suffix(".json")
    published = read(metadata, {}).get("through_step", -1) if stable.exists() else -1
    while True:
        launch = read(public / "launch_manifest.json", {})
        native = Path(launch["native_output"])
        if not native.is_dir():
            native = public / "episode"
        from event_trigger.history_io import read_transitions

        transitions = read_transitions(native / "experience/manifest.json")
        through = transitions[-1]["after_step_id"] if transitions else 0
        result = read(public / "result.json")
        if through > 0 and through > published:
            target = versions / f"through_step{through}.mp4"
            command = [
                sys.executable,
                "-B",
                "-m",
                "event_trigger.cli",
                "video",
                "--episode",
                str(public),
                "--through-step",
                str(through),
                "--output",
                str(target),
            ]
            try:
                if not target.exists():
                    done = subprocess.run(command, capture_output=True, text=True)
                    if done.returncode:
                        raise RuntimeError((done.stderr or done.stdout)[-1200:])
                receipt = read(target.with_suffix(".json"), {})
                if (
                    receipt.get("through_step") != through
                    or receipt.get("frames") != through + 1
                ):
                    raise RuntimeError("Video must contain every actual ACK once")
                temporary = current / f".rollout_so_far.{os.getpid()}.mp4"
                temporary.unlink(missing_ok=True)
                os.link(target, temporary)
                temporary.replace(stable)
                receipt.update(
                    path=str(stable),
                    version_path=str(target),
                    auto_refresh=True,
                    final_outcome_pending=result is None,
                )
                atomic(metadata, receipt)
                published = through
                for obsolete in sorted(
                    versions.glob("through_step*.mp4"),
                    key=lambda p: int(p.stem.removeprefix("through_step")),
                )[:-6]:
                    obsolete.unlink()
                    obsolete.with_suffix(".json").unlink(missing_ok=True)
            except (RuntimeError, OSError) as error:
                atomic(
                    versions / "last_error.json",
                    dict(error=str(error), through_step=through),
                )
        if result is not None and (
            (through > 0 and published >= through) or not transitions
        ):
            if metadata.is_file():
                receipt = read(metadata, {})
                receipt["final_outcome_pending"] = False
                atomic(metadata, receipt)
            break
        if (public / "failure.json").exists() and not transitions:
            break
        time.sleep(min(interval, 30))
