"""Frozen cohorts with bounded host concurrency and the local actor channel.

This supervisor launches hosts and reports metadata. An existing collaboration
agent must be assigned separately to each episode's first real review.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from .local_channel import atomic


def _live_hosts(root):
    """Cleanup retains a slot until its actual launcher process has exited."""
    active = []
    for path in sorted((Path(root) / "hosts").glob("*.json")):
        receipt = json.loads(path.read_text())
        if receipt.get("resident_job"):
            job = Path(receipt["resident_job"])
            if (job / "result.json").exists():
                continue
            from event_trigger.evaluation.resident_process import process_identity

            if process_identity(receipt["pid"]) != receipt["process_identity"]:
                continue
        pid = receipt["pid"]
        try:
            os.kill(pid, 0)
            state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[0]
        except (ProcessLookupError, FileNotFoundError):
            continue
        if state != "Z":
            active.append(receipt)
    return active


def _launch_barrier(root):
    path = Path(root) / "SWITCH_BARRIER.json"
    if not path.exists():
        return None
    barrier = json.loads(path.read_text())
    if not isinstance(barrier, dict) or type(barrier.get("active")) is not bool:
        raise ValueError("SWITCH_BARRIER.json requires a boolean active field")
    return barrier


def set_launch_barrier(root, active, *, reason):
    """Hold new launches without affecting any running episode or frozen source."""
    if type(active) is not bool:
        raise ValueError("active must be a boolean")
    if not reason or not reason.strip():
        raise ValueError("An explicit scheduling reason is required")
    root = Path(root).resolve()
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        barrier = _launch_barrier(root) or {}
        changed_at = datetime.now(timezone.utc).isoformat()
        barrier.setdefault("history", []).append(
            dict(
                timestamp=changed_at,
                previous=barrier.get("active"),
                active=active,
                reason=reason,
            )
        )
        barrier.update(active=active, updated_at=changed_at, reason=reason)
        atomic(root / "SWITCH_BARRIER.json", barrier)
        return dict(
            held=active,
            barrier=barrier,
            active_hosts=_live_hosts(root),
            active_hosts_preserved=True,
        )


def set_parallelism(root, workers, *, reason):
    """Change scheduling only; keep all controller/configuration freezes intact."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not reason or not reason.strip():
        raise ValueError("An explicit scheduling reason is required")
    root = Path(root).resolve()
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads((root / "campaign.json").read_text())
        previous = plan.get("max_parallel_hosts", 1)
        plan["max_parallel_hosts"] = workers
        plan.setdefault("scheduling_revisions", []).append(
            dict(
                timestamp=datetime.now(timezone.utc).isoformat(),
                previous=previous,
                max_parallel_hosts=workers,
                reason=reason,
            )
        )
        atomic(root / "campaign.json", plan)
        return dict(
            max_parallel_hosts=workers,
            active_hosts=_live_hosts(root),
            active_hosts_preserved=True,
            controller_release_unchanged=plan["release"],
        )


def stop_models(
    root, *, reason="Explicit request to release idle resident models", timeout=30
):
    """Hold launches and gracefully close confirmed-idle lanes; keep jobs intact."""
    from event_trigger.evaluation.resident_process import ResidentProcess

    root = Path(root).resolve()
    if not (root / "campaign.json").is_file():
        raise FileNotFoundError(root / "campaign.json")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("An explicit scheduling reason is required")
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        barrier = _launch_barrier(root) or {}
        changed_at = datetime.now(timezone.utc).isoformat()
        barrier.setdefault("history", []).append(
            dict(
                timestamp=changed_at,
                previous=barrier.get("active"),
                active=True,
                reason=reason,
            )
        )
        barrier.update(active=True, updated_at=changed_at, reason=reason)
        atomic(root / "SWITCH_BARRIER.json", barrier)
        lanes = []
        for directory in sorted((root / "resident_lanes").glob("lane_*")):
            try:
                outcome = ResidentProcess(directory, persistent=True).close_idle(
                    timeout=timeout
                )
            except (OSError, ValueError, KeyError) as error:
                outcome = dict(
                    status="busy",
                    reason="unverified_lane_receipt",
                    error_type=type(error).__name__,
                )
            lanes.append(dict(outcome, lane=directory.name))
        report = dict(
            held=True,
            barrier=barrier,
            lanes=lanes,
            active_hosts_preserved=True,
            forced_termination=False,
        )
        atomic(root / "MODELS_STOP.json", report)
        return report


def initialize(
    config,
    root,
    *,
    count=30,
    seed=100000,
    episode_index=0,
    task=None,
    decision_mode="single",
    resident_models=None,
):
    from .latest import build_plan, freeze

    if count < 1:
        raise ValueError("count must be positive")
    root = Path(root).resolve()
    release_plan = build_plan(
        config,
        output=root / "release",
        task=task,
        seed=seed,
        episode_index=episode_index,
        controller=config.get("controller", "local"),
        decision_mode=decision_mode,
    )
    # Validate output boundaries before creating a campaign directory.
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    release, framework, launcher = freeze(release_plan)
    if resident_models is None:
        resident_models = json.loads((release / "config.json").read_text()).get(
            "resident_models", config.get("resident_models", True)
        )
    if type(resident_models) is not bool:
        raise ValueError("resident_models must be a boolean")
    cohort = [
        dict(
            seed=seed + i,
            episode_index=episode_index + i,
            output=str(root / "runs" / f"episode_s{seed + i}_e{episode_index + i}"),
        )
        for i in range(count)
    ]
    plan = dict(
        schema="hybrid.local_campaign.v1",
        task=release_plan["task"],
        decision_mode=release_plan["decision_mode"],
        resident_models=resident_models,
        controller=release_plan["controller"],
        release=str(release),
        framework_source=str(framework),
        launcher_source=str(launcher),
        python=release_plan["python"],
        config=str(release / "config.json"),
        cohort=cohort,
        config_sha256=hashlib.sha256(
            (release / "config.json").read_bytes()
        ).hexdigest(),
        release_snapshot_sha256=hashlib.sha256(
            (release / "source_snapshot.json").read_bytes()
        ).hexdigest(),
        policy=(
            "One fresh persistent Codex actor per episode; host-only waiting; no requested compaction"
            if release_plan["controller"] == "codex"
            else "One fresh collaboration actor per episode; no API client, actor status calls or requested compaction"
        ),
    )
    atomic(root / "campaign.json", plan)
    return status(root)


def status(root):
    from event_trigger.evaluation.outcomes import completed_result

    root = Path(root)
    plan = json.loads((root / "campaign.json").read_text())
    rows = []
    for row in plan["cohort"]:
        run = Path(row["output"])
        data = dict(row, classification="pending")
        for name in (
            "status",
            "result",
            "failure",
            "operator_cancelled",
            "controller_token_usage",
        ):
            path = run / (name + ".json")
            if path.exists():
                data[name] = json.loads(path.read_text())
        host_path = root / "hosts" / (run.name + ".json")
        if host_path.exists():
            host = json.loads(host_path.read_text())
            job_result = (
                Path(host["resident_job"]) / "result.json"
                if host.get("resident_job")
                else None
            )
            if job_result is not None and job_result.exists():
                data["resident_completion"] = json.loads(job_result.read_text())
                if data["resident_completion"]["returncode"]:
                    data.setdefault(
                        "failure",
                        dict(
                            classification="resident_host_failure",
                            error_type=data["resident_completion"].get("error_type"),
                        ),
                    )
            elif job_result is not None:
                from event_trigger.evaluation.resident_process import process_identity

                if process_identity(host["pid"]) != host["process_identity"]:
                    data.setdefault(
                        "failure",
                        dict(
                            classification="resident_job_completion_unknown",
                            error_type="MissingCompletionReceipt",
                            retry_allowed=False,
                        ),
                    )
        if "failure" in data:
            data["classification"] = "infrastructure_incomplete"
        elif (
            "operator_cancelled" in data
            or data.get("result", {}).get("reason") == "operator_cancelled"
        ):
            data["classification"] = "operator_cancelled"
        elif "result" in data:
            result = data["result"]
            if not completed_result(result):
                data["classification"] = "incomplete"
            else:
                data["classification"] = (
                    "native_success"
                    if result.get("native_success")
                    else "native_failure"
                )
        elif (run / "delegation/evidence_blocked.json").exists():
            data["hold"] = json.loads(
                (run / "delegation/evidence_blocked.json").read_text()
            )
            data["classification"] = (
                "controller_blocked"
                if data["hold"].get("controller_blocked")
                else "evidence_blocked"
            )
        elif (run / "delegation/budget_admission_stop.json").exists():
            data["hold"] = json.loads(
                (run / "delegation/budget_admission_stop.json").read_text()
            )
            data["classification"] = "budget_blocked"
        elif (root / "hosts" / (run.name + ".json")).exists():
            data["classification"] = "running"
        if (run / "current_event.json").exists():
            event = json.loads((run / "current_event.json").read_text())
            data["event"] = dict(event_id=event["event_id"], step_id=event["step_id"])
        data["actor_bound"] = (run / "actor_binding.json").exists()
        rows.append(data)
    retired_tokens = 0
    for row in rows:
        for attempt in row.get("previous_attempts", []):
            usage = Path(attempt["output"]) / "controller_token_usage.json"
            if usage.exists():
                retired_tokens += (
                    json.loads(usage.read_text())
                    .get("usage", {})
                    .get("total_tokens", 0)
                )
    report = dict(
        schema=plan["schema"],
        total=len(rows),
        episodes=rows,
        completed=sum(
            x["classification"] in ("native_success", "native_failure") for x in rows
        ),
        native_successes=sum(x["classification"] == "native_success" for x in rows),
        operator_cancellations=sum(
            x["classification"] == "operator_cancelled" for x in rows
        ),
        retired_attempt_tokens=retired_tokens,
        total_controller_tokens=retired_tokens
        + sum(
            x.get("controller_token_usage", {}).get("usage", {}).get("total_tokens", 0)
            for x in rows
        ),
    )
    atomic(root / "CAMPAIGN_STATE.json", report)
    return report


def revise(config, root, *, reason):
    """Freeze a repair; preserve completed/cancelled runs and retire incomplete attempts."""
    from .latest import build_plan, freeze

    root = Path(root).resolve()
    if not reason or not reason.strip():
        raise ValueError("An explicit repair reason is required")
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _live_hosts(root):
            raise RuntimeError("Cannot revise a campaign with a live host")
        report = status(root)
        plan = json.loads((root / "campaign.json").read_text())
        revision = len(plan.get("revisions", [])) + 2
        release_plan = build_plan(
            config,
            output=root / f"release_v{revision}",
            task=plan["task"],
            controller=config.get("controller", plan.get("controller", "local")),
            decision_mode=plan.get("decision_mode", "single"),
        )
        release, framework, launcher = freeze(release_plan)
        plan.setdefault("revisions", []).append(
            dict(
                previous_release=plan["release"],
                previous_snapshot_sha256=plan["release_snapshot_sha256"],
                new_release=str(release),
                reason=reason,
            )
        )
        for row, outcome in zip(plan["cohort"], report["episodes"]):
            if outcome["classification"] not in (
                "pending",
                "native_success",
                "native_failure",
                "operator_cancelled",
            ):
                row.setdefault("previous_attempts", []).append(
                    dict(
                        output=row["output"],
                        classification=outcome["classification"],
                        release=plan["release"],
                        reason=reason,
                    )
                )
                row["output"] = str(
                    root
                    / "runs"
                    / f"episode_s{row['seed']}_e{row['episode_index']}_r{revision}"
                )
        plan.update(
            controller=release_plan["controller"],
            release=str(release),
            framework_source=str(framework),
            launcher_source=str(launcher),
            python=release_plan["python"],
            config=str(release / "config.json"),
            config_sha256=hashlib.sha256(
                (release / "config.json").read_bytes()
            ).hexdigest(),
            release_snapshot_sha256=hashlib.sha256(
                (release / "source_snapshot.json").read_bytes()
            ).hexdigest(),
        )
        atomic(root / "campaign.json", plan)
        attention = root / "ATTENTION.json"
        if attention.exists():
            attention.rename(root / f"ATTENTION_retired_v{revision}.json")
        return status(root)


def launch_next(root):
    root = Path(root).resolve()
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = status(root)
        plan = json.loads((root / "campaign.json").read_text())
        barrier = _launch_barrier(root)
        if barrier and barrier["active"]:
            return dict(
                started=False,
                held=True,
                barrier=barrier,
                active_hosts=_live_hosts(root),
            )
        blocked = [
            dict(seed=row["seed"], classification=row["classification"])
            for row in report["episodes"]
            if row["classification"]
            in ("controller_blocked", "evidence_blocked", "budget_blocked")
        ]
        if blocked:
            return dict(started=False, held=True, blocking_episodes=blocked)
        limit = plan.get("max_parallel_hosts", 1)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_parallel_hosts must be a positive integer")
        active = _live_hosts(root)
        if len(active) >= limit:
            return dict(
                started=False,
                waiting_for_pid=active[0]["pid"],
                output=active[0]["output"],
                active_hosts=active,
                max_parallel_hosts=limit,
            )
        pending = next(
            (x for x in report["episodes"] if x["classification"] == "pending"), None
        )
        if pending is None:
            return dict(started=False, exhausted=True)
        release = Path(plan["release"])
        snapshot = release / "source_snapshot.json"
        if (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
            != plan["release_snapshot_sha256"]
        ):
            raise RuntimeError("Frozen release manifest changed")
        if (
            hashlib.sha256(Path(plan["config"]).read_bytes()).hexdigest()
            != plan["config_sha256"]
        ):
            raise RuntimeError("Frozen deployment configuration changed")
        for name, expected in json.loads(snapshot.read_text())["files"].items():
            if hashlib.sha256((release / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError("Frozen release source changed: " + name)
        output = Path(pending["output"])
        if output.exists():
            raise RuntimeError("Existing unclassified run cannot be replayed")
        output.parent.mkdir(exist_ok=True)
        resident = plan.get("resident_models", False)
        if type(resident) is not bool:
            raise ValueError("resident_models must be a boolean")
        if resident:
            return _launch_resident(root, plan, pending, active, limit)
        command = [
            plan["python"],
            "-u",
            "-m",
            "event_trigger.launcher.cli",
            "run",
            "--controller",
            plan.get("controller", "local"),
            "--task",
            plan["task"],
            "--seed",
            str(pending["seed"]),
            "--episode-index",
            str(pending["episode_index"]),
            "--output",
            str(output),
            "--config",
            plan["config"],
            "--decision-mode",
            plan.get("decision_mode", "single"),
        ]
        env = dict(os.environ, PYTHONPATH=str(Path(plan["launcher_source"]) / "src"))
        # The frozen profile normally resolves its sibling Framework. Pin it to
        # the cohort release explicitly, without changing the original sources.
        runner = (
            "import sys; from event_trigger.launcher import latest; "
            'c=latest.load_profile(); c["framework_root"]=sys.argv[1]; '
            "latest.load_profile=lambda:c; latest.main(sys.argv[2:])"
        )
        command = [
            plan["python"],
            "-u",
            "-c",
            runner,
            plan["framework_source"],
            *command[4:],
        ]
        log_path = root / (output.name + ".launcher.log")
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                command, env=env, stdout=log, stderr=log, start_new_session=True
            )
        # freeze() owns directory creation; process receipts live outside it
        # until creation completes, so initialization is never mistaken for a retry.
        receipt = dict(
            pid=process.pid,
            output=str(output),
            command=command,
            log=str(log_path),
            max_parallel_hosts=limit,
        )
        (root / "hosts").mkdir(exist_ok=True)
        atomic(root / "hosts" / (output.name + ".json"), receipt)
        atomic(root / "active_host.json", receipt)
        atomic(
            root / "active_hosts.json",
            dict(max_parallel_hosts=limit, hosts=[*active, receipt]),
        )
        return dict(started=True, **receipt)


def _launch_resident(root, plan, pending, active, limit):
    """Called under the campaign lock; only confirmed idle lanes are reusable."""
    from event_trigger.evaluation.resident_process import ResidentProcess, process_identity

    occupied = {row.get("resident_lane") for row in active}
    lane = next(i for i in range(limit) if i not in occupied)
    identity = {
        key: plan[key]
        for key in (
            "framework_source",
            "launcher_source",
            "python",
            "config_sha256",
            "release_snapshot_sha256",
            "decision_mode",
        )
        if key in plan
    }
    identity["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    identity["controller"] = plan.get("controller", "local")
    worker = ResidentProcess(
        root / "resident_lanes" / f"lane_{lane:03d}",
        persistent=True,
        executor="local",
        identity=identity,
    )
    output = Path(pending["output"])
    launch_plan = dict(
        schema="event_trigger.launcher.latest-plan.v1",
        framework_root=plan["framework_source"],
        deployment_config=plan["config"],
        output=str(output),
        task=plan["task"],
        seed=pending["seed"],
        episode_index=pending["episode_index"],
        controller=plan.get("controller", "local"),
        python=plan["python"],
        decision_mode=plan.get("decision_mode", "single"),
        actor_presentation="actor_view_v2",
    )
    auth_file = (
        json.loads(Path(plan["config"]).read_text()).get("agent", {}).get("auth_file")
    )
    if auth_file is not None:
        launch_plan["auth_file"] = str(Path(auth_file).expanduser().resolve())
    log_path = root / (output.name + ".launcher.log")
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(plan["launcher_source"]) / "src"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    command = [plan["python"], "-m", "event_trigger.cli", json.dumps(launch_plan)]
    handle = worker.launch(
        command, cwd=plan["framework_source"], env=env, log_path=log_path
    )
    receipt = dict(
        pid=handle.pid,
        output=str(output),
        command=command,
        log=str(log_path),
        max_parallel_hosts=limit,
        resident_lane=lane,
        resident_job=str(handle.job),
        process_identity=process_identity(handle.pid),
    )
    atomic(root / "hosts" / (output.name + ".json"), receipt)
    atomic(root / "active_host.json", receipt)
    atomic(
        root / "active_hosts.json",
        dict(max_parallel_hosts=limit, hosts=[*active, receipt]),
    )
    return dict(started=True, **receipt)
