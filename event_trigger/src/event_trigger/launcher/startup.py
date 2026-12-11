"""Pinned launch preparation, before any host, actor or physical execution."""

import fcntl
import json
from pathlib import Path

from .local_channel import atomic
from .config import PROJECT_ROOT


def initialize_campaign(
    config,
    root,
    *,
    count=30,
    seed=100000,
    episode_index=0,
    task=None,
    cohort=None,
    workers=None,
    decision_mode="single",
):
    from . import local_campaign

    workers = config.get("max_parallel_hosts", 2) if workers is None else workers
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    selection = cohort
    if (
        selection is None
        and config.get("cohort")
        and task in (None, config["task"])
        and seed == 100000
        and episode_index == 0
    ):
        selection = PROJECT_ROOT / config["cohort"]
    panel = None
    if selection:
        panel = json.loads(Path(selection).read_text())
        if task and task != panel["task"]:
            raise ValueError("Explicit task differs from the selected seed panel")
        rows = panel["episodes"][:count]
        if len(rows) != count or any(
            type(r.get("seed")) is not int
            or type(r.get("episode_index")) is not int
            or r["episode_index"] < 0
            for r in rows
        ):
            raise ValueError(
                "Cohort must provide enough explicit integer seed/index pairs"
            )
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Duplicate cohort seed")
        task = panel["task"]
    local_campaign.initialize(
        config,
        root,
        count=count,
        seed=seed,
        episode_index=episode_index,
        task=task,
        decision_mode=decision_mode,
    )
    root = Path(root).resolve()
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads((root / "campaign.json").read_text())
        if panel:
            plan["cohort"] = [
                dict(
                    seed=r["seed"],
                    episode_index=r["episode_index"],
                    output=str(
                        root / "runs" / f"episode_s{r['seed']}_e{r['episode_index']}"
                    ),
                )
                for r in rows
            ]
            atomic(root / "cohort.json", dict(panel, episodes=rows))
            plan["seed_panel"] = str(root / "cohort.json")
        plan["max_parallel_hosts"] = workers
        atomic(root / "campaign.json", plan)
    return local_campaign.status(root)
