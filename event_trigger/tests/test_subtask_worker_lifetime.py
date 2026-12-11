"""A worker ends after old outcome plus successor is actually committed."""

from copy import deepcopy
import json

from event_trigger.launcher import delegation as d, stage_memory
from event_trigger.launcher.local_channel import atomic
from test_delegation import fixture, event


def stage_config(root):
    atomic(
        root / "config.json",
        dict(
            agent=dict(
                decision_mode="delegated_v2",
                delegation=dict(max_reviews_per_worker=1, max_worker_input_tokens=1),
            )
        ),
    )


def test_same_subtask_survives_review_count_owner_and_input_thresholds(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)
    first = d.assign(root, event(root, 0))
    active = d.read(root / "delegation/active_worker.json")
    active.update(reviews=100, thread_id="same-worker")
    atomic(root / "delegation/active_worker.json", active)
    atomic(
        root / "delegation/agents/same-worker/usage_cursor.json",
        dict(provider_latest=dict(last=dict(input_tokens=100000))),
    )
    same = d.assign(root, event(root, 1, owner="gpt"))
    assert same["reuse_worker"] and same["worker_id"] == first["worker_id"]
    next_event = event(root, 2, owner="system0")
    packet = d.read(next_event["input_path"])
    packet["system05"]["instance_id"] = "stage_1"
    atomic(next_event["input_path"], packet)
    next_event["input_sha256"] = d.sha(next_event["input_path"])
    atomic(root / "current_event.json", next_event)
    atomic(root / "events" / next_event["event_id"] / "event.json", next_event)
    assert d.assign(root, next_event)["worker_id"] != first["worker_id"]


def test_only_post_commit_complete_outcome_and_successor_releases_old_worker(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)
    ev = event(root, 0)
    record = dict(
        at_step=5,
        advance=False,
        next_text="Next stage",
        completed_subtasks=["Old stage"],
        evidence=dict(
            instance_id="stage_0",
            entire_subtask_complete=True,
            requirements=[dict(description="Observed old result", satisfied=True)],
        ),
    )
    path = root / "episode/rollout/semantic_patches.json"
    atomic(path, [record])
    assert stage_memory.released(root, "worker-0000", ev, "stage_0") is None
    record["advance"] = True
    record["evidence"]["entire_subtask_complete"] = False
    atomic(path, [record])
    assert stage_memory.released(root, "worker-0000", ev, "stage_0") is None
    record["evidence"]["entire_subtask_complete"] = True
    atomic(path, [record])
    release = stage_memory.released(root, "worker-0000", ev, "stage_0")
    assert (
        release["window_done"]
        and release["subtask_complete"]
        and not release["finished"]
    )
    # No new stage event, motion or extra assessment is required for release.
    assert d.read(root / "current_event.json") == ev
    cards = stage_memory.publish(root)
    assert cards[0]["accepted_successor"] == "Next stage"
    assert "images" not in cards[0] and "executed_action" not in cards[0]
    assert stage_memory.released(root, "other-worker", ev, "stage_1") is None
    directory = root / "delegation/events" / ev["event_id"]
    atomic(
        directory / "staged.json",
        dict(worker_id="worker-0000", worker_thread_id="actual-worker"),
    )
    atomic(
        directory / "view.json", dict(input=dict(system05=dict(instance_id="stage_0")))
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "actual-worker")
    assert d.await_next(root, "worker-0000", ev["event_id"])["subtask_complete"]
    assert not (
        directory / "next.json"
    ).exists()  # No wait for the next stage's native event.


def test_current_goal_repair_changes_semantic_version_without_ending_subtask(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)

    def owned(n, instance, index):
        value = event(root, n)
        packet = d.read(value["input_path"])
        packet["system05"].update(instance_id=instance, committed_idx=index)
        atomic(value["input_path"], packet)
        value["input_sha256"] = d.sha(value["input_path"])
        atomic(root / "current_event.json", value)
        atomic(root / "events" / value["event_id"] / "event.json", value)
        return d.assign(root, value)

    first = owned(0, "s0_idx0", 0)
    repaired = owned(1, "s1_idx0", 0)
    assert repaired["reuse_worker"] and repaired["worker_id"] == first["worker_id"]
    successor = owned(2, "s2_idx1", 1)
    assert (
        not successor["reuse_worker"] and successor["worker_id"] != first["worker_id"]
    )


def test_cross_subtask_details_stay_on_disk_and_current_stage_history_is_preserved(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)
    records = []
    for index in range(14):
        records.append(
            dict(
                at_step=index + 1,
                advance=True,
                next_text="Next stage",
                completed_subtasks=["Repeated label"],
                evidence=dict(
                    instance_id=f"s{index}_idx{index}",
                    entire_subtask_complete=True,
                    requirements=[
                        dict(
                            description="Detailed accepted visual evidence. " * 100,
                            satisfied=True,
                        )
                    ],
                    observation_paths=[
                        str(
                            root
                            / f"episode/rollout/observations/{index}/observation.json"
                        )
                    ],
                ),
            )
        )
    atomic(root / "episode/rollout/semantic_patches.json", records)
    notes = root / "episode/agent/NOTES.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(4):
        row = dict(
            stage=dict(instance_id="current"),
            decision=dict(
                mode="eef",
                reason=f"Recent correction {index}",
                assessment=dict(
                    current_subgoal="Current local goal", execution_status="failed"
                ),
            ),
            acknowledged_operation=dict(
                start_step=20 + index, end_step=21 + index, executed_steps=1
            ),
        )
        rows.append(
            f"<!-- accepted-decision:local-{index:04d} -->\n```json\n"
            + json.dumps(row)
            + "\n```\n"
        )
    notes.write_text("".join(rows))
    atomic(root / "delegation/active_worker.json", {})
    memory = d.acknowledged_memory(
        root, dict(step_id=24, system05=dict(instance_id="current"))
    )
    summaries = memory["completed_subtask_keys"]
    assert len(summaries) == 14  # Repeated labels retain their ordered occurrences.
    assert all(
        "actor_verified_requirements" not in card and "observation_paths" not in card
        for card in summaries
    )
    assert len(json.dumps(summaries)) < len(json.dumps(stage_memory.receipts(root))) / 4
    for card in summaries:
        full = d.read(root / "delegation/memory" / (card["record_id"] + ".json"))
        assert full["actor_verified_requirements"] == [
            "Detailed accepted visual evidence. " * 100
        ]
    assert [row["record_id"] for row in memory["entries"]] == [
        "local-0002",
        "local-0003",
    ]
    assert len(memory["correction_index"]) == 4
    atomic(root / "delegation/active_worker.json", dict(memory_through=24))
    delta = d.acknowledged_memory(
        root, dict(step_id=24, system05=dict(instance_id="current"))
    )
    assert delta["entries"] == [] and delta["new_acknowledgments"] == []
    assert "completed_subtask_keys" not in delta


def test_identical_text_committed_occurrences_always_get_distinct_workers(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)
    ids = []
    for occurrence in range(3):
        value = event(root, occurrence)
        packet = d.read(value["input_path"])
        packet["system05"].update(
            current_subtask="Press the same button once.",
            instance_id=f"s{occurrence}_idx{occurrence}",
            committed_idx=occurrence,
        )
        atomic(value["input_path"], packet)
        value["input_sha256"] = d.sha(value["input_path"])
        atomic(root / "current_event.json", value)
        atomic(root / "events" / value["event_id"] / "event.json", value)
        assigned = d.assign(root, value)
        ids.append(assigned["worker_id"])
        assert assigned["reuse_worker"] is False
        active = d.read(root / "delegation/active_worker.json")
        assert (
            active["reviews"] == 0
            and active["instruction_sent"] == []
            and active["thread_id"] is None
        )
    assert len(set(ids)) == 3


def test_identical_successor_text_releases_and_preserves_each_stage_receipt(
    tmp_path, monkeypatch
):
    root = fixture(tmp_path, monkeypatch)
    stage_config(root)
    ev = event(root, 0)
    records = []
    for occurrence in range(2):
        records.append(
            dict(
                at_step=occurrence + 5,
                advance=True,
                next_text="Press once.",
                completed_subtasks=["Press once."] * (occurrence + 1),
                evidence=dict(
                    instance_id=f"s{occurrence}_idx{occurrence}",
                    entire_subtask_complete=True,
                    requirements=[
                        dict(
                            description=f"Actual press and retreat of occurrence {occurrence}",
                            satisfied=True,
                        )
                    ],
                ),
            )
        )
    atomic(root / "episode/rollout/semantic_patches.json", records)
    for occurrence in range(2):
        release = stage_memory.released(
            root, f"worker-{occurrence:04d}", ev, f"s{occurrence}_idx{occurrence}"
        )
        assert release["window_done"] and release["subtask_complete"]
    cards = stage_memory.publish(root)
    assert len(cards) == 2 and len({card["record_id"] for card in cards}) == 2
    assert all(
        card["completed_subtask"] == card["accepted_successor"] == "Press once."
        for card in cards
    )
