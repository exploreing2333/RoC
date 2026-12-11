"""Small public stage receipts; detailed evidence stays in episode records."""

import json
from pathlib import Path
import re

from .local_channel import atomic
from event_trigger.engine.press_policy_trust import is_trusted


def lifetime(root):
    config = json.loads((Path(root) / "config.json").read_text())
    value = config["agent"].get("delegation", {}).get("worker_lifetime", "subtask")
    if value not in ("subtask", "bounded_window"):
        raise ValueError("worker_lifetime is subtask or legacy bounded_window")
    return value


def receipts(root):
    """Only the native post-provider-commit journal can close a stage.

    Assessments, NOTES, predicted successors and local-only handbacks do not
    create a receipt. Statements remain accepted actor evidence, not GT.
    """
    root = Path(root)
    sources = [
        root / "episode/rollout" / name
        for name in ("stage_commits.json", "semantic_patches.json")
    ]
    result = []
    seen = set()
    rows = [
        (source, index, record)
        for source in sources
        if source.exists()
        for index, record in enumerate(json.loads(source.read_text()))
    ]
    for source, index, record in rows:
        evidence = record.get("evidence") or {}
        trusted = is_trusted(evidence)
        if (
            record.get("advance") is not True
            or (evidence.get("entire_subtask_complete") is not True and not trusted)
            or not evidence.get("instance_id")
            or not record.get("next_text")
            or evidence["instance_id"] in seen
        ):
            continue
        seen.add(evidence["instance_id"])
        result.append(
            dict(
                stage_instance=evidence["instance_id"],
                at_ack=record["at_step"],
                completed_subtask=(record.get("completed_subtasks") or [None])[-1],
                accepted_successor=record["next_text"],
                actor_verified_requirements=[
                    item["description"]
                    for item in evidence.get("requirements", [])
                    if item.get("satisfied") is True and item.get("description")
                ],
                unresolved=["Press effect unverified; accepted by trusting policy."]
                if trusted
                else [],
                **(
                    dict(completion_basis="policy_trusted", effect_status="unverified")
                    if trusted
                    else {}
                ),
                provenance=(
                    "native semantic commit by policy trust; physical effect unverified"
                    if trusted
                    else "native semantic commit of actor outcome/successor judgment; not object GT"
                ),
                evidence_record=dict(path=str(source), index=index),
                observation_paths=evidence.get("observation_paths", []),
            )
        )
    return sorted(result, key=lambda row: row["at_ack"])


def publish(root):
    """Publish navigation summaries; keep full accepted receipts out of prompts."""
    root = Path(root)
    cards = receipts(root)
    directory = root / "delegation/memory"
    summaries = []
    for card in cards:
        instance = card["stage_instance"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,153}", instance):
            raise ValueError("Invalid committed stage record identity")
        record_id = "stage_" + instance
        atomic(
            directory / (record_id + ".json"),
            dict(record_type="committed_subtask", **card),
        )
        summaries.append(
            dict(
                stage_instance=instance,
                at_ack=card["at_ack"],
                completed_subtask=card["completed_subtask"],
                accepted_successor=card["accepted_successor"],
                record_id=record_id,
            )
        )
        if card.get("completion_basis") == "policy_trusted":
            summaries[-1].update(
                completion_basis="policy_trusted", effect_status="unverified"
            )
    atomic(
        root / "delegation/subtask_memory.json",
        dict(
            stages=summaries,
            record_directory=str(directory),
            full_record="record_directory/<record_id>.json",
            detailed_history_in_coordinator=False,
            source="native post-commit public journal",
        ),
    )
    return summaries


def completion_evidence(root, through_ack):
    """Expose acceptance versus observed effect at a whole-task review.

    A committed occurrence advances control memory. It does not upgrade an
    explicitly unverified effect to an observed success, even when labels repeat.
    This is a public-journal projection, not a new completion gate or GT check.
    """
    cards = [card for card in receipts(root) if card["at_ack"] <= through_ack]
    unverified = [
        dict(
            stage_instance=card["stage_instance"],
            at_ack=card["at_ack"],
            record_id="stage_" + card["stage_instance"],
        )
        for card in cards
        if card.get("effect_status") == "unverified"
    ]
    if not unverified:
        return None
    return dict(
        accepted_occurrences=len(cards),
        unverified_occurrences=unverified,
        actor_verified_occurrences=len(cards) - len(unverified),
        meaning="Accepted stage counts are control history, not observed successful effects. "
        "These effects remain unverified; later stage acceptance or one later successful "
        "interaction cannot retroactively verify them. Read supplied record IDs or actual "
        "causal history if needed. Unverified also does not mean failed. "
        "Keep the existing terminal judgment and native scoring contract.",
    )


def released(root, worker, event, stage_instance):
    """Finish the old worker before waiting for any next-stage physical event."""
    if lifetime(root) != "subtask":
        return None
    card = next(
        (item for item in receipts(root) if item["stage_instance"] == stage_instance),
        None,
    )
    if card is None:
        return None
    receipt = dict(
        worker_id=worker,
        completed_event_id=event["event_id"],
        window_done=True,
        subtask_complete=True,
        finished=False,
        stage_instance=stage_instance,
        committed_at_ack=card["at_ack"],
    )
    if card.get("completion_basis") == "policy_trusted":
        receipt.update(
            completion_basis="policy_trusted",
            effect_status="unverified",
            outcome_verified=False,
        )
    atomic(
        Path(root) / "delegation/events" / event["event_id"] / "subtask_release.json",
        receipt,
    )
    return receipt
