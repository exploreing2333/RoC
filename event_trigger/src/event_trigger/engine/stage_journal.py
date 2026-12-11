"""Public stage receipts written only after the existing provider commit."""

from copy import deepcopy
import json


def record(session, condition, evidence):
    from .press_policy_trust import is_trusted

    if (
        evidence.get("entire_subtask_complete") is not True and not is_trusted(evidence)
    ) or not evidence.get("instance_id"):
        return
    path = session.output / "stage_commits.json"
    records = json.loads(path.read_text()) if path.exists() else []
    instance = evidence["instance_id"]
    if any(row["evidence"]["instance_id"] == instance for row in records):
        return
    records.append(
        dict(
            at_step=int(session.task.take_action_cnt),
            advance=True,
            from_committed_idx=condition.planner_committed_idx - 1,
            to_committed_idx=condition.planner_committed_idx,
            next_text=condition.current_subtask,
            completed_subtasks=list(condition.execution_history),
            evidence=deepcopy(evidence),
            source="verified_provider_commit",
        )
    )
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(records, indent=2))
    temporary.replace(path)
