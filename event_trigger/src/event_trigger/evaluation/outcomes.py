"""Scorable normal endings retain the native success value, including false positives."""


def completed_result(result):
    if not isinstance(result, dict) or type(result.get("native_success")) is not bool:
        return False
    if result.get("reason") in (
        "host_exception_incomplete",
        "gpt_token_budget_exhausted",
        "operator_cancelled",
    ):
        return False
    if not result.get("early_stopped"):
        return True
    review = result.get("task_completion_review") or {}
    return (
        result.get("reason") == "agent_approved_task_complete"
        and result.get("agent_approved_task_complete") is True
        and review.get("entire_task_complete") is True
        and review.get("agent_approved_task_complete") is True
        and type(review.get("native_success")) is bool
        and review["native_success"] == result["native_success"]
    )
