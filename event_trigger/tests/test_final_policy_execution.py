from event_trigger.interaction_intent import reusable_press_receipt, requests_press_intent
from event_trigger.policy_agent.robodojo.skill.decision_contract import DecisionTicket
from support import mixed_response, composition
from test_combined_semantic_review import decide, ready
from test_successor_recurrence import transaction


def test_final_candidate_can_be_corrected_and_handed_back_to_exact_policy():
    with transaction() as (session, tools):
        decision = ready(session, tools)
        decide(tools, **dict(decision, press_arms=[], final_policy_stage=True))
        assert session._policy_finish_active() and session.owner == "system0"
        tools._packet(dict(result=None, packet=session.publish("Inspect final stage")))
        assert tools.request["finish_routing"]["policy_finishes"]
        assert "eef" in tools.request["allowed_decisions"]
        response = mixed_response(session, "eef", 1)
        correction = {
            k: response[k] for k in ("mode", "target", "steps", "assessment", "reason")
        }
        if requests_press_intent(tools.request, "eef"):
            correction.update(press_arms=[], final_policy_stage=True)
        prev = session.task.take_action_cnt
        decide(tools, **correction)
        assert session.task.take_action_cnt == prev + 1
        assert (
            session.owner == "system0"
            and session._experience[-1]["source"] == "GPT_ACTION"
        )
        assert "verify_completion" not in tools.request["allowed_decisions"]
        response = mixed_response(session, "approve", 1)
        allow = {k: response[k] for k in ("mode", "steps", "assessment", "reason")}
        if requests_press_intent(tools.request, "approve"):
            allow.update(press_arms=[], final_policy_stage=True)
        decide(tools, **allow)
        assert session._experience[-1]["source"] == "SYSTEM0_POLICY"


def test_final_exclusive_can_hand_back_without_changing_goal():
    with transaction() as (session, tools):
        goal = session._operation_goal()
        session._classify_policy_finish(goal, True)
        tools._packet(dict(result=None, packet=session.publish("Final correction")))
        assert "resume_system0" in tools.request["allowed_decisions"]
        decide(
            tools,
            mode="resume_system0",
            reason="The original policy can finish from this recovered pose.",
            trajectory_recovered=True,
            safe_system0_entry=True,
            requirements=[
                dict(
                    description="The corrected pose permits policy entry.",
                    satisfied=True,
                )
            ],
        )
        assert session._operation_goal() == goal and session.owner == "system0"
        assert session.takeover is None
        if not session._experience:
            response = mixed_response(session, "approve", 1)
            decision = {
                k: response[k] for k in ("mode", "reason", "steps", "assessment")
            }
            if requests_press_intent(tools.request, "approve"):
                decision.update(press_arms=[], final_policy_stage=True)
            decide(tools, **decision)
        assert session._experience[-1]["source"] == "SYSTEM0_POLICY"


def test_final_classification_can_be_cleared_and_horizon_reserves_policy_ack():
    with transaction() as (session, tools):
        goal = session._operation_goal()
        session._classify_policy_finish(goal, True)
        packet = session.publish("Final correction")
        packet = dict(packet, remaining_steps=2)
        session._route_final_execution(packet)
        ticket = DecisionTicket(packet, composition().tool_specs("gpt_only"))
        assert ticket.branches["eef"]["properties"]["steps"]["maximum"] == 1
        packet = dict(packet, remaining_steps=1)
        session._route_final_execution(packet)
        assert not {"eef", "edit", "takeover"}.intersection(packet["allowed_decisions"])
        assert "resume_system0" in packet["allowed_decisions"]
        session._classify_policy_finish(goal, False)
        assert not session._policy_finish_active()


def test_pose_attainment_does_not_certify_target_motion_at_completion():
    scope = {"goals": {"left": "press"}}
    receipt = {
        "retreated": True,
        "arms": ["left"],
        "basis": "reviewed_loading_execution",
    }
    assert reusable_press_receipt(scope, receipt, "keep_system0")
    for mode in ("verify_completion", "complete_subtask"):
        assert not reusable_press_receipt(scope, receipt, mode)
        assert reusable_press_receipt(
            scope, dict(receipt, basis="visual_displacement"), mode
        )
