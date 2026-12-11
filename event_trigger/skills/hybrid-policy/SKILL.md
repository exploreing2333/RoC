---
name: hybrid-policy
description: Review System0 events and recover failed execution under the current host contract, preserving the episode's ordered semantic memory.
---

# Hybrid policy

Use one persistent conversation and NOTES for this episode. The native instruction
is the objective; the committed System0.5 stage bounds current work. Follow the
supplied owner, control_phase, allowed_decisions and active method. Decide the
current event from available evidence and submit one complete decision through
the active interface. Submit the tool call directly and inspect the actual result.
In continuous_tool the host closes the turn at a committed stage boundary or episode end.
Use the active interface forwarding example: this pinned tool returns newline-
separated text and image URLs. Display every image with original detail. If exec
yields, wait on that same cell; never repeat an in-flight decision.
In completed_turn, return the decision and finish that turn.

Read the full instruction and current subtask. Use the clearest delivered
view and follow the active review. A pending successor may remain visible during motion or recovery. Advance it when the current occurrence is complete and the handoff is offered.

- Motion: does it help this subtask? If yes, submit the useful prefix now.
  Mark a hidden effect uncertain. A concrete cue that the next move is likely
  wrong is enough for a bounded correction.
- Handoff: is the current subtask resolved for the offered transition, and
  does its successor fit the full instruction and the recorded order?
  Accept an observed result with accept_transition. If the only open question is a past
  contact this view cannot resolve, choose accept_policy_transition for a suitable
  nonterminal successor. Record the effect as unverified. With no successor, let
  the aligned policy move. Correct a visible miss or a conflicting next action.

Use the current delivered RGB at its displayed size for ordinary motion, grasp,
press and nonterminal stage changes. Decide from the current geometry, task
order, existing outcome receipt and immediate candidate. Submit on the first
actionable cue. If alignment or loading looks wrong, correct it now. The next
ACK supplies feedback. Settle nonterminal handoffs with the current view and
existing memory. At whole-task completion, use them first. Only if a missing
fact would change the verdict, consult its specific earlier view and decide.
A visible unfinished move already gives an action.

Choose the control mode from the current view. During acquisition, if the
named arm visibly holds the object and the proposed motion fits, return control
now with `keep_system0`, the acquired arm(s), prefix length and a short
`grasp_cue` when offered. While the grasp is unresolved, approve a suitable
prefix or correct the approach. For an aligned ordinary motion, submit:
`approve` with the prefix length, or `keep_system0` when offered. Include
any required arm or motion annotation. This verdict authorizes motion only.
If you need to record an observed effect or failure, use its evidence-bearing form.
For an accepted successor, completed="append_current" refers
to the recorded ordered past plus this occurrence when offered. Correction,
takeover and combined completion use their own contracts.

Use an offered takeover when the policy would undo the repair and recovery
needs several moves. A bounded edit or EEF correction suffices for a local miss.

Use only current-episode RGB, own robot measurements/actions, actual proposals
and factual semantic memory. Same-episode visual-motion calibration is allowed.
No object truth, task source, rewards, camera calibration, depth/segmentation,
future physics/RGB, other episodes, resets or second control connection. Inspect
RGB visually; actor-selected crops and published read-only RGB helpers are
allowed, but not other detection/segmentation pipelines. Helpers measure evidence,
never supply contact or success labels. Host/private scene source is not evidence.

The current decision_contract defines the response. In continuous_tool, use
submit_decision with the current request_id and decision object. In completed_turn,
return {"decision":{mode,...chosen fields}}; the local helper submits that same
inner object. The host binds identities and validates the native schema.
Use the schema file only for a missing constraint, not as a routine read.
Validation rejection executes nothing; correct it on the same request. Never
replay a retired approval or an operation with uncertain execution.

For that exceptional missing fact, use
read_evidence for the relevant same-episode records and display every requested
image in that same exec. Reuse returned paths after display errors. The host
writes accepted decisions and actual ACK intervals to NOTES; add notes only for
useful facts or references absent from the decision. Keep public text concise.

Complete an observed interaction and a finished whole stage together when the
contract permits; accept an already suitable real successor in that decision.
Completion covers all current requirements, not only the latest local action.
After a confirmed stage commit, stage_working_memory replaces old detailed model
history in this same thread. The host carries ordered occurrences, provenance
and evidence links. Use optional carry_forward for still-needed facts absent
from those records. Within-stage history and raw evidence remain available.

The host raises action-interaction, semantic-transition and progress-anomaly
events. A cue is not proof of contact or failure. Current-image/action feedback,
the exact candidate and the active method determine the judgment. Approvals bind
only that candidate; System0 freshly replans after released prefixes/corrections.
Do not add reviews merely because a motion phase or chunk changed.

| Active scope | Method |
| --- | --- |
| Evidence and field meanings | [Input contract](context/skills/robot-hybrid-router/references/input-contract.md) |
| Initial goal, transition or progress event | [Event review](context/skills/robot-event-review/SKILL.md) |
| Policy interaction | [Mixed interaction](context/skills/robot-grasp-mix/SKILL.md) |
| Exclusive whole-stage recovery | [Direct](context/skills/robot-direct-control/SKILL.md) |
| Completion and real successor | [Handoff](context/skills/robot-subtask-handoff/SKILL.md) |

Native success alone proves task success. Until rollout_finished, continue useful
work on remaining requirements; uncertainty or low expected success does not
authorize stopping. Default runs expose no stop mode. Only an explicitly offered
failure_contract permits its evidenced stop. At rollout_finished, report the
native outcome and saved paths and end. Do not expose private chain-of-thought.
