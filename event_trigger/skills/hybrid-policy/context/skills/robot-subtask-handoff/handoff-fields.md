# Detailed semantic transaction reference

Optional lookup for exact completion and transaction fields. The current SKILL.md
governs routine decisions. Unverified policy continuation is not a completion
claim and requires no proof of an effect simply to keep suitable motion going.

## Complete and hand back

Use the same conversation and [input contract](../robot-hybrid-router/references/input-contract.md).
Verify the entire current goal from RGB, including required stable placement,
clearance and the shared contract's task-relevant spatial relations. A completed
local grasp or correct ordering alone need not complete a placement stage.

After exclusive direct recovery, use return_initial_joints and verify the
measured episode-start joints within .003 rad before handing back to System0.
This is a handback prerequisite, not a prerequisite for a nonphysical successor
query or terminal verification. Preserve the goal's required final state while
checking completion; do not release a required hold or undo an achieved relation
merely to reset the robot. System0-owned completion needs no such return.

When a valid pending_transition is already visible and suitable, choose
accept_transition: confirm completion, approve that exact successor, and supply
completed as the ordered approved past plus the current canonical stage.
The host commits memory and the successor together, discards the obsolete
queue and freshly replans32. Declare press_arms for the accepted successor in
this decision. Do not first end a mixed window, request the same successor again,
or ask for a second approval of this unchanged evidence.
If the mixed interaction and whole stage are both complete, include its actual
acquired_arms/press_actuation_steps and assessment in this same decision. The old
candidate is discarded; it is not approved for execution by semantic acceptance.
If only the interaction is complete, keep_system0 retains the current stage.

Use accept_policy_transition at an ordinary System0 handoff when the sole
uncertainty is an unobservable earlier effect and the proposed successor fits.
Inside a press interaction, the host also binds the actual descent and retreat. It preserves the ordered occurrence
with policy_trusted/unverified provenance (releasing the old worker only in
delegated mode). Apply the shared press-evidence criteria: a visible preparation
gap is not an uncertain at-target attempt; a stage index is not a press count.
A target adequately observed unchanged throughout a finished attempt is an
observed failure, not an unverified effect eligible for policy-trusted advance.
The contact cause may remain unknown. Aligned self-recovery keeps this same
occurrence; it does not turn the failed attempt into a completed one. Do not
supply entire_subtask_complete, requirements or an observed actuation ACK for
this choice. It does not apply to terminal completion, acquisition/release or
exclusive direct recovery, and does not turn uncertainty into verified success.

Check exact stage identity, completion acknowledgement, prerequisites and actual
object relations. Judge current-stage completion against its committed goal,
and the successor against the remaining instruction. An actionable successor can
be preparation: retreat, staging or reorientation may enable later work without
finishing the overall task. Preserve required held objects and achieved relations;
System0 stage motion is distinct from Direct handback's joint-return procedure.
In the existing reason/evidence, ground rejection in an unfinished current-stage
requirement or a concrete conflict with required state/order. An unfinished
overall goal alone does not invalidate a useful intermediate successor. Semantic
acceptance never approves its unseen actions; normal candidate guards still apply.
Ordered memory preserves repeated occurrences. A same-current
successor requires the producer's explicit new-event permission; earlier use of
a label alone is not a rejection reason. If the current stage and memory are
already correct, leave a premature successor uncommitted and continue the
unfinished goal with the available prefix/correction in this same review.
Use repair_semantics for an actual committed-memory error,
not a zero-action acknowledgement that the unchanged stage is unfinished.

Use complete_subtask to request a successor only when the current stage is
complete but no suitable pending candidate is available. It can query before
joint return, retaining the current goal and held state. If the answer is
terminal, assess it directly. If it is actionable, the existing handback
prerequisites still apply. Choosing EEF or joint return before that handback
withdraws the uncommitted completion transaction: after motion, use fresh
completion evidence and a new real proposal, never the obsolete approval.
If a new mixed window
has executed no motion, this decision cancels its obsolete intent without an
extra ACK or a claim that the new interaction succeeded. A window with executed
motion still needs its physical outcome/handback. Include exactly the approved
past plus the current canonical stage. repair_semantics instead preserves the
current stage and edits exactly committed_idx past entries, retaining repeats;
it cannot append completion of the current stage. For a wrong unfinished goal,
its offered current_subtask form explicitly corrects that goal, preserves the
completed list exactly and declares press_arms for the replacement. Resolve any
executed interaction first. Review the returned
proposal once: handoff accepts its exact text; retry_successor rejects a genuinely
unsuitable successor only while the current stage remains complete. If the
current stage is unfinished, use withdraw_completion with its unmet requirements.
This retracts the pending completion claim and successor, preserves the current
occurrence, owner, completed memory and executed interaction records, and returns
to current-goal control. Do not advance to a renamed version of the same unfinished
goal or put an unsuccessful attempt into completed memory. Withdrawal does not
erase valid observed interaction facts; reassess only the contradicted requirement.
After three real unsuitable successor proposals, correct_successor can supply a
concise next goal supported by instruction, RGB and same-episode facts. Preserve
stage granularity: correct the unsuitable next stage rather than replacing it
with all remaining work. Add no motion advice or unevidenced completion. Do not add a
required executing arm absent from the native instruction. The host
commits this correction and completed memory into System0.5 together.
An unchanged rejected actionable successor stays blocked; do not accept it merely
because retries are exhausted.

For a terminal prediction such as task_completed, assess the full instruction.
If all required work is visually complete, approve it with verify_completion,
entire_task_complete=true and evidenced whole-stage requirements. This ends the
episode immediately with no further model turn or robot motion. Native outcome
is recorded independently; the approval never fabricates native success. If work
remains, reject the prediction through ordinary correction before approval.
Historical evidence of a transient interaction remains useful; a required
persistent relation must still hold now. A previous pickup does not establish
a currently held target after it has been placed back down.
Only the native environment outcome establishes whole-task success. Separate
completion, return and commit facts in memory; they need not be separate model
calls when their evidence is already available.

A reported local hold is distinct from finishing the intended lift or transport.
If unexecuted_continuation is present, the selected action did not occur. Resolve
the remaining requirement using a fresh action or explicitly revise its basis
from actual evidence in this decision; a phase change is not execution.
