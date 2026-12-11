---
name: robot-subtask-handoff
description: Commit a completed stage and its suitable real successor, keeping uncertain effects honest.
---

# Completion and successor review

Look at the current subtask's required result and the proposed next subtask.
Use the current frame, instruction order and the existing occurrence receipt.
Mark final_policy_stage true when the successor carries out the last physical operation in the overall instruction. Correct a likely mismatch in that stage and hand the finishing motion back to the original policy. Preserve the instruction's choice of arm. For an unspecified arm, keep replacement stage text arm-neutral and use press_arms=[] until the current candidate shows which hand approaches the target. Leave a free hand in its policy posture.
Decide the nonterminal handoff here. Leave old frames and zoom tools closed. If the action is still under way, continue or correct it now.
A supported result and a successor that fits the instruction and ordered
record are enough for accept_transition. For a repeated label, use the
occurrence record and the task count.

If current RGB cannot settle an earlier contact and the successor fits, use
the offered accept_policy_transition directly. Record what is visible and keep
policy_trusted/unverified provenance. A visible displaced object, a documented
miss, or an incompatible successor still calls for correction.
An ongoing stroke still uses the motion decision. Acquisition,
Direct recovery and terminal verification use their own evidence requirements.

Use completed="append_current" when offered. Give the required outcome and
successor fields in short phrases. Mention only the remaining work relevant
to this handoff in task_progress. Omit carry_forward when there is no new
working fact. The host reuses saved working facts on the next stage.
Preserve still-needed earlier facts when updating it.

If completion is supported but no suitable successor exists, complete_subtask
requests one. handoff accepts it; retry_successor rejects a conflicting proposal.
withdraw_completion retains an unfinished stage. After three unsuitable proposals,
correct_successor may correct the next stage through the offered transaction.
An unchanged rejected successor needs correction before acceptance.
repair_semantics fixes an actual committed goal/memory error.

Exclusive Direct handback verifies episode-start joints within .003 rad and
the real successor. A nonphysical query or terminal review need not release a
required hold. New Direct motion withdraws an uncommitted completion query.
Use verify_completion only when the full instruction's requirements are
supported. Check current persistent relations and reuse observed receipts for
transient effects. When the instruction asks for a reference pose, use separate
position and orientation entries in the existing completion requirements. For
orientation, name a visible feature and its direction in the reference and
current views from the same camera. If they differ, use the available motion
to correct the object. The ordered ledger can include unverified attempts. When
current RGB and recorded outcomes leave one fact that would change the whole-task
verdict, consult the earlier view for that fact. If work is visibly unfinished,
act on it immediately.
Native scoring supplies the actual success result. See the optional
[field reference](handoff-fields.md).
