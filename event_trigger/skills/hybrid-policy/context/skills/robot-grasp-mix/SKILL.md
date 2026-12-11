---
name: robot-grasp-mix
description: Assess the last interaction and the next policy candidate in one decision, using the current outcome/intent gate.
---

# Mixed interaction

Apply the supplied [gate](gate.md). A task name does not determine an arm's role:
grasping, pressing and release can coexist, including on one arm. Confirming one
interaction does not complete another or the entire stage.

Where requested, press_arms declares intended pressing. press_preparation_arms
exempts only closing that prepares a press; omission uses press_arms, while []
retains acquisition review on both arms. An arm that also grasps is not
preparation-only. These
declarations express intent, not observed effects, and need no separate call.

When current RGB shows the object held and the next motion fits, use the offered
grasp handback. Name the holding arm(s) and the visible cue in that decision.
While acquisition is still pending, use the current grip, target and next motion to release a suitable policy prefix. A lift-to-transport
change alone needs no observation endpoint. A visible contact or clearance
issue can justify shortening the prefix or correcting the approach now.

Let the policy open the gripper and continue. At an independent pickup or
handoff, judge its current target or stage. A placement goal is assessed from
the scene at its ordinary handoff or terminal decision.

Use interaction_outcome to combine an observed old result with the next action.
keep_system0 preserves the canonical stage. Whole-stage completion additionally
requires all of that stage's clauses and follows the supplied handoff method.
A premature successor can stay uncommitted while current-goal motion continues;
no separate confirmation or wait decision is needed.

If loading metadata is present, the supplied [loading field reference](../robot-hybrid-router/references/loading-interface.md)
defines its phase fields and reusable receipts. Use it for the current operation;
it adds no required lookup or physical probe. Repairs within one occurrence do
not create another completion count.
