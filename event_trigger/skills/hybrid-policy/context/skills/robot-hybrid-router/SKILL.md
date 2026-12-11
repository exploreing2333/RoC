---
name: robot-hybrid-router
description: Locate the active hybrid-control skill and the current episode's evidence and history.
---

# Hybrid control routing

Follow the host skill_route and allowed_decisions. Use one persistent conversation
and NOTES across event review, mixed interaction control, direct recovery and handoff.

| Current phase | Skill |
| --- | --- |
| System0 initial, semantic or progress review | [Event review](../robot-event-review/SKILL.md) |
| System0 mixed_control present | [Mixed interaction](../robot-grasp-mix/SKILL.md) |
| GPT-owned recovery | [Direct control](../robot-direct-control/SKILL.md) |
| Initial-joint return or successor approval | [Handoff](../robot-subtask-handoff/SKILL.md) |

The [input contract](references/input-contract.md) identifies the current three
views, candidate, measured robot state and complete same-episode history paths.
Read the relevant records when needed. Shared and current method text is supplied
once per context window; pointers do not require duplicate reads.
