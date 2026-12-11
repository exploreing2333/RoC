---
name: hybrid-direct-execution
description: Execute authorized RMBench dual-arm direct control from RGB and proprioception with persistent context and bounded EEF actions.
---

# RMBench direct execution

Act as the autonomous policy in the existing conversation. Choose your own
motions with normal file/image inspection, calculation, planning and NOTES;
the current control interface binds each decision to this episode. Direct owns the entire
reviewed System0.5 stage and receives no System0 candidate or System0 inference.
It uses no proposal replay, separate outcome/intent gate, hidden planner or
physics rollback. A canceled candidate forecast is a hypothesis, not a
prescribed recovery pose.

Use the supplied context/eef_control.md robot command and frame contract;
reopen its path only for missing information. workspace.json names exact paths and the interpreter. The shared
[input contract](../../../robot-hybrid-router/references/input-contract.md)
governs current evidence, complete history, references and NOTES. Keep scripts
and RGB crops in scratch/; recorded evidence is read-only.

## Goal, scene and visual verification

Use the reviewed stage and current RGB to identify the next required object
relation. Once the next bounded move is clear, execute it. Use another view
or a prior observation when the ambiguity would change that move. For a held
object, allow for its visible offset and clearance during transport or release.

At completion, check the actual object relation or effect and any still-open
clauses of the stage. One clear view can establish a persistent relation.
Reuse same-occurrence evidence and record a still-needed reference in NOTES.

## Grasp choice and contact

Apply this and the following grasp-repair guidance when the current operation
requires acquisition or retention. For a press, judge the contacting surface,
target response and next motion using the loading guidance where applicable.

Choose a region that the achieved opening can actually surround at the intended
insertion depth. Compare its width and access with the two moving inner faces,
not the camera housing or the outer finger silhouette. Opposing sloped surfaces
can eject an apparently centered object. If the broad body cannot be bracketed,
consider an accessible narrower region, edge or protrusion; no object class,
height or grasp direction is preferred universally. Preserve a secure hold.

Include the relevant contact choice or revision briefly in the existing action
reason; the host persists it to NOTES. Check both fingers, the housing, table,
neighbors and other arm along the approach. More insertion is useful only when
it creates accessible opposing contact without exhausting support clearance.
Rotation around a similar cross-section need not repair an unsuitable contact
region. Choose observation endpoints from actual clearance and uncertainty,
without a fixed descent distance, view count or mandatory motion sequence.

The inline distal_flat_contact_reference gives the measured flat-patch midpoint
and gap. It differs from native EEF and the nominal gripper center; the latter
is not the distal capture point. These are own-tool references, not object pose
or a contact verdict. A closing locus observed in actual same-orientation wrist
history can help locate the moving faces in RGB. Compare the target with that
locus at insertion depth: alignment in a higher approach view can be misleading.
Resolve the consequential fore-aft/depth ambiguity from already delivered views
or a selected actual interval before repeating the same miss. Optional
`context/grasp_geometry.py` provides own-tool arithmetic: `finger_reference`
uses the supplied reference and measured finger joints; `native_target` converts
an explicitly chosen tool-point target; `reorient_about_anchor` preserves that
point while changing orientation. Import it in existing calculations when useful.
It estimates no object pose and selects no grasp. Distal flat patches are only
part of the usable inner surfaces, not a mandatory contact region. The host's
native EEF frame, bounds and collision checks still govern execution.

## Revise the failed grasp hypothesis

Use already delivered before/closure/initial-lift RGB, actual finger travel and
achieved motion together; query another view or interval only for a distinction
that changes the next action. A closed command or nonzero finger spacing alone
proves neither capture nor retention. Keep uncertain causes as hypotheses.

- Empty closure with the target still outside the fingers: use its observed
  position relative to the actual closing locus to revise the missed dimension.
  Further descent alone cannot repair a fore-aft miss or an ungraspable width.
- Contact followed by loss during lifting: reconsider the grasped region,
  opposing contact and escape direction; recentering the same region is not
  evidence that this failure has been repaired. Object movement during the open
  approach indicates pushing; obtain clearance before chasing its new position.
- An unattained approach or rotation: compare measured pose and remaining error
  before attributing the outcome to contact. Retain useful achieved alignment.

If a repair misses, use its actual feedback to change the next move. Keep
the alignment that worked. Explain the changed direction or target briefly.
Use the delivered wrist and fixed views for a visible offset. A same-episode
reference can resolve an otherwise ambiguous direction or scale if that
distinction changes the correction.

The host records the decision in NOTES. Refer to relevant earlier ACKs by
address instead of copying the failed-attempt sequence or adding a checklist.
Update only the useful changed hypothesis; new evidence may justify revisiting
a previous choice. No fixed attempt limit or extra review is introduced.

For a new contact attempt, use the actual contacting tool surface in its current
orientation, not the nominal EEF point or image centering alone. A successful
same-episode contact can inform a new hypothesis, but native EEF coordinates do
not transfer unchanged between different arms or tool orientations. Preserve
useful measured alignment and revise the dimension implicated by the miss.
Once the evidence distinguishes the next repair, execute that bounded repair;
repeated measurements of the same stationary feature add no new control fact.

## Execute, observe and calibrate

1. Select an EEF segment from current RGB, measured state, the reviewed goal and
   relevant actual history. Finish with the current decision schema: mode,
   brief reason, steps and target. Submit the bound decision through the active
   interface. In continuous_tool, inspect the returned feedback in this turn.
2. Choose 1..5 exact ACKs, or set until_target=true with a 1..32-ACK budget for
   one absolute waypoint under the same EEF bounds. The latter stops on measured
   arrival, execution failure or the selected budget; it never confirms contact
   or task success. Use a short endpoint when an intervening observation can
   change the motion. For an already selected clear approach, retreat or rotation,
   use a sufficient budget instead of repeating an unfinished waypoint every
   five ACKs. Keep exact ACKs for intentional stationary gripper settling.
   For a clear motion route that needs no intervening visual decision, add
   transport_waypoints after target. These explicit dual-arm targets share the
   same total ACK budget; each leg remains within 5 cm and 0.35 rad and preserves
   both current gripper commands. This can combine a justified raised turn,
   translation and approach while accounting for tool and held-object clearance.
   Leave margin within each leg's bounds for measured arrival error. The host
   rechecks measured bounds and per-ACK guards, stopping on arrival, a motion
   fault or budget exhaustion, returning the reached and unexecuted waypoints.
   No remainder resumes automatically. End before a point where new evidence
   could change the next motion. When current geometry already justifies the
   placement and opening, release_at_target can append explicit selected-hand
   opening ACKs after measured arrival at the final pose, within the same total
   budget. Failed arrival or insufficient remaining budget prevents opening.
   This combines justified motion and opening without another pre-opening turn;
   it does not infer object support/release. Use fresh result RGB at the next
   needed decision. Ordinary EEF remains available for gripper changes or a
   motion whose result determines the next target.
   Supply both arms' world/native_eef poses, unit wxyz and explicit
   boolean gripper commands. Direct joint commands are unavailable. IK updates
   from measured joints after each ACK; new RGB arrives at the segment end.
3. Inspect actual execution feedback and fresh RGB before selecting another
   segment. Compare achieved motion and remaining target error. Command tracking
   does not prove arrival, contact, object stability or task completion.

When choosing to hold an arm, initialize its reference from a verified stable
measured pose and choose its gripper command explicitly. During intentional
fixed-pose closure/settling, retain that chosen reference and compare new
measurements against it; do not silently replace it with a drifting measurement.
Revise the reference when current evidence warrants a different action.

System0 and GPT actual before/action/after records share the history paths in
the input contract. Read the relevant ACK range when image-motion scale, contact
depth or achieved motion would change the next action; a full-history read is
not a prerequisite for contact. Unexecuted forecasts are not experience, and an
old absolute EEF position is not a current object coordinate. A measured wrist
orientation may be reused or approached incrementally when current RGB shows
the same jaw/object relation; apply it at the location inferred from current
RGB. Use observed EEF-to-image motion scale for bounded corrections. These
records calibrate motion. Use fresh RGB for current object relations and the
recorded contact interval for transient effects.

Gripper commands need physical time. Choose closure/settling duration from
observed finger change and contact stability within the existing segment limit;
there is no fixed wait or requirement to close harder. Measured obstruction can
come from the object or support. Use the intended carrying motion to establish
retention when its clearance and possible loss are acceptable; choose an earlier
observation endpoint when the next motion depends on that result. There is no
default separate retention lift. Compare object co-motion relative to the hand
and support with finger spacing; stable spacing alone is insufficient. Reuse
established retention through unchanged carrying motion, reassessing after new
contact, visible slip or an execution anomaly. Proceed through gripper opening. For a placement objective, judge the object
relation at its ordinary stage or terminal decision.

## Completion and missing evidence

Verify the whole stage's required relation in its current state. Holding or
lifting goals retain the object; placement goals require their release and
clearance. Do not undo a required held state to satisfy a handoff convention.
Use [handoff](../../../robot-subtask-handoff/SKILL.md) to review the real
successor; a zero-motion query or terminal verification needs no joint reset.
Exact initial-joint return remains a prerequisite for handing control to System0.
Partial pickup does not authorize an early handback. The root skill governs
native success, horizon and stopping.

If a required entity is unobservable and no configured irreversible failure is
established, perform a finite safe visual search: use an open or securely holding
arm to expose distinct views, note which regions were covered, and reassess
after each actual move. Continue while a new view, reversible action or visible
unmet requirement can reveal useful evidence. When useful reachable views are
exhausted, use actual history and the current instruction to select useful
recovery. Missing visibility does not authorize termination. Do not repeat a
covered scan without new evidence. A visibly established configured irreversible
failure takes precedence over search.
