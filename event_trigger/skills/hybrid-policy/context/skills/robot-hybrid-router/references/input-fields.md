# Public input contract

## Snapshot and source

The supplied output schema defines the current decision. Its file is at
workspace.json.decision_schema_path for a missing branch or field; do not dump
it routinely. Validation errors execute nothing. Shared and active instructions
are supplied once per context window, so their paths need no duplicate reads.
Local code-mode delivery provides the complete current decision schema root and
new shared definitions together. Resolve its `#/$defs` references from the union
of successfully delivered definitions for this episode/context generation;
unchanged definitions are not missing fields or a reason to query their files.

Automatic compaction does not end the episode. A `context_refresh` input retires
only its identified unexecuted decision and supplies complete current evidence
and schema in the same scene/conversation. Judge that freshly delivered request;
never replay the retired approval or infer an ACK from it. Actual semantic state,
NOTES and executed history remain authoritative. Native host contract errors
still end the attempt and are not repaired by guessing missing fields.

`system0_proposal.candidate_full_motion_table` contains every valid candidate
command as an array, ordered exactly by `candidate_motion_columns`. The first
columns identify the action and queue index; the remaining columns give left
then right native-EEF/nominal-center motion in integer micrometres, world rotation
in integer millidegrees and opening in integer parts per million. Thus1000um=1mm,
1000mdeg=1degree, and opening0/1000000 means closed/open. This is an exact fixed-point
encoding of the previously displayed precision, not a loss of candidate values.
`candidate_motion_units` specifies these units. Edit/EEF target units and native
execution remain unchanged. The full bound raw candidate remains at proposal_path;
display layout never changes which exact commands a prefix executes.

Every decision uses one episode_id/request_id/step_id/owner binding. Current
high, left-wrist and right-wrist RGB, measured robot state and System0.5 state refer
to that snapshot. Historical RGB carries its actual before/after step and
camera identity; it is never relabeled as current. Keep raw RGB paths
available when previews lose detail. Left wrist belongs to the left arm even
when that image is displayed on the right of a montage. Do not infer camera
identity from screen position.

Images are labeled once in images[]; attachment_index maps each descriptor to
the inputImage at that index. An unchanged physical frame reuses its earlier
attachment. evidence_delivery.complete_current_evidence_path points to the
canonical agent_evidence.json, before reference substitution. evidence_ref
names an earlier input's identical value. Resolve the reference's JSON pointer in that
current file when the earlier context is unavailable. Only changed evidence
is resent. Input references carry no action approval and do not create a new
judgment. Full raw observations and actual history remain accessible; read
only the relevant fields and intervals.

Use evidence_access.python_executable and reader_path. Select `PATH --pointer
/FIELD`, `--index`, `--steps ACK ...` or `--acks START END`; add arm, camera,
fields or stride only as needed. Ranges retain every actual ACK by default;
only an explicit --stride selects spaced ACKs, retaining range endpoints.
There is no frame-count quota; RGB output has an explicit pixel-capacity bound
and an oversized selection fails without sampling. The index is commands, not contact.
For multiple selections use `PATH --batch JSON`: an array of option objects
without `--`; acks is an array of [start,end] pairs. Each entry may select its
own steps, fields, camera, strip, crop and scale. Duplicate entries reuse output.
Batch independent reads, calculations and image views in ONE exec invocation.
When `fixed_evidence_v1` is available, `kind:batch` combines independent requests
in one delivery. `history` with `stream:detail` reads actual higher-resolution
ACK RGB when recorded; pixel crops use that stream's native dimensions, or use
`normalized_crop:[x0,y0,x1,y1]` in [0,1] to select the region from the same camera view.
For an indispensable effect obscured at delivered scale, a target-and-reference crop
can answer the remaining question. Keep the
stable local reference visible; scaling aids inspection but creates no new pixels.
This is an evidence-selection preference, not a required extra lookup or motion.
`compare_observations` measures actor-selected visible color boundaries across
one recorded stream. It defaults to a compact summary and full-record ID, without
images; request samples or an annotated reference when useful. A parallel anchor
can subtract local reference motion, but cannot remove arbitrary camera motion
or parallax. Missing measurements are unknown, and pixel changes are not task
success labels. Use a relative-boundary comparison when an unresolved shift would change the
current motion or completion decision and the target and support are visible. Check `reference_status` for the target and anchor and
`measurement_status` for the combined result. Neutral gray/white references use
luminance edges. An unavailable reference is not a measured stationary target;
do not cite it, or a later off-edge tool pose alone, as proof an earlier effect
failed. Choose another visible material boundary or historical view if needed.
These tools are optional evidence within the existing review, not
another mandatory review stage. Read additional detail to resolve a specific
uncertainty; unchanged evidence need not be fetched again.
For strips, await tools.exec_command, parse its JSON result, then immediately
await tools.view_image for each new image_path and emit its image_url with image()
inside that SAME invocation. Do not end a tool request after generation merely
to ask the model to request viewing. Emit selected text or images once, not both
full records and copies. Current images need no reopen unless delivery is missing,
a crop adds detail, or compaction requires recovery. Own-robot geometry starts
at workspace.json.robot_reference_path; the root skill defines evidence boundaries.

## Default packet

| Block | Contents and meaning |
| --- | --- |
| binding | Episode, request, actual step, owner and control phase |
| goal | Native instruction, exact System0.5 text, instance/version and factual completed memory |
| current | Three labeled current RGB references, own measured EEF and robot state; direct's `measured_finger_joints_m` gives actual finger travel, independently of the opening command |
| last_execution | Source, before/requested/measured EEF, requested/executed ACKs, remaining target error and tracking status |
| history | `history_path`: chronological public action decisions; `episode_experience.manifest_path`: complete executed RGB/action/ACK/EEF records through the current step |
| episode memory | Current goal, evidenced facts, open hypotheses, chosen control references and outstanding request |
| candidate | Event-only current proposal; absent during exclusive direct |

The same two absolute paths are also in `workspace.json`; `same_episode_history`
links to their canonical packet fields. Open the manifest and its referenced files
when earlier motion, contact or feedback matters. Do not routinely dump the
full history into the main conversation. This does not select experience by
success or assign rewards.
During direct ownership, `same_episode_history.previous_takeovers_path` points
to this episode's takeover list. A relevant prior takeover can be located by
its `started_step` and matched to actual images/actions in the manifest; this
lookup is optional.

## Execution semantics

For motion decisions, context/eef_control.md supplies native_eef, quaternion,
nominal-center, ACK and tracking semantics when first needed. Requested targets and measured EEF
are distinct fields; compare requested/executed ACKs and remaining errors.
Neither command acceptance nor tracking_ok proves object contact or task success.

For an ordinary next action, use the clearest delivered frame. If a transient
effect is essential to a completion claim, reuse its occurrence receipt or
the delivered stroke. If both leave the required effect unresolved, a targeted
causal comparison is available. A hidden effect stays uncertain.

## Goal and interaction evidence

Derive the required observable change or relation from the native instruction and
committed stage. Keep what must remain true alongside what should change. State
the useful predicate once in the existing assessment/reason; update it only when
the goal or evidence changes. Do not add an analysis form or separate planning
turn. A multi-interaction stage covers all its requirements, while each repeated
occurrence retains its own identity.

Judge the object or effect rather than merely commanded motion. Select current
views for persistent relations and the recorded causal interval for transient
changes. Own translation, rotation, gripper change and tracking feedback locate
relevant evidence; they are not contact or success labels. Loading-to-withdrawal
and other changes of interaction phase can mark informative intervals, but a
turn, pause or new chunk alone requests no review. Use the current interaction's
intended direction and physical relation, not a universal world axis or camera.

Choose evidence that could change this decision. Existing observations can suffice;
another view, crop, interval or approved RGB comparison is optional when it resolves
a material ambiguity. Preserve enough temporal coverage to distinguish a transient
change from occlusion or camera motion. Missing measurement is unknown, not zero.
No fixed view count, image quota, object shape or universal contact depth is a
completion prerequisite. Once the required effect is established, do not demand
another confirmation just because a phase ended. Unproved outcomes still need
actual feedback. A protocol's published physical bounds still apply; measured
travel locates an event, not its effect.

Sufficient positive evidence resolves the relevant predicate. Adequately observed
absence of the required effect can establish failure; missing visibility alone
cannot. Keep the past outcome separate from the next policy intent. Aligned
self-recovery may remain suitable after failure. Use only the continuation,
correction or completion choices offered by the current interface; uncertainty
neither fabricates success nor automatically requests correction.

A repair within the same unresolved interaction does not add another occurrence.
Reuse a confirmed result and its causal record at handoff unless new evidence
contradicts it. Combine outcome, remaining intent and a suitable actual successor
in the same permitted decision. Independent requirements remain live. Read more
when a specific unresolved fact could change that decision, not simply because
an earlier evidence path or rule remains available.

## History and working memory

System0, mixed and direct share the same raw before/action/after representation:
source, actual ACK interval and duration, actual 14D command, measured before/
after robot state and EEF, and matched before/after RGB. Unexecuted chunks are
stored separately as candidates, not experience. Do not interpret old absolute
EEF as current target coordinates. Measured changes and matched RGB provide
this episode's embodiment calibration.

The host appends each accepted decision and its actual ACK interval to NOTES
after execution, without another model call. Put the current judgment in the
decision once; a separate write is needed only for useful facts, uncertainties
or control references absent from it. Saved assessments apply to the observation
before execution; an ACK does not confirm the predicted object outcome. Current
evidence supersedes contradicted notes. Risk statements remain hypotheses and
the provider commit records accepted occurrences in order. An observed result
and a policy-trusted occurrence with an unverified effect keep distinct provenance.
Repeated labels can denote separate events. Use the committed stage index,
proposal identity, memory version and completion acknowledgement to distinguish
them. When one approved stage groups multiple objects/actions, its completion
predicate covers the whole stage. Retain same-episode factual identity, ordering
and layout observations in NOTES when needed for subsequent choices or temporary
occlusion; a stage label alone does not establish those facts.

## Task-relevant spatial references

Apply spatial checks only to destinations or relations required by the committed
goal. In an exchange/restoration, identities can change while required sites
remain; accidental drift does not redefine those sites. A goal relative to a
movable counterpart instead uses its current pose. Do not impose initial
positions, uniform spacing or exact alignment on unconstrained goals.

At the existing outcome/completion review, compare the object's required geometry
with that reference; correct ordering, release and EEF arrival alone do not
establish it. Account for visible object-to-hand offset when aiming. A clearly
unmet relation can need repair; mere pixel variation or uncertain geometry does
not. Prefer suitable policy self-recovery.

Reuse delivered RGB and established evidence. Read a relevant reference/crop only
for a material unresolved difference, without a separate release/chunk check.
Preserve still-needed references and unresolved differences concisely in existing
carry_forward/NOTES with evidence paths; update instead of accumulating layouts.
Judge intentional changes from the goal, not from image height alone.

## Phase-specific interpretation

The current interface can request interaction intent on an existing decision.
Declare each arm's intended role from the current goal and candidate, not the task
name, an isolated movement or gripper posture. Independent interactions may share
a stage and even an arm; confirming one does not complete the others. Interface
fields describe current intent unless that decision explicitly commits a successor.
The optional loading_directions supplies world unit motion directions before a
loading interaction executes. Omission preserves that occurrence's bound direction,
or the legacy [0,0,-1] convention for a new occurrence. A direction describes
motion and evidence timing, never an object effect. Rotation or a changing contact
path uses ordinary guarded control and goal evidence, not a forced translation.
Where press_arms is requested, use [] when no pressing interaction is intended.
press_preparation_arms only exempts closing used to prepare that interaction;
omission uses press_arms. Keep acquisition on an arm that also grasps; opening the gripper proceeds under the policy. These declarations add no call.

All three current cameras remain available. The [mixed interaction skill](../../robot-grasp-mix/SKILL.md)
defines candidate-motion interpretation, camera focus and monitoring. The
[direct execution skill](../../robot-direct-control/references/control/SKILL.md)
defines direct visual predicates and feedback use. Event/handoff verification
uses whichever current view clearly exposes the required task relation;
uncertain geometry may need another existing view. Do not turn mode-specific
camera guidance into a fixed view-count requirement.

## Integrity checks

The input adapter rejects wrong episode, noncausal step intervals, missing
ACK records, mixed observation directories and direct proposals. Rejection
executes nothing and is an input problem, not native task failure. Do not
invent missing images, measured states or target errors.
