# Detailed loading field reference

This is an optional field/evidence reference. The current loading-interface.md
and active review method govern decision selection. Read this file for a missing
field interpretation; it does not require an evidence query before motion.

# Loading interaction interface

This reference interprets an already offered loading/withdrawal interface. The
shared goal and evidence principles determine what is relevant; this module adds
no task classifier, trigger, motion, fixed recipe or required lookup. Legacy
press_* field names remain executable protocol names. Loading direction is bound
to the current occurrence; without an explicit loading_directions declaration,
the compatible direction is [0,0,-1]. Legacy *_z coordinates and eef_down_up_mm
are projections opposite/along that direction when an explicit direction is used.
The world robot poses themselves are unchanged.

## Locate and judge the effect

For an evidenced failed retry or effect claim, use the delivered stroke and
RGB first. A bounded approach correction can rest on misaligned candidate
intent alone. Use this history procedure when the old effect changes the move. If detail is missing, actual action/EEF history locates the acting
arm and loading interval. Target-side labels do not identify robot arms, and visible target motion
can precede maximum robot loading. Compare a pre-interaction reference with the
causal interval in the same view and a useful target-and-reference crop. Automatic
before/low/after images are a starting point. An exposed material boundary relative
to stable support can resolve small movement; wrist views can clarify contact.
Occlusion, camera motion and projected overlap alone are not target motion.

For an unresolved, required transient effect, select the specific missing
interval only when the result will change the decision. Use recorded detail
or substeps if the supplied endpoints missed that effect. The
read-only evidence tool can combine selected history, crops and relative-boundary
comparisons in the same request. Check coverage and reference validity. An
unavailable boundary is not a measured stationary target. Prefer a different
informative view or material feature over repeatedly enlarging resting images.
There is no fixed photo count or mandatory confirmation sequence.
For a compact boundary comparison, a history camera selection accepts
compare={reference:{ack,tick?},points:[x0,y0,x1,y1],anchor_points:[x0,y0,x1,y1]}.
Normalized endpoints cross the target and reference edges. Omitted tick selects
that ACK's first selected physics frame; images=false returns measurements only.
All selected frames are scanned; extrema and a full-record link avoid a large
mosaic without hiding the retrievable raw frames. The required evidence interval,
not a frame quota, determines selection.

For a visual press receipt, a clearly loaded target relative to its support in
the current low-point frame establishes visible depression. Contact onset alone does not finish an
unfinished stroke. Describe the observed response without inferring a hidden
registration threshold. Rebound is optional.
Do not impose a hidden end-stop, pixel/depth threshold, opposite-edge agreement or
second image after a clear effect. An image-fit estimate within its reported spread
does not resolve motion or its absence; track the target rather than tool occlusion.
This receipt proves only that interaction; the full goal may require other facts.
A later controller error cannot erase an already visible effect. Actual withdrawal
is a separate physical handback prerequisite; native task scoring is independent.

A clear miss throughout the intended attempt, or a sufficiently visible unchanged
target over the full relevant interval, is positive failure evidence. Inspect
between-ACK history if an earlier transient could change that conclusion. A
returned target alone, occlusion or inadequate temporal coverage establishes
neither success nor failure. Preparation is not a completed target interaction.
A small robot cycle or a producer transition proposal cannot bootstrap a count.

press_review.loading_context and comparison_reference locate actual history beside
the unexecuted candidate. Earlier same-label occurrence claims can be wrong: reuse
their pose/ACK range to locate evidence, not as a required depth or success oracle.
Do not re-audit a previous resolved occurrence merely to match its motion. Classify
the old outcome and remaining intent together; aligned policy recovery can remain
suitable after failure. Preserve the failure label rather than relabeling it to
obtain motion permission.

## Choose the offered motion once

At press_review.low_point, choose press_low_decision in the existing action:
- policy_continue approves aligned same-stroke motion while retaining the actual
  old outcome, including uncertainty or failure, without a confirmation or commit.
- visual_confirmed records the effect independently of next motion. Declare load
  for residual loading followed by same-stroke withdrawal; unload starts withdrawal
  without substantial residual loading. The prefix guard excludes a new attempt.
- deepen chooses sufficient additional loading while contact remains held, from
  target/tool geometry and execution feedback. It is an explicitly offered local
  correction, not a universal response to uncertainty. Preserve perpendicular
  position, orientation, other-arm pose and gripper state. The endpoint is selected
  by the actor; no default depth, attempt count or automatic motion is added.
- preparation records approach without claiming an effect. Continue aligned
  policy or use the ordinary correction gate when its conditions hold.

The legacy target.down_m shorthand means positive distance along the bound loading
direction. continue_loading retains the original plan and its attainment requirement.
Target convergence differs from tracking an individual command. Partial execution
or no-progress feedback needs reconsideration rather than assumed completion.
Optional press_retreat combines loading and opposite-direction withdrawal within
the same 1..5-ACK budget; actual loading-target attainment gates that withdrawal.
Progressive edit offsets are applied once over the selected prefix.
After confirmation, press_review.withdrawal_prefix gives an exact phase choice
and its current candidate limit; it does not constrain other phases or corrections.

A reached, reviewed sufficient loading target records reviewed_loading_execution;
a visible effect records visual_displacement. Reuse these distinct receipts at
motion handback. An explicit stage-completion query or terminal claim needs an observed effect ACK. Deeper continuation of
this contact repairs the same occurrence. An offered after_press_successor can
bind a suitable visible successor to the same selected motion when all other
requirements hold; actual execution, withdrawal and the transaction guard still
have to succeed. An explicit prefix retains its observation endpoint otherwise.

## Continue, hand back or repair

The event_driven_policy profile inserts no automatic supplement. Offered
continue_current_press or policy_continuation resumes aligned policy toward the
current occurrence until the published boundary or an independent event. A
confirmed correction may resume sparse execution; unresolved execution retains
its feedback. Independent acquisition, progress and semantic events remain
active. These options do not authorize an edit, manual retry or semantic advance.

After an actual at-target attempt and withdrawal, an offered suitable
accept_policy_transition can retain policy_trusted/unverified when effect remains
uncertain and no positive failure was observed. Establish the attempted interaction
from actual evidence first; robot retreat and a transition proposal alone do not
establish target engagement. This path does not claim observed success, complete a
grasp/release requirement or authorize terminal completion. Without a successor,
an offered aligned policy continuation may preserve the old unverified effect.

Do not repeat an observed interaction solely to obtain more proof. Current
clearance can inform the next action but cannot reconstruct a vanished effect;
use its recorded causal interval. A new candidate or retained uncertainty alone
does not rearm a model review. Select local correction or whole-stage Direct
through the shared outcome/intent gate and the actual remaining recovery work.
