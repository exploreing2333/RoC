# Current evidence and execution contract

Use the current snapshot: labeled high/left-wrist/right-wrist RGB, measured own
state/EEF, last actual execution, committed System0.5 stage and exact unexecuted
candidate. Image camera labels and attachment_index determine identity, not
montage position. Historical images retain their original camera and ACK time.
An unchanged image may reuse an earlier attachment. Missing data is unknown.

The supplied decision_contract defines currently permitted operations and fields.
The host binds episode/request/step/owner and proposal identities and validates
all native constraints; do not reconstruct those transactions in prose. The
current presentation guide explains references and candidate units. References
reuse identical data, never old action approval. Consult workspace.json and the
full [field/evidence reference](input-fields.md) only for a missing interpretation
or evidence-tool option. These paths are not mandatory reads.

Candidate commands remain in their exact order. candidate_motion_columns and
candidate_motion_units explain the motion table: integer micrometres, world
rotation millidegrees and opening parts per million (0 closed,1000000 open).
The proposal_path retains the full raw candidate. Display units do not change
native execution or edit/EEF units. Requested and achieved poses are different;
ACK/tracking success proves robot motion, not an object effect. The supplied
EEF contract defines control coordinates, bounds and measured feedback.

Use the last observed outcome and the suitability of the offered motion to
decide. Record an unclear effect as uncertain and release an aligned candidate.
Use the supplied loading guide for pressing and withdrawal. At an offered
nonterminal handoff, choose accept_policy_transition if that hidden effect is
the only uncertainty and the successor fits. A visible miss or wrong target
can justify an immediate correction. Use the
motion-only verdict for an aligned ordinary approval when offered, and the required fields for
the selected correction or completion.

For a completion claim, current RGB can establish a persistent relation. A
transient effect needs evidence from its causal interval. Own motion and
unresolved image estimates cannot establish the object's response. Reuse
already established facts for the same occurrence.

Required spatial relations come from the goal. Preserve destination sites in an
exchange/restoration despite accidental drift; use a movable counterpart's
current pose for a goal defined relative to it. Do not impose unconstrained
initial spacing or pixel-exact geometry. Confirmed results remain usable for
the same occurrence unless new evidence contradicts them.

The host records accepted decisions and actual ACK intervals in NOTES; these
pre-execution judgments do not become confirmed outcomes merely because an ACK
occurred. Add notes only for useful facts/references absent from the decision.
Completed memory is an ordered sequence of accepted stage occurrences, including
repeated labels, with observed versus policy-trusted provenance. A stage containing
several interactions must finish all its requirements. Local task_progress does
not commit that sequence. Carry forward still-needed working facts absent from the host's ordered stage
records, such as goal-relevant geometry or a visual instruction reading. The host
already retains accepted occurrence order, provenance and evidence references;
repeating that ledger in carry_forward adds no fact. Preserve useful prior
working facts when updating carry_forward. Raw same-episode records remain
accessible.

Decide ordinary motion and every nonterminal handoff from delivered views
and existing memory. At whole-task completion, consult a specific earlier view
only if a missing fact could change the verdict. The optional field reference
describes that lookup.
Display any requested image_paths in the same call and reuse those paths after
a display error. The episode retains the complete actual records.

A context_refresh replaces only its identified unexecuted request in the same
scene/thread. Judge its fresh evidence; never replay a retired decision or infer
execution from it. Validation errors execute nothing and can be corrected on
that request. Missing causal evidence and host-contract faults cannot be repaired
by inventing images, states, IDs or ACKs; uncertain execution must not be replayed.
