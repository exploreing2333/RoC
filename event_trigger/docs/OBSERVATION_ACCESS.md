# Observation and history access

An actor review is bound to an immutable episode, request ID and physical step. The public packet contains current robot state, the current monitor subtask, eligible decisions and image references. It must not expose environment reward labels, object ground truth, hidden task state or other episodes.

A history query may retrieve only observations already recorded in the current episode. Source images retain their original causal identity. Detail crops, comparisons and rendered views identify their source frames; they do not create new observations. Duplicate image requests reuse the same verified delivery when appropriate.

Action execution produces acknowledgements and an append-only journal. Queue changes and external corrections invalidate stale proposals. Accepted action prefixes remain tied to the exact reviewed proposal; replaying a transport request cannot re-execute a physical dispatch. Subtask memory commits reference an existing proposal and the observed source clock.

Robot tracking evidence establishes command execution, not task completion or contact. The actor assesses visible outcomes before approving a semantic handoff. Camera interpretation and robot geometry come from the configured embodiment contract. The provided controller assumes world-frame EEF poses in meters with wxyz quaternions, six arm joints plus one gripper command per arm, and the tool reference documented in the environment interface; an environment with different semantics needs an explicit compatible adapter.

The controller stores observations, receipts and diagnostics outside the source tree. Runtime authentication is never included in model inputs, public evidence or source distributions.
