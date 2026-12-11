# Architecture

Event Trigger separates action prediction, progress monitoring and event-driven reasoning. The controller owns execution admission and semantic transactions. Model providers own their neural state, and an external environment owns the robot or simulator.

## Control cycle

1. The environment supplies RGB observations and measured robot state. The policy ingests every executed source step and maintains its action queue.
2. The monitor evaluates local progress at the configured source-frame cadence. Its binary event readout requests language generation at initialization or an advance event.
3. The policy proposes a 32-action chunk conditioned on the monitor's committed current subtask.
4. An eligible review event creates an immutable request with current evidence, the exact candidate and the legal decision schema.
5. An approved prefix executes once. Every acknowledgement is recorded before the next proposal or semantic transaction.
6. Completion review may commit the pending successor, request another proposal or apply an explicit semantic correction. A commit invalidates stale policy actions and starts the next subtask's memory interval.

Events include initial-goal review, progress decline, semantic transitions, declared interactions and execution failures. The framework does not select review behavior from an episode identifier. Interaction guidance uses the monitor's current subtask and the actor's explicit arm declaration.

## Components

| Component | Main modules | State owner |
| --- | --- | --- |
| Controller | `event_trigger.engine.combined_session`, `event_trigger.engine.hybrid_session` | Execution queue, ownership, review requests and accepted prefixes |
| Review and evidence | `event_trigger.launcher`, `event_trigger.policy_agent.robodojo.skill` | Event delivery, decisions, source-bound image receipts and history |
| Monitor | `monitor.conditioner`, `monitor.client` | Current subtask, completed memory, numeric clock and pending transition |
| Policy | `policy.provider`, `policy.models.wan22` | Diffusion model, current observation, action queue and visual memory caches |
| Environment | Deployment-supplied factory | Physical state, camera acquisition, actuation, kinematics and recorders |

The controller's `System0` and `System05` interfaces correspond to policy and monitor. `event_trigger.bindings.attached_system05` attaches the policy's existing conditioner so neural progress updates and semantic transactions operate on the same state.

## Monitor

The monitor uses a Qwen3-VL backbone, ten-bin C51 progress and a tied binary keep/advance readout. The temporal layout retains frame zero, up to four completed-subtask starts and recent observations of the current subtask. Invalid historical slots are masked. Completed language memory is explicit, and the numeric readout uses the causal visual prefix.

Language generation returns `current_subtask` and `memory_update`. An advance must acknowledge the currently committed subtask. In transactional mode, a valid successor becomes a proposal and leaves committed memory unchanged. While a proposal is pending, later observations can update numeric evidence without creating a second semantic transition. Commit validates proposal identity, active index, memory acknowledgement and source history. It advances exactly one event instance without inventing another observation.

Repeated text may represent distinct events when `event_instance_memory` is explicitly enabled. That option applies uniformly to the supplied data; it is not selected by task name.

## Policy

The video and action experts share attention and positional coordinates. In addition to current visual state, the policy receives frame-zero memory and one recent frame at `t - 8`. Recent memory is valid only when that frame belongs to the committed current subtask. A new event index establishes a boundary even if its text repeats. Training computes gradients through the memory's visual projection; inference reuses eligible prefix keys and values.

The supplied policy contract uses three cameras, absolute 14-dimensional joint actions and a 32-action horizon. Training video samples contain the current image and eight future images at four-step intervals. Online subtask text is encoded with an external T5 model. Numeric monitor progress controls review scheduling; the selected policy configuration does not add a numeric progress conditioning channel.

## Execution and ownership

The policy normally owns action proposal generation. A review can accept a prefix of 1–32 exact commands, request a bounded correction or enter exclusive direct recovery. Mixed corrections retain the current ownership and interaction record. Exclusive direct control executes explicit EEF targets against the environment's guarded controller. Physical tracking is evidence of command execution, not proof of contact or task success.

Acquisition, release and press handling are generic interaction contracts. Press-specific guidance activates from current-subtask semantics and an explicit arm declaration, never a benchmark task name. The host records actuation and retreat acknowledgements; the actor interprets visible effects. Successor approval uses factual completed memory and the current pending proposal.

Admission rejects stale requests, changed physical steps and mismatched candidate identities. Ambiguous transport outcomes are resolved from existing receipts before continuation; a completed physical dispatch is never blindly repeated.

## Isolation and reproducibility

The launcher freezes controller source, prompts and configuration outside the repository before execution. Website media and model weights are excluded from that snapshot. The frozen manifest records file hashes. Model receipts identify external checkpoint paths and runtime settings without copying model parameters.

The environment is an explicit dependency. No environment implementation, task registry, reward oracle, dataset selection table or trained checkpoint is bundled. The actor receives current-episode public evidence through scoped tools. Model assets, credentials and runtime journals remain outside the source tree.

Offline validation checks source integrity, synthetic execution contracts, causal memory, monitor transitions and model components. These checks do not measure physical success or full-model performance. The exact interfaces, coordinate assumptions and supported control limits are documented in [INTERFACES.md](INTERFACES.md).
