# Integration interfaces

## Agent decision boundary

Direct `eef` with `until_target=true` may include `release_at_target={"arms":["left"],"steps":3}`. The actor selects arms and 1..5 opening ACKs, sharing the total 1..32 ACK budget. Selected hands remain closed throughout the preceding path. Only measured arrival with enough remaining authorized budget starts fixed-pose opening; existing per-ACK guards and native terminal stop still apply. `eef_control_feedback.endpoint_release` reports command execution, never object support/release or task success.

At a provider-confirmed stage commit, the idle persistent thread retires old turns through native `thread/revert`. `stage_working_memory` carries ordered accepted occurrences/provenance, actor notes/carry_forward, initial scene reference and raw evidence links. The existing semantic decision can supply optional `carry_forward` text without another inference. This field does not authorize motion or commit state. Delivery caches reset only after the confirmed native receipt. The raw conversation archive, ACK history and unique-response accounting span all resulting log segments.

Exclusive Direct `eef` with `until_target=true` optionally supplies `transport_waypoints` (1..7 additional explicit dual-arm targets after `target`). All waypoints share the selected total ACK budget and native horizon. Each leg is checked against the preceding authorized pose before any motion, then against the actual measured pose before each ACK. Both wrist orientations and continuous gripper commands remain fixed. `eef_control_feedback.transport_execution` reports reached waypoint indices/ACKs, completion of the route, stop reason and unexecuted targets with `automatic_resume=false`. Measured route completion is not contact, retention, release or task completion. A new decision is required for remaining motion. Without this field, the existing exact and single-waypoint behavior applies.

The agent returns one decision under the current phase output schema. The same
schema is available at workspace.json.decision_schema_path. The host binds
request/proposal/goal identities and current evidence paths, validates the
completed decision, then performs its operation between model turns. No physical
dynamic tools are exposed during inference.

System0 ordinary motion approvals can use an offered five-field assessment.
Corrections and combined completion use the full outcome/intent assessment. Direct EEF supplies steps and dual-arm targets. Completion supplies
whole-stage facts and requirements. Only protocol identity is filled by the host;
judgments, subgoals and task progress are never synthesized from the packet.
Initial goal-only confirmation omits the assessment and candidate approval.
An already present action cue uses the full action contract instead.

`operation_review` asks for `press_arms` (distinct `left`/`right` entries or `[]`)
within the existing decision. Its target is the current canonical stage or the
actual successor for handoff. This configures operation triggers without an
extra model call or rewriting subtask text. `mixed_control.goals` supplies each
active arm's `acquire`/`release`/`press` objective; it does not infer contact truth.
`mixed_control.press_motion` exposes measured `descended`/`retreated` booleans.
An outstanding press retreat remains required if the same arm enters release;
release still needs its separate visual outcome and executed-command evidence.
Acquisition handback supplies `acquired_arms`, the arms visually retaining an
intended object. Empty or uninvolved arms are omitted even if commanded closed.
Release handback supplies `release_outcomes` for its release arms, with values
`released` or `retained`. The existing assessment contains the visual evidence;
the host checks actual opening or continued holding commands separately.

The interfaces below connect action candidates, canonical semantics and native
observations/execution to the controller. Python/JSON uses system0 and system05.
Implementations and assets are configured externally; only framework-facing
contracts are specified here.

## Factory boundary

```python
def system0_factory(usr_args: dict):
    """Return the stateful System0 action model with progress integration."""

def system05_factory(*, system0, options: dict):
    """Return the conditioner for the raw System0 model."""

def environment_factory(
    root, output, seed, task_name,
    controller_mode="guarded", record_physics_video=False,
):
    """Return a Environment protocol object, before setup()."""
```

`system0` in `system05_factory` is the raw model returned by `system0_factory`, not a framework proxy. A provider whose model already owns a compatible conditioner may return that same `system0.conditioner`. The model's progress updates and the framework's semantic transactions must reach the same raw conditioner and planner memory. Do not construct a second independent planner, reset an already initialized conditioner, or introduce an extra inference call during attachment. `options` is the configured conditioner-options dictionary; it is not a replacement for the model's progress configuration.

The raw System0 object must define a writable `conditioner` attribute before binding compares it with the System0.5 factory result. For a separate conditioner construction it may initially be `None`; the binding assigns the returned conditioner to that attribute. A model without the attribute fails during attachment, before structural checks or reset.

The environment receives its externally configured root and the episode output, seed, and task identifier. Its factory constructs the object; the session calls `setup()` once. Construction must not secretly start another episode. The current setup order is environment construction, environment `setup()`, model construction and conditioner binding, model `reset()`, and a measured native observation refresh. Setup then enables transactional subtask commit and prepares the initial zero-actuation proposal.

Factories are explicit dependencies. Binding configuration requires `system0`, `system05`, and `environment` entries, each with a `factory` locator of the form `module:symbol` (a dotted symbol is allowed). Each entry may provide an `options` dictionary; the environment entry supplies `root` (the binding uses `"."` if that key is omitted). Model options are merged into the session arguments before the model factory call; conditioner options are passed separately. The environment root is expanded/resolved and passed with the configured episode identity. `attached_system05` returns an already attached raw conditioner.

`python_paths` adds explicit provider module directories to the host import path. Component `env` dictionaries supply environment variables, and `system0.asset_root` supplies the external model asset root. The environment factory is provided by the deployment. These settings configure the host; the actor workspace remains scoped to public evidence.

Missing factories, import failures, invalid roots/configuration, incompatible returned objects, and missing required hooks are integration errors. Report their causes and fail; initialization has no hidden mock, substitute model/controller, environment reset, checkpoint download, or `predict()` fallback. Current initialization checks the model method/state names and deque `appendleft`, and the conditioner methods/pending state. Those structural checks do not validate queue values, writable hook forwarding, observation shapes, continuation support, or end-to-end physical operation; the execution paths require those additional contracts below.

### Model configuration

The session supplies the following `usr_args`. External paths and device assignments come from the model binding; they must refer to the provider's actual model/configuration.

| Keys | Current values / meaning |
| --- | --- |
| `task_name` | Configured native task identifier. |
| `run_dir`, `checkpoint_path`, `ckpt_setting` | Provider-supplied model resources; the two checkpoint arguments identify the same configured checkpoint. |
| `progress_run_config` | Provider-supplied System0.5 configuration. |
| `device`, `progress_device` | Configured model devices; the composed setup passes `cuda:0` and `cuda:1`. |
| `action_horizon`, `replan_steps` | `32`, `32`. |
| `num_inference_steps`, `inference_seed` | Denoise defaults to `10` and accepts explicit integer `50`; inference seed is `42`, distinct from the environment seed. |
| `use_action_ensembler` | `False`; the model exposes `action_ensembler.reset()`. |
| `jpeg_parity`, `timing_enabled`, `progress_overlays` | `True`, `True`, `False`. |
| `progress_stride`, `max_progress_new_tokens` | Configured source-frame stride `1` (default) or `2`; `96` maximum language tokens. |
| `transition_confirm_observations` | `1`. |
| `numeric_progress_eval_mode` | `"raw"`. |
| `episode_index_offset` | The configured episode index. |
| `terminal_subtask_mode`, `event_memory_mask_mode` | `"raw"`, `"none"`. |

The environment seed and model episode index are separate inputs. The provider determines the interpretation of the configured index, reset, RNG, configuration loading, and defaults. Do not infer the index from the seed, rebase it to zero, reseed around previews, reduce the 32-action chunk or 10 inference steps, or silently change the configured progress stride. Preview preparation restores the temporary model step counter; it does not undo model inference or rewind RNG state. The binding rejects overrides that change any listed action/inference/progress setting, except the supported `progress_stride` values and `timing_enabled`; paths, task, devices, index, and timing are not in that binding's fixed-value check. Unlocked options must identify the intended provider and episode. Environment binding requires `guarded` control and a boolean physics-recording option (disabled by default). The policy-agent CLI reads `agent.model` and `agent.effort`, defaulting to `gpt-6.1-sol` and `xhigh`. Its current client uses provider `openai`; it does not expose a configurable provider setting. Component factories do not select the actor model.

### Mutable component proxies

A component proxy first resolves the requested attribute on the raw backend, then tries the backend attribute name supplied by its component-name mapping. Reads, writes, and temporary method replacement operate on the raw object. A proxy must not copy the action queue, counters, conditioner, futures, or planner state, and must not translate calls into a different inference schedule. A read-only `__getattr__` wrapper is insufficient when assignments land on the wrapper instead of the backend: the raw `step()` would then miss the temporary hooks.

Component attribute resolution must preserve native instructions and semantic
strings exactly. System0.5 normally supplies current and successor text. The
explicit semantic correction transactions replace an unsuitable completion
successor or a wrong unfinished current goal. They record GPT provenance and
commit the text into the same backend state before System0 uses it.

## Required model surface

The following methods are called by the session composition, including protected methods. They must accept these arguments and implement the described effects.

| Method | Required behavior |
| --- | --- |
| `reset()` | Initialize the configured model episode once. |
| `reset_episode(index)` | Optional provider method for resident execution: drain outstanding work, reset every episode-specific state and set the exact cohort episode index without reloading weights. Alternatively expose an integer `episode_index` that `reset()` increments exactly once; the binding assigns `index - 1` and verifies the result. |
| `step(task, raw_observation)` | Consume the native observation, update progress as scheduled, generate/use the action queue, call mutable `task.take_action(...)` once, and advance `step_count` once on the normal execution path. |
| `finish_episode()` | Finish episode bookkeeping and the model's pending work. |
| `enable_transactional_subtask_commit()` | Enable proposal/commit semantics without prematurely committing proposed language. |
| `pending_subtask_transition()` | Return `None` or the real pending transition dictionary. |
| `commit_pending_subtask_transition(proposal_id=..., instruction=...)` | Commit the identified pending transition and return its condition. |
| `_record_observation(raw_observation)` | Record the current native RGB/proprio observation for progress conditioning. |
| `_collect_completed_progress()` | Collect completed asynchronous progress work; usable both as a normal call and a temporarily replaced hook. |
| `_submit_progress(instruction, is_replan=True)` | Submit the scheduled progress update. |
| `_condition_for_replan(progress_due=...)` | Resolve the condition used for the next plan, including an already-ingested observation. |

| Attribute | Shape, mutability, and use |
| --- | --- |
| `pending_actions` | Mutable deque-compatible queue: iteration, length/truth testing, `clear()`, `popleft()`, and `appendleft(action)`. Each action is finite shape `(14,)`, absolute arm qpos and opening commands in left/right order. |
| `step_count`, `inference_count` | Writable counters. The framework restores the temporary preview step and advances the real step for guarded ACKs; continuation restores both cursors. |
| `action_control_type` | Native action type passed through to `task.take_action`; chunks use qpos actions. |
| `action_ensembler` | Object with `reset()`; suffix discard resets it even when ensembling is disabled. |
| `conditioner` | The same raw System0.5 conditioner used by model updates and framework transactions. |
| `progress_stride` | Numeric-query cadence used by policy and external-action ingestion; configured as `1` or `2`. Source-image history remains dense. |
| `_task_env` | Writable reference to the active native task. |
| `_latest_progress_condition` | Writable latest condition object. |
| `_latched_progress_condition`, `_latched_progress_env_step`, `_latched_progress_from_idx` | Writable latch state; semantic repair clears it. |
| `_deferred_progress_committed_idx`, `_ensemble_committed_idx`, `_action_committed_idx` | Writable commit/queue bookkeeping; clear operations must reach the raw model. |
| `_progress_futures` | Mutable mapping keyed by progress step; values support blocking `.result()`. Transactions wait in sorted step order, then collect or clear as the session requires. |
| `_progress_gate_limits` | Mutable collection supporting `clear()` during semantic repair. |
| `_episode_progress_records` | Ordered mutable records with `env_step`, `committed_idx`, `current_subtask`, `local_progress`; used by the exact anomaly logic and cleared during continuation. |
| `_episode_action_records` | Ordered action-generation records; consumed fields include `replan`, `env_step`, and `condition`. |
| `_timing` | Mutable mapping including numeric `sim_s`; a prepared first action contributes its actual simulation timing. |
| `progress_head_history` | Ordered progress-frame history; continuation requires one initial frame, appends observations of the replayed physical prefix, and passes the complete rebuilt tuple to the conditioner. |
| `_last_planner_active_idx` | Writable planner index restored from the continuation condition. |

All condition objects used here expose `current_subtask`, `planner_committed_idx`, `local_progress`, `global_progress`, `done_probability`, `language_invoked`, `state_event`, and `execution_history`. Continuation also reads `planner_active_idx`. `execution_history` is the approved completed-text sequence. A pending transition supplies `proposal_id`, `from_committed_idx`, `to_committed_idx`, `from_subtask`, and `candidate_subtask`.

For stride `2`, the model must also implement `sync_progress_source_history()`.
After pending numeric futures are drained, this method copies all recorded source
frames through the latest observation into the shared provider without numeric
inference, language generation, semantic mutation or physical execution. Completion
queries and semantic commits use that fresh history even on odd source frames.
The next routine numeric query keeps its original even-frame schedule.

### Mutable hooks and zero-actuation preview

The framework temporarily replaces `task.take_action` to capture the model's first generated action. It calls `model.step(...)`, verifies zero native ACKs and exactly one temporary model step, restores `step_count`, and prepends the captured action to `pending_actions`. The prepared identity is `(native take_action_cnt, model step_count)`. The next real ACK pops this action and executes it directly, without ingesting the same observation again.

Replanning from an already-ingested observation additionally replaces `_record_observation`, `_collect_completed_progress`, `_submit_progress`, and `_condition_for_replan` while calling the same raw `step()`. The temporary hooks suppress duplicate ingestion/submission and supply the committed condition; the saved callables are restored in `finally`. Wrapping only public inference, freezing method attributes, returning detached queues, or letting raw `step()` bypass these hooks changes the architecture.

## Required System0.5 conditioner surface

Binding calls `enable_etg_language_gate()` before model reset and the first
observation. The provider must enable the mode in its actual inference worker
and return `{"mode": "etg_first", "numeric_stride": <configured stride>, "scheduled_language": false}`. The stride must agree with the model configuration.
No inference or semantic reset occurs during activation. The mode survives
episode reset. Missing support or a mismatched receipt is an integration error;
the framework never silently falls back to periodic language generation.
`system05.language_generation` defaults to `"etg_first"` and accepts only that
value. The returned receipt is saved as `system05_protocol.json`.

Numeric progress and ETG run at the configured one- or two-frame stride. All source images remain available in causal order; skipping a numeric query does not discard its image. KEEP retains
current text and memory without language decoding; initialization and ADVANCE
decode text. ADVANCE can occur between any former cadence boundaries. A pending
transition continues numeric updates without further ordinary decoding or
automatic memory commit. Explicit `propose_after_gpt_completion` requests remain
available with the same completion and memory contract.

The conditioner also exposes `reset(batch_size=1)`, callable `enable_transactional_system05` and `commit_pending_transition` with the backend's transaction call signatures, and `pending_transition` state (a dictionary or `None`). These are part of the provider's transactional model interface and the binding's structural checks; model-level transaction methods dispatch to this same conditioner. Framework component-name proxies forward these names without wrapping the returned conditions into replacement state.

```python
conditioner.sync_gpt_memory(
    expected_subtask=..., expected_committed_idx=...,
    completed_subtasks=..., memory_version=..., clear_pending=True,
)

proposal = conditioner.propose_after_gpt_completion(
    instruction=..., source_task_name=...,
    completed_subtasks=..., memory_version=...,
)

condition = conditioner.repair_semantic_state(
    instruction=..., source_task_name=...,
    patch={
        "expected_subtask": ...,
        "expected_committed_idx": ...,
        "approved_current_subtask": ...,
        "approved_completed_subtasks": ...,
        "advance": ...,
        "memory_version": ...,
    },
)

condition = conditioner.restore_executed_episode(
    instruction=..., source_task_name=..., frames=...,
    snapshot={
        "current_subtask": ...,
        "completed_subtasks": ...,
        "committed_idx": ...,
        "current_start_frame": ...,
        "transition_history_frames": ...,
        "last_frame": ...,
    },
    memory_version=..., pending_transition=...,
)

conditioner.close()
```

`restore_executed_episode` is required for same-episode continuation. It rebuilds neural features from actual replayed observation frames while restoring approved semantics and the pending transaction. It must not generate a new task state or select a recovery action.

Successor proposals contain the real `proposal_id`, `from_committed_idx`, `to_committed_idx`, `from_subtask`, `candidate_subtask`, `parse_valid`, `memory_update`, `completed_input`, integer `memory_version`, and boolean `same_text_event_allowed`; `parse_error` may describe an invalid query. Handoff requires the exact active from index, to index = from + 1, canonical current text, normalized matching completion acknowledgement, the factual completed prefix including the just-completed occurrence, and the current memory version. Same-current text additionally requires `same_text_event_allowed=true`, derived by the provider from its saved event-instance configuration. A nonconsecutive repeated label is allowed when it describes the valid next stage; completed memory retains duplicates. The proposal is valid only for its current request and unchanged physical step. The default actor packet retains the from/to indices, same-current permission and memory version; direct packets retain semantic/memory versions while omitting System0 candidates. The session records the raw proposal ID as `system05_proposal_id` and publishes a review-specific `proposal_id` by appending `-review<N>`. Handoff uses the current published ID and the exact generated candidate string. Requery is a new real conditioner call, not a fabricated local successor.

## Required native environment surface

`environment_factory` returns the session object, not a minimal Gym-style observation/action API. The external environment implementation supplies configuration, robot description, instructions, simulator dependencies and assets.

| Surface | Required members / behavior |
| --- | --- |
| Session lifecycle | `setup()`, `observation()`, `mosaic(obs)`, `close()`, `_close_physics_video()`. Setup initializes exactly once; close releases the active scene/recorders. |
| Optional observation reuse | `raw_observation()` returns a private copy of the current native-format observation, reused only while its physical identity is unchanged. Without it the framework uses `task.get_obs()`. `invalidate_observation()` is required after external camera/scene changes without a physics tick when reuse is enabled. |
| Session state | Writable `last_obs`, `task`, `robot`, `entity`, `ids`, `fks`, `offsets`, `root_transform`, and guarded `controller`. |
| Recorders | `video.append_data(frame)`, `video.close()` reuse action observations. `_close_physics_video()` is idempotent and does nothing when auxiliary recording is disabled. |
| Native task | Mutable `take_action(action, action_type=...)`; `get_obs()`, `get_instruction()`, `take_action_cnt`, `step_lim`, `eval_success`. Raw `get_obs()` is the provider's model input. |
| Counted scene | `physics_steps`, `get_timestep()`, `step()`, and mutable `after_step`; continuation temporarily disables the physics-video callback. |
| Robot FK | For each arm, `fks[arm].matrix(q)` and the fixed transforms used by `root_transform @ FK(q) @ offsets[arm]`. |
| Guarded controller | `propose(targets)`, `execute(task, action)`, `begin_eef_request(targets)`, `end_eef_request()`, plus measured `entity`, per-arm `ids`, `last_proposal`, `last_status`, and robot collision/FK data. |

An observation contains NumPy-compatible `states: (14,)`, `command_proprio: (14,)`, `eef_positions: (2,3)`, `eef_quaternions_wxyz: (2,4)`, and RGB arrays `cam_high`, `cam_left_wrist`, `cam_right_wrist`. `states` orders measured six arm joints plus commanded gripper opening, left then right. `command_proprio` orders native arm drive targets plus commanded openings; it is the System0 policy input and may differ from measured qpos. The bridge also returns the native `instruction` and `remaining_steps`.

Controller proposals carry `action`, `diagnostics`, `controller_status`, and an acceptance flag. The controller's stored `last_proposal` also carries the attempted `targets`. Execution reports `executed`, `tracking_ok`, and status/interruption details. A real ACK requires `take_action_cnt` to increase by exactly one. Record its actual physics-substep count and duration, then refresh measured observation. Rejection executes no action; partial/interrupted execution must report its actual count and feedback.

Own-tool geometry reads the robot's cooked collision shapes and measured joints: the checker exposes `fk(qpos)`, `shapes`, and `joint_names`; shapes expose link, offset, center, and half-extents. The robot provides each arm's gripper joints and camera link, and `entity.get_qpos()` supplies the joint values. This describes the robot, never scene objects or contact truth.

### EEF coordinates and physical execution

Public `target` contains exactly `left` and `right`, each with `position: [x,y,z]`, `quaternion_wxyz: [w,x,y,z]`, and explicit boolean `gripper_closed`. Values must be finite; quaternion norm tolerance is `1e-4`. Positions are meters in the world frame at `native_eef`. Each target is bounded by `0.05 m` translation and `0.35 rad` rotation from the current measured EEF. Direct joint arrays are unavailable to the actor.

The nominal TCP is local `[0.12, 0, 0]` from native EEF: `p_tcp = p_eef + R(q) @ [0.12, 0, 0]`. Local `+x` points along the tool and opposing fingers move along local `+/-y`. Targets remain native EEF poses; applying the 12 cm offset a second time changes the command. The bridge audits FK against native measured EEF with `2e-5 m` / `2e-5 rad` thresholds.

The controller is `guarded_dls_synchronized_topp_v5`: DLS from measured joints, uniform joint scaling and FK backtracking, robot-only swept self-collision checks, native MPlib TOPP with synchronized dual-arm resampling, and measured tracking/interruption feedback. The DLS local task increments are capped at `0.02 m` / `0.1 rad`, damping is `0.05`, joint increments are uniformly bounded by `0.05 rad` and joint limits, and up to 12 scale-halving backtracks test FK descent and robot collision. Orientation-dominant position-hold requests (`position error <=0.0005 m`, rotation error `>=0.01 rad`) use the same request classification across ACKs and a `0.002 m` predicted position-error cap. Ordinary requests use a position-error cap of `max(initial_position_error, 0.0002 m)`. All descent proposals also require rotation error <=`max(initial_rotation_error, 0.003 rad)` (with numerical tolerance) and a decrease in the weighted position/rotation error score. These internal IK limits do not replace the actor's `0.05 m` / `0.35 rad` request bounds.

`steps` counts real native ACKs toward the same absolute EEF target. It is neither a repeatedly added Cartesian delta nor a fixed-duration 25 Hz action. IK is recomputed after each ACK. `tracking_ok` verifies tracking of the bounded joint command, not arrival at the full EEF goal, object contact, grasp, or stable release. Opening commands are not measured finger gap.

## Host operations and decisions

The host exposes `robodojo_start(task, output_dir)` for initialization and
`robodojo_act(observation_path, response)` for completed structured decisions.
They run between model turns. The actor receives a phase-specific schema;
identifiers and current evidence paths are bound by the host.

| Phase | Allowed decisions |
| --- | --- |
| Ordinary event review | keep_system0, approve, edit, eef, takeover, complete_subtask, repair_semantics, stop |
| Interaction window | approve, edit, eef, keep_system0, takeover, repair_semantics, stop |
| Exclusive GPT control | eef, return_initial_joints, complete_subtask, stop |
| Successor approval, proposals 1–2 | handoff, retry_successor, stop |
| Successor approval, proposal 3 | handoff, correct_successor, stop |
| Suitable visible pending successor | accept_transition, in addition to valid phase decisions |
| Terminal candidate | verify_completion instead of handoff; rejection remains available |
| Task completion verification | eef, return_initial_joints, stop |

`stop` in this table is present only when an explicit irreversible failure contract
is configured; it is absent from every default phase and decision schema.

`approve` uses 1–32 exact candidate commands and requires aligned intent for the
selected prefix. A shorter prefix provides closer observation before approving
more. `mixed_control.policy_execution_limit` exposes its current upper bound;
the proposal's limit remains the complete valid candidate.
Outside it, an explicitly selected event prefix is bounded by the available
candidate and remaining native horizon. `edit` and `eef` use 1–5 commands.
`press_review.withdrawal_prefix`, when present, supplies the exact press-action
map and largest unedited withdrawal prefix accepted by the existing phase guard.
A zero maximum permits no such prefix; it does not remove separately validated
loading or correction choices. `press_retreat` is offered only in the same
System0-owned press-only scope accepted by the executor.
For a release-only window, an aligned full-candidate approval may continue ordinary
policy execution after actual opening until the next independent event. The old
release outcome remains unverified and is judged there through the existing
outcome/intent contract. Selecting a shorter prefix keeps immediate feedback.
Each prefix/correction discards the unused queue and freshly replans32.
Interaction `keep_system0` requires `steps` (1–32), the exact current proposal
binding and aligned intent. It executes that prefix before replanning; it never
delegates an unseen replacement candidate. Event-only `keep_system0` and
non-motion transactions take no execution step count.
The phase schema omits `keep_system0` at an action cue outside the acquisition
window, and at window entry before any new execution. Action approval requires
`approve` with explicit steps or a permitted correction/takeover.
`edit` specifies explicit left/right world-frame delta_position,
delta_rotation_vector and gripper keep/open/closed. Zero/keep preserves that
arm's candidate motion and continuous opening. `eef` specifies both absolute
native-EEF poses and boolean gripper_closed values. Bounds are .05 m/.35 rad.

The full actor-authored assessment has the fields below. An ordinary approval
can use its offered compact variant, omitting task_progress, expected_next_intent
and predicted_next_intent.

```text
task_progress: {verified_completed: list[str], currently_attempting: str, remaining: list[str]}
current_subgoal: str
execution_status: not_started | progressing | failed | uncertain | recovered
execution_evidence: str
expected_next_intent: str
predicted_next_intent: str
intent_status: aligned | misaligned | uncertain
intent_evidence: str
```

`not_started` applies exactly at physical step zero. Corrections require failed
execution or misaligned intent. Failed execution may still approve an aligned
System0 self-recovery prefix. Acquisition handback requires newer physical evidence, progressing
or recovered execution, aligned continuation and actual visual acquisition.
The host validates these declarations and bindings, not hidden grasp truth.

When handback is mechanically eligible, `approve`, `edit` or `eef` may include
`interaction_outcome: {acquired_arms: [...], release_outcomes: {...}}`, with only
the fields required by the current window. The fields confirm the old actual
interaction. The same eight-field assessment selects the next action; its
intent may be misaligned for correction. Pending semantic/progress events block
the action after committing the local outcome. New interaction cues in the
same candidate enter their window before the selected prefix/correction.
`takeover` is omitted from allowed_decisions until the independent escalation
gate has host evidence. Its existing `reason` field selects
`repeated_local_failure`, `sustained_goal_recovery` or `local_control_limit`;
actual evidence remains in the eight-field assessment. The first two require two
distinct positive-ACK edit/EEF repairs of the same semantic occurrence and
current_subgoal, with fresh candidates and recurring misalignment. Same-target
EEF continuations count once (within 1 mm and .01 rad, identical grippers).
Repeated failure requires observed failure of an earlier repair; sustained
recovery may retain an explicit goal failure followed by two distinct repairs
whose own motion is progressing. Neither ordinary waypoints without a failure
nor correction count alone offers takeover. A current uncertain execution or
aligned/uncertain policy intent cannot enter Direct. The controller-limit route
requires current actual rejected_ik/rejected_self_collision/tracking_failed
feedback, failed execution and evidence that another bounded correction is
insufficient. Local grip/release closure with an explicit misaligned corrective
continuation does not resolve the whole goal. Aligned handback, changed subgoal,
semantic occurrence and whole-stage completion retire proof. A reviewed policy
prefix preserves unresolved proof but is not a correction; it makes old controller
failure noncurrent. No actor counter, extra model call or automatic transfer is
added. Host exceptions and zero-ACK calls never count as executed repairs.

The action trigger scans closing trends/crossings within32 valid commands before
execution. Only an existing explicit button-press declaration enables immediate
or sustained short-prefix descent inspection before execution. Semantic/progress
events independently review the outcome using the same-stage actual history.
See [architecture](ARCHITECTURE.md) for event priority. A scope is tied to
owner epoch and semantic stage identity. Semantic and progress events remain
independent while an exact accepted action prefix suppresses duplicate cues.

### Exclusive direct and completion transactions

`direct_input.pose_specs()` adds each arm's required boolean `gripper_closed` to the EEF tool schema. Public EEF calls require this explicit boolean before conversion. During exclusive direct, the direct-input converter maps booleans to internal `open`/`close` gripper commands and the executor constructs the native target. Mixed EEF uses the requested booleans directly. Public history expresses internal commands in the same boolean format as the public tool. Invalid booleans are rejected before motion; an omitted value is never guessed from the previous command.

`takeover` discards the System0 queue, changes owner to `gpt`, and locks the current System0.5 subtask instance. Exclusive direct follows that entire approved goal. GPT chooses exact settling lengths within 1..5 ACKs. With explicit `until_target=true`, steps is a 1..32-ACK maximum for one fixed waypoint, stopping at measured position error <=1mm and rotation error <=0.01rad on both arms, execution failure, or the native horizon. Each actual ACK retains the same guarded controller and causal RGB. Arrival never proves task success. The current decision schema bounds execution steps by the remaining native horizon and, during System0 ownership, the available reviewed candidate; EEF also respects the published EEF limit. GPT chooses direct actions and actuator settling from current RGB and measured feedback. Each call uses guarded IK, local EEF bounds, real ACKs, and completion gates.

`return_initial_joints` requires an active takeover, current observation evidence, `entire_subtask_complete=true`, and a nonempty list of `{description: <nonempty>, satisfied: true}` requirements. Both gripper commands must be open (`>=0.5`). The host returns the measured six initial joints of each arm through the guarded controller and verifies maximum absolute joint error **<=0.003 rad**. This dedicated operation can issue up to 64 return iterations; it is not an EEF call and is not limited to five ACKs. Every executed return ACK is recorded as `GPT_RETURN_INITIAL_JOINTS`. A later direct EEF call invalidates the prior return verification.

`accept_transition` binds the exact visible/live pending System0.5 proposal,
confirms whole-stage completion and commits the successor and ordered memory
in one decision with zero successor language queries. It has the completion
requirements below plus proposal identity and successor press_arms. Within an
eligible mixed window it also supplies the existing assessment and per-arm
interaction outcomes. The obsolete policy candidate is discarded, not approved.

`complete_subtask` requests a successor when no suitable candidate is available.
At a newly opened, still-unexecuted mixed window it can cancel obsolete intent
without claiming a new grasp/release or executing any candidate command. A mixed
interaction that already executed includes its full assessment and actual per-arm outcomes in the same completion decision. Those checks finish before interaction closure or successor query. It requires `evidence.instance_id` matching the current stage, `entire_subtask_complete=true`, all explicit requirements satisfied, and `completed` exactly equal to approved past strings followed by the unchanged current canonical subtask string. A GPT takeover additionally requires the matching locked instance. Initial-joint return gates actionable handback, not this nonphysical query. A query made before return offers direct motion if needed; that motion withdraws the uncommitted completion and exact proposal, preserving committed memory and requiring fresh evidence/query afterward. The session waits for progress futures, collects them, synchronizes approved memory, increments its memory version, and requests the real successor. Querying executes zero physical ACKs.

`retry_successor` references the current observation and requeries without motion. `handoff` uses the current published successor `proposal_id`, requires a parse-valid nonempty candidate, and commits that exact candidate with the completed memory. Rejected semantic content remains ineligible on unchanged physical evidence, even under a new query ID; a changed real successor remains reviewable. The lower-level method's optional `next_text`, if supplied internally, must equal the candidate exactly; the public tool excludes it. `repair_semantics` requires `advance=false`. Its completed list remains
editable for factual corrections but must contain exactly committed_idx nonempty
ordered prior occurrences. The phase schema fixes this count and the host checks
it before mutation; completion is the route for appending the current stage.

When System0 owns the scene and no executed interaction, press attempt or pending
completion transaction would be erased, `repair_semantics` may additionally supply
`current_subtask` and `press_arms` for an explicit correction of the unfinished
current goal. This form preserves the completed list exactly and does not advance
the stage index or claim completion. It commits a new memory version through the
same provider, discards stale candidates and replans before motion. An unexecuted
acquisition window may be cancelled without recording acquisition or release.
`current_goal_corrections.json` records provenance. Provider goal, completed list
and index are checked against the approved commit before planning or execution;
a mismatch is a host contract failure. Assessment `task_progress` is a public
judgment, not a second automatic semantic commit.

`successor_after_completion.query_attempts` counts successfully returned real
proposals for this completion, including the initial query. After three,
`correct_successor` replaces `retry_successor`. Its actor decision contains
`current_subtask`, `reason` and the requested `press_arms`; the host binds the
current request, proposal and evidence. It commits the verified completed prefix
and corrected goal together, advances one stage, updates the memory version,
resets stage-local progress history, and freshly replans System0. The host derives
`memory_update` from the actually completed stage; the actor cannot rewrite
completed memory through this operation. `successor_corrections.json` records
the rejected proposal and correction source. Terminal labels and unchanged valid
candidates are rejected; use handoff to accept the real candidate. An otherwise
valid goal with a wrong completion acknowledgement can use correction. This fallback
does not change the subsequent completion and event-instance requirements.

**Terminal transaction:** handoff never accepts a terminal label as action text.
verify_completion binds the actual terminal candidate and requires whole-stage
completion, ordered completed memory and entire_task_complete=true. It records
the visual completion judgment separately, preserves System0.5's final canonical
stage, and enters TASK_COMPLETION_REVIEW with unchanged ownership. It creates no
takeover and never grants initial-joint return as a completion probe. System0
retains approve/edit/EEF review against the exact candidate and the ordinary
direct escalation gate. repair_semantics can withdraw the claim and retain the
current goal/memory. Already approved direct ownership can use EEF or stop.
No successor query or native success is fabricated; only the native result
establishes success.
Numeric inference and dense source history continue during verification.
Ingesting a cached candidate's current observation marks its next action as
prepared; execution must not append the same source frame a second time.

Press-window handback, combined outcome and semantic completion require
`press_actuation_steps`: integer ACKs keyed by the actual acting arms, strictly
after window entry. An earlier `press_arms` intent is provisional and cannot
force a receipt for an uninvolved arm. The host checks same-window ACK existence,
preceding measured descent and subsequent rise for each cited arm; a retreat
before the claimed effect does not satisfy the prerequisite.
The actor describes the visible target actuation
once in `assessment.execution_evidence`. This remains a visual judgment, not a
host object-state oracle. Missing, future or prior-window citations cannot close
the interaction or commit completed memory.
Measured descent/retreat alone does not establish a contact attempt and cannot
block an otherwise aligned prefix. The existing outcome/intent assessment
distinguishes continued approach from repeating an actual interaction.
During a reviewed press, the default attachment selection includes up to four
previously undelivered RGB landmarks from one measured stroke. This default is
not a quota on on-demand history access. A declared arm with
real travel takes precedence; a stationary provisional arm does not hide the
other arm's stroke. The existing approve/edit/EEF decision declares nullable `press_actions` keyed
by actual arm: load, unload, inspect, or retry_failed. Preparation uses null.
Load is intended interaction, not proven contact or actuation; only its first
actual ACK starts an attempt. Selecting unload preserves the loading low point;
later lowering during withdrawal cannot replace it. Actual unloading fixes the
unloaded phase at the first 2 mm rise. The paired after-image is the actual
unload segment endpoint, so a small initial rise does not hide later rebound.
Later alignment cannot replace it; another explicit unload may reveal more.
That 2 mm is robot-motion sampling, never a target actuation threshold. The attempt
is scoped to the committed stage occurrence; rejected zero-ACK requests cannot
change it. The compact `press_review.states` supplies loading/unloaded state.
After unloading, uncertainty alone cannot authorize an agent-generated loading
retry. When `policy_continuation` is offered, an uncertain effect with aligned
System0 intent may instead approve an exact unmodified policy prefix with `load`
on its actual loading arms, even without a successor. The old effect remains
unverified and retires only on the new action's actual ACK.
`retry_failed` requires an explicit failed-execution assessment in mixed control;
direct control declares the same evidenced failure in its existing reason.
The exact approved prefix/edit/EEF target is checked before execution against
the unresolved press arm's descent. Independent grasp/release arms keep their
existing rules. Simultaneous arm attempts retain independent state; one failed
retry cannot clear the other. A verified visual receipt resolves the attempt. Numeric evidence
and wrist/fixed images share the exact host-selected ACKs.
`press_stroke.reference=reviewed_load` identifies this interval. Until load is
declared, the motion-only fallback makes no contact claim; an actual correction
keeps its unfinished stroke current through subsequent policy continuation.
Initial button displacement establishes progress, not a completed press. Visual
confirmation judges completion of the intended target loading response relative
to fixed support. Rebound is optional supporting evidence, not a second
requirement; no pixel or hidden native depth threshold is supplied. A cap remaining above
its housing does not establish failure; no flush position or unseen end-stop
may be invented. A later off-edge tool pose cannot prove that the preceding
load missed; side contact may actuate before slipping away. Hand/camera motion
and changing occlusion prove no effect.
A visibly unchanged target throughout a sufficiently revealing loading interval
supports failed execution; obscured motion remains unresolved. Neither alone
proves observed completion. When `accept_policy_transition` is offered, an
actual System0 press and retreat with uncertain effect and an aligned actionable
System0.5 successor may be accepted explicitly as `policy_trusted`/`unverified`.
This commits the exact provider proposal and accepted occurrence without claiming
visual actuation, an actuation ACK or native success. Positive failure evidence
blocks that route. Terminal completion, exclusive recovery, acquisition/release
and native scoring retain their independent gates. Tracking halt calls for a
short revealing retreat before further pressing. An evidenced miss permits
aligned continuous correction under the existing outcome/intent gate.
`press_stroke` exposes the acting arm, those ACKs, measured EEF descent/rise
in millimetres and orientation change. These values are robot travel, not target
travel or proof of actuation. Default image delivery selects fixed-camera
before/low/after landmarks and one wrist low point, omitting representations
already delivered. Complete ACK ranges, cameras and crops remain selectable on
demand without a frame-count quota; the explicit output pixel-capacity bound
still applies. This default selection adds no model call.
RGB edge significance is not an actuation discriminator: shallow deflection can
be significant and a real stroke can have weak/occluded pixels. Legacy optional
probes remain in complete source records, without actor-facing verdicts or
completion vetoes. The actor no longer has to select probe coordinates.
Effect, stroke extent, same-target/support wrist changes and withdrawal must be
judged together. Before unloading, evidenced insufficient travel may be corrected
within the same contact. Abandoning an unmet loading prerequisite is a misaligned
next intent even if the prior outcome remains uncertain. Off-edge approach needs
alignment; centered contact needs loading; occlusion needs an informative view.
No extra inference or timer implements these judgments. After unloading, unresolved effect never authorizes an
automatic repeat; mechanical ACK/retreat prerequisites still apply independently.
After a corrective load tracks its target, a still-loaded ambiguous effect may
call for a short revealing unload unless a remaining gap or insufficient stroke
is clearly visible. An already-ended transient must be judged from its recorded
loading-to-retreat interval; later motion cannot reconstruct it.
An observation prefix can be aligned when it can resolve a still-observable
fact. Uncertainty alone does not make policy unloading or departure misaligned
and cannot justify chaining depth extensions.
History lookup accepts `PATH --batch JSON` for independent selections of fields,
ACK intervals and camera strips. All entries use one manifest snapshot and the
same explicit selection and delivery rules. Ranges retain every requested ACK
unless a stride is supplied; strips are bounded by8,000,000 output pixels,
including labels and layout, rather than by frame count. Oversized selections
fail explicitly without sampling. Identical selections
reuse one result, and distinct strips cannot overwrite a common output path.
The shared input contract requires generation and image viewing in one exec
invocation; preparing paths alone does not complete image delivery. This avoids
an intermediate model round trip without adding automatic evidence or model calls.

Current images and previously delivered pixels are excluded; delivery is
committed only after transport acceptance and reset on context compaction.
The complete history remains available by path. An optional reader strip
omits current RGB and previously delivered full frames and can crop before
viewing, avoiding separate full/cropped copies. Enlargement preserves exact
source pixels without interpolated edges. Small fixed-camera strips keep
one horizontal baseline and report ACKs without redundant robot positions.
The host records successful
image-view delivery in `context/image_receipts.json`; preparing an image does
not mark it delivered. An uncropped strip has a content-checked source sidecar,
so one successful view also records its original frames. A crop does not mark
the full source frame as delivered. Receipts reset on context compaction.
An unfinished stage can execute a reviewed prefix or correction with a successor
still pending. It need not repair unchanged memory just to defer that proposal.

### Stop and error semantics

Default runs expose no `stop` decision in any control phase. An explicit
`agent.failure_contract.irreversible_conditions` enables it only for the declared
visible criteria; the same contract reaches both mixed and direct observations.
The decision schema enumerates only those criteria and requires
`stop_observation_steps` to contain exactly the current actual ACK. The host
checks the configured criterion and citation before execution. Missing visibility,
uncertainty and unfinished work cannot authorize early termination. This route
does not assert success. Native horizon and token-budget termination remain
separate host-owned limits; agent-approved whole-task completion ends immediately.

Evidence requires a nonempty reason, inclusion of the latest actual observation path, and files inside this episode's observations or executed-transition directories. The host validates references and declared requirements, not the visual truth of completion, support, or configured failure.

Recognized argument/validation failures become recoverable `InputError` only before physical execution and before the request is resolved. Canonical EEF boolean validation also occurs before contact execution dispatch. Once an action or decision has been consumed, do not replay it as a validation retry. Physics and uncertain execution failures end the attempt; factories do not automatically reset or replay actions. Model-transport timeouts, transient rate limits and overloads instead retain the scene and same conversation for recovery. An explicit provider content/safety refusal records `private/codex/provider_blocked.json` and holds the exact request without automatic model retries, motion or a task outcome. This hold remains separate from agent completion and native scoring.
Missing host-mapped assessment is a `ControllerContractError`, recorded as
`host_contract_error` with no actor retry. It is not an agent input mistake.

The provider hold is outside the actor workspace. After the provider confirms a
block is cleared, the operator may record `provider_resolution.json` beside
`provider_blocked.json`, matching its exact `thread_id`, `turn_id`, `step_id`
and `request_id`, with `resolution="provider_confirmed_cleared"`, a nonempty
`provider_reference` and `reason`. Only that matching resolution releases the
hold for the same unexecuted request. Stale acknowledgements cannot release a
later block. The framework never rewrites the blocked prompt or clears its
history to seek acceptance.

This release requirement is a local framework recovery policy, not evidence
that the provider permanently blocked an account or conversation. Hold records
include host-only `diagnosis` and `resolution_requirement_source`. A generic
gateway `invalid_prompt` with a flagged-prompt message remains a reported content
rejection; it does not establish the OpenAI `misalignment_policy_violation`
stop code or identify the triggering input. `tools/diagnose_provider_block.py`
exports existing request IDs, statuses, request hashes and selection counts for
provider investigation without sending a model request or publishing reasoning,
credentials or raw image payloads. Its output stays outside the package tree.

## Delivered observations and records

An active public packet includes identity (`episode_id`, `request_id`, `step_id`, `observation_path`), native `instruction`, current measured state/EEF and images, current `system05` semantics, owner/stage decisions, remaining native horizon, and record paths. It may additionally supply the current proposal, mixed acquisition scope, takeover, successor, `previous_result`, and new executed segments. Direct packets foreground `history_path` and `same_episode_history`. `rollout_finished=true` returns `result`, empty images, and `next_call=null`.

Direct packets deliver current measured state/EEF, `previous_result`,
`eef_control_feedback`, the three current RGB, and the same persistent
conversation. `history_path` points to the public chronological action history;
`same_episode_history.rgb_action_eef_manifest_path` points to full per-ACK
before/action/after records. Relevant older observations are read by path on
demand. No historical image burst or derived robot-motion table is automatically
injected at takeover.

`images[].path` is the raw recorded image; attachment preview sizing does not change stored RGB. Normal actor delivery projects the current three cameras and causal segment feedback. Complete raw per-ACK before/action/after experience remains available by path. At direct entry only the current three RGB are automatically attached; earlier EEF/RGB can calibrate embodiment through the explicit same-episode history paths, never current object coordinates.

| Record | Meaning |
| --- | --- |
| `observations/<index>/observation.json`, `latest.json` | Current public observation. |
| `observations/<index>/observation_full.json` | Full session packet recorded before actor projection. |
| `experience/manifest.json`, `experience/transitions/step_<id>/` | Every actual ACK in order, with before/after RGB, executed action, measured state/EEF, source, duration, and feedback. |
| `experience/transitions.jsonl`, `experience/chunks.jsonl` | Incremental ACK and candidate journals. The complete manifest is synchronized before actor observation publication and at shutdown. Live video consumes committed ACK lines directly. |
| `frames/`, `recording_metrics.json` | Episode-local immutable PNG content shared through public image hardlinks, and host-only capture/encoding/index-write metrics. |
| `experience/chunks/`, proposal's `proposal_path` | Unexecuted planned robot intent, separately marked from executed experience. |
| `original_policy_history.json` | Public command history in boolean EEF format; this is the public `history_path`. |
| `policy_history.json`, `execution_<index>.npz` | Stored execution segments and exact executed actions/states. |
| `history.json`, `reviews.json`, `segments.json` | Supervisor decisions, resolved reviews, and physical execution accounting. |
| `system0_prefix_replans.json`, `system0_action_reviews.json` | Discard/replan receipts and proposal-bound approvals. |
| `result.json`, `sensors.mp4` | Native outcome and the initial plus actual action observations, encoded at 25fps without extra physics-step captures. |
| `preview/current/rollout_so_far.mp4` | Annotated ACK replay at 25fps by default. Optional `preview/video_settings.json` sets an episode's positive integer `fps`; every actual frame and decision marker remains present. |
| Optional `physics.mp4` | Auxiliary physics-step recording, disabled by default. The result's `physics_video` is null when no such file was recorded. |

The permitted actor evidence is this episode's RGB, own robot measurements and ACK feedback, actual action history, native instruction, real System0.5 language/memory, and the actual issued System0 candidate during System0 ownership. Scene-object coordinates, reward/score internals, future simulated RGB, other episodes, reset-based planning, and model-training data are outside this interface.

## Provider turn recovery

`bin/event-trigger provider-recovery --run RUN` is read-only. It reports an actual outstanding transient provider error only when the original episode router is live and the current worker ticket is unsubmitted. Its bootstrap restores the same worker tool binding and current evidence without resubmitting a decision or changing the configured model. Terminal, cancelled, budget-held, evidence-held and uncertain-submission scenes are refused. The caller follows up the named existing agent; no model client or agent is created by this command.

Terminal completion without a next System0 action candidate retains full prior-outcome review and actual interaction prerequisites. It validates the real System0.5 successor and whole-stage/task completion before committing; absence of a motion candidate never proves completion. No future motion is approved or dispatched.

Occurrence boundaries: a repeated successor label is a new committed instance. Release the old subtask worker immediately after its old-outcome/successor transaction, then use a new worker for the next independently executed occurrence. Preserve ordered repeated receipts. Do not aggregate a valid local one-occurrence goal merely because the full instruction requires repetitions; those are future occurrences, not missing clauses of the current subtask.

English fixed protocols: worker startup, public fixed input rules, event callbacks, context/evidence recovery, replay validation and presentation labels are English. Public reasons, assessments and notes use English; exact provider labels, schema identifiers and committed conditioning text are preserved.

Recovery-evidence lifetime: a reviewed System0 prefix may reveal a previous correction outcome. Preserve the same unresolved occurrence's actual correction prerequisites across it; do not count policy motion as a correction or infer recovery from an ACK. Verified interaction handback and semantic boundaries clear the proof. Direct selection still requires the original current failed-outcome/misaligned-intent assessment and whole-stage handoff; there is no automatic escalation or new stop.

## Optional observation access

The single-actor evidence_access.stream_recording map reports configured ACK,
detail and substep recording when the adapter exposes those capabilities. False
means the stream is disabled; true still requires coverage for each selected ACK.
Partial read_evidence failures retain ordered successful records and image_paths
alongside indexed errors, so a failed selection need not repeat successful reads.
ACK/detail comparison representatives are keyed by ACK; capture ticks remain
provenance. Only substep selection uses (ACK, physics tick) as image identity.

The observation interface provides recorded detail RGB, aggregate evidence requests, compact RGB measurements and a shared post-provider-commit stage journal. See [the interface and cost contract](OBSERVATION_ACCESS.md). These capabilities add no periodic model review or task-success classifier.

The standard campaign init accepts explicit --decision-mode single|delegated_v2.
The selected value is pinned in campaign.json, the release deployment, every
subsequent launch argument and source revisions. The default remains single;
old deployment metadata alone does not silently select another topology.


## Conditional press transaction

The optional `after_press_successor` object accompanies an existing lowest-point
`approve`, `edit` or `eef` decision. It has `proposal_id`, `reason`,
`other_requirements_satisfied: true`, and successor `press_arms`. It approves only
the visible actionable System0.5 proposal, after the exact selected motion and
confirmed effect plus retreat. The host persists prepare/commit/invalidation in
`press_after_motion_transactions.json`; no second actor request or stale-action
replay is used. Omitting it preserves the selected observation endpoint.

Loaded EEF deepening additionally accepts `target: {"down_m": 0.02}` or a current
`target: {"continue_loading": "plan_id"}`. Depth is actor-selected; these forms
mechanically preserve current XY/orientation/grippers and archive explicit
world/native_eef dual-arm targets. Endpoint attainment and bounded-command
tracking remain separate. Every selected correction retains the 1..5 ACK bound.

`complete_subtask.rejected_successor_id` optionally rejects the exact currently
visible pending proposal while querying a replacement. Identical content is
requeried within the original three-provider-query limit without another actor
rejection. Novel content and the final semantic correction still require review.
