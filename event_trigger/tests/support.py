"""Deterministic component doubles; no simulator, learned model, or saved rollout.

Only packet delivery is replaced on sessions. Scheduling, queue transactions,
candidate approval, experience recording, and successor handoff use package code.
"""

from collections import deque
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from PIL import Image
from event_trigger.engine.combined_session import write_json
from event_trigger.engine.routed_tools import RoutedEpisodeTools as RoutingBoundary

ARMS = ("left", "right")
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
GOAL = "Acquire, relocate and release the item, then clear both arms"
SUCCESSOR = "Inspect the released item and finish the remaining goal"


@lru_cache(maxsize=1)
def composition():
    from event_trigger.engine import episode_tools
    from event_trigger.runtime import inspect_composition

    if not getattr(episode_tools, "_composition_installed", False):
        return inspect_composition()
    return episode_tools


def condition(text=GOAL, completed=("Prepare the workspace",), index=1):
    return SimpleNamespace(
        current_subtask=text,
        execution_history=list(completed),
        planner_committed_idx=index,
        local_progress=0.4,
        global_progress=0.2,
        done_probability=0.1,
        language_invoked=False,
        state_event="steady",
    )


class OwnRobot:
    def __init__(self):
        self.state = np.zeros(14, dtype=np.float32)
        self.state[[6, 13]] = 1.0

    def get_qpos(self):
        return self.state.copy()


class RobotFK:
    def matrix(self, joints):
        value = np.eye(4)
        value[:3, 3] = np.asarray(joints)[:3]
        return value


class TaskDouble:
    def __init__(self, horizon=64):
        self.ownrobot = OwnRobot()
        self.take_action_cnt = 0
        self.step_lim = horizon
        self.eval_success = False
        self.scene = SimpleNamespace(physics_steps=0, get_timestep=lambda: 0.01)
        self.actuator_calls = []

    def get_instruction(self):
        return "Move the item to the destination and leave both arms clear"

    def get_obs(self):
        state = self.ownrobot.get_qpos()
        grid = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        result = {
            camera: np.roll(grid, i + self.take_action_cnt, axis=0)
            for (i, camera) in enumerate(CAMERAS)
        }
        result.update(
            states=state,
            command_proprio=state.copy(),
            eef_positions=np.stack((state[:3], state[7:10])),
            eef_quaternions_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        )
        return result

    def take_action(self, action, *, action_type):
        if action_type != "qpos":
            raise AssertionError("This double accepts native qpos only")
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (14,):
            raise AssertionError("Expected a dual-arm action")
        self.actuator_calls.append(value.copy())
        self.ownrobot.state[:] = value
        self.take_action_cnt += 1
        self.scene.physics_steps += 3


class ControllerDouble:
    def __init__(self, task):
        self.ownrobot = self.entity = task.ownrobot
        self.ids = {"left": np.arange(6), "right": np.arange(7, 13)}
        self.collisions = None
        self.last_proposal = None
        self.last_status = None
        self.requests = []

    def begin_eef_request(self, target):
        self.requests.append(deepcopy(target))

    def end_eef_request(self):
        pass

    def propose(self, target):
        action = self.ownrobot.get_qpos()
        for arm, offset in (("left", 0), ("right", 7)):
            action[offset : offset + 3] = target[arm]["position"]
            action[offset + 6] = target[arm].get(
                "gripper_opening", float(not target[arm]["gripper_closed"])
            )
        self.last_proposal = dict(
            accepted=True,
            action=action,
            targets=deepcopy(target),
            diagnostics={},
            controller_status={"accepted": True},
        )
        return self.last_proposal

    def execute(self, task, action):
        task.take_action(action, action_type="qpos")
        self.last_status = dict(executed=True, tracking_ok=True, status="executed")
        return self.last_status


class EnvironmentDouble:
    def __init__(self):
        self.task = TaskDouble()
        self.ownrobot = self.entity = self.task.ownrobot
        self.controller = ControllerDouble(self.task)
        self.root_transform = np.eye(4)
        self.offsets = {arm: np.eye(4) for arm in ARMS}
        self.fks = {arm: RobotFK() for arm in ARMS}
        self.last_obs = self.observation()
        self.video = SimpleNamespace(append_data=Mock(), close=Mock())
        self._close_physics_video = Mock()

    def observation(self):
        return self.task.get_obs()

    def mosaic(self, observation):
        return observation[CAMERAS[0]]


class System05Double:
    def __init__(self):
        self.current = condition()
        self.pending_transition = None
        self.memory_calls = []
        self.successor_calls = []
        self.repair_calls = []
        self.successor_text = SUCCESSOR
        self.successor_metadata = {}

    def reset(self, batch_size=1):
        pass

    def close(self):
        pass

    def enable_transactional_system05(self):
        pass

    def enable_etg_language_gate(self):
        return dict(mode="etg_first", numeric_stride=1, scheduled_language=False)

    def commit_pending_transition(self, **kwargs):
        raise AssertionError("No automatic semantic advance in this fixture")

    def sync_gpt_memory(self, **patch):
        self.memory_calls.append(deepcopy(patch))

    def propose_after_gpt_completion(self, **query):
        self.successor_calls.append(deepcopy(query))
        proposal = dict(
            proposal_id=f"successor-{len(self.successor_calls)}",
            candidate_subtask=self.successor_text,
            parse_valid=True,
            from_committed_idx=self.current.planner_committed_idx,
            to_committed_idx=self.current.planner_committed_idx + 1,
            from_subtask=self.current.current_subtask,
            completed_input=list(query["completed_subtasks"]),
            memory_version=query["memory_version"],
            memory_update=self.current.current_subtask,
        )
        proposal.update(deepcopy(self.successor_metadata))
        return proposal

    def repair_semantic_state(self, *, instruction, source_task_name, patch):
        self.repair_calls.append(deepcopy(patch))
        self.current = condition(
            patch["approved_current_subtask"],
            patch["approved_completed_subtasks"],
            self.current.planner_committed_idx + int(patch["advance"]),
        )
        self.pending_transition = None
        return self.current


class System0Double:
    """A coupled ingest/infer/pop/act adapter, intentionally ignorant of previews."""

    def __init__(self):
        self.conditioner = System05Double()
        self.pending_actions = deque()
        self.step_count = self.inference_count = 0
        self.action_control_type = "qpos"
        self.progress_stride = 1
        self.action_ensembler = SimpleNamespace(reset=Mock())
        self._timing = {"sim_s": 0.0}
        self._action_committed_idx = self._ensemble_committed_idx = None
        self._deferred_progress_committed_idx = None
        self._latched_progress_condition = None
        self._latched_progress_env_step = self._latched_progress_from_idx = None
        self._latest_progress_condition = self.conditioner.current
        self._progress_futures = {}
        self._progress_gate_limits = {}
        self._episode_action_records = []
        self._episode_progress_records = []
        self._task_env = None
        self.observations = []
        self.collect_calls = 0
        self.progress_submissions = []
        self.generated_conditions = []
        self.generated_chunks = []
        self.fail_step = False
        self.fixed_openings = None

    def reset(self):
        self.pending_actions.clear()

    def finish_episode(self):
        pass

    def enable_transactional_subtask_commit(self):
        pass

    def pending_subtask_transition(self):
        return self.conditioner.pending_transition

    def commit_pending_subtask_transition(self):
        raise AssertionError("No implicit commit expected")

    def _record_observation(self, observation):
        self.observations.append(deepcopy(observation))

    def _collect_completed_progress(self):
        self.collect_calls += 1
        return False

    def _submit_progress(self, instruction, *, is_replan):
        self.progress_submissions.append((instruction, is_replan))

    def _condition_for_replan(self, *, progress_due):
        return self._latest_progress_condition

    def step(self, task, observation):
        self._task_env = task
        self._record_observation(observation)
        self._collect_completed_progress()
        self._submit_progress(
            task.get_instruction(), is_replan=not self.pending_actions
        )
        selected_condition = self._condition_for_replan(progress_due=True)
        if self.fail_step:
            raise RuntimeError("Synthetic inference failure")
        if not self.pending_actions:
            self.generated_conditions.append(selected_condition)
            actions = []
            for index in range(32):
                value = task.ownrobot.get_qpos()
                value[[0, 7]] += 0.0005 * (index + 1)
                if callable(getattr(self, "fixed_heights", None)):
                    value[[2, 9]] = self.fixed_heights(
                        index, task.take_action_cnt, value.copy()
                    )
                value[[6, 13]] = (
                    self.fixed_openings(index, task.take_action_cnt)
                    if callable(self.fixed_openings)
                    else self.fixed_openings
                    if self.fixed_openings is not None
                    else max(0.1, 0.7 - 0.01 * index)
                )
                value[[5, 12]] = 0.001 * (self.inference_count + 1)
                actions.append(value)
            self.generated_chunks.append([a.copy() for a in actions])
            self.pending_actions.extend(actions)
            self.inference_count += 1
        action = self.pending_actions.popleft()
        task.take_action(action, action_type=self.action_control_type)
        self._episode_action_records.append(dict(env_step=self.step_count))
        self.step_count += 1


def publish_snapshot(session, reason):
    """Synthetic packet/file boundary; all proposals come from the actual session."""
    directory = session.output / "observations" / f"{session.observation_index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    session.native.last_obs = session.native.observation()
    images = []
    for camera in CAMERAS:
        path = directory / f"{camera}.png"
        Image.fromarray(session.native.last_obs[camera]).save(path)
        images.append(dict(camera=camera, path=str(path)))
    session.request_id = f"request-{session.observation_index}"
    session.current_event = session._next_event or session.current_event
    session._next_event = None
    packet = dict(
        episode_id="synthetic-episode",
        task="generic_transfer",
        instruction=session.task.get_instruction(),
        request_id=session.request_id,
        step_id=session.task.take_action_cnt,
        owner=session.owner,
        current_state=session.native.last_obs["states"].tolist(),
        current_eef=session._eef_summary(),
        system05=session._condition_summary(),
        system0_proposal=session._system0_proposal_summary(directory),
        supervisor_event=deepcopy(session.current_event),
        images=images,
        remaining_steps=session.task.step_lim - session.task.take_action_cnt,
        observation_path=str(directory / "observation.json"),
        allowed_decisions=[
            "keep_system0",
            "approve",
            "edit",
            "eef",
            "takeover",
            "stop",
        ],
        episode_experience=dict(
            manifest_path=str(session.output / "experience/manifest.json")
        ),
        rollout_finished=False,
        takeover=deepcopy(session.takeover),
        successor_after_completion=deepcopy(session.awaiting_successor),
    )
    packet["interaction_control_mode"] = "grasp_or_reviewed_press"
    session._open_stage_press_review(packet)
    from event_trigger.engine.hybrid_session import system0_decisions

    packet["allowed_decisions"] = system0_decisions(session.current_event)
    if session._mixed_grasp_scope():
        from event_trigger.interaction_intent import press_outcome_arms
        from event_trigger.engine.press_intent import receipt_candidates

        if press_outcome_arms(session._mixed_grasp):
            candidates = receipt_candidates(
                session._experience,
                session._mixed_grasp["entry_step_id"],
                packet["step_id"],
            )
            session._mixed_grasp["press_retreat_available"] = any(candidates.values())
        session._mixed_grasp["release_handback_options"] = (
            session._release_handback_options(session._mixed_grasp)
        )
        packet["mixed_control"] = dict(
            goals=deepcopy(session._mixed_grasp["goals"]),
            entry_step_id=session._mixed_grasp["entry_step_id"],
            policy_execution_limit=min(
                32, packet["system0_proposal"]["execution_limit"]
            ),
            release_handback_options=deepcopy(
                session._mixed_grasp["release_handback_options"]
            ),
        )
        packet["allowed_decisions"] = system0_decisions(
            session.current_event, grasp=session._mixed_grasp, step_id=packet["step_id"]
        )
    if session.awaiting_successor is not None:
        packet["allowed_decisions"] = session._successor_decisions()
    from event_trigger.engine.direct_escalation import filter_decisions

    filter_decisions(session, packet)
    from event_trigger.failure_contract import filter_decisions as filter_stopping

    filter_stopping(packet)
    session.packet = packet
    write_json(directory / "observation.json", packet)
    session.observation_index += 1
    return packet


def session_double(root, *, legacy_release_review=False):
    adapter = composition()
    session = adapter.HybridDirectSession(
        output=Path(root) / "episode",
        seed=0,
        episode_index=0,
        run_dir=Path(root),
        checkpoint=Path(root),
        progress_config=Path(root),
        system0_review_prefix=32,
        task_name="generic_transfer",
    )
    session.output.mkdir(parents=True)
    session.native = EnvironmentDouble()
    session.model = System0Double()
    # Component tests exercise the original exact-prefix interaction contract.
    # Sparse press fixtures explicitly enable it; default-routing tests remove
    # this opt-out to exercise declaration-based activation across task names.
    # Existing release-window fixtures replay the older event contract.
    if legacy_release_review:
        session.review_gripper_release = True
    session.press_routine_config = dict(enabled=False)
    session.started = True
    session.publish = partial(publish_snapshot, session)
    return session


def tools_double(session):
    tools = composition().EpisodeTools.__new__(composition().EpisodeTools)
    tools.session = session
    tools.output = session.output
    tools.observation_path = session.output / "observations/0000/observation.json"
    tools.phase = "act"
    tools.tick = session.task.take_action_cnt
    tools.request = deepcopy(session.packet)
    tools._packet = lambda reply: reply
    context = session.output.parent / "agent/context"
    context.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
        context / "tool_anatomy.png"
    )
    return tools


def composed_tools_double(session):
    """Use the real packet/projection/routing chain with the supplied doubles."""
    from event_trigger.paths import SKILL_ROOT

    tools = tools_double(session)
    del tools._packet
    tools._actor_segments_delivered = 0
    tools.observation_path = (
        session.output
        / "observations"
        / f"{session.observation_index - 1:04d}"
        / "observation.json"
    )
    context = tools.output.parent / "agent/context"
    shutil.copytree(SKILL_ROOT / "context", context, dirs_exist_ok=True)
    shutil.copyfile(
        SKILL_ROOT / "robot_tool_anatomy.json", context / "robot_tool_anatomy.json"
    )
    tools._packet(dict(result=None, packet=session.packet))
    return tools


def assessment(*, corrective=False, step=0):
    return dict(
        task_progress=dict(
            verified_completed=[], currently_attempting=GOAL, remaining=[SUCCESSOR]
        ),
        current_subgoal=GOAL,
        execution_status="not_started" if step == 0 else "progressing",
        execution_evidence="Current measured observations support continued approach",
        expected_next_intent="Approach the item while leaving room to correct",
        predicted_next_intent="Both arms approach and narrow the grippers",
        intent_status="misaligned" if corrective else "aligned",
        intent_evidence="The selected prefix has a reachable contact geometry",
    )


def evidence(session, **extra):
    return dict(
        reason="Current synthetic RGB supports this decision",
        observation_paths=[
            str(
                session.output
                / "observations"
                / f"{session.observation_index - 1:04d}"
                / "observation.json"
            )
        ],
        **extra,
    )


def mixed_response(session, mode, steps=2):
    result = dict(
        mode=mode,
        request_id=session.request_id,
        reason="Use the current measured robot state and reviewed candidate",
        proposal_id=session.packet["system0_proposal"]["proposal_id"],
        assessment=assessment(
            corrective=mode in ("edit", "eef"), step=session.task.take_action_cnt
        ),
    )
    if (
        mode in ("approve", "edit", "eef")
        or mode == "keep_system0"
        and session.packet.get("mixed_control")
    ):
        result["steps"] = steps
    if mode == "edit":
        result["edit"] = {
            arm: dict(
                delta_position=[0.0, 0.0, 0.0],
                delta_rotation_vector=[0.0, 0.0, 0.0],
                gripper="keep",
            )
            for arm in ARMS
        }
    if mode == "eef":
        result["target"] = {
            arm: dict(
                position=list(pose["position"]),
                quaternion_wxyz=list(pose["quaternion_wxyz"]),
                gripper_closed=False,
            )
            for (arm, pose) in session._eef_summary().items()
        }
    goals = (session.packet.get("mixed_control") or {}).get("goals", {})
    if mode == "keep_system0" and "acquire" in goals.values():
        result["acquired_arms"] = [
            arm
            for arm, goal in goals.items()
            if goal == "acquire"
            and session._grippers()[0 if arm == "left" else 1] < 0.5
        ]
    return result
