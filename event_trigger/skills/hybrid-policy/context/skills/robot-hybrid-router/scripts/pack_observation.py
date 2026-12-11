#!/usr/bin/env python3
"""Normalize saved public robot inputs. No actuation, inference or image analysis."""
import argparse
import json
import math
from pathlib import Path

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def require_local_file(path, root):
    path = Path(path).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError('Evidence outside this episode: ' + str(path))
    if not path.is_file():
        raise ValueError('Missing public evidence: ' + str(path))
    return path


def measured_pose(pose):
    result = {}
    for arm in ('left', 'right'):
        value = pose[arm]
        position, quaternion = value['position'], value['quaternion_wxyz']
        if len(position) != 3 or len(quaternion) != 4:
            raise ValueError('Malformed EEF pose')
        if not all(math.isfinite(x) for x in position + quaternion):
            raise ValueError('Nonfinite robot state')
        if abs(sum(x*x for x in quaternion) - 1) > .01:
            raise ValueError('EEF quaternion is not unit wxyz')
        if value.get('frame', 'world') != 'world' or value.get('link', 'native_eef') != 'native_eef':
            raise ValueError('EEF reference mismatch')
        result[arm] = {k: value[k] for k in
                       ('position', 'quaternion_wxyz', 'gripper_opening_command') if k in value}
    return result


def image_refs(images, root, step, role, observation_dir=None):
    result = []
    for camera in CAMERAS:
        matches = [x for x in images if x['camera'] == camera]
        if len(matches) != 1:
            raise ValueError('Expected exactly one image for ' + camera)
        path = require_local_file(matches[0]['path'], root)
        if observation_dir is not None and path.parent != observation_dir:
            raise ValueError('Current image belongs to a different observation')
        result.append(dict(camera=camera, step_id=step, role=role, path=str(path)))
    return result


def normalize(observation_path, out, start_step=None, end_step=None):
    observation_path, out = Path(observation_path).resolve(), Path(out).resolve()
    if observation_path.parent.parent.name != 'observations':
        raise ValueError('Expected the public observations/NNNN/observation.json')
    root = observation_path.parents[2]
    try:
        out.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError('Write normalized snapshots outside the read-only rollout evidence')
    packet = read_json(observation_path)
    step = packet['step_id']
    if not isinstance(step, int) or step < 0:
        raise ValueError('Invalid current ACK')
    if packet.get('owner') == 'gpt' and packet.get('system0_proposal'):
        raise ValueError('Exclusive direct must not contain a System0 candidate')
    current_eef = measured_pose(packet['current_eef'])
    current_images = image_refs(packet['images'], root, step, 'current', observation_path.parent)
    experience = packet['episode_experience']
    manifest_path = require_local_file(experience['manifest_path'], root)
    manifest = read_json(manifest_path)
    if manifest.get('current_episode_only') is not True or manifest.get('outcome_labels_used') is not False:
        raise ValueError('Manifest is not an unlabeled same-episode experience record')
    # Historical manifests may have grown since the saved packet. Materialize a
    # causal copy instead of exposing the final manifest to a past-step actor.
    transitions = [x for x in manifest['transitions'] if x['after_step_id'] <= step]
    expected = 0
    for transition in transitions:
        before, after = transition['before_step_id'], transition['after_step_id']
        if before != expected or after != before + 1:
            raise ValueError('Missing or nonchronological executed ACK')
        if len(transition['executed_action']) != 14:
            raise ValueError('Actual action must be 14D')
        image_refs(transition['before_images'], root, before, 'historical_before')
        image_refs(transition['after_images'], root, after, 'historical_after')
        expected = after
    if expected != step:
        raise ValueError('Manifest does not cover the current observation')
    causal = {k: v for k, v in manifest.items() if k not in ('transitions', 'chunks')}
    causal['through_step_id'] = step
    causal['transitions'] = transitions
    causal['chunks'] = [x for x in manifest.get('chunks', []) if x['start_tick'] <= step]

    previous = packet.get('previous_result') or {}
    execution_start, execution_end = previous.get('start_tick', step), previous.get('end_tick', step)
    if not (0 <= execution_start <= execution_end <= step):
        raise ValueError('Previous execution interval is not causal')
    selected_start = execution_start if start_step is None else start_step
    selected_end = execution_end if end_step is None else end_step
    if not (0 <= selected_start <= selected_end <= step):
        raise ValueError('Requested history includes future or invalid steps')
    selected = [x for x in transitions
                if selected_start <= x['before_step_id'] and x['after_step_id'] <= selected_end]
    previous_records = [x for x in transitions
                        if execution_start <= x['before_step_id'] and x['after_step_id'] <= execution_end]
    feedback = packet.get('eef_control_feedback') or {}
    attempt = feedback.get('last_attempt') or feedback
    response = previous.get('response') or {}
    requested = response.get('target')
    last_execution = None
    if previous:
        status = attempt.get('execution_status') or attempt.get('execution') or {}
        last_execution = dict(
            source=previous.get('source'), source_detail=previous.get('source_detail'),
            start_step=execution_start, end_step=execution_end,
            requested_steps=response.get('steps', feedback.get('requested_steps')),
            executed_steps=previous.get('executed_steps'),
            simulation_duration_s=previous.get('simulation_duration_s'),
            before_eef=previous.get('before_eef'), requested_target=requested,
            gripper_command=response.get('gripper_commands'), measured_eef=current_eef,
            target_error=attempt.get('target_error'),
            execution_status={k: status[k] for k in
                              ('executed', 'status', 'tracking_ok', 'halt_at_measured_state') if k in status},
            actual_actions=[dict(before_step=x['before_step_id'], after_step=x['after_step_id'],
                                 source=x['source'], action_14=x['executed_action']) for x in previous_records])
        if previous_records:
            last_execution['before_images'] = image_refs(
                previous_records[0]['before_images'], root, execution_start, 'historical_before')
        # Explicit target-to-measurement relation, derived from own robot data.
        if requested:
            last_execution['requested_minus_measured_world_m'] = {
                arm: [a-b for a, b in zip(requested[arm]['position'], current_eef[arm]['position'])]
                for arm in ('left', 'right')}
    system05 = packet.get('system05') or {}
    packed = dict(
        schema='robot-public-input-v1',
        binding={k: packet[k] for k in
                 ('episode_id', 'request_id', 'step_id', 'owner', 'control_phase')},
        goal=dict(native_instruction=packet['instruction'],
                  system05={k: system05[k] for k in ('current_subtask', 'instance_id', 'semantic_version',
                       'committed_idx', 'approved_completed_subtasks', 'local_progress',
                       'global_progress', 'state_event') if k in system05}),
        current=dict(images=current_images, measured_eef=current_eef,
                     robot_state_14=packet['current_state'],
                     gripper_state_semantics='Opening command is not measured finger gap'),
        last_execution=last_execution,
        candidate=None,
        candidate_delivery='Current event tool only; absent in direct',
        history=dict(through_step_id=step, transition_count=len(transitions),
                     selected_start_step=selected_start, selected_end_step=selected_end,
                     selected_transition_count=len(selected)),
        control=dict(allowed_decisions=packet.get('allowed_decisions'),
                     remaining_steps=packet.get('remaining_steps'),
                     eef_execution_limit=packet.get('eef_execution_limit'),
                     frame='world', reference='native_eef', quaternion='wxyz', steps='native ACKs'))
    if len(packed['current']['robot_state_14']) != 14:
        raise ValueError('Robot state must be 14D')
    if not all(math.isfinite(x) for x in packed['current']['robot_state_14']):
        raise ValueError('Nonfinite measured robot state')
    out.parent.mkdir(parents=True, exist_ok=True)
    causal_path = out.with_name(out.stem + '.causal_history.json')
    write_json(causal_path, causal)
    selected_path = out.with_name(out.stem + '.selected_history.json')
    write_json(selected_path, dict(through_step_id=step, start_step=selected_start,
                                  end_step=selected_end, transitions=selected))
    packed['history']['causal_manifest_path'] = str(causal_path)
    packed['history']['selected_history_path'] = str(selected_path)
    write_json(out, packed)
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start-step', type=int)
    parser.add_argument('--end-step', type=int)
    args = parser.parse_args()
    packet = normalize(args.observation, args.out, args.start_step, args.end_step)
    print(json.dumps(dict(output=str(args.out), step=packet['binding']['step_id'],
                          history_through=packet['history']['through_step_id'],
                          actuation=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
