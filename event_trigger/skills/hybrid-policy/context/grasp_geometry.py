"""Own-robot reference arithmetic; no object estimate, grasp verdict or motion."""
import argparse
import json
import math
from pathlib import Path


def vector(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f'Expected {size} finite numbers')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError('Expected finite numbers')
    return list(value)


def rotation(quaternion_wxyz):
    q = vector(quaternion_wxyz, 4)
    norm = math.sqrt(sum(x*x for x in q))
    if abs(norm-1) > .001:
        raise ValueError('Expected a unit wxyz quaternion')
    w, x, y, z = [v/norm for v in q]
    return [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]


def rotate(quaternion_wxyz, point):
    point = vector(point, 3)
    return [sum(a*b for a, b in zip(row, point)) for row in rotation(quaternion_wxyz)]


def anchor_world(eef, anchor_native_eef_m):
    """World position of an explicitly selected own-tool point."""
    p = vector(eef['position'], 3)
    offset = rotate(eef['quaternion_wxyz'], anchor_native_eef_m)
    return [a+b for a, b in zip(p, offset)]


def native_target(anchor_world_m, quaternion_wxyz, anchor_native_eef_m):
    """Convert a selected tool-point target to the unchanged native EEF frame.

    The caller chooses the point and target from permitted evidence. This does
    not select a contact point on an object, test clearance, or bypass bounds.
    """
    point = vector(anchor_world_m, 3)
    offset = rotate(quaternion_wxyz, anchor_native_eef_m)
    return dict(position=[a-b for a, b in zip(point, offset)],
                quaternion_wxyz=vector(quaternion_wxyz, 4))


def reorient_about_anchor(eef, quaternion_wxyz, anchor_native_eef_m):
    return native_target(anchor_world(eef, anchor_native_eef_m),
                         quaternion_wxyz, anchor_native_eef_m)


def finger_reference(reference, measured_joints, arm, eef):
    """Measured distal flat patches, not all inner surfaces or object contact."""
    if arm not in ('left', 'right'):
        raise ValueError('Choose left or right')
    prefix = 'fl' if arm == 'left' else 'fr'
    bodies = {b['link']: b for b in reference['bodies']}
    patches = []
    for number in (7, 8):
        body = bodies[f'{prefix}_link{number}']
        travel = vector([measured_joints[f'{prefix}_joint{number}']], 1)[0]
        delta = travel-body['reference_joint_m']
        bounds = [[v+delta*axis for v, axis in zip(vector(corner, 3), body['opening_axis_native'])]
                  for corner in body['distal_flat_inner_bounds_native_m']]
        center = [(lo+hi)/2 for lo, hi in zip(*bounds)]
        patches.append(dict(link=body['link'], bounds_native_eef_m=bounds,
                            center_native_eef_m=center,
                            center_world_m=anchor_world(eef, center)))
    midpoint = [(a+b)/2 for a, b in zip(*(x['center_native_eef_m'] for x in patches))]
    return dict(arm=arm, patches=patches, midpoint_native_eef_m=midpoint,
                midpoint_world_m=anchor_world(eef, midpoint),
                closing_axis_world=rotate(eef['quaternion_wxyz'], [0, 1, 0]),
                meaning='Own distal flat patches only; other sloped inner surfaces remain usable. '
                        'No object contact, clearance, capture or retention is inferred.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--arm', choices=['left', 'right'], required=True)
    args = parser.parse_args()
    packet = json.loads(args.observation.read_text())
    packet = packet.get('input', packet)
    reference = json.loads(Path(__file__).with_name('robot_tool_reference.json').read_text())
    print(json.dumps(finger_reference(reference, packet['measured_finger_joints_m'][args.arm],
                                    args.arm, packet['current_eef'][args.arm])))


if __name__ == '__main__':
    main()
