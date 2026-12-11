"""Robot-only DLS, joint bounds, collision checks and synchronized execution."""

from __future__ import annotations

from copy import deepcopy
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

from ..robodojo.robodojo_server.action_edit_kinematics import pose, transform

VERSION = "guarded_dls_synchronized_topp_v5"


def target_gripper_opening(target):
    """Validate continuous opening commands and boolean target commands."""
    if "gripper_opening" not in target:
        if type(target.get("gripper_closed")) is not bool:
            raise ValueError("Explicit boolean gripper or continuous opening required")
        return float(not target["gripper_closed"])
    opening = target["gripper_opening"]
    if (
        isinstance(opening, (bool, np.bool_))
        or not isinstance(opening, (int, float, np.integer, np.floating))
        or not np.isfinite(opening)
        or not 0.0 <= opening <= 1.0
    ):
        raise ValueError("Gripper opening must be a finite number in [0,1]")
    # The boolean, when present, is only a threshold summary of this command.
    if "gripper_closed" in target and (
        type(target["gripper_closed"]) is not bool
        or target["gripper_closed"] != (opening < 0.5)
    ):
        raise ValueError("Gripper threshold summary conflicts with continuous opening")
    return float(opening)


def pose_errors(actual, goal):
    return (
        float(np.linalg.norm(goal[:3, 3] - actual[:3, 3])),
        float(Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).magnitude()),
    )


def bounded_target(
    fk, q, limits, root, target, collision_free=None, *, orientation_dominant_hold=None
):
    """Preserve DLS direction, backtrack and verify FK after applying bounds."""
    q, limits = np.asarray(q, float), np.asarray(limits, float)
    if (
        limits.shape != (len(q), 2)
        or not np.isfinite(limits).all()
        or np.any(q < limits[:, 0] - 1e-6)
        or np.any(q > limits[:, 1] + 1e-6)
    ):
        raise ValueError("Invalid measured joints or joint limits")
    now, goal = (
        root @ fk.matrix(q),
        transform(target["position"], target["quaternion_wxyz"]),
    )
    translation = goal[:3, 3] - now[:3, 3]
    rotation = Rotation.from_matrix(goal[:3, :3] @ now[:3, :3].T).as_rotvec()
    p0, r0 = pose_errors(now, goal)
    # A position-holding orientation target is generally coupled to a small TCP
    # translation by this 6-DoF arm.  Requiring the first-order DLS solution to
    # stay within 0.2 mm made useful wrist rotation impossible even in clear
    # space.  Permit a tightly bounded temporary drift only for this case.  The
    # collision, joint-limit, score-descent, TOPP and measured-tracking guards
    # still apply, and ordinary translation targets retain the strict bound.
    if orientation_dominant_hold is None:
        orientation_dominant_hold = p0 <= 0.0005 and r0 >= 0.01
    position_error_limit = 0.002 if orientation_dominant_hold else max(p0, 0.0002)
    diagnostic = dict(
        method=VERSION,
        target_position_error_m=p0,
        target_rotation_error_rad=r0,
        physical_tracking_verified=False,
        orientation_dominant_hold=orientation_dominant_hold,
        allowed_predicted_position_error_m=position_error_limit,
    )
    if p0 <= 0.0002 and r0 <= 0.002:
        return q.astype(np.float32), dict(
            diagnostic,
            accepted=True,
            status="hold",
            proposed_joint_delta=np.zeros_like(q).tolist(),
            predicted_position_error_m=p0,
            predicted_rotation_error_rad=r0,
        )
    bound = lambda value, cap: value * min(1.0, cap / max(np.linalg.norm(value), 1e-12))
    error = np.r_[bound(translation, 0.02), bound(rotation, 0.1)]
    jacobian = np.empty((6, len(q)))
    for index in range(len(q)):
        shifted = q.copy()
        shifted[index] += 1e-5
        nxt = root @ fk.matrix(shifted)
        jacobian[:3, index] = (nxt[:3, 3] - now[:3, 3]) / 1e-5
        jacobian[3:, index] = (
            Rotation.from_matrix(nxt[:3, :3] @ now[:3, :3].T).as_rotvec() / 1e-5
        )
    delta = jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + 0.05**2 * np.eye(6), error
    )
    singular = np.linalg.svd(jacobian, compute_uv=False)
    scale = min(1.0, 0.05 / max(np.max(np.abs(delta)), 1e-12))
    for index, value in enumerate(delta):
        if value > 0:
            scale = min(scale, max(0.0, (limits[index, 1] - q[index]) / value))
        elif value < 0:
            scale = min(scale, max(0.0, (limits[index, 0] - q[index]) / value))
    score0 = (p0 / 0.02) ** 2 + (r0 / 0.1) ** 2
    initial_scale = float(scale)
    collision_rejections = 0
    pose_descent_rejections = 0
    for attempt in range(12):
        candidate = (q + scale * delta).astype(np.float32)
        if np.max(np.abs(candidate - q)) < 1e-4:
            break
        p1, r1 = pose_errors(root @ fk.matrix(candidate), goal)
        score1 = (p1 / 0.02) ** 2 + (r1 / 0.1) ** 2
        # Once close to either component, keep it within tolerance while
        # reducing the other. Large pose errors must not grow further.
        improves = (
            p1 <= position_error_limit + 1e-7
            and r1 <= max(r0, 0.003) + 1e-7
            and score1 < score0 - 1e-8
        )
        if improves:
            safe = collision_free is None or collision_free(candidate)
            if safe:
                return candidate, dict(
                    diagnostic,
                    accepted=True,
                    status="descent",
                    bounded_task_delta=error.tolist(),
                    raw_joint_delta=delta.tolist(),
                    proposed_joint_delta=(candidate - q).tolist(),
                    uniform_scale=float(scale),
                    initial_uniform_scale=initial_scale,
                    backtrack_scale=float(scale / max(initial_scale, 1e-12)),
                    backtracks=attempt,
                    sigma_min=float(singular[-1]),
                    collision_rejections=collision_rejections,
                    pose_descent_rejections=pose_descent_rejections,
                    predicted_position_error_m=p1,
                    predicted_rotation_error_rad=r1,
                )
            collision_rejections += 1
        else:
            pose_descent_rejections += 1
        scale *= 0.5
    return q.astype(np.float32), dict(
        diagnostic,
        accepted=False,
        status="self_collision_or_ik_stall" if collision_rejections else "ik_stall",
        sigma_min=float(singular[-1]),
        collision_rejections=collision_rejections,
        pose_descent_rejections=pose_descent_rejections,
        initial_uniform_scale=initial_scale,
        uniform_scale=float(scale),
        backtrack_scale=float(scale / max(initial_scale, 1e-12)),
        backtracks=collision_rejections + pose_descent_rejections,
        proposed_joint_delta=np.zeros_like(q).tolist(),
        predicted_position_error_m=p0,
        predicted_rotation_error_rad=r0,
    )


class RobotCollisionChecker:
    """Use the robot's cooked physics shapes, not a different mesh model.

    Only robot collision shapes are read. FK and FCL queries do not modify the
    live articulation or step any hypothetical scene.
    """

    def __init__(self, robot):
        from mplib import Pose
        from mplib.pymp.collision_detection import fcl

        self.Pose, self.fcl = Pose, fcl
        entity = robot.left_entity
        self.joint_names = [joint.get_name() for joint in entity.get_active_joints()]
        self.base = entity.get_links()[0].get_name()
        edges = {}
        for joint in ET.parse(robot.left_urdf_path).getroot().findall("joint"):
            origin = joint.find("origin")
            xyz = (
                np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            rpy = (
                np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            value = np.eye(4)
            value[:3, :3], value[:3, 3] = (
                Rotation.from_euler("xyz", rpy).as_matrix(),
                xyz,
            )
            axis = joint.find("axis")
            axis = (
                np.fromstring(axis.get("xyz"), sep=" ")
                if axis is not None
                else np.array([1.0, 0.0, 0.0])
            )
            edges.setdefault(joint.find("parent").get("link"), []).append(
                (
                    joint.find("child").get("link"),
                    joint.get("name"),
                    joint.get("type"),
                    value,
                    axis,
                )
            )
        self.edges = []
        pending = [self.base]
        while pending:
            parent = pending.pop(0)
            for child, name, kind, origin, axis in edges.get(parent, []):
                self.edges.append((parent, child, name, kind, origin, axis))
                pending.append(child)
        disabled = {tuple(sorted((parent, child))) for parent, child, *_ in self.edges}
        if robot.left_srdf_path:
            disabled.update(
                tuple(sorted((entry.get("link1"), entry.get("link2"))))
                for entry in ET.parse(robot.left_srdf_path)
                .getroot()
                .findall("disable_collisions")
            )
        self.moving_links = set()
        for arm in ("left", "right"):
            joints = [
                *getattr(robot, f"{arm}_arm_joints"),
                *(item[0] for item in getattr(robot, f"{arm}_gripper")),
            ]
            self.moving_links.update(joint.child_link.get_name() for joint in joints)
            self.moving_links.add(getattr(robot, f"{arm}_camera").get_name())
        self.shapes = []
        for link in entity.get_links():
            for shape in link.get_collision_shapes():
                local = shape.get_local_pose()
                offset = transform(local.p, local.q)
                kind = type(shape).__name__
                if kind.endswith("Box"):
                    half = np.asarray(shape.get_half_size(), float)
                    geom, center = fcl.Box(*(half * 2)), np.zeros(3)
                elif kind.endswith("ConvexMesh"):
                    vertices = np.asarray(shape.get_vertices(), float) * np.asarray(
                        shape.get_scale(), float
                    )
                    triangles = np.asarray(shape.get_triangles(), np.int32)
                    geom = fcl.Convex(vertices, triangles)
                    low, high = vertices.min(axis=0), vertices.max(axis=0)
                    center, half = (low + high) / 2, (high - low) / 2
                elif kind.endswith("Sphere"):
                    radius = shape.get_radius()
                    geom, center, half = (
                        fcl.Sphere(radius),
                        np.zeros(3),
                        np.full(3, radius),
                    )
                elif kind.endswith(("Capsule", "Cylinder")):
                    radius, length = shape.get_radius(), shape.get_half_length()
                    geom = (
                        fcl.Capsule(radius, 2 * length)
                        if kind.endswith("Capsule")
                        else fcl.Cylinder(radius, 2 * length)
                    )
                    # PhysX axial primitives lie along X; FCL's lie along Z.
                    rotation = np.eye(4)
                    rotation[:3, :3] = Rotation.from_euler("y", np.pi / 2).as_matrix()
                    offset = offset @ rotation
                    center = np.zeros(3)
                    half = np.array(
                        [
                            radius,
                            radius,
                            length + (radius if kind.endswith("Capsule") else 0.0),
                        ]
                    )
                else:
                    raise ValueError(f"Unsupported robot collision shape: {kind}")
                self.shapes.append(
                    dict(
                        link=link.get_name(),
                        offset=offset,
                        object=fcl.CollisionObject(geom),
                        center=center,
                        half=half,
                        groups=shape.collision_groups,
                    )
                )

        def can_collide(first, second):
            a, b = first["groups"], second["groups"]
            return bool(
                ((a[0] & b[1]) or (a[1] & b[0]))
                and not ((a[2] & b[2]) and ((a[3] & 0xFFFF) == (b[3] & 0xFFFF)))
            )

        self.candidates = [
            (i, j)
            for i, first in enumerate(self.shapes)
            for j, second in enumerate(self.shapes[:i])
            if first["link"] != second["link"]
            and can_collide(first, second)
            and (
                first["link"] in self.moving_links
                or second["link"] in self.moving_links
            )
            and tuple(sorted((first["link"], second["link"]))) not in disabled
        ]
        self.margin = 0.002  # conservative clearance, robot geometry only
        self.contact_request = fcl.CollisionRequest(16, True)

    def fk(self, q):
        values = dict(zip(self.joint_names, q))
        poses = {self.base: np.eye(4)}
        for parent, child, name, kind, origin, axis in self.edges:
            motion = np.eye(4)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis * values[name]).as_matrix()
            elif kind == "prismatic":
                motion[:3, 3] = axis * values[name]
            elif kind != "fixed":
                raise ValueError(f"Unsupported robot joint: {kind}")
            poses[child] = poses[parent] @ origin @ motion
        return poses

    def proximities(self, q):
        """Return only pairs inside the guard margin with signed clearance.

        Positive values are separated distances and negative values are FCL
        penetration depths.  A continuous value lets the controller leave an
        already flagged posture without disabling collision checks.
        """
        poses = self.fk(q)
        boxes = []
        for shape in self.shapes:
            value = poses[shape["link"]] @ shape["offset"]
            shape["object"].set_pose(self.Pose(value))
            center = value[:3, :3] @ shape["center"] + value[:3, 3]
            half = np.abs(value[:3, :3]) @ shape["half"]
            boxes.append((center - half, center + half))
        values = {}
        for i, j in self.candidates:
            low1, high1 = boxes[i]
            low2, high2 = boxes[j]
            separation = np.maximum(0.0, np.maximum(low1 - high2, low2 - high1))
            if np.linalg.norm(separation) > self.margin:
                continue
            first, second = self.shapes[i], self.shapes[j]
            collision = self.fcl.collide(
                first["object"], second["object"], self.contact_request
            )
            pair = tuple(sorted((first["link"], second["link"])))
            if collision.is_collision():
                depths = [
                    float(collision.get_contact(k).penetration_depth)
                    for k in range(collision.num_contacts())
                ]
                depths = [
                    value for value in depths if np.isfinite(value) and value >= 0.0
                ]
                if depths:
                    clearance = -max(depths)
                else:
                    overlap = np.minimum(high1, high2) - np.maximum(low1, low2)
                    positive = overlap[overlap > 0.0]
                    clearance = -max(
                        1e-6, float(np.min(positive)) if len(positive) else 1e-6
                    )
            else:
                clearance = float(
                    self.fcl.distance(first["object"], second["object"]).min_distance
                )
                if clearance > self.margin:
                    continue
            values[pair] = min(clearance, values.get(pair, np.inf))
        return values

    def pairs(self, q):
        return sorted(self.proximities(q))


class GuardedController:
    def __init__(self, robot, fks, ids, root, offsets):
        if robot.left_entity is not robot.right_entity:
            raise ValueError("This controller requires the combined dual-arm robot")
        self.robot, self.entity = robot, robot.left_entity
        self.fks, self.ids, self.root, self.offsets = fks, ids, root, offsets
        self.collisions = RobotCollisionChecker(robot)
        self.last_status = None
        self.last_proposal = None
        self._request_orientation_hold = None

    def begin_eef_request(self, targets):
        """Classify the measured request once, before its first real ACK.

        Reclassifying after each ACK used to remove the 2mm orientation drift
        allowance as soon as drift crossed 0.5mm. Retain the request's type;
        the absolute drift cap, score, joint and collision checks still apply.
        """
        before = self.entity.get_qpos().astype(float)
        holds = {}
        for arm in ("left", "right"):
            target = targets[arm]
            goal = transform(
                target["position"], target["quaternion_wxyz"]
            ) @ np.linalg.inv(self.offsets[arm])
            actual = self.root @ self.fks[arm].matrix(before[self.ids[arm]])
            p, r = pose_errors(actual, goal)
            holds[arm] = p <= 0.0005 and r >= 0.01
        self._request_orientation_hold = holds

    def end_eef_request(self):
        self._request_orientation_hold = None

    def _orientation_hold(self, arm):
        holds = getattr(self, "_request_orientation_hold", None)
        return holds[arm] if holds is not None else None

    def trajectory_free(self, samples):
        """Check one synchronized dual-arm trajectory as a single escape.

        When the measured start is already inside the conservative collision
        margin, improvement must be evaluated across the combined motion.  A
        per-arm or per-timestep reset can reject every safe escape even though
        the complete synchronized path monotonically separates the same pair.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or len(samples) == 0:
            raise ValueError("Expected a nonempty [time, joint] trajectory")
        baseline = self.collisions.proximities(samples[0])
        active = set(baseline)
        previous = dict(baseline)
        improved = False
        self.last_collision_escape = None
        denominator = max(1, len(samples) - 1)
        for index, sample in enumerate(samples):
            fraction = float(index / denominator)
            scores = self.collisions.proximities(sample)
            pairs = set(scores)
            if not active:
                if pairs:
                    self.last_collision_pairs = sorted(pairs)
                    return False
                continue
            new_pairs = pairs - active
            if new_pairs:
                self.last_collision_pairs = sorted(new_pairs)
                self.last_collision_escape = dict(
                    status="rejected_new_pair",
                    starting_pairs=sorted(active),
                    new_pairs=sorted(new_pairs),
                    fraction=float(fraction),
                )
                return False
            for pair in active:
                # proximities omits pairs beyond the conservative margin.
                # Clearing that margin is improvement even when the censored
                # score (margin + 1um) differs from the start by less than the
                # 10um noise tolerance. Otherwise a near-boundary posture
                # rejects every valid escape as "no improvement".
                if pair not in scores:
                    improved = True
                score = float(scores.get(pair, self.collisions.margin + 1e-6))
                prior = float(previous.get(pair, baseline[pair]))
                if score < prior - 1e-5:
                    self.last_collision_pairs = [pair]
                    self.last_collision_escape = dict(
                        status="rejected_worsening",
                        pair=list(pair),
                        starting_clearance_m=float(baseline[pair]),
                        previous_clearance_m=prior,
                        candidate_clearance_m=score,
                        fraction=float(fraction),
                    )
                    return False
                if score > float(baseline[pair]) + 1e-5:
                    improved = True
                previous[pair] = score
        if active and not improved:
            self.last_collision_pairs = sorted(active)
            self.last_collision_escape = dict(
                status="rejected_no_improvement",
                starting_clearance_m={
                    "|".join(pair): float(value) for pair, value in baseline.items()
                },
                ending_clearance_m={
                    "|".join(pair): float(previous[pair]) for pair in active
                },
            )
            return False
        if active:
            self.last_collision_escape = dict(
                status="accepted_monotonic_escape",
                starting_clearance_m={
                    "|".join(pair): float(value) for pair, value in baseline.items()
                },
                ending_clearance_m={
                    "|".join(pair): float(previous[pair]) for pair in active
                },
                cleared_pairs=[
                    list(pair)
                    for pair in active
                    if pair not in self.collisions.proximities(samples[-1])
                ],
            )
        return True

    def path_free(self, before, after):
        n = max(1, int(np.ceil(np.max(np.abs(after - before)) / 0.005)))
        samples = [
            before + fraction * (after - before)
            for fraction in np.linspace(0.0, 1.0, n + 1)
        ]
        return self.trajectory_free(samples)

    def _independent_targets(self, before, targets):
        """Solve each EEF target without prematurely freezing the other arm."""
        combined = before.copy()
        diagnostics = {}
        limits = self.entity.get_qlimits()
        for arm in ("left", "right"):
            target = targets[arm]
            goal = transform(
                target["position"], target["quaternion_wxyz"]
            ) @ np.linalg.inv(self.offsets[arm])
            joints, diagnostic = bounded_target(
                self.fks[arm],
                before[self.ids[arm]],
                limits[self.ids[arm]],
                self.root,
                pose(goal),
                None,
                orientation_dominant_hold=self._orientation_hold(arm),
            )
            combined[self.ids[arm]] = joints
            diagnostics[arm] = diagnostic
        return combined, diagnostics

    def propose(self, targets):
        openings = {
            arm: target_gripper_opening(targets[arm]) for arm in ("left", "right")
        }
        before = self.entity.get_qpos().astype(float)
        combined = before.copy()
        action, diagnostics = [], {}
        self.last_collision_pairs = []
        self.last_collision_escape = None
        for arm in ("left", "right"):
            target = targets[arm]
            goal = transform(
                target["position"], target["quaternion_wxyz"]
            ) @ np.linalg.inv(self.offsets[arm])

            def free(candidate):
                after = combined.copy()
                after[self.ids[arm]] = candidate
                return self.path_free(combined, after)

            joints, diagnostic = bounded_target(
                self.fks[arm],
                before[self.ids[arm]],
                self.entity.get_qlimits()[self.ids[arm]],
                self.root,
                pose(goal),
                free,
                orientation_dominant_hold=self._orientation_hold(arm),
            )
            combined[self.ids[arm]] = joints
            diagnostics[arm] = diagnostic
        accepted = all(value["accepted"] for value in diagnostics.values())
        collision_strategy = "sequential_per_arm"
        # In an already flagged posture, a valid escape can require both arms
        # to move together.  The sequential solver evaluates the first arm
        # while the second is frozen and can therefore deadlock.  Fall back to
        # independent IK followed by one combined, synchronized path check.
        if not accepted and self.collisions.proximities(before):
            candidate, candidate_diagnostics = self._independent_targets(
                before, targets
            )
            candidate_accepted = all(
                value["accepted"] for value in candidate_diagnostics.values()
            )
            if candidate_accepted and self.path_free(before, candidate):
                combined = candidate
                diagnostics = {
                    arm: dict(value, collision_strategy="synchronized_dual_arm_escape")
                    for arm, value in candidate_diagnostics.items()
                }
                accepted = True
                collision_strategy = "synchronized_dual_arm_escape"
        action = []
        for arm in ("left", "right"):
            action.extend([*combined[self.ids[arm]].tolist(), openings[arm]])
        status = dict(
            version=VERSION,
            accepted=accepted,
            status="ready" if accepted else "rejected_ik",
            collision_strategy=collision_strategy,
            robot_self_collision_pairs=self.last_collision_pairs,
            collision_escape=self.last_collision_escape,
        )
        self.last_status = status
        # Execution overwrites last_status and collision caches. Retain the
        # robot-only IK attempt independently, including rejected candidates.
        # This is feedback, not a change to the generated action or guards.
        self.last_proposal = deepcopy(
            dict(
                targets=targets,
                diagnostics=diagnostics,
                controller_status=status,
                action=action,
            )
        )
        return dict(
            action=action,
            diagnostics=diagnostics,
            physical_steps=0,
            accepted=accepted,
            controller_status=status,
        )

    def halt(self):
        for arm in ("left", "right"):
            self.robot.set_arm_joints(
                self.entity.get_qpos()[self.ids[arm]], np.zeros(6), arm
            )
            for joint, _, _ in getattr(self.robot, f"{arm}_gripper"):
                joint.set_drive_velocity_target(0.0)

    def tracking(self, action):
        result = {}
        for index, arm in enumerate(("left", "right")):
            actual = self.entity.get_qpos()[self.ids[arm]].astype(float)
            command = np.asarray(action[index * 7 : index * 7 + 6])
            predicted = self.root @ self.fks[arm].matrix(command) @ self.offsets[arm]
            value = getattr(self.robot, f"get_{arm}_ee_pose")()
            p, r = pose_errors(transform(value[:3], value[3:]), predicted)
            error = float(np.max(np.abs(command - actual)))
            speed = float(np.max(np.abs(self.entity.get_qvel()[self.ids[arm]])))
            result[arm] = dict(
                joint_error_max_rad=error,
                eef_position_error_m=p,
                eef_rotation_error_rad=r,
                joint_velocity_max_rad_s=speed,
                passed=bool(
                    error <= 0.02 and p <= 0.004 and r <= 0.025 and speed <= 0.05
                ),
            )
        return result

    def loading_endpoint_reached(self):
        endpoint = getattr(self, "_loading_endpoint", None) or {}
        return all(
            float(
                np.linalg.norm(
                    np.asarray(getattr(self.robot, f"get_{arm}_ee_pose")()[:3])
                    - item["position"]
                )
            )
            <= item["tolerance_m"]
            for arm, item in endpoint.items()
        )

    def execute(self, task, action):
        """Measured TOPP starts, synchronized timestamps, explicit tracking ACK."""
        action = np.asarray(action, float)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Expected one finite 14D action")
        if task.eval_success or task.take_action_cnt >= task.step_lim:
            raise RuntimeError("Cannot execute after native episode end")
        before = self.entity.get_qpos().astype(float)
        dt = task.scene.get_timestep()
        plans = {}
        try:
            for index, arm in enumerate(("left", "right")):
                q0, q1 = before[self.ids[arm]], action[index * 7 : index * 7 + 6]
                if np.max(np.abs(q1 - q0)) > 0.050002:
                    raise ValueError("Joint update exceeds 0.05 rad")
                limits = self.entity.get_qlimits()[self.ids[arm]]
                if np.any(q1 < limits[:, 0] - 1e-6) or np.any(q1 > limits[:, 1] + 1e-6):
                    raise ValueError("Joint target outside limits")
                if not 0 <= action[index * 7 + 6] <= 1:
                    raise ValueError("Gripper command outside [0, 1]")
                if np.max(np.abs(q1 - q0)) < 1e-6:
                    plans[arm] = (
                        np.array([0.0, 0.2]),
                        np.stack([q0, q1]),
                        np.zeros((2, 6)),
                        0.2,
                    )
                else:
                    ts, ps, vs, _, duration = getattr(
                        self.robot, f"{arm}_mplib_planner"
                    ).TOPP(np.stack([q0, q1]), dt, verbose=False)
                    if (
                        len(ts) < 2
                        or duration <= 0
                        or not np.isfinite(np.r_[ps.ravel(), vs.ravel(), ts]).all()
                    ):
                        raise ValueError("Invalid native TOPP output")
                    plans[arm] = (ts, ps, vs, duration)
            duration = max(0.2, *(plan[3] for plan in plans.values()))
            duration = np.ceil(duration / dt) * dt
            timeline = np.arange(int(round(duration / dt)) + 1) * dt
            positions, velocities = {}, {}
            for arm, (ts, ps, vs, native_duration) in plans.items():
                scale = native_duration / duration
                positions[arm] = np.stack(
                    [np.interp(timeline * scale, ts, ps[:, j]) for j in range(6)],
                    axis=1,
                )
                velocities[arm] = np.stack(
                    [
                        np.interp(timeline * scale, ts, vs[:, j]) * scale
                        for j in range(6)
                    ],
                    axis=1,
                )
                positions[arm][0] = before[self.ids[arm]]
                velocities[arm][[0, -1]] = 0.0
            # Check the actual synchronized path, including its start. Both
            # arms can have different progress along their individual paths.
            synchronized = []
            for step in range(len(timeline)):
                current = before.copy()
                for arm in ("left", "right"):
                    current[self.ids[arm]] = positions[arm][step]
                synchronized.append(current)
            if not self.trajectory_free(synchronized):
                self.last_status = dict(
                    version=VERSION,
                    executed=False,
                    tracking_ok=False,
                    status="rejected_self_collision",
                    robot_self_collision_pairs=self.last_collision_pairs,
                    collision_escape=self.last_collision_escape,
                )
                return self.last_status
        except Exception as error:
            self.last_status = dict(
                version=VERSION,
                executed=False,
                tracking_ok=False,
                status="planning_failed",
                error=f"{type(error).__name__}: {error}",
            )
            return self.last_status
        grippers = {
            arm: getattr(self.robot, f"get_{arm}_gripper_val")()
            for arm in ("left", "right")
        }
        task.take_action_cnt += 1
        status = "executed"

        def physics_step():
            task.scene.step()
            task._update_render()
            if task.check_success():
                task.eval_success = True

        for step in range(1, len(timeline)):
            for index, arm in enumerate(("left", "right")):
                self.robot.set_arm_joints(
                    positions[arm][step], velocities[arm][step], arm
                )
                grip = (
                    grippers[arm]
                    + (action[index * 7 + 6] - grippers[arm])
                    * timeline[step]
                    / duration
                )
                self.robot.set_gripper(grip, arm)
            physics_step()
            if task.eval_success:
                status = "native_success"
                break
            if any(
                np.max(
                    np.abs(self.entity.get_qpos()[self.ids[arm]] - positions[arm][step])
                )
                > 0.08
                for arm in ("left", "right")
            ):
                status = "tracking_failed"
                self.halt()
                break
        if status == "executed":
            for index, arm in enumerate(("left", "right")):
                self.robot.set_arm_joints(
                    action[index * 7 : index * 7 + 6], np.zeros(6), arm
                )
            for step in range(int(np.ceil(0.25 / dt))):
                # Refresh passive forces while holding both arm goals.
                self.robot._entity_qf(self.entity)
                physics_step()
                if task.eval_success:
                    status = "native_success"
                    break
                if (
                    step >= 9
                    and all(value["passed"] for value in self.tracking(action).values())
                    and self.loading_endpoint_reached()
                ):
                    break
        tracking = self.tracking(action)
        ok = all(value["passed"] for value in tracking.values())
        if status == "executed" and not ok:
            status = "tracking_failed"
            self.halt()
        self.last_status = dict(
            version=VERSION,
            executed=True,
            status=status,
            tracking_ok=ok,
            physical_tracking_verified=ok,
            arms=tracking,
            interpolation_start="measured_qpos",
            synchronized_duration_s=float(duration),
            halt_at_measured_state=status == "tracking_failed",
            loading_endpoint_reached=self.loading_endpoint_reached()
            if getattr(self, "_loading_endpoint", None)
            else None,
        )
        return self.last_status
