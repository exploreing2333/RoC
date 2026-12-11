"""Press attempt continuity from actual ACKs, independent of task/object state."""

from copy import deepcopy
import unittest

from event_trigger.engine.press_cycles import observe, finish_segment, stroke, validate, review
from event_trigger.engine.press_evidence import compact_stroke
from event_trigger.interaction_intent import press_action_schema
from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape
from event_trigger.policy_agent.robodojo.io import InputError


def pose(z):
    return dict(position=[0.0, 0.0, z], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])


def rows(z):
    return [
        dict(
            before_step_id=i,
            after_step_id=i + 1,
            before_eef={"left": pose(a), "right": pose(0.4)},
            after_eef={"left": pose(b), "right": pose(0.4)},
            before_images=[],
            after_images=[],
        )
        for i, (a, b) in enumerate(zip(z, z[1:]))
    ]


def packet(z=0.5, right=0.4):
    return dict(
        owner="system0",
        current_eef={"left": pose(z), "right": pose(right)},
        mixed_control=dict(goals={"left": "press", "right": "release"}),
        system0_proposal=dict(
            eef_trajectory=[
                {"left": pose(z - 0.005), "right": pose(right - 0.02)},
                {"left": pose(z - 0.01), "right": pose(right - 0.04)},
            ]
        ),
    )


def response(mode="approve", phase=None, status="uncertain"):
    r = dict(
        mode=mode,
        steps=2,
        press_actions=phase,
        assessment=dict(execution_status=status),
    )
    if mode == "edit":
        r["edit"] = {a: dict(delta_position=[0, 0, 0]) for a in ("left", "right")}
    elif mode == "eef":
        r["target"] = {"left": pose(0.49), "right": pose(0.36)}
    return r


class PressCyclesTests(unittest.TestCase):
    def loaded(self, z=(0.5, 0.49, 0.485)):
        history = rows(z)
        cycles, context = {}, dict(actions={"left": "load"})
        for row in history:
            observe(cycles, context, row)
        finish_segment(cycles, history, len(history))
        return cycles, history

    def unloaded(self):
        cycles, history = self.loaded((0.5, 0.49, 0.485, 0.488, 0.51))
        self.assertEqual(cycles["left"]["end"], 3)
        return cycles, history

    def test_preparation_and_zero_ack_intent_create_no_attempt(self):
        cycles = {}
        ctx = dict(actions=validate(cycles, packet(), response(phase={"left": "load"})))
        self.assertEqual(cycles, {})
        for row in rows([0.5, 0.49, 0.493, 0.48]):
            observe(cycles, dict(actions={}), row)
        self.assertEqual(cycles, {})
        observe(cycles, ctx, rows([0.5, 0.49])[0])
        self.assertEqual(cycles["left"]["start"], 0)
        self.assertNotIn("success", cycles["left"])

    def test_intraprefix_preparation_jitter_does_not_freeze_the_final_loaded_point(
        self,
    ):
        cycles, history = self.loaded((0.5, 0.49, 0.493, 0.48, 0.477))
        self.assertIsNone(cycles["left"]["end"])
        self.assertEqual(cycles["left"]["low"], 4)
        self.assertEqual(compact_stroke(stroke(history, 4, cycles))["acks"], [2, 4, 4])

    def test_load_without_actual_descent_cannot_create_unloaded_attempt(self):
        cycles, _ = self.loaded((0.5, 0.51, 0.52))
        self.assertIsNone(cycles["left"]["end"])

    def test_explicit_unload_freezes_first_revealing_ack_even_if_prefix_later_descends(
        self,
    ):
        cycles, history = self.loaded()
        more = rows([0.5, 0.49, 0.485, 0.489, 0.48])[2:]
        for row in more:
            observe(cycles, dict(actions={"left": "unload"}), row)
            history.append(row)
        finish_segment(cycles, history, 4)
        self.assertEqual((cycles["left"]["low"], cycles["left"]["end"]), (2, 3))

    def test_unload_preparation_cannot_replace_the_loaded_evidence_with_a_later_rest_pose(
        self,
    ):
        cycles, history = self.loaded()
        more = rows([0.5, 0.49, 0.485, 0.484, 0.489])[2:]
        for row in more:
            observe(cycles, dict(actions={"left": "unload"}), row)
            history.append(row)
        self.assertEqual((cycles["left"]["low"], cycles["left"]["end"]), (2, 4))
        self.assertEqual(compact_stroke(stroke(history, 4, cycles))["acks"], [0, 2, 4])

    def test_revealing_endpoint_includes_full_unload_not_just_first_small_rise(self):
        cycles, history = self.loaded()
        ctx = dict(actions={"left": "unload"})
        more = rows([0.5, 0.49, 0.485, 0.488, 0.492, 0.50, 0.55])[2:]
        for row in more[:3]:
            observe(cycles, ctx, row)
            history.append(row)
        self.assertEqual((cycles["left"]["end"], cycles["left"]["after"]), (3, 5))
        expected = compact_stroke(stroke(history, 5, cycles))
        observe(cycles, dict(actions={"left": "inspect"}), more[-1])
        history.append(more[-1])
        self.assertEqual(compact_stroke(stroke(history, 6, cycles)), expected)

    def test_substantial_loading_is_not_mislabeled_unloading(self):
        cycles, _ = self.loaded()
        with self.assertRaisesRegex(ValueError, "remaining downstroke"):
            validate(cycles, packet(0.485), response(phase={"left": "unload"}))

    def test_landmarks_survive_alignment_and_deeper_navigation_without_new_attempt(
        self,
    ):
        cycles, history = self.unloaded()
        expected = compact_stroke(stroke(history, 4, cycles))
        for row in rows([0.5, 0.49, 0.485, 0.488, 0.51, 0.50, 0.30, 0.31])[4:]:
            observe(cycles, dict(actions={"left": "inspect"}), row)
            history.append(row)
            finish_segment(cycles, history, row["after_step_id"])
            self.assertEqual(
                compact_stroke(stroke(history, row["after_step_id"], cycles)), expected
            )
        self.assertEqual(expected["reference"], "reviewed_load")

    def test_unresolved_attempt_rejects_new_downward_approve_edit_and_eef_without_mutation(
        self,
    ):
        cycles, _ = self.unloaded()
        saved = deepcopy(cycles)
        for mode in ("approve", "edit", "eef"):
            for phase in (
                None,
                {"left": "inspect"},
                {"left": "load"},
                {"right": "load"},
            ):
                with (
                    self.subTest(mode=mode, phase=phase),
                    self.assertRaises(ValueError),
                ):
                    validate(cycles, packet(), response(mode, phase))
                self.assertEqual(cycles, saved)

    def test_guard_checks_exact_selected_prefix_and_edit_interpolation(self):
        cycles, _ = self.unloaded()
        p = packet()
        p["system0_proposal"]["eef_trajectory"][0]["left"] = pose(0.5)
        r = response()
        r["steps"] = 1
        validate(cycles, p, r)  # the rejected suffix is not executed
        r["steps"] = 2
        with self.assertRaises(ValueError):
            validate(cycles, p, r)
        r = response("edit")
        r["edit"]["left"]["delta_position"][2] = 0.012
        validate(cycles, p, r)  # exact edited prefix rises
        r["edit"]["left"]["delta_position"][2] = -0.01
        with self.assertRaises(ValueError):
            validate(cycles, p, r)

    def test_unload_prefix_cannot_include_repress_in_its_suffix(self):
        cycles, _ = self.loaded()
        p = packet(0.485)
        p["system0_proposal"]["eef_trajectory"][0]["left"] = pose(0.50)
        p["system0_proposal"]["eef_trajectory"][1]["left"] = pose(0.49)
        r = response(phase={"left": "unload"})
        with self.assertRaises(ValueError):
            validate(cycles, p, r)
        r["steps"] = 1
        validate(cycles, p, r)

    def test_same_stroke_loading_correction_and_independent_release_stay_available(
        self,
    ):
        cycles, _ = self.loaded()
        validate(cycles, packet(), response("eef", {"left": "load"}))
        cycles, _ = self.unloaded()
        p = packet()
        for row in p["system0_proposal"]["eef_trajectory"]:
            row["left"] = pose(0.501)
        validate(cycles, p, response(phase={"left": "inspect"}))
        self.assertLess(
            p["system0_proposal"]["eef_trajectory"][-1]["right"]["position"][2], 0.4
        )

    def test_failed_retry_requires_actual_unload_and_explicit_failure_then_commits_on_ack(
        self,
    ):
        cycles, history = self.unloaded()
        for status in ("uncertain", "progressing", "recovered"):
            with (
                self.subTest(status=status),
                self.assertRaisesRegex(ValueError, "evidenced failed"),
            ):
                validate(
                    cycles,
                    packet(),
                    response(phase={"left": "retry_failed"}, status=status),
                )
        r = response(phase={"left": "retry_failed"}, status="failed")
        for unready in ({}, self.loaded()[0]):
            with self.assertRaises(ValueError):
                validate(unready, packet(), r)
        actions = validate(cycles, packet(), r)
        saved = deepcopy(cycles)
        ctx = dict(actions=actions)
        self.assertEqual(cycles, saved)
        row = rows([0.5, 0.49, 0.485, 0.488, 0.51, 0.50])[-1]
        observe(cycles, ctx, row)
        self.assertEqual(
            (cycles["left"]["start"], cycles["left"]["low"], cycles["left"]["end"]),
            (4, 5, None),
        )

    def test_direct_same_attempt_uses_its_existing_reason_contract(self):
        cycles, _ = self.unloaded()
        p = packet()
        p["owner"] = "gpt"
        p.pop("system0_proposal")
        with self.assertRaises(ValueError):
            validate(cycles, p, response("eef", {"left": "inspect"}))
        validate(cycles, p, response("eef", {"left": "retry_failed"}))

    def test_strict_schema_has_no_load_choice_after_unload(self):
        cycles, _ = self.unloaded()
        schema = press_action_schema(review(cycles))
        for value in (None, {"left": "inspect"}, {"right": "retry_failed"}):
            validate_shape(value, schema)
        for value in ({}, {"left": "load"}, {"left": "bad"}):
            with self.assertRaises(InputError):
                validate_shape(value, schema)

    def test_two_arm_attempts_have_independent_retry_and_loading_states(self):
        cycles, _ = self.unloaded()
        cycles["right"] = dict(start=1, low=2, low_z=0.4, end=None)
        right = deepcopy(cycles["right"])
        schema = press_action_schema(review(cycles))
        actions = {"left": "retry_failed", "right": "load"}
        validate_shape(actions, schema)
        validate(cycles, packet(), response(phase=actions, status="failed"))
        # Only the failed left attempt is replaced on its next real ACK.
        row = rows([0.5, 0.49, 0.485, 0.488, 0.51, 0.50])[-1]
        observe(cycles, dict(actions=actions), row)
        self.assertEqual(cycles["right"], right)
        self.assertEqual(cycles["left"]["start"], 4)

    def test_unambiguous_failed_attempt_may_change_acting_arm(self):
        cycles, _ = self.unloaded()
        actions = {"right": "retry_failed"}
        validate(cycles, packet(), response(phase=actions, status="failed"))
        row = rows([0.5, 0.49, 0.485, 0.488, 0.51, 0.50])[-1]
        observe(cycles, dict(actions=actions), row)
        self.assertEqual(set(cycles), {"right"})
        self.assertEqual(cycles["right"]["start"], 4)

    def test_one_retry_cannot_clear_or_authorize_the_other_unresolved_arm(self):
        cycles, _ = self.unloaded()
        cycles["right"] = dict(start=1, low=2, low_z=0.35, end=3)
        with self.assertRaises(ValueError):
            validate(
                cycles,
                packet(),
                response(phase={"left": "retry_failed"}, status="failed"),
            )
        cycles.pop("right")
        with self.assertRaises(ValueError):
            validate(
                cycles,
                packet(),
                response(
                    phase={"left": "retry_failed", "right": "retry_failed"},
                    status="failed",
                ),
            )
