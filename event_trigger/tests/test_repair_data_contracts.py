"""Production evidence paths, provenance and lossless prompt presentation."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

from event_trigger.paths import PROJECT_ROOT
from event_trigger.launcher.path_presentation import compact, expand
from event_trigger.launcher.stage_memory import completion_evidence
from test_evidence_api import pending, write, snapshot


def install_reference(p):
    agent = p.root / "episode/agent"
    for name in (
        "robot_tool_anatomy.json",
        "context/robot_tool_reference.json",
        "context/tool_anatomy.png",
    ):
        shutil.copyfile(PROJECT_ROOT / "skills/hybrid-policy" / name, agent / name)
    return agent


def test_worker_can_retrieve_own_contact_reference_and_diagram(pending):
    p = pending
    agent = install_reference(p)
    reference = json.loads((agent / "context/robot_tool_reference.json").read_text())
    assert (agent / reference["exact_anatomy_path"]).is_file()
    before = snapshot(p.root)
    result = p.call(dict(kind="robot_reference", images=True, links=["fr_link7"]))
    assert result["evidence"]["status"] == "ok", result
    assert [body["link"] for body in result["data"]["bodies"]] == ["fr_link7"]
    assert len(result["view_images"]) == 1
    assert Path(result["view_images"][0]["path"]).is_file()
    exact = p.call(dict(kind="robot_reference", part="anatomy", links=["fr_link7"]))
    assert exact["evidence"]["status"] == "ok", exact
    assert exact["data"]["bodies"][0]["inward_mesh_triangles_native_m"]
    # No host state, ticket, queue or scene is changed by reading a reference.
    assert snapshot(p.root) == before


def test_reference_is_closed_and_cannot_open_external_resource(pending, tmp_path):
    p = pending
    agent = install_reference(p)
    assert (
        p.call(dict(kind="robot_reference", path="/etc/passwd"))["evidence"]["status"]
        == "error"
    )
    assert (
        p.call(dict(kind="robot_reference", links=["object"]))["evidence"]["status"]
        == "error"
    )
    diagram = agent / "context/tool_anatomy.png"
    diagram.unlink()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"not own robot")
    diagram.symlink_to(outside)
    assert (
        p.call(dict(kind="robot_reference", images=True))["evidence"]["error"]["code"]
        == "cross_episode_path"
    )


def test_all_requested_anatomy_is_explicitly_bounded_not_silently_sampled(pending):
    install_reference(pending)
    result = pending.call(dict(kind="robot_reference", part="anatomy"))
    assert result["evidence"]["error"]["code"] == "response_too_large"
    assert result["data"] is None and result["view_images"] == []


def test_unverified_stage_effect_survives_whole_task_review_without_future_records(
    tmp_path,
):
    # Use the public trust receipt markers produced by the native transaction.
    record = dict(
        at_step=12,
        advance=True,
        next_text="next",
        completed_subtasks=["first"],
        evidence=dict(
            instance_id="stage0",
            completion_basis="policy_trusted",
            effect_status="unverified",
            entire_subtask_complete=False,
        ),
    )
    verified = dict(
        at_step=24,
        advance=True,
        next_text="last",
        completed_subtasks=["first", "second"],
        evidence=dict(instance_id="stage1", entire_subtask_complete=True),
    )
    future = deepcopy(record)
    future["at_step"] = 40
    future["evidence"]["instance_id"] = "future"
    write(tmp_path / "episode/rollout/stage_commits.json", [record, verified, future])
    value = completion_evidence(tmp_path, 30)
    assert value["accepted_occurrences"] == 2
    assert value["actor_verified_occurrences"] == 1
    assert [r["record_id"] for r in value["unverified_occurrences"]] == ["stage_stage0"]
    assert "unverified" in json.dumps(value)


def test_path_presentation_is_lossless_and_keeps_commands_and_other_episodes():
    root = "/long/runtime/root/episode_s100005_e5"
    original = dict(
        paths=[root + "/observations/0001/" + str(i) + ".json" for i in range(10)],
        command="python " + root + "/helper.py",
        note="See " + root + "/file",
        other=root + "_r2/record.json",
        number=0.00012345678912345,
    )
    before = deepcopy(original)
    value = compact(original, root)
    assert expand(value) == original == before
    assert value["paths"][0].startswith("@run/")
    assert (
        value["command"] == original["command"] and value["other"] == original["other"]
    )
    assert len(json.dumps(value)) < len(json.dumps(original))
    collision = dict(path=root + "/foo", literal="@run/already-present")
    assert compact(collision, root) == collision
