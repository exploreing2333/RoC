"""Multiple helper results share a tool output without sharing their images."""

import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import pytest
from event_trigger.launcher import bounded_delivery as wire
from test_evidence_transport import transport, supplement, decide, read
from test_evidence_api import pending


def blocks(packet):
    return [dict(type="input_text", text=wire.encoded(packet))] + [
        dict(
            type="input_image",
            image_url="data:image/png;base64,"
            + base64.b64encode(Path(item["path"]).read_bytes()).decode(),
        )
        for item in packet["view_images"]
    ]


def fixtures(p):
    _, a, _ = supplement(p)
    _, b, _ = supplement(p, dict(kind="history", steps=[1951], camera="cam_high"))
    return a["complete_packet"], b["complete_packet"]


def receipt(p, parts, *, include_main=False):
    if include_main:
        p.log.write_text("")
    row = dict(
        timestamp=(datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat(),
        payload=dict(
            type="custom_tool_call_output", call_id="combined-real-exec", output=parts
        ),
    )
    with p.log.open("a") as stream:
        stream.write(json.dumps(row) + "\n")


@pytest.mark.parametrize("include_main", [False, True])
def test_exact_multiple_results_in_one_exec_keep_independent_text_image_bindings(
    transport, include_main
):
    p = transport
    a, b = fixtures(p)
    parts = (
        (blocks(p.main["complete_packet"]) if include_main else [])
        + blocks(a)
        + blocks(b)
    )
    receipt(p, parts, include_main=include_main)
    proof = wire.verify(p.root, p.event["event_id"], p.prepared)
    assert len(proof["supplements"]) == 2
    assert all(s["call_id"] == "combined-real-exec" for s in proof["supplements"])
    if include_main:
        assert all(x["call_id"] == "combined-real-exec" for x in proof["pages"])
    assert decide(p)["decision_path"]
    assert not Path(
        p.event["decision_path"]
    ).exists()  # Staging still cannot move the robot.


@pytest.mark.parametrize(
    "damage", ["swapped", "missing_first", "extra_first", "wrong_first", "wrong_text"]
)
def test_one_packet_cannot_use_its_neighbors_images_or_hide_wrong_bytes(
    transport, damage
):
    p = transport
    a, b = fixtures(p)
    first, second = blocks(a), blocks(b)
    assert first[1]["image_url"] != second[1]["image_url"]
    if damage == "swapped":
        first[1], second[1] = second[1], first[1]
    elif damage == "missing_first":
        first.pop()
    elif damage == "extra_first":
        first.append(second[1])
    elif damage == "wrong_first":
        first[1] = blocks(p.main["complete_packet"])[1]
    else:
        wrong = json.loads(first[0]["text"])
        wrong["data"]["through_ack"] += 1
        first[0]["text"] = wire.encoded(wrong)
    receipt(p, first + second)
    with pytest.raises(ValueError):
        wire.verify(p.root, p.event["event_id"], p.prepared)
    assert not (p.folder / "staged.json").exists()
    assert not Path(p.event["decision_path"]).exists()


def test_arbitrary_text_boundary_does_not_let_rgb_satisfy_previous_packet(transport):
    p = transport
    a, b = fixtures(p)
    first = blocks(a)
    receipt(
        p,
        [first[0], dict(type="input_text", text="unrelated text"), first[1]]
        + blocks(b),
    )
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify(p.root, p.event["event_id"], p.prepared)


@pytest.mark.parametrize("actual", [[], ["a"], ["b"], ["c"], ["a", "c"], ["b", "c"]])
def test_confirmed_missing_images_request_readonly_refresh_without_acceptance(actual):
    with pytest.raises(wire.DeliveryIncomplete):
        wire.verify_image_hashes(actual, ["a", "b", "c"])


@pytest.mark.parametrize(
    "actual", [["c", "a"], ["a", "b", "c", "c"], ["unknown"], ["a", "unknown"]]
)
def test_wrong_reordered_or_extra_image_is_never_classified_as_missing(actual):
    with pytest.raises(ValueError) as error:
        wire.verify_image_hashes(actual, ["a", "b", "c"])
    assert not isinstance(error.value, wire.DeliveryIncomplete)
