"""Transport parity and delivery transactions, without a provider or simulator."""

from copy import deepcopy
import json

import pytest

from event_trigger.launcher.event_presentation import EventPresentation
from event_trigger.launcher.path_presentation import expand
from event_trigger.launcher.contract_view import decode_contract, expanded
from event_trigger.policy_agent.robodojo.skill.evidence_delivery import EvidenceDelivery
from test_compact_presentation import native_ticket


def inputs(data, images=()):
    return [dict(type="text", text=json.dumps(data)), *images]


def test_exact_constraint_and_image_parity_across_delivery_and_compaction(tmp_path):
    data, ticket = native_ticket()
    data["observation_path"] = str(tmp_path / "observation.json")
    data["images"] = [
        dict(camera="cam_high", path=str(tmp_path / "frame.png"), attachment_index=1)
    ]
    image = dict(
        type="image", url="data:image/png;base64,EXACT_PAYLOAD", detail="original"
    )
    delivery = EvidenceDelivery()
    stream = EventPresentation(tmp_path / "channel", path_root=tmp_path)
    first = stream.prepare(
        inputs(delivery.prepare(data), [image]),
        ticket.schema,
        step_id=1,
        request_id="current",
    )
    view = expand(json.loads(first[0]["text"]))
    assert decode_contract(view["decision_contract"], view["types_added"]) == expanded(
        ticket.schema
    )
    assert first[1:] == [image]
    assert view["input"]["current_eef"] == data["current_eef"]
    with pytest.raises(RuntimeError, match="receipt"):
        stream.prepare(inputs(data), ticket.schema, step_id=1, request_id="current")
    stream.commit()
    delivery.commit()
    changed = deepcopy(data)
    changed.update(step_id=2, request_id="next")
    changed["current_eef"]["left"]["position"][2] -= 0.01
    changed["images"] = []
    projected = delivery.prepare(changed)
    assert "evidence_ref" in projected["current_state"]
    second = stream.prepare(
        inputs(projected), ticket.schema, step_id=2, request_id="next"
    )
    current = expand(json.loads(second[0]["text"]))
    assert len(second) == 1
    assert current["input"]["current_state"] == data["current_state"]
    assert current["input"]["current_eef"] == changed["current_eef"]
    assert "types_added" not in current
    stream.commit()
    delivery.commit()
    fresh = stream.prepare(
        inputs(changed), ticket.schema, step_id=2, request_id="next", generation=1
    )
    assert "types_added" in expand(json.loads(fresh[0]["text"]))


def test_unconfirmed_delivery_cannot_seed_references(tmp_path):
    data, ticket = native_ticket()
    stream = EventPresentation(tmp_path)
    stream.prepare(inputs(data), ticket.schema, step_id=1, request_id="current")
    stream.retire()
    second = stream.prepare(
        inputs(data), ticket.schema, step_id=1, request_id="current", generation=1
    )
    assert "types_added" in json.loads(second[0]["text"])
    assert not (tmp_path / "events/local-0000/delivered.json").exists()


def test_extra_image_or_correction_cannot_be_silently_dropped(tmp_path):
    data, ticket = native_ticket()
    stream = EventPresentation(tmp_path)
    with pytest.raises(ValueError, match="descriptors"):
        stream.prepare(
            inputs(data, [dict(type="image", url="orphan")]),
            ticket.schema,
            step_id=1,
            request_id="current",
        )
    value = stream.prepare(
        [*inputs(data), dict(type="text", text="No action executed; fix field.")],
        ticket.schema,
        step_id=1,
        request_id="current",
    )
    assert (
        json.loads(value[0]["text"])["input"]["validation_correction"]
        == "No action executed; fix field."
    )


def test_reader_contract_matches_real_batch_cli_and_is_delivered_once(tmp_path):
    import subprocess
    import sys
    from event_trigger.paths import PROJECT_ROOT

    reader = PROJECT_ROOT / "skills/hybrid-policy/context/read_evidence.py"
    history = tmp_path / "history.json"
    history.write_text(json.dumps(dict(first={"step": 1}, second={"step": 2})))
    result = subprocess.run(
        [
            sys.executable,
            str(reader),
            str(history),
            "--batch",
            json.dumps([dict(pointer="/first"), dict(pointer="/second")]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(result.stdout.splitlines()) == 1
    items = json.loads(result.stdout)
    assert isinstance(items, list) and len(items) == 2
    data, ticket = native_ticket()
    data["evidence_access"] = dict(
        python_executable=sys.executable, reader_path=str(reader)
    )
    stream = EventPresentation(tmp_path / "channel")
    first = json.loads(
        stream.prepare(inputs(data), ticket.schema, step_id=1, request_id="current")[0][
            "text"
        ]
    )
    contract = first["standing_context"]["evidence_access"]["reader_contract"]
    assert (
        "ARRAY" in contract["output"]
        and "does not require rerunning" in contract["images"]
    )
    stream.commit()
    second = json.loads(
        stream.prepare(inputs(data), ticket.schema, step_id=1, request_id="current")[0][
            "text"
        ]
    )
    assert "evidence_access" not in second.get("standing_context", {})
