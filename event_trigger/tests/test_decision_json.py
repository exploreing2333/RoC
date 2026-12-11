import json
import pytest

from event_trigger.policy_agent.robodojo.skill.decision_json import decode


def test_one_surplus_closing_brace_preserves_the_complete_decision():
    value = {"decision": {"mode": "approve", "steps": 3, "reason": "literal } in text"}}
    wire = json.dumps(value)
    assert decode(wire) == (value, False)
    assert decode(" \n" + wire + "}\n") == (value, True)


@pytest.mark.parametrize(
    "wire",
    [
        '{"decision":{"mode":"approve"}',
        '{"decision":{"mode":"approve"}}}}',
        '{"decision":{"mode":"approve"}} {"decision":{"mode":"eef"}}',
        'Choose this: {"decision":{"mode":"approve"}}}',
        '{"decision":{"mode":"approve"}} trailing text',
        '{"decision":{"mode":"approve","mode":"eef"}}}',
        '{"decision":{},"other":true}}',
        '[{"decision":{}}]}',
        "",
    ],
)
def test_ambiguous_or_incomplete_output_still_requires_a_valid_decision(wire):
    with pytest.raises(json.JSONDecodeError):
        decode(wire)


def test_normalization_grants_no_action_or_schema_permission():
    from event_trigger.policy_agent.robodojo.skill.decision_contract import validate_shape
    from event_trigger.policy_agent.robodojo.io import InputError

    value, normalized = decode('{"decision":{"mode":"invented","steps":999}}}')
    assert normalized
    with pytest.raises(InputError):
        validate_shape(
            value["decision"],
            dict(
                type="object",
                properties=dict(
                    mode=dict(type="string", enum=["approve"]),
                    steps=dict(type="integer", minimum=1, maximum=32),
                ),
                required=["mode", "steps"],
                additionalProperties=False,
            ),
        )
