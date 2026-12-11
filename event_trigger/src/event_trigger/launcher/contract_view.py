"""Readable, lossless decision constraints; the native ticket remains authoritative."""

from copy import deepcopy
import base64
import hashlib
import json


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def type_identity(prefix, value):
    # Preserve the previous 40-bit identity; URL-safe radix merely shortens it.
    return prefix + base64.urlsafe_b64encode(
        bytes.fromhex(digest(value)[:10])
    ).decode().rstrip("=")


def expanded(schema):
    """Expand local references without dropping a validation keyword or annotation."""

    def visit(value, trail=()):
        if isinstance(value, list):
            return [visit(item, trail) for item in value]
        if not isinstance(value, dict):
            return deepcopy(value)
        if "$ref" in value:
            ref = value["$ref"]
            if set(value) != {"$ref"} or not ref.startswith("#/") or ref in trail:
                raise ValueError("Unsupported or cyclic schema reference")
            target = schema
            for part in ref[2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
            return visit(target, (*trail, ref))
        return {
            key: visit(item, trail) for key, item in value.items() if key != "$defs"
        }

    return visit(schema)


GUIDE = (
    "Submit helper({mode,...chosen fields}); host adds envelope and episode/request/step/owner IDs. "
    "fields is closed/all-required unless required lists a subset. @T=immutable types_added.T; note:@T=its annotation. "
    "forms may be @T for types_added.T.forms; omit removes keys; replace overrides field types; required overrides remaining requirements. choices/as=typed enum; each/count=array items/inclusive length; "
    "integer/number=[inclusive min,max], null=unbounded; text_length=string length; alternatives=one complete form; schema=exact native fallback. "
    "branch_order preserves native alternative order; it is not a decision field. "
    "No patches/old schema roots. interaction_outcome=prior execution only. Native validation precedes execution."
)


def compile_contract(schema):
    native = expanded(schema)
    types = {}

    def remember(name, value):
        if name in types and types[name] != value:
            raise ValueError("Content-addressed presentation type identity collision")
        types[name] = value

    def annotation(note):
        if len(note) < 100:
            return note
        name = type_identity("r", note)
        remember(name, {"annotation": note})
        return "@" + name

    def intern(result, node, hint, share):
        if share and len(json.dumps(result, separators=(",", ":"))) > 110:
            # Identity is the exact native definition, independent of the
            # property using it. Identical left/right definitions share one
            # datum; descriptive property names remain beside each reference.
            name = type_identity("t", node)
            remember(name, result)
            return "@" + name
        return result

    def encode(node, hint="value", share=True):
        if not isinstance(node, dict):
            return {"schema": deepcopy(node)}
        keys = set(node)
        note = node.get("description")
        if (
            node.get("type") == "object"
            and node.get("additionalProperties") is False
            and (
                keys
                <= {
                    "type",
                    "properties",
                    "required",
                    "additionalProperties",
                    "description",
                }
                and isinstance(node.get("properties"), dict)
                and "required" in node
            )
        ):
            fields = {
                key: encode(value, key) for key, value in node["properties"].items()
            }
            result = {"fields": fields}
            if node["required"] != list(fields):
                result["required"] = deepcopy(node["required"])
            if note is not None:
                result["note"] = annotation(note)
            return intern(result, node, hint, share)
        if keys <= {"anyOf", "description"} and "anyOf" in node:
            result = {
                "alternatives": [
                    encode(value, hint, share=False) for value in node["anyOf"]
                ]
            }
        elif "enum" in node and keys <= {"type", "enum", "description"}:
            result = {"choices": deepcopy(node["enum"])}
            if "type" in node:
                result["as"] = deepcopy(node["type"])
        elif (
            node.get("type") == "array"
            and "items" in node
            and keys <= {"type", "items", "minItems", "maxItems", "description"}
        ):
            result = {"each": encode(node["items"], hint + "_item")}
            if "minItems" in node or "maxItems" in node:
                result["count"] = [node.get("minItems"), node.get("maxItems")]
        elif node.get("type") in ("integer", "number") and keys <= {
            "type",
            "minimum",
            "maximum",
            "description",
        }:
            if keys == {"type"}:
                return node["type"]
            result = {node["type"]: [node.get("minimum"), node.get("maximum")]}
        elif node.get("type") == "string" and keys <= {
            "type",
            "minLength",
            "maxLength",
            "description",
        }:
            if keys == {"type"}:
                return "string"
            result = {"text_length": [node.get("minLength"), node.get("maxLength")]}
        elif node == {"type": "boolean"}:
            return "boolean"
        else:
            # Unknown keywords remain visible and unchanged, never silently lost.
            return {"schema": deepcopy(node)}
        if note is not None:
            result["note"] = annotation(note)
        return intern(result, node, hint, share)

    decision = native.get("properties", {}).get("decision")
    if decision is None:
        return (
            dict(format="typed_constraints_v1", native_schema=deepcopy(schema)),
            {},
            native,
        )
    branches = decision.get("anyOf", [decision])
    modes = {}
    branch_keys = []
    for branch in branches:
        mode_schema = branch.get("properties", {}).get("mode", {})
        choices = mode_schema.get("enum", [])
        if len(choices) != 1 or mode_schema != {"type": "string", "enum": choices}:
            return (
                dict(format="typed_constraints_v1", native_schema=deepcopy(schema)),
                {},
                native,
            )
        mode = choices[0]
        body = deepcopy(branch)
        body["properties"].pop("mode")
        body["required"].remove("mode")
        values = modes.setdefault(mode, [])
        branch_keys.append((mode, len(values)))
        values.append(encode(body, mode, share=False))

    def combine(values):
        if len(values) == 1:
            return values[0]
        if not all(
            isinstance(v, dict) and "fields" in v and set(v) <= {"fields", "required"}
            for v in values
        ):
            return {"alternatives": values}
        fields = {}
        for value in values:
            for key, item in value["fields"].items():
                fields.setdefault(key, item)
        forms = []
        for value in values:
            form = {}
            missing = [key for key in fields if key not in value["fields"]]
            if missing:
                form["omit"] = missing
            replaced = {
                key: item
                for key, item in value["fields"].items()
                if item != fields[key]
            }
            if replaced:
                form["replace"] = replaced
            if "required" in value:
                form["required"] = value["required"]
            elif [key for key in fields if key not in missing] != list(value["fields"]):
                form["required"] = list(value["fields"])
            forms.append(form)
        # Optional-field combinations are immutable and recur across modes and
        # requests. Reuse the exact list through the existing successful-delivery
        # cache; never infer or drop a legal combination to shorten the view.
        if len(json.dumps(forms, separators=(",", ":"))) > 110:
            name = type_identity("f", forms)
            remember(name, dict(forms=forms))
            forms = "@" + name
        return dict(fields=fields, forms=forms)

    contract = dict(
        format="typed_constraints_v1",
        submit="One helper argument: {mode: chosen mode key, ...only that mode fields}. Host supplies envelope and identity bindings.",
        modes={mode: combine(values) for mode, values in modes.items()},
    )
    # Compact and full assessments can interleave modes in the native anyOf.
    # Group the readable forms without changing the exact authoritative schema.
    grouped = {
        (mode, index): offset
        for offset, (mode, index) in enumerate(
            (mode, index)
            for mode, values in modes.items()
            for index in range(len(values))
        )
    }
    order = [grouped[key] for key in branch_keys]
    if order != list(range(len(branches))):
        contract["branch_order"] = order
    if decode_contract(contract, types) != native:
        raise ValueError("Readable contract changed the native schema")
    return contract, types, native


def decode_contract(contract, types):
    if "native_schema" in contract:
        return expanded(contract["native_schema"])

    def decode(value):
        if isinstance(value, str):
            return (
                decode(types[value[1:]]) if value.startswith("@") else {"type": value}
            )
        if "schema" in value:
            return deepcopy(value["schema"])
        if "fields" in value:
            fields = {key: decode(item) for key, item in value["fields"].items()}
            result = dict(
                type="object",
                properties=fields,
                required=deepcopy(value.get("required", list(fields))),
                additionalProperties=False,
            )
        elif "alternatives" in value:
            result = {"anyOf": [decode(item) for item in value["alternatives"]]}
        elif "choices" in value:
            result = {"enum": deepcopy(value["choices"])}
            if "as" in value:
                result["type"] = deepcopy(value["as"])
        elif "each" in value:
            result = dict(type="array", items=decode(value["each"]))
            for key, item in zip(
                ("minItems", "maxItems"), value.get("count", (None, None))
            ):
                if item is not None:
                    result[key] = item
        elif "text_length" in value:
            result = {"type": "string"}
            for key, item in zip(("minLength", "maxLength"), value["text_length"]):
                if item is not None:
                    result[key] = item
        else:
            kind = "integer" if "integer" in value else "number"
            result = {"type": kind}
            for key, item in zip(("minimum", "maximum"), value[kind]):
                if item is not None:
                    result[key] = item
        if "note" in value:
            note = value["note"]
            result["description"] = (
                types[note[1:]]["annotation"] if note.startswith("@") else note
            )
        return result

    branches = []
    for mode, entry in contract["modes"].items():
        if "forms" in entry:
            values = []
            forms = entry["forms"]
            if isinstance(forms, str):
                forms = types[forms[1:]]["forms"]
            for form in forms:
                fields = {
                    key: value
                    for key, value in entry["fields"].items()
                    if key not in form.get("omit", [])
                }
                fields.update(form.get("replace", {}))
                value = dict(fields=fields)
                if "required" in form:
                    value["required"] = form["required"]
                values.append(value)
        else:
            values = entry.get("alternatives", [entry])
        for value in values:
            branch = decode(value)
            branch["properties"] = dict(
                mode=dict(type="string", enum=[mode]), **branch["properties"]
            )
            branch["required"].insert(0, "mode")
            branches.append(branch)
    if "branch_order" in contract:
        order = contract["branch_order"]
        if (
            not isinstance(order, list)
            or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(branches)))
        ):
            raise ValueError("Invalid native branch order")
        branches = [branches[index] for index in order]
    return dict(
        type="object",
        properties=dict(decision=dict(anyOf=branches)),
        required=["decision"],
        additionalProperties=False,
    )
