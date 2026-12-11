"""Check the strict-output subset we emit before any model request.

This is intentionally narrower than JSON Schema and does not rewrite constraints.
New schema keywords need both transport support and local value validation.
"""

from ..io import ControllerContractError


KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "anyOf",
    "$defs",
    "$ref",
    "description",
    "enum",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "minLength",
}
TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


def validate_output_schema(schema):
    def fail(path, message):
        raise ControllerContractError(
            f"Invalid host output schema at {path}: {message}"
        )

    def walk(node, path):
        if not isinstance(node, dict) or not node:
            fail(path, "nonempty schema required")
        unsupported = node.keys() - KEYWORDS
        if unsupported:
            fail(path, "unsupported keywords " + ", ".join(sorted(unsupported)))
        if "$ref" in node:
            ref = node["$ref"].split("/")
            if (
                len(ref) != 3
                or ref[:2] != ["#", "$defs"]
                or ref[2] not in schema.get("$defs", {})
            ):
                fail(path, "unresolved local definition")
        elif "anyOf" in node:
            if not node["anyOf"]:
                fail(path, "empty alternatives")
            for index, branch in enumerate(node["anyOf"]):
                walk(branch, f"{path}/anyOf/{index}")
        else:
            kinds = node.get("type")
            kinds = kinds if isinstance(kinds, list) else [kinds]
            if not kinds or any(kind not in TYPES for kind in kinds):
                fail(path, "unsupported type")
            if "object" in kinds:
                props = node.get("properties", {})
                required = node.get("required", [])
                if (
                    node.get("additionalProperties") is not False
                    or set(required) != set(props)
                    or len(required) != len(props)
                ):
                    fail(path, "objects must be closed and every property required")
                for key, child in props.items():
                    walk(child, f"{path}/properties/{key}")
            if "array" in kinds:
                walk(node.get("items"), path + "/items")
        if "enum" in node and not node["enum"]:
            fail(path, "empty enum")
        for low, high in (("minimum", "maximum"), ("minItems", "maxItems")):
            if low in node and high in node and node[low] > node[high]:
                fail(path, "empty bounds")
        for key, child in node.get("$defs", {}).items():
            walk(child, f"{path}/$defs/{key}")

    if schema.get("type") != "object" or "anyOf" in schema:
        fail("#", "root must be an object")
    walk(schema, "#")
