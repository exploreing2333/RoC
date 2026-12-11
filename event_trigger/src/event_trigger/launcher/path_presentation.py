"""Lossless shortening of repeated episode paths in public structured text.

Image transport still uses exact absolute files. No payload, numeric value,
command, free-form instruction or evidence selection is removed.
"""

from copy import deepcopy
import re


PREFIX = "@run/"


def _map(value, transform):
    if isinstance(value, dict):
        return {key: _map(item, transform) for key, item in value.items()}
    if isinstance(value, list):
        return [_map(item, transform) for item in value]
    return transform(value) if isinstance(value, str) else deepcopy(value)


def expand(value):
    if "path_encoding" not in value:
        return deepcopy(value)
    body = {key: item for key, item in value.items() if key != "path_encoding"}
    base = value["path_encoding"]["base"]

    def decode(text):
        if text.startswith(PREFIX):
            return base + "/" + text[len(PREFIX) :]
        if value["path_encoding"].get("source_headers"):
            return re.sub(
                r"(?m)^Source: @run/([^\r\n]+)$",
                lambda match: "Source: " + base + "/" + match[1],
                text,
            )
        return text

    return _map(body, decode)


def compact(value, root):
    base = str(root).rstrip("/")
    if not base.startswith("/") or base == "" or "path_encoding" in value:
        return deepcopy(value)
    collision = []
    headers = []

    def encode(text):
        if text.startswith(PREFIX) or re.search(r"(?m)^Source: @run/", text):
            collision.append(True)
        # Only a whole structured path value is eligible; do not rewrite shell
        # commands, prose containing paths or an adjacent episode's prefix.
        if text.startswith(base + "/") and not any(c in text for c in ("\n", "\r")):
            return PREFIX + text[len(base) + 1 :]
        pattern = r"(?m)^Source: " + re.escape(base + "/") + r"([^\r\n]+)$"

        def source(match):
            headers.append(True)
            return "Source: " + PREFIX + match[1]

        text = re.sub(pattern, source, text)
        return text

    result = _map(value, encode)
    if collision or result == value:
        return deepcopy(value)
    result["path_encoding"] = dict(
        base=base,
        prefix=PREFIX,
        meaning="Expand @run/ to base + /. Exact paths only; evidence requests still use the closed helper.",
    )
    if headers:
        result["path_encoding"]["source_headers"] = True
    if expand(result) != value:
        raise ValueError("Path presentation changed public data")
    return result
