"""Decode one decision without inventing or changing any decision fields."""

import json


def decode(text):
    try:
        return json.loads(text), False
    except json.JSONDecodeError as original:
        # A complete envelope followed by one surplus closing brace is
        # unambiguous. Never extract a decision from prose, a second object,
        # truncated content, duplicate keys, or any other malformed suffix.
        def unique(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("Ambiguous duplicate decision key")
                value[key] = item
            return value

        try:
            source = text.lstrip()
            value, end = json.JSONDecoder(object_pairs_hook=unique).raw_decode(source)
            if (
                source[end:].strip() != "}"
                or not isinstance(value, dict)
                or set(value) != {"decision"}
                or not isinstance(value["decision"], dict)
            ):
                raise ValueError("Not one complete decision envelope")
            return value, True
        except (ValueError, TypeError):
            raise original
