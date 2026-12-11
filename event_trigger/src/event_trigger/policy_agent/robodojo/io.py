"""Small file helpers shared by the three independent components."""

import hashlib
import json
import os
from pathlib import Path
import uuid


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    stream = temporary.open("x")
    try:
        with stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class InputError(ValueError):
    """Rejected before inference/physics: safe for the caller to correct arguments."""


class ControllerContractError(RuntimeError):
    """A host invariant failed; requesting another actor judgment cannot fix it."""


class DecisionContextRetired(RuntimeError):
    """Transport-confirmed unexecuted review whose context must be redelivered."""

    def __init__(self, generation, event_id=None, usage=None):
        self.generation = generation
        self.event_id = event_id
        self.usage = usage
        super().__init__(
            "Unexecuted decision context retired; rebuild current evidence"
        )
