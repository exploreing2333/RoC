"""Content keys for open-vocabulary subtask text conditioning."""

import hashlib
import numpy as np


def subtask_token_ids_sha256(token_ids):
    values = np.asarray(token_ids, dtype="<i4").reshape(-1)
    if values.size == 0:
        raise ValueError("Subtask token IDs cannot be empty")
    return hashlib.sha256(values.tobytes()).hexdigest()
