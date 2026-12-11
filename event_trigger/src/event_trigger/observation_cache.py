"""Reuse a captured observation only while its physical identity is unchanged."""

from copy import deepcopy
from time import monotonic


class ObservationCache:
    def __init__(self):
        self.key = None
        self.value = None
        self.stats = dict(requests=0, captures=0, reuses=0, capture_seconds=0.0)

    def invalidate(self):
        self.key = self.value = None

    def read(self, key, capture, *, enabled=True):
        self.stats["requests"] += 1
        if enabled and self.value is not None and key == self.key:
            self.stats["reuses"] += 1
        else:
            started = monotonic()
            value = capture()
            self.stats["capture_seconds"] += monotonic() - started
            self.stats["captures"] += 1
            self.value, self.key = deepcopy(value), key if enabled else None
        # Providers may retain or modify an input. Neither can mutate the frame
        # subsequently used by another provider, GPT or the causal recorder.
        return deepcopy(self.value)
