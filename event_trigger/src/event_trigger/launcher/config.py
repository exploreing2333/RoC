"""Self-contained defaults; external resources enter only through configuration."""

from event_trigger.paths import PROJECT_ROOT


def load_config():
    from .latest import load_profile

    return load_profile()
