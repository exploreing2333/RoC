"""Sequential episode host with resident models and fresh isolated actors."""

import argparse
from contextlib import contextmanager
import gc
import json
import os
import random
from pathlib import Path
import signal
import sys
import time
import traceback

from .campaign import atomic_json


@contextmanager
def episode_process_state(log_path):
    """Restore host globals and file descriptors after an episode entry returns."""
    environment, argv, cwd = dict(os.environ), sys.argv[:], os.getcwd()
    search_path = sys.path[:]
    random_state = random.getstate()
    import numpy as np

    numpy_state = np.random.get_state()
    torch = sys.modules.get("torch")
    torch_state = torch.get_rng_state() if torch is not None else None
    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch is not None and torch.cuda.is_initialized()
        else None
    )
    from .. import bindings

    settings = bindings._settings
    from ..engine import episode_tools as adapter

    defaults = {
        name: getattr(adapter, name)
        for name in ("DEFAULT_RUN_DIR", "DEFAULT_CHECKPOINT", "DEFAULT_PROGRESS_CONFIG")
    }
    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    from ..policy_agent.robodojo.skill import run as framework

    names = (
        "SKILL_ROOT",
        "prepare_workspace",
        "agent_config",
        "tool_specs",
        "MODEL",
        "EFFORT",
        "PROVIDER",
    )
    saved = {
        name: getattr(framework, name) for name in names if hasattr(framework, name)
    }
    sys.stdout.flush()
    sys.stderr.flush()
    descriptors = [os.dup(1), os.dup(2)]
    try:
        with Path(log_path).open("a", buffering=1) as stream:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, saved_fd in zip((1, 2), descriptors):
            os.dup2(saved_fd, fd)
            os.close(saved_fd)
        for name in names:
            if name in saved:
                setattr(framework, name, saved[name])
            elif hasattr(framework, name):
                delattr(framework, name)
        os.environ.clear()
        os.environ.update(environment)
        sys.path[:] = search_path
        bindings._settings = settings
        for name, value in defaults.items():
            setattr(adapter, name, value)
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        if torch_state is not None:
            torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        os.chdir(cwd)
        sys.argv = argv
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def serve(directory, *, execute=None):
    from .. import bindings
    from ..cli import main
    from ..model_lifecycle import ResidentModels

    directory = Path(directory)
    if bindings._resident_models is not None:
        raise RuntimeError("Model residency already active in this process")
    models = ResidentModels()
    bindings._resident_models = models
    execute = main if execute is None else execute
    atomic_json(directory / "READY.json", dict(pid=os.getpid()))
    number = 0
    try:
        while not (directory / "STOP.json").exists():
            job = directory / ("job_%06d" % number)
            request = job / "request.json"
            if not request.exists():
                time.sleep(0.1)
                continue
            payload = json.loads(request.read_text())
            started = time.monotonic()
            code, error = 0, None
            try:
                with episode_process_state(payload["log"]):
                    try:
                        code = execute(payload["argv"]) or 0
                    except BaseException:
                        traceback.print_exc()
                        raise
                if models.leased:
                    raise RuntimeError(
                        "Episode returned without releasing its model lease"
                    )
            except BaseException as exc:
                code, error = 1, type(exc).__name__
            gc.collect()
            atomic_json(
                job / "result.json",
                dict(
                    returncode=code,
                    error_type=error,
                    elapsed_seconds=time.monotonic() - started,
                    model_lifecycle=models.receipt,
                    worker_pid=os.getpid(),
                ),
            )
            # A failed cleanup/inference contract retires the whole worker. Never
            # reuse a model whose episode boundary may not have completed.
            if code:
                return int(code)
            number += 1
        return 0
    finally:
        try:
            models.close()
        finally:
            bindings._resident_models = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--executor", choices=("local",))
    args = parser.parse_args()

    def terminate(signum, frame):
        raise KeyboardInterrupt("Resident worker shutdown")

    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.executor == "local":
            from ..launcher.local_host_entry import resident_episode

            return serve(args.directory, execute=resident_episode)
        return serve(args.directory)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
