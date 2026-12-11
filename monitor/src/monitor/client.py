from __future__ import annotations
import argparse
import atexit
from dataclasses import fields
import os
import sys
from multiprocessing.connection import Client, Listener
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from monitor.conditioner import FrozenMonitorConditioner
from pathlib import Path
import subprocess
import threading
import time
import uuid
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
from monitor.protocol import MonitorCondition

MONITOR_RUNTIME = Path(os.environ.get("MONITOR_PYTHON", sys.executable))
AUTHKEY = b"policy-monitor-progress"


def _serialize_tensor(value: torch.Tensor) -> dict[str, Any]:
    tensor = value.detach().cpu().contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    if tensor.dtype == torch.bfloat16:
        array = tensor.float().reshape(-1).numpy()
    else:
        array = tensor.reshape(-1).numpy()
    return {"shape": tuple(tensor.shape), "dtype": dtype, "array": array}


def _deserialize_tensor(payload: dict[str, Any]) -> torch.Tensor:
    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bool": torch.bool,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    dtype_name = str(payload["dtype"])
    if dtype_name not in dtypes:
        raise ValueError(f"Unsupported IPC tensor dtype: {dtype_name}")
    return (
        torch.from_numpy(np.asarray(payload["array"]))
        .to(dtype=dtypes[dtype_name])
        .reshape(tuple(payload["shape"]))
        .contiguous()
    )


def _serialize_condition(condition: MonitorCondition) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in fields(MonitorCondition):
        value = getattr(condition, item.name)
        result[item.name] = (
            {"tensor": _serialize_tensor(value)} if torch.is_tensor(value) else value
        )
    return result


def _deserialize_condition(payload: dict[str, Any]) -> MonitorCondition:
    values = {
        key: _deserialize_tensor(value["tensor"])
        if isinstance(value, dict) and set(value) == {"tensor"}
        else value
        for (key, value) in payload.items()
    }
    return MonitorCondition(**values)


def _source_image(frame: Any) -> np.ndarray:
    if torch.is_tensor(frame):
        frame = frame.detach().cpu().numpy()
    image = np.asarray(frame, dtype=np.uint8)
    if image.ndim != 3:
        raise ValueError(f"Monitor frame must be rank three, got {image.shape}.")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3 or min(image.shape) <= 0:
        raise ValueError(f"Monitor frame must be HWC RGB, got {image.shape}.")
    return np.ascontiguousarray(image)


def _pack_source_frames(
    history: Sequence[Any], start: int, query: int
) -> list[np.ndarray]:
    """Send every unseen source image, including skipped numeric-query frames."""
    if (
        type(query) is not int
        or query < 0
        or start < 0
        or (start > query + 1)
        or (len(history) != query + 1)
    ):
        raise ValueError("Monitor source history must be dense and end at query_frame.")
    return [_source_image(frame) for frame in history[start : query + 1]]


def _append_source_frames(history: list[np.ndarray], request: dict[str, Any]) -> None:
    """Validate the entire delta before mutating worker history."""
    (start, query) = (request["frame_start"], request["query_frame"])
    images = request["frames"]
    if (
        type(start) is not int
        or type(query) is not int
        or query < 0
        or (start != len(history))
        or (query < start - 1)
        or (len(images) != query - start + 1)
    ):
        raise ValueError(
            "Monitor source images must remain dense, consecutive and causal."
        )
    converted = [_source_image(image) for image in images]
    history.extend(converted)


class MonitorClient(nn.Module):
    """Run Monitor in its pinned Torch/FlashAttention runtime on the second GPU."""

    compact_v56_protocol = False
    monitor_cortex_protocol = True
    compact_online_protocol = True
    planner_query_stride = 8
    keyframe_stride = 30
    frame_sampling = "taskstart1_transition4_subtask3"
    preprogress_history_stride = 4
    numeric_stride = 1

    def __init__(
        self,
        *,
        checkpoint_path: str,
        run_config_path: str,
        max_new_tokens: int,
        num_layers: int,
        transition_confirm_observations: int,
        capture_subtask_layers: bool,
        device: str,
        dtype: torch.dtype,
        monitor_etg_decode_gate: bool = False,
        numeric_stride: int = 1,
    ) -> None:
        super().__init__()
        if type(numeric_stride) is not int or numeric_stride not in (1, 2):
            raise ValueError("Monitor numeric_stride must be 1 or 2.")
        self.numeric_stride = numeric_stride
        if not MONITOR_RUNTIME.is_file():
            raise FileNotFoundError(
                f"Pinned Monitor runtime is missing: {MONITOR_RUNTIME}"
            )
        if str(dtype) != "torch.bfloat16":
            raise ValueError("Monitor deployed inference requires bfloat16.")
        self.device = str(device)
        self.dtype = dtype
        self.monitor_etg_decode_gate = bool(monitor_etg_decode_gate)
        self._lock = threading.RLock()
        self._closed = False
        self._last_pending_transition: dict[str, Any] | None = None
        self._last_sent_frame = -1
        self.last_input_receipt = None
        self.last_decode_receipt = None
        self.last_source_history_receipt = None
        self._socket_path = Path(
            f"/tmp/fw_monitor_{os.getpid()}_{uuid.uuid4().hex[:8]}.sock"
        )
        env = os.environ.copy()
        env.update(
            {
                "MONITOR_REQUIRE_FLASH_ATTN": "1",
                "USE_TF": "0",
                "USE_FLAX": "0",
                "OMP_NUM_THREADS": "2",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONNOUSERSITE": "1",
            }
        )
        env.pop("TRANSFORMERS_CACHE", None)
        self._process = subprocess.Popen(
            [
                str(MONITOR_RUNTIME),
                "-m",
                "monitor.client",
                "--worker",
                str(self._socket_path),
            ],
            env=env,
            cwd=Path.home(),
        )
        startup_timeout = float(os.environ.get("MONITOR_IPC_START_TIMEOUT", "300"))
        deadline = time.monotonic() + startup_timeout
        while not self._socket_path.exists():
            returncode = self._process.poll()
            if returncode is not None:
                raise RuntimeError(
                    f"Monitor Monitor worker exited before opening IPC: returncode={returncode}"
                )
            if time.monotonic() >= deadline:
                self._process.terminate()
                raise TimeoutError(
                    f"Timed out waiting for Monitor Monitor IPC socket after {startup_timeout:.1f}s."
                )
            time.sleep(0.1)
        self._connection = Client(str(self._socket_path), authkey=AUTHKEY)
        ready = self._request(
            {
                "op": "initialize",
                "checkpoint_path": str(checkpoint_path),
                "run_config_path": str(run_config_path),
                "max_new_tokens": int(max_new_tokens),
                "num_layers": int(num_layers),
                "transition_confirm_observations": int(transition_confirm_observations),
                "capture_subtask_layers": bool(capture_subtask_layers),
                "monitor_etg_decode_gate": self.monitor_etg_decode_gate,
                "numeric_stride": self.numeric_stride,
                "device": self.device,
            },
            timeout=900.0,
        )
        if ready.get("attention_backend") != "flash_attention_2":
            self.close()
            raise RuntimeError(
                f"Monitor worker did not activate FlashAttention 2: {ready.get('attention_backend')!r}"
            )
        self.hidden_dim = int(ready["hidden_dim"])
        if ready.get("monitor_etg_decode_gate", False) != self.monitor_etg_decode_gate:
            self.close()
            raise RuntimeError(
                "Monitor worker decoding protocol does not match the requested protocol."
            )
        if ready.get("numeric_stride") != self.numeric_stride:
            self.close()
            raise RuntimeError(
                "Monitor worker numeric stride does not match the requested stride."
            )
        self.runtime_receipt = dict(ready)
        atexit.register(self.close)

    def _request(
        self, request: dict[str, Any], *, timeout: float = 900.0
    ) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Monitor Monitor worker is closed.")
            self._connection.send(request)
            if not self._connection.poll(timeout):
                returncode = self._process.poll()
                raise TimeoutError(
                    f"Monitor Monitor worker did not respond: op={request.get('op')}, returncode={returncode}"
                )
            reply = self._connection.recv()
        if not bool(reply.get("ok", False)):
            raise RuntimeError(
                f"Monitor Monitor worker failed: op={request.get('op')}, error={reply.get('error')}"
            )
        return reply

    def train(self, mode: bool = True):
        del mode
        super().train(False)
        return self

    def to(self, *args, **kwargs):
        requested_device = kwargs.get("device")
        requested_dtype = kwargs.get("dtype")
        if requested_device is not None and str(requested_device) != self.device:
            raise ValueError(
                f"Monitor worker device is fixed at {self.device}, got {requested_device}."
            )
        if requested_dtype is not None and requested_dtype != self.dtype:
            raise ValueError(
                f"Monitor worker dtype is fixed at {self.dtype}, got {requested_dtype}."
            )
        return self

    def reset(self, batch_size: int = 1) -> None:
        if int(batch_size) != 1:
            raise ValueError("Monitor deployed worker requires batch size one.")
        with self._lock:
            self._request({"op": "reset"})
            self._last_sent_frame = -1
            self._last_pending_transition = None
            self.last_input_receipt = None
            self.last_decode_receipt = None
            self.last_source_history_receipt = None

    def enable_etg_language_gate(self) -> dict[str, Any]:
        reply = self._request({"op": "enable_etg_language_gate"})
        receipt = reply.get("language_generation")
        expected = {
            "mode": "etg_first",
            "numeric_stride": self.numeric_stride,
            "scheduled_language": False,
        }
        if receipt != expected:
            raise RuntimeError(
                f"Monitor worker did not confirm ETG-first decoding: {receipt!r}"
            )
        self.monitor_etg_decode_gate = True
        self.runtime_receipt["monitor_etg_decode_gate"] = True
        self.runtime_receipt["numeric_stride"] = self.numeric_stride
        self.language_generation_receipt = dict(receipt)
        return dict(receipt)

    def enable_transactional_monitor(self) -> None:
        self._request({"op": "enable_transactional_monitor"})
        self._last_pending_transition = None

    @property
    def pending_transition(self) -> dict[str, Any] | None:
        pending = self._last_pending_transition
        return None if pending is None else dict(pending)

    def commit_pending_transition(
        self, *, proposal_id: str, instruction: str, source_task_name: str
    ) -> MonitorCondition:
        reply = self._request(
            {
                "op": "commit_transition",
                "proposal_id": str(proposal_id),
                "instruction": str(instruction),
                "source_task_name": str(source_task_name),
            }
        )
        self._last_pending_transition = reply.get("pending_transition")
        return _deserialize_condition(reply["condition"])

    def repair_semantic_state(
        self, *, instruction: str, source_task_name: str, patch: dict[str, Any]
    ) -> MonitorCondition:
        reply = self._request(
            dict(
                op="repair_semantic_state",
                instruction=instruction,
                source_task_name=source_task_name,
                patch=patch,
            )
        )
        self._last_pending_transition = reply.get("pending_transition")
        self.last_input_receipt = reply.get("input_receipt")
        return _deserialize_condition(reply["condition"])

    def sync_gpt_memory(self, **patch):
        reply = self._request(dict(op="sync_gpt_memory", patch=patch))
        self._last_pending_transition = reply.get("pending_transition")
        return reply["memory"]

    def propose_after_gpt_completion(
        self, *, instruction, completed_subtasks, memory_version, source_task_name
    ):
        reply = self._request(
            dict(
                op="propose_after_gpt_completion",
                instruction=instruction,
                source_task_name=source_task_name,
                completed_subtasks=completed_subtasks,
                memory_version=memory_version,
            )
        )
        self.last_input_receipt = reply["proposal"]["input_receipt"]
        return reply["proposal"]

    def _source_request(
        self, frames: Sequence[Any], *, query_frame: int, operation: str, **fields: Any
    ) -> dict[str, Any]:
        with self._lock:
            start = self._last_sent_frame + 1
            images = _pack_source_frames(frames, start, query_frame)
            reply = self._request(
                dict(
                    op=operation,
                    query_frame=query_frame,
                    frame_start=start,
                    frames=images,
                    **fields,
                )
            )
            self._last_sent_frame = query_frame
            self.last_source_history_receipt = reply["source_history"]
            return reply

    def observe_source_frames(
        self, frames: Sequence[Any], *, query_frame: int
    ) -> dict[str, int]:
        """Flush complete, unbatched source history without numeric or language inference.

        Drain scheduled futures first. Call before an external semantic operation
        so that odd-frame handoffs use current RGB while numeric calls stay even.
        """
        reply = self._source_request(
            frames, query_frame=query_frame, operation="observe_source_frames"
        )
        return dict(reply["source_history"])

    @torch.inference_mode()
    def forward(
        self,
        tasks: Sequence[str],
        frames: Sequence[Any],
        states: Sequence[Any],
        history_indices: Sequence[torch.Tensor],
        source_task_names: Sequence[str] | None = None,
    ) -> MonitorCondition:
        del states
        if (
            len(tasks) != 1
            or len(frames) != 1
            or len(history_indices) != 1
            or (source_task_names is None)
            or (len(source_task_names) != 1)
        ):
            raise ValueError("Monitor deployed worker requires one complete sample.")
        query_frame = int(history_indices[0][-1].item())
        indices = history_indices[0].detach().cpu()
        if not torch.equal(indices, torch.arange(query_frame + 1, dtype=indices.dtype)):
            raise ValueError(
                "Monitor history indices must contain every native source frame."
            )
        reply = self._source_request(
            frames[0],
            query_frame=query_frame,
            operation="forward",
            instruction=str(tasks[0]),
            source_task_name=str(source_task_names[0]),
        )
        self._last_pending_transition = reply.get("pending_transition")
        self.last_input_receipt = reply.get("input_receipt")
        self.last_decode_receipt = reply.get("decode_receipt")
        return _deserialize_condition(reply["condition"])

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        try:
            self._request({"op": "shutdown"}, timeout=10.0)
        except Exception:
            pass
        self._closed = True
        try:
            self._connection.close()
        except Exception:
            pass
        try:
            self._process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=10.0)
        self._socket_path.unlink(missing_ok=True)


def _attention_backend(conditioner: FrozenMonitorConditioner) -> str:
    objects = [conditioner.model]
    current = conditioner.model
    for _ in range(4):
        current = getattr(current, "model", None)
        if current is None:
            break
        objects.append(current)
    for item in objects:
        config = getattr(item, "config", None)
        implementation = getattr(config, "_attn_implementation", None)
        if implementation:
            return str(implementation)
    return "unknown"


def _run_worker(socket_path: Path) -> None:
    from monitor.conditioner import FrozenMonitorConditioner

    socket_path.unlink(missing_ok=True)
    listener = Listener(str(socket_path), family="AF_UNIX", authkey=AUTHKEY)
    connection = listener.accept()
    conditioner: FrozenMonitorConditioner | None = None
    frame_history: list[np.ndarray] = []
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            operation = request.get("op")
            try:
                if operation == "initialize":
                    if conditioner is not None:
                        raise RuntimeError("Monitor worker was initialized twice.")
                    conditioner = FrozenMonitorConditioner(
                        checkpoint_path=request["checkpoint_path"],
                        run_config_path=request["run_config_path"],
                        max_new_tokens=int(request["max_new_tokens"]),
                        num_layers=int(request["num_layers"]),
                        transition_confirm_observations=int(
                            request["transition_confirm_observations"]
                        ),
                        capture_subtask_layers=bool(request["capture_subtask_layers"]),
                        monitor_etg_decode_gate=bool(
                            request.get("monitor_etg_decode_gate", False)
                        ),
                        numeric_stride=request["numeric_stride"],
                    )
                    conditioner.to(
                        device=str(request["device"]), dtype=torch.bfloat16
                    ).eval()
                    from monitor.attention import install

                    install(conditioner.model)
                    print(
                        "[Monitor_RUNTIME] exact within-forward attention-unpadding reuse enabled",
                        flush=True,
                    )
                    backend = _attention_backend(conditioner)
                    if backend != "flash_attention_2":
                        raise RuntimeError(
                            f"Pinned Monitor worker requires flash_attention_2, got {backend!r}."
                        )
                    connection.send(
                        {
                            "ok": True,
                            "hidden_dim": int(conditioner.hidden_dim),
                            "attention_backend": backend,
                            "torch_version": torch.__version__,
                            "monitor_etg_decode_gate": conditioner.monitor_etg_decode_gate,
                            "numeric_stride": conditioner.numeric_stride,
                        }
                    )
                elif operation == "reset":
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    conditioner.reset(1)
                    frame_history.clear()
                    connection.send({"ok": True})
                elif operation == "enable_etg_language_gate":
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    receipt = conditioner.enable_etg_language_gate()
                    connection.send({"ok": True, "language_generation": receipt})
                elif operation == "enable_transactional_monitor":
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    conditioner.enable_monitor_transactional_mode()
                    connection.send({"ok": True})
                elif operation in {"forward", "observe_source_frames"}:
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    query_frame = request["query_frame"]
                    updated_history = list(frame_history)
                    _append_source_frames(updated_history, request)
                    if operation == "observe_source_frames":
                        receipt = conditioner.observe_source_frames(
                            updated_history, query_frame=query_frame
                        )
                        frame_history = updated_history
                        connection.send({"ok": True, "source_history": receipt})
                        continue
                    conditioner._validate_monitor_numeric_query(query_frame)
                    indices = torch.arange(query_frame + 1, dtype=torch.long)
                    condition = conditioner(
                        tasks=[str(request["instruction"])],
                        frames=[tuple(updated_history)],
                        states=[()],
                        history_indices=[indices],
                        source_task_names=[str(request["source_task_name"])],
                    )
                    frame_history = updated_history
                    connection.send(
                        {
                            "ok": True,
                            "condition": _serialize_condition(condition),
                            "pending_transition": conditioner.monitor_pending_transition(),
                            "input_receipt": getattr(
                                conditioner, "_monitor_last_input_receipt", None
                            ),
                            "decode_receipt": getattr(
                                conditioner, "_monitor_last_decode_receipt", None
                            ),
                            "source_history": conditioner._monitor_source_receipt(),
                        }
                    )
                elif operation == "commit_transition":
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    condition = conditioner.commit_monitor_transition(
                        proposal_id=str(request["proposal_id"]),
                        task=str(request["instruction"]),
                        source_task_name=str(request["source_task_name"]),
                        frame_history=tuple(frame_history),
                    )
                    connection.send(
                        {
                            "ok": True,
                            "condition": _serialize_condition(condition),
                            "pending_transition": conditioner.monitor_pending_transition(),
                        }
                    )
                elif operation == "repair_semantic_state":
                    if conditioner is None:
                        raise RuntimeError("Monitor worker is not initialized.")
                    condition = conditioner.repair_monitor_state(
                        **request["patch"],
                        task=str(request["instruction"]),
                        source_task_name=str(request["source_task_name"]),
                        frame_history=tuple(frame_history),
                    )
                    connection.send(
                        dict(
                            ok=True,
                            condition=_serialize_condition(condition),
                            pending_transition=conditioner.monitor_pending_transition(),
                            input_receipt=getattr(
                                conditioner, "_monitor_last_input_receipt", None
                            ),
                        )
                    )
                elif operation == "sync_gpt_memory":
                    memory = conditioner.sync_gpt_memory(**request["patch"])
                    connection.send(
                        dict(
                            ok=True,
                            memory=memory,
                            pending_transition=conditioner.monitor_pending_transition(),
                        )
                    )
                elif operation == "propose_after_gpt_completion":
                    proposal = conditioner.propose_after_gpt_completion(
                        completed_subtasks=request["completed_subtasks"],
                        memory_version=request["memory_version"],
                        task=str(request["instruction"]),
                        source_task_name=str(request["source_task_name"]),
                        frame_history=tuple(frame_history),
                    )
                    connection.send(dict(ok=True, proposal=proposal))
                elif operation == "shutdown":
                    connection.send({"ok": True})
                    break
                else:
                    raise ValueError(f"Unknown Monitor worker operation: {operation!r}")
            except Exception as error:
                connection.send(
                    {"ok": False, "error": f"{type(error).__name__}: {error}"}
                )
    finally:
        connection.close()
        listener.close()
        socket_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    _run_worker(args.worker)


if __name__ == "__main__":
    main()
