"""Worker-local model ownership; episode evidence is reset before every lease."""

from copy import deepcopy
import os
import time


class ResidentModels:
    def __init__(self):
        self.model = None
        self.key = None
        self.leased = False
        self.loads = 0
        self.episodes = 0
        self.receipt = {}

    def acquire(self, key, create):
        if self.leased:
            raise RuntimeError("A resident worker can own only one active episode")
        if self.model is not None and key != self.key:
            raise RuntimeError(
                "Resident model configuration changed; start a new worker"
            )
        started = time.monotonic()
        reused = self.model is not None
        if not reused:
            self.model = create()
            self.key = deepcopy(key)
            self.loads += 1
        self.leased = True
        self.receipt = dict(
            worker_pid=os.getpid(),
            weights_reused=reused,
            model_load_count=self.loads,
            acquire_seconds=time.monotonic() - started,
        )
        return self.model

    def reset(self, model, episode_index):
        if model is not self.model or not self.leased:
            raise RuntimeError("Episode reset requires the current model lease")
        started = time.monotonic()
        # The provider drains asynchronous work and resets all episode state.
        model.reset_episode(episode_index)
        if getattr(model, "episode_index", episode_index) != episode_index:
            raise RuntimeError(
                "Resident reset did not restore the exact cohort episode index"
            )
        # Check provider-owned reset results, without rewriting its RNG formula,
        # private generators or semantic implementation.
        for name in (
            "pending_actions",
            "_progress_futures",
            "vae_history",
            "_streaming_pending_vae_frames",
            "progress_head_history",
            "progress_state_history",
            "endpose_state_history",
            "_episode_progress_records",
            "_episode_action_records",
            "_event_injections",
            "_event_images",
            "_memory_physical_trace",
            "_diagnostic_snapshots",
        ):
            if len(getattr(model, name, ())):
                raise RuntimeError("Resident reset retained episode state: " + name)
        for name in ("step_count", "inference_count"):
            if getattr(model, name, 0) != 0:
                raise RuntimeError("Resident reset retained episode cursor: " + name)
        for name in (
            "_latest_progress_condition",
            "_latched_progress_condition",
            "_deferred_progress_committed_idx",
            "_ensemble_committed_idx",
            "_action_committed_idx",
            "_task_env",
            "_last_action_inference_seed",
        ):
            if getattr(model, name, None) is not None:
                raise RuntimeError("Resident reset retained episode binding: " + name)
        if getattr(model.conditioner, "_last_sent_frame", -1) != -1:
            raise RuntimeError(
                "Resident System0.5 reset retained the previous source-frame cursor"
            )
        activate = getattr(model.conditioner, "enable_etg_language_gate", None)
        if callable(activate):
            receipt = activate()
            expected = dict(
                mode="etg_first",
                numeric_stride=model.progress_stride,
                scheduled_language=False,
            )
            if not isinstance(receipt, dict) or any(
                receipt.get(k) != v for k, v in expected.items()
            ):
                raise RuntimeError(
                    "Resident episode did not confirm ETG-first activation after reset"
                )
            model.conditioner.language_generation_receipt = dict(receipt)
            self.receipt["post_reset_language_generation"] = dict(receipt)
        self.episodes += 1
        self.receipt.update(
            episode_index=episode_index,
            reset_count=self.episodes,
            reset_seconds=time.monotonic() - started,
        )

    def release(self, model):
        if model is not self.model or not self.leased:
            raise RuntimeError("Model release does not match the active episode")
        # No outstanding inference may retain an old environment or later commit
        # into a new episode. The next checkout resets all observation/memory state.
        model.finish_episode()
        if getattr(model, "_progress_futures", {}):
            raise RuntimeError("Resident release retained asynchronous progress work")
        model._task_env = None
        self.leased = False

    def close(self):
        model, self.model = self.model, None
        if model is None:
            return
        try:
            model.finish_episode()
        finally:
            try:
                executor = getattr(model, "_progress_executor", None)
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
            finally:
                model.conditioner.close()
                self.leased = False
