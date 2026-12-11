"""Causal online counterpart of EventAnchorLatentStore (no environment labels)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import torch


class OnlineEventAnchors:
    def __init__(self, max_anchors: int = 3):
        if max_anchors != 3:
            raise ValueError("Audited deployment requires init + two rolling events.")
        self.max_anchors = max_anchors
        self.reset()

    def reset(self):
        self.pending_frames = OrderedDict()
        self.frames = OrderedDict()
        self.latents = {}
        self.last_source_step = -1
        self.last_key = None
        self.records = []

    def observe(self, step: int, cameras):
        if step in self.pending_frames or step <= self.last_source_step:
            raise RuntimeError(f"Duplicate/out-of-order event observation {step}.")
        self.pending_frames[int(step)] = cameras

    def consume(self, source_step: int, token_ids, *, current_step: int, subtask: str):
        """Use the source image, not the image at asynchronous completion time.

        Monitor aligned condition_index is interned by the exact subtask token IDs,
        so adjacent token-ID changes, not progress bins, define event frames.
        """
        source_step = int(source_step)
        if not self.last_source_step < source_step <= current_step:
            raise RuntimeError("Noncausal/out-of-order Progress source frame.")
        if source_step not in self.pending_frames:
            raise RuntimeError(f"Missing three-view source frame {source_step}.")
        key = tuple(int(x) for x in torch.as_tensor(token_ids).flatten().tolist())
        if not key:
            raise ValueError("Empty Monitor subtask condition.")
        changed = key != self.last_key
        if self.last_key is None and source_step != 0:
            raise RuntimeError("Init anchor must come from episode frame zero.")
        if changed:
            self.frames[source_step] = self.pending_frames[source_step]
            if len(self.frames) > self.max_anchors:
                removed = list(self.frames)[1]
                del self.frames[removed]
                self.latents.pop(removed, None)
            self.records.append(
                {
                    "source_step": source_step,
                    "consumed_at_step": int(current_step),
                    "current_subtask": str(subtask),
                    "retained_source_steps": list(self.frames),
                }
            )
        self.last_key = key
        self.last_source_step = source_step
        for step in list(self.pending_frames):
            if step <= source_step:
                del self.pending_frames[step]
        return changed

    def model_inputs(self, encode: Callable):
        if not self.frames or next(iter(self.frames)) != 0:
            raise RuntimeError("The fixed init anchor has not been captured.")
        for step, cameras in self.frames.items():
            if step not in self.latents:
                # encode returns [1,C,1,H,W]; immutable latent is reusable.
                self.latents[step] = encode(cameras).detach()
        steps = list(self.frames)
        anchors = torch.cat([self.latents[s] for s in steps], dim=2)
        valid = torch.ones((1, len(steps)), device=anchors.device, dtype=torch.bool)
        return anchors, valid, steps


class OnlineInitFrameAnchor(OnlineEventAnchors):
    """Keep the episode-start image when later subtask labels change."""

    def __init__(self):
        super().__init__(max_anchors=3)
        self.max_anchors = 1

    def consume(self, source_step: int, token_ids, *, current_step: int, subtask: str):
        if self.last_key is None:
            return super().consume(
                source_step, token_ids, current_step=current_step, subtask=subtask
            )
        source_step = int(source_step)
        if not self.last_source_step < source_step <= current_step:
            raise RuntimeError("Noncausal/out-of-order Progress source frame.")
        if source_step not in self.pending_frames:
            raise RuntimeError(f"Missing three-view source frame {source_step}.")
        self.last_key = tuple(
            int(x) for x in torch.as_tensor(token_ids).flatten().tolist()
        )
        if not self.last_key:
            raise ValueError("Empty Monitor subtask condition.")
        self.last_source_step = source_step
        for step in list(self.pending_frames):
            if step <= source_step:
                del self.pending_frames[step]
        return False


class OnlineInitRecentFrames:
    """Episode init plus t-8, masked for the first eight steps of each subtask."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = OrderedDict()
        self.latents = {}
        self.records = []
        self.current_step = -1
        self.last_source_step = -1
        self.last_key = None
        self.subtask_start = 0

    def observe(self, step, cameras):
        step = int(step)
        if step != self.current_step + 1:
            raise RuntimeError(
                "Recent-frame memory requires every control-step observation."
            )
        self.current_step = step
        self.frames[step] = cameras
        # Retain exactly init and the nine frames needed for an exact t-8 read.
        for old in list(self.frames):
            if old != 0 and old < step - 8:
                del self.frames[old]
                self.latents.pop(old, None)

    def consume(
        self,
        source_step,
        token_ids,
        *,
        current_step,
        subtask,
        subtask_id=None,
        allow_same_frame_transition=False,
    ):
        source_step, current_step = int(source_step), int(current_step)
        # finish_episode drains outstanding results after the last action, one
        # control step beyond the final observed frame. It adds no new image.
        same_frame = source_step == self.last_source_step
        if not (
            (
                self.last_source_step < source_step
                or (same_frame and allow_same_frame_transition)
            )
            and source_step <= self.current_step
            and self.current_step <= current_step <= self.current_step + 1
        ):
            raise RuntimeError("Noncausal/out-of-order subtask update.")
        tokens = tuple(int(x) for x in torch.as_tensor(token_ids).flatten().tolist())
        if not tokens:
            raise ValueError("Empty subtask condition.")
        key = (subtask_id, tokens)
        if same_frame and (
            self.last_key is None
            or subtask_id is None
            or self.last_key[0] is None
            or subtask_id != self.last_key[0] + 1
        ):
            raise RuntimeError(
                "A same-frame semantic commit must advance exactly one event instance."
            )
        changed = key != self.last_key
        if self.last_key is None and source_step != 0:
            raise RuntimeError("Initial condition must start at trajectory frame zero.")
        if changed:
            # The accepted condition comes from this observed frame. A delayed
            # response cannot make frames before that boundary valid history.
            self.subtask_start = source_step
            self.records.append(
                dict(
                    source_step=source_step,
                    consumed_at_step=current_step,
                    current_subtask=str(subtask),
                    subtask_id=subtask_id,
                )
            )
        self.last_key, self.last_source_step = key, source_step
        return changed

    def model_inputs(self, encode):
        if self.last_key is None or 0 not in self.frames:
            raise RuntimeError("Trajectory init and initial subtask must be recorded.")
        recent = self.current_step - 8
        valid_recent = recent >= self.subtask_start
        steps = [0, recent if valid_recent else -1]
        for step in set(s for s in steps if s >= 0):
            if step not in self.frames:
                raise RuntimeError(f"Missing exact history frame {step}.")
            if step not in self.latents:
                self.latents[step] = encode(self.frames[step]).detach()
        init = self.latents[0]
        z = self.latents[recent] if valid_recent else torch.zeros_like(init)
        return (
            torch.cat((init, z), dim=2),
            torch.tensor([[True, valid_recent]], device=init.device),
            steps,
        )
