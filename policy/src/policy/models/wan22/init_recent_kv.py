"""Full init + same-subtask t-8 tokens in the shared visual/action attention.

Memory uses clean, independent VAE frames. Init reads only init; recent reads
init and itself. The original current/future/action visibility stays intact.
Training recomputes all trainable DiT K/V; inference reuses the init prefix.
"""

import torch

from .init_frame_kv import InitFrameKVPolicy


class InitRecentKVPolicy(InitFrameKVPolicy):
    def configure_init_frame_kv(self, config):
        expected = dict(
            anchor_frames=1,
            recent_frames=1,
            recent_frame_offset=8,
            recent_frame_scope="subtask",
            gist_tokens=0,
            control_steps_per_latent=16,
            position_encoding="shared_video_3d_rope",
        )
        if dict(config) != expected:
            raise ValueError(
                "Expected complete trajectory init and within-subtask t-8."
            )
        super().configure_init_frame_kv(
            dict(
                anchor_frames=1,
                recent_frames=0,
                gist_tokens=0,
                control_steps_per_latent=16,
                position_encoding="shared_video_3d_rope",
            )
        )
        self.init_frame_kv_config = expected
        self._memory_subtask_start = None

    def training_loss(self, sample, tiled=False):
        self._memory_subtask_start = sample["memory_subtask_start"]
        try:
            return super().training_loss(sample, tiled=tiled)
        finally:
            self._memory_subtask_start = None

    def _validate_memory(self, indices, valid):
        batch = indices.shape[0]
        device = indices.device
        current = torch.as_tensor(self._init_current_frame, device=device).reshape(
            batch
        )
        if self._memory_subtask_start is None:
            raise ValueError(
                "Current subtask start is required to prevent history crossing its boundary."
            )
        start = torch.as_tensor(self._memory_subtask_start, device=device).reshape(
            batch
        )
        expected_valid = current - 8 >= start
        expected_recent = torch.where(expected_valid, current - 8, -1)
        if (
            indices.shape != (batch, 2)
            or valid.shape != (batch, 2)
            or not bool((start >= 0).all() and (start <= current).all())
            or not bool((indices[:, 0] == 0).all() and valid[:, 0].all())
            or not torch.equal(valid[:, 1].bool(), expected_valid)
            or not torch.equal(indices[:, 1], expected_recent)
        ):
            raise ValueError(
                "Memory must be trajectory frame zero and exact t-8 within the current subtask."
            )

    def _memory_freqs(self, pre, indices):
        _, height, width = pre["meta"]["grid_size"]
        time = indices.clamp_min(0).to(torch.float64)[:, :, None, None] / 16
        row = torch.arange(height, device=time.device)[None, None, :, None]
        col = torch.arange(width, device=time.device)[None, None, None, :]
        return self.shared_rope(time, row, col).reshape(
            indices.shape[0], -1, 1, sum(x.shape[1] for x in self.video_expert.freqs)
        )

    def _grouped_event_predictions(
        self,
        *,
        current_latents,
        event_anchor_latents,
        event_anchor_frame_indices,
        event_anchor_valid_mask,
        event_anchor_group_id,
        event_context,
        event_context_mask,
        action,
        timestep_action,
        noisy_action,
        progress_context,
        progress_context_mask,
        progress_modulations,
        fuse_vae_embedding_in_latents,
        noisy_future_latents=None,
        timestep_video=None,
    ):
        batch, device = current_latents.shape[0], current_latents.device
        if (
            event_anchor_latents.shape[2] != 2
            or noisy_action.shape[1] != 32
            or noisy_future_latents is None
        ):
            raise ValueError(
                "Require two full memory frames and original 32-control training targets."
            )
        self._validate_memory(event_anchor_frame_indices, event_anchor_valid_mask)
        # Base build_inputs deliberately keeps grouping metadata on CPU.
        # Here these two tensors also drive GPU RoPE and attention visibility.
        event_anchor_frame_indices = event_anchor_frame_indices.to(device=device)
        event_anchor_valid_mask = event_anchor_valid_mask.to(device=device)
        if self.video_expert.action_conditioned:
            raise ValueError("Require original action_conditioned=false.")
        # Joint projection of both clean frames avoids extra small GPU kernels.
        # Attention is causal between these frames, including in cached inference.
        mp = self.video_expert.pre_dit(
            x=event_anchor_latents,
            timestep=torch.zeros(batch, device=device, dtype=current_latents.dtype),
            context=event_context,
            context_mask=event_context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        vp = self.video_expert.pre_dit(
            x=torch.cat([current_latents, noisy_future_latents], dim=2),
            timestep=timestep_video,
            context=progress_context,
            context_mask=progress_context_mask,
            action=action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        ap = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=progress_context,
            context_mask=progress_context_mask,
        )
        times = self._frame_times(batch, device)
        mp["freqs"] = self._memory_freqs(mp, event_anchor_frame_indices)
        vp["freqs"] = self._video_freqs(vp, times)
        ap["freqs"] = self._action_freqs(times, noisy_action.shape[1])
        self._apply_progress_modulation(vp, "video", progress_modulations)
        self._apply_progress_modulation(ap, "action", progress_modulations)
        mx, vx, ax = mp["tokens"], vp["tokens"], ap["tokens"]
        nm, nv, na = mx.shape[1], vx.shape[1], ax.shape[1]
        p = nm // 2
        memory_mask = torch.ones(nm, nm, dtype=torch.bool, device=device)
        memory_mask[:p, p:] = False
        old = self._build_mot_attention_mask(nv, na, p, device)
        visible = event_anchor_valid_mask.bool().repeat_interleave(p, dim=1)
        mask = torch.cat(
            (visible[:, None].expand(-1, nv + na, -1), old[None].expand(batch, -1, -1)),
            dim=-1,
        )[:, None]
        payloads = [
            {"context": pre["context"], "mask": pre["context_mask"]}
            for pre in (mp, vp, ap)
        ]
        for layer in range(self.mot.num_layers):
            vb, ab = self.video_expert.blocks[layer], self.action_expert.blocks[layer]
            mi = self.mot._build_expert_attention_io(
                self.video_expert, vb, mx, mp["freqs"], mp["t_mod"]
            )
            vi = self.mot._build_expert_attention_io(
                self.video_expert, vb, vx, vp["freqs"], vp["t_mod"]
            )
            ai = self.mot._build_expert_attention_io(
                self.action_expert, ab, ax, ap["freqs"], ap["t_mod"]
            )
            mixed = self.mot._mixed_attention(
                torch.cat((vi[0], ai[0]), dim=1),
                torch.cat((mi[1], vi[1], ai[1]), dim=1),
                torch.cat((mi[2], vi[2], ai[2]), dim=1),
                mask,
            )
            # Final memory outputs are unused; their K/V above still get gradients.
            if layer + 1 < self.mot.num_layers:
                memory = self.mot._mixed_attention(mi[0], mi[1], mi[2], memory_mask)
                mx = self.mot._apply_post_with_optional_checkpoint(
                    vb, *mi[3:], memory, payloads[0]
                )
            vx = self.mot._apply_post_with_optional_checkpoint(
                vb, *vi[3:], mixed[:, :nv], payloads[1]
            )
            ax = self.mot._apply_post_with_optional_checkpoint(
                ab, *ai[3:], mixed[:, nv:], payloads[2]
            )
        return self.video_expert.post_dit(vx, vp)[
            :, :, 1:
        ], self.action_expert.post_dit(ax, ap)

    def _build_event_memory_cache(
        self,
        *,
        current_latents,
        event_anchor_latents,
        context,
        context_mask,
        fuse_vae_embedding_in_latents,
        event_anchor_valid_mask=None,
        event_memory_cache_key=None,
        event_memory_mask_mode="none",
    ):
        if current_latents.shape[0] != 1 or event_anchor_latents.shape[2] != 2:
            raise ValueError("Online cache requires one episode and two memory slots.")
        current = int(torch.as_tensor(self._init_current_frame).item())
        valid = torch.as_tensor(
            event_anchor_valid_mask, device=current_latents.device
        ).bool()
        indices = torch.tensor(
            [[0, current - 8 if bool(valid[0, 1]) else -1]],
            device=current_latents.device,
        )
        self._validate_memory(indices, valid)
        if event_memory_mask_mode != "none":
            raise ValueError(
                "Memory ablations are not enabled for init+recent deployment."
            )
        prefix, count, _ = self._event_prefix_for_inference(
            cache_key=event_memory_cache_key,
            event_anchor_latents=event_anchor_latents[:, :, :1],
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        if bool(valid[0, 1]):
            pre = self.video_expert.pre_dit(
                x=event_anchor_latents[:, :, 1:],
                timestep=torch.zeros(
                    1, device=current_latents.device, dtype=current_latents.dtype
                ),
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
            pre["freqs"] = self._video_freqs(pre, indices[:, 1].to(torch.float64) / 16)
            n = pre["tokens"].shape[1]
            prefix = self.mot.append_video_with_cache(
                pre["tokens"],
                pre["freqs"],
                pre["t_mod"],
                {"context": pre["context"], "mask": pre["context_mask"]},
                prefix,
                torch.ones(
                    n, count + n, dtype=torch.bool, device=current_latents.device
                ),
                count,
            )
            count += n
        if self._init_current_proprio is not None:
            proprio = torch.as_tensor(
                self._init_current_proprio, device=context.device, dtype=context.dtype
            )
            context, context_mask = self._append_proprio_to_context(
                context, context_mask, proprio.reshape(1, -1)
            )
        pre = self.video_expert.pre_dit(
            x=current_latents,
            timestep=torch.zeros(
                1, device=current_latents.device, dtype=current_latents.dtype
            ),
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        pre["freqs"] = self._video_freqs(
            pre, self._frame_times(1, current_latents.device)
        )
        n = pre["tokens"].shape[1]
        cache = self.mot.append_video_with_cache(
            pre["tokens"],
            pre["freqs"],
            pre["t_mod"],
            {"context": pre["context"], "mask": pre["context_mask"]},
            prefix,
            torch.ones(n, count + n, dtype=torch.bool, device=current_latents.device),
            count,
        )
        return cache, count + n

    @torch.no_grad()
    def infer_action(self, *args, current_subtask_start=None, **kwargs):
        if current_subtask_start is None:
            raise ValueError("Pass current_subtask_start to keep t-8 within subtask.")
        self._memory_subtask_start = [int(current_subtask_start)]
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._memory_subtask_start = None
