"""Current InitRecentKV Policy provider port; model code and weights are external."""

import json
import os
from pathlib import Path


def create_system0(usr_args):
    arguments = dict(usr_args)
    receipt_path = arguments.pop("provider_receipt_path", None)
    if arguments.pop("system05_protocol", None) is not None:
        raise ValueError(
            "system05_protocol was removed; use the standard monitor provider"
        )
    from policy.provider import get_model

    model = get_model(arguments)
    if not (
        model.init_recent_frames
        and model.init_frame_kv_enabled
        and type(model.model).__name__ == "InitRecentKVPolicy"
        and model.model.init_frame_kv_config["recent_frame_offset"] == 8
        and type(model.event_anchors).__name__ == "OnlineInitRecentFrames"
    ):
        raise RuntimeError(
            "External Policy does not match the deployed InitRecentKV/recent8 model"
        )
    receipt = dict(
        checkpoint=str(model.checkpoint_path),
        run_dir=str(model.run_dir),
        model_class=type(model.model).__name__,
        policy_class=type(model).__name__,
        online_memory_class=type(model.event_anchors).__name__,
        init_recent_config=model.model.init_frame_kv_config,
        event_memory_mask_mode=model.event_memory_mask_mode,
        host_semantic_boundary_sync=True,
        strict_checkpoint_load=True,
        action_horizon=model.action_horizon,
        replan_steps=model.replan_steps,
        num_inference_steps=model.num_inference_steps,
        progress_stride=getattr(
            model, "progress_stride", arguments.get("progress_stride")
        ),
        inference_seed=getattr(
            model, "inference_seed", arguments.get("inference_seed")
        ),
    )
    model.standalone_provider_receipt = receipt
    if receipt_path:
        from event_trigger.paths import PROJECT_ROOT

        target = Path(receipt_path).expanduser().resolve()
        if target.is_relative_to(PROJECT_ROOT):
            raise ValueError("Provider receipts belong outside the source tree")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt, indent=2) + "\n")
    active = os.environ.get("EVENT_TRIGGER_ACTIVE_RUN")
    if active:
        from event_trigger.paths import PROJECT_ROOT

        target = Path(active).resolve()
        if (
            target.is_relative_to(PROJECT_ROOT)
            or not (target / "launch_manifest.json").is_file()
        ):
            raise ValueError(
                "Loaded-model receipt requires the active external frozen run"
            )
        from event_trigger.launcher.local_channel import atomic

        atomic(target / "loaded_model_receipt.json", receipt)
    return model
