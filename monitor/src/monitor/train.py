"""Train the monitor on a portable prepared JSONL dataset."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from transformers import TrainingArguments
    from monitor.configs.experiment_configs import ModelConfig, LossConfig
    from monitor.utils.setup_utils import setup_model_and_processor
    from monitor.data.collators.subtask_rbm import SubtaskRBMBatchCollator
    from monitor.dataset import ProgressDataset
    from monitor.trainers.subtask_rbm_trainer import SubtaskRBMTrainer

    raw = yaml.safe_load(args.config.read_text())
    model_config = ModelConfig(**raw["model"])
    tokenizer, processor, model = setup_model_and_processor(
        model_config, hf_model_id=str(args.checkpoint) if args.checkpoint else ""
    )
    model.model.model.visual.requires_grad_(model_config.train_vision_encoder)
    model.model.model.language_model.requires_grad_(model_config.train_language_model)
    model.progress_head.requires_grad_(model_config.train_progress_head)
    config = SimpleNamespace(
        model=model_config,
        loss=LossConfig(**raw.get("loss", {})),
        data=SimpleNamespace(**raw.get("data", {})),
    )
    collator = SubtaskRBMBatchCollator(
        processor=processor,
        tokenizer=tokenizer,
        base_model_id=model_config.base_model_id,
        max_length=4096,
        use_multi_image=True,
        use_per_frame_progress_token=True,
        dense_current_subtask_conditioning=True,
        causal_language_schema="current_subtask_memory_update",
        uniform_terminal_prompt=True,
        event_instance_memory=bool(
            raw.get("data", {}).get("event_instance_memory", False)
        ),
    )
    options = dict(raw.get("training", {}))
    options.update(
        output_dir=str(args.output), remove_unused_columns=False, report_to=[]
    )
    trainer = SubtaskRBMTrainer(
        model=model,
        args=TrainingArguments(**options),
        config=config,
        train_dataset=ProgressDataset(args.dataset),
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model()
    processor.save_pretrained(args.output)
    (args.output / "monitor.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))


if __name__ == "__main__":
    main()
