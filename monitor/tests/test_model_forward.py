import torch
from types import SimpleNamespace
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from monitor.models.subtask_rbm import SubtaskRBM
from monitor.configs.experiment_configs import ModelConfig


class Tokenizer:
    unk_token_id = 0
    vocabulary = {
        name: i + 3
        for i, name in enumerate(
            [
                "<|prog_token|>",
                "<|instruction_token|>",
                "<|plan_token|>",
                "<|done_token|>",
                "<|subtask_ground_token|>",
                "keep",
                "advance",
                "rollback",
                "complete",
                "true",
                "false",
            ]
        )
    }

    def convert_tokens_to_ids(self, name):
        return self.vocabulary.get(name, 0)

    def encode(self, text, **kw):
        return [self.convert_tokens_to_ids(text)]


def test_tiny_monitor_forward_backward_and_gate_causality():
    tokenizer = Tokenizer()
    cfg = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    cfg._attn_implementation = "sdpa"
    model = SubtaskRBM(
        cfg,
        processor=None,
        tokenizer=tokenizer,
        model_config=ModelConfig(
            model_type="subtask_rbm",
            progress_loss_type="discrete",
            progress_discrete_bins=10,
            use_causal_etg_decision=True,
            causal_etg_binary_advance=True,
            use_success_head=False,
        ),
    )
    ids = torch.tensor([[1, 20, 3, 21, 6, 22, 23, 2]])
    output = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        labels=ids,
        planner_protocol_id=torch.tensor([6]),
        sample_type="progress",
    )
    assert output.progress_logits.shape == (1, 1, 10)
    assert output.etg_decision_logits.shape == (1, 2)
    loss = (
        output.progress_logits.square().mean()
        + output.etg_decision_logits.square().mean()
        + output.lm_loss
    )
    loss.backward()
    assert model.progress_head[0].weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        original = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            planner_protocol_id=torch.tensor([6]),
            sample_type="progress",
        )
        changed = ids.clone()
        changed[:, 3] = 24
        alternate = model(
            input_ids=changed,
            attention_mask=torch.ones_like(ids),
            planner_protocol_id=torch.tensor([6]),
            sample_type="progress",
        )
        torch.testing.assert_close(
            original.etg_decision_logits, alternate.etg_decision_logits, rtol=0, atol=0
        )
