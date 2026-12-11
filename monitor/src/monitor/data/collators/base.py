"""Shared interface for visual progress batches."""

from monitor.data.dataset_types import ProgressSample


class BaseCollator:
    def __init__(
        self,
        processor,
        tokenizer=None,
        max_length=4096,
        resized_height=None,
        resized_width=None,
        base_model_id=None,
        load_embeddings=False,
        **kwargs,
    ):
        self.processor = processor
        self.tokenizer = tokenizer or processor.tokenizer
        self.max_length = max_length
        self.resized_height = resized_height
        self.resized_width = resized_width
        self.base_model_id = base_model_id
        self.load_embeddings = load_embeddings

    def __call__(self, samples):
        samples = [ProgressSample(**s) if isinstance(s, dict) else s for s in samples]
        if not samples or any(not isinstance(s, ProgressSample) for s in samples):
            raise ValueError("Expected a nonempty batch of ProgressSample objects")
        return dict(
            progress_inputs=self._process_progress_batch(samples),
            num_progress=len(samples),
            num_preferences=0,
        )
