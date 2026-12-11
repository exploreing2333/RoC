from __future__ import annotations
import tempfile
import uuid
from pathlib import Path
from typing import List, Dict, Union
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from .base import BaseCollator
from .utils import write_mp4

MAX_IMAGE_SIDE = 480
MAX_IMAGE_PIXELS = 1024 * 1024


def _resize_pil(
    pil: Image.Image, max_side: int = MAX_IMAGE_SIDE, max_pixels: int = MAX_IMAGE_PIXELS
) -> Image.Image:
    pil = pil.convert("RGB")
    (w, h) = pil.size
    scale_side = min(1.0, max_side / float(max(w, h)))
    scale_area = (max_pixels / float(w * h)) ** 0.5 if w * h > max_pixels else 1.0
    scale = min(scale_side, scale_area)
    if scale < 1.0:
        (nw, nh) = (max(1, int(w * scale)), max(1, int(h * scale)))
        pil = pil.resize((nw, nh), resample=Image.BICUBIC)
    return pil


class RBMBatchCollator(BaseCollator):
    def __init__(
        self,
        processor,
        tokenizer=None,
        max_length: int = 1024,
        resized_height: int = 128,
        resized_width: int = 128,
        base_model_id: str = None,
        load_embeddings: bool = False,
        use_multi_image: bool = False,
        prog_pref: bool = False,
        use_per_frame_progress_token: bool = False,
        shuffle_progress_frames: bool = False,
        inference: bool = False,
        **kwargs,
    ):
        super().__init__(
            processor=processor,
            tokenizer=tokenizer,
            max_length=max_length,
            resized_height=resized_height,
            resized_width=resized_width,
            base_model_id=base_model_id,
            load_embeddings=load_embeddings,
            **kwargs,
        )
        self.use_multi_image = use_multi_image
        self.prog_pref = prog_pref
        self.use_per_frame_progress_token = use_per_frame_progress_token
        if self.use_per_frame_progress_token and (not self.use_multi_image):
            raise ValueError(
                "use_per_frame_progress_token=True requires use_multi_image=True. Per-frame progress tokens can only be added in multi-image mode."
            )
        self.shuffle_progress_frames = shuffle_progress_frames
        self.inference = inference

    def _prepare_frames_for_conversation(
        self, frames: List, prefix: str = "tmp"
    ) -> tuple[Union[List, str], dict]:
        """
        Prepare frames for conversation based on use_multi_image flag.

        Args:
            frames: List of PIL Images
            prefix: Prefix for temporary video file (if needed)

        Returns:
            tuple: (video_field, content_extras)
                - video_field: Either list of PIL Images (if use_multi_image) or video file path (str)
                - content_extras: Dictionary with resized_height/width or empty dict
        """
        if self.use_multi_image:
            content_extras = {}
            return (frames, content_extras)
        elif "Qwen" in self.base_model_id or "Molmo" in self.base_model_id:
            if self.resized_height is not None and self.resized_width is not None:
                content_extras = {
                    "resized_height": self.resized_height,
                    "resized_width": self.resized_width,
                }
            else:
                frames = [_resize_pil(frame) for frame in frames]
                content_extras = {}
            return (frames, content_extras)
        elif "SmolVLM" in self.base_model_id:
            frames = [_resize_pil(frame) for frame in frames]
            unique_id = uuid.uuid4().hex
            tmp = Path(tempfile.gettempdir()) / f"{prefix}_{unique_id}.mp4"
            write_mp4(frames, tmp, fps=1)
            return (str(tmp), {})
        else:
            return (frames, {})

    def _add_vision_content_to_list(
        self,
        content_list: List[Dict],
        frames_or_video: Union[List, str],
        content_extras: dict,
    ) -> None:
        """
        Add vision content (images or video) to a content list.

        Args:
            content_list: List to append vision content to
            frames_or_video: Either list of PIL Images (if use_multi_image) or video file path (str)
            content_extras: Dictionary with additional content parameters
        """
        if self.use_multi_image:
            for img in frames_or_video:
                content_list.append({"type": "image", "image": img, **content_extras})
                if self.use_per_frame_progress_token:
                    content_list.append({"type": "text", "text": "<|prog_token|>"})
        else:
            content_list.append(
                {
                    "type": "video",
                    "video": frames_or_video,
                    "sample_fps": 1.0,
                    **content_extras,
                }
            )

    def _process_conversation(
        self, conversations: List[List[Dict]], add_generation_prompt: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Process a list of conversations into a batch of inputs.

        Args:
            conversations: List of conversations
            add_generation_prompt: Whether to add generation prompt (otherwise conversation will be closed with </im_end> token)
        Returns:
            Batch of inputs
        """
        texts = [
            self.processor.apply_chat_template(
                msg,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                add_vision_id=True,
                enable_thinking=False,
                fps=1,
            )
            for msg in conversations
        ]
        is_qwen3 = True
        process_kwargs = {
            "return_video_kwargs": True,
            "return_video_metadata": is_qwen3,
        }
        if (
            is_qwen3
            and hasattr(self.processor, "image_processor")
            and hasattr(self.processor.image_processor, "patch_size")
        ):
            process_kwargs["image_patch_size"] = (
                self.processor.image_processor.patch_size
            )
        (image_inputs, video_inputs, video_kwargs) = process_vision_info(
            conversations, **process_kwargs
        )
        if is_qwen3 and video_inputs is not None and (len(video_inputs) > 0):
            if isinstance(video_inputs[0], tuple) and len(video_inputs[0]) == 2:
                (videos, video_metadatas) = zip(*video_inputs)
                (videos, video_metadatas) = (list(videos), list(video_metadatas))
            else:
                videos = video_inputs
                video_metadatas = None
        else:
            videos = video_inputs if video_inputs else None
            video_metadatas = None
        processor_kwargs = {
            "text": texts,
            "images": image_inputs,
            "padding": True,
            "truncation": False,
            "return_tensors": "pt",
            "do_resize": False,
        }
        if videos is not None:
            processor_kwargs["videos"] = videos
        if is_qwen3:
            if video_metadatas is not None:
                processor_kwargs["video_metadata"] = video_metadatas
            if video_kwargs:
                processor_kwargs.update(video_kwargs)
        batch_inputs = self.processor(**processor_kwargs)
        return batch_inputs
