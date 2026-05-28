import dataclasses
import enum
from typing import Generic, TypeVar, Union

import numpy as np
import torch

import openpi_value.shared.array_typing as at

ArrayT = TypeVar("ArrayT", bound=np.ndarray | torch.Tensor)


class ModelType(enum.Enum):
    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


IMAGE_RESOLUTION = (224, 224)


@dataclasses.dataclass
class Observation(Generic[ArrayT]):
    images: dict[str, ArrayT]
    image_masks: dict[str, ArrayT]
    state: ArrayT
    tokenized_prompt: ArrayT | None = None
    tokenized_prompt_mask: ArrayT | None = None
    token_ar_mask: ArrayT | None = None
    token_loss_mask: ArrayT | None = None
    episode_index: ArrayT | None = None
    frame_index: Union[ArrayT, None] = None
    frame_index_progress: Union[ArrayT, None] = None
    is_failure_data: ArrayT | None = None
    progress_loss_mask: ArrayT | None = None
    td_loss_mask: ArrayT | None = None
    is_infer_data: ArrayT | None = None
    episode_length: Union[ArrayT, None] = None
    action_advantage: Union[ArrayT, None] = None
    action_advantage_original: Union[ArrayT, None] = None
    image_original: dict[str, ArrayT] | None = None
    inferred_action: Union[ArrayT, None] = None
    noise: ArrayT | None = None

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")

        if "image" in data:
            img_key = "image"
        else:
            raise ValueError("No image key found in observation.")

        for key in data[img_key]:
            if data[img_key][key].dtype == np.uint8:
                data[img_key][key] = data[img_key][key].astype(np.float32) / 255.0 * 2.0 - 1.0
            elif hasattr(data[img_key][key], "dtype") and data[img_key][key].dtype == torch.uint8:
                data[img_key][key] = data[img_key][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0

        if data.get("noise", None) is not None:
            if len(data["noise"].shape) == 2 and data["noise"].shape[1] == 700:
                data["noise"] = data["noise"].reshape(data["noise"].shape[0], 1, 50, 14)
            elif len(data["noise"].shape) == 2 and data["noise"].shape[1] == 50:
                data["noise"] = data["noise"].unsqueeze(1)

        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
            frame_index=data.get("frame_index"),
            frame_index_progress=data.get("frame_index_progress"),
            is_failure_data=data.get("is_failure_data"),
            progress_loss_mask=data.get("progress_loss_mask"),
            td_loss_mask=data.get("td_loss_mask"),
            is_infer_data=data.get("is_infer_data"),
            episode_length=data.get("episode_length"),
            action_advantage=data.get("action_advantage"),
            action_advantage_original=data.get("action_advantage_original"),
            image_original=data.get("image_original"),
            episode_index=data.get("episode_index"),
            inferred_action=data.get("inferred_action"),
            noise=data.get("noise"),
        )

    def drop_images(self, image_keys):
        for key in image_keys:
            self.images.pop(key, None)
            self.image_masks.pop(key, None)
