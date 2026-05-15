#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import collections
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import (
    Transform,
    functional as F,  # noqa: N812
)


class RandomSubsetApply(Transform):
    """Apply a random subset of N transformations from a list of transformations.

    Args:
        transforms: list of transformations.
        p: represents the multinomial probabilities (with no replacement) used for sampling the transform.
            If the sum of the weights is not 1, they will be normalized. If ``None`` (default), all transforms
            have the same probability.
        n_subset: number of transformations to apply. If ``None``, all transforms are applied.
            Must be in [1, len(transforms)].
        random_order: apply transformations in a random order.
    """

    def __init__(
        self,
        transforms: Sequence[Callable],
        p: list[float] | None = None,
        n_subset: int | None = None,
        random_order: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(transforms, Sequence):
            raise TypeError("Argument transforms should be a sequence of callables")
        if p is None:
            p = [1] * len(transforms)
        elif len(p) != len(transforms):
            raise ValueError(
                f"Length of p doesn't match the number of transforms: {len(p)} != {len(transforms)}"
            )

        if n_subset is None:
            n_subset = len(transforms)
        elif not isinstance(n_subset, int):
            raise TypeError("n_subset should be an int or None")
        elif not (1 <= n_subset <= len(transforms)):
            raise ValueError(f"n_subset should be in the interval [1, {len(transforms)}]")

        self.transforms = transforms
        total = sum(p)
        self.p = [prob / total for prob in p]
        self.n_subset = n_subset
        self.random_order = random_order

        self.selected_transforms = None

    def forward(self, *inputs: Any) -> Any:
        needs_unpacking = len(inputs) > 1

        selected_indices = torch.multinomial(torch.tensor(self.p), self.n_subset)
        if not self.random_order:
            selected_indices = selected_indices.sort().values

        self.selected_transforms = [self.transforms[i] for i in selected_indices]

        for transform in self.selected_transforms:
            outputs = transform(*inputs)
            inputs = outputs if needs_unpacking else (outputs,)

        return outputs

    def extra_repr(self) -> str:
        return (
            f"transforms={self.transforms}, "
            f"p={self.p}, "
            f"n_subset={self.n_subset}, "
            f"random_order={self.random_order}"
        )


class SharpnessJitter(Transform):
    """Randomly change the sharpness of an image or video.

    Similar to a v2.RandomAdjustSharpness with p=1 and a sharpness_factor sampled randomly.
    While v2.RandomAdjustSharpness applies — with a given probability — a fixed sharpness_factor to an image,
    SharpnessJitter applies a random sharpness_factor each time. This is to have a more diverse set of
    augmentations as a result.

    A sharpness_factor of 0 gives a blurred image, 1 gives the original image while 2 increases the sharpness
    by a factor of 2.

    If the input is a :class:`torch.Tensor`,
    it is expected to have [..., 1 or 3, H, W] shape, where ... means an arbitrary number of leading dimensions.

    Args:
        sharpness: How much to jitter sharpness. sharpness_factor is chosen uniformly from
            [max(0, 1 - sharpness), 1 + sharpness] or the given
            [min, max]. Should be non negative numbers.
    """

    def __init__(self, sharpness: float | Sequence[float]) -> None:
        super().__init__()
        self.sharpness = self._check_input(sharpness)

    def _check_input(self, sharpness):
        if isinstance(sharpness, (int | float)):
            if sharpness < 0:
                raise ValueError("If sharpness is a single number, it must be non negative.")
            sharpness = [1.0 - sharpness, 1.0 + sharpness]
            sharpness[0] = max(sharpness[0], 0.0)
        elif isinstance(sharpness, collections.abc.Sequence) and len(sharpness) == 2:
            sharpness = [float(v) for v in sharpness]
        else:
            raise TypeError(f"{sharpness=} should be a single number or a sequence with length 2.")

        if not 0.0 <= sharpness[0] <= sharpness[1]:
            raise ValueError(f"sharpness values should be between (0., inf), but got {sharpness}.")

        return float(sharpness[0]), float(sharpness[1])

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        sharpness_factor = torch.empty(1).uniform_(self.sharpness[0], self.sharpness[1]).item()
        return {"sharpness_factor": sharpness_factor}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        sharpness_factor = params["sharpness_factor"]
        return self._call_kernel(F.adjust_sharpness, inpt, sharpness_factor=sharpness_factor)


@dataclass
class ImageTransformConfig:
    """
    For each transform, the following parameters are available:
      weight: This represents the multinomial probability (with no replacement)
            used for sampling the transform. If the sum of the weights is not 1,
            they will be normalized.
      type: The name of the class used. This is either a class available under torchvision.transforms.v2 or a
            custom transform defined here.
      kwargs: Lower & upper bound respectively used for sampling the transform's parameter
            (following uniform distribution) when it's applied.
    """

    weight: float = 1.0
    type: str = "Identity"
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageTransformsConfig:
    """
    These transforms are all using standard torchvision.transforms.v2
    You can find out how these transformations affect images here:
    https://pytorch.org/vision/0.18/auto_examples/transforms/plot_transforms_illustrations.html
    We use a custom RandomSubsetApply container to sample them.
    """

    # Set this flag to `true` to enable transforms during training
    enable: bool = False
    # This is the maximum number of transforms (sampled from these below) that will be applied to each frame.
    # It's an integer in the interval [1, number_of_available_transforms].
    max_num_transforms: int = 3
    # By default, transforms are applied in Torchvision's suggested order (shown below).
    # Set this to True to apply them in a random order.
    random_order: bool = False
    tfs: dict[str, ImageTransformConfig] = field(
        default_factory=lambda: {
            "brightness": ImageTransformConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"brightness": (0.8, 1.2)},
            ),
            "contrast": ImageTransformConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"contrast": (0.8, 1.2)},
            ),
            "saturation": ImageTransformConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"saturation": (0.5, 1.5)},
            ),
            "hue": ImageTransformConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"hue": (-0.05, 0.05)},
            ),
            "sharpness": ImageTransformConfig(
                weight=1.0,
                type="SharpnessJitter",
                kwargs={"sharpness": (0.5, 1.5)},
            ),
            "affine": ImageTransformConfig(
                weight=1.0,
                type="RandomAffine",
                kwargs={"degrees": (-5.0, 5.0), "translate": (0.05, 0.05)},
            ),
        }
    )


def make_transform_from_config(cfg: ImageTransformConfig):
    if cfg.type == "SharpnessJitter":
        return SharpnessJitter(**cfg.kwargs)

    transform_cls = getattr(v2, cfg.type, None)
    if isinstance(transform_cls, type) and issubclass(transform_cls, Transform):
        return transform_cls(**cfg.kwargs)

    raise ValueError(
        f"Transform '{cfg.type}' is not valid. It must be a class in "
        f"torchvision.transforms.v2 or 'SharpnessJitter'."
    )


class ImageTransforms(Transform):
    """A class to compose image transforms based on configuration."""

    def __init__(self, cfg: ImageTransformsConfig) -> None:
        super().__init__()
        self._cfg = cfg

        self.weights = []
        self.transforms = {}
        for tf_name, tf_cfg in cfg.tfs.items():
            if tf_cfg.weight <= 0.0:
                continue

            self.transforms[tf_name] = make_transform_from_config(tf_cfg)
            self.weights.append(tf_cfg.weight)

        n_subset = min(len(self.transforms), cfg.max_num_transforms)
        if n_subset == 0 or not cfg.enable:
            self.tf = v2.Identity()
        else:
            self.tf = RandomSubsetApply(
                transforms=list(self.transforms.values()),
                p=self.weights,
                n_subset=n_subset,
                random_order=cfg.random_order,
            )

    def forward(self, *inputs: Any) -> Any:
        return self.tf(*inputs)


def resolve_crop_camera_keys(camera_keys: list[str], select: str) -> frozenset[str]:
    """Resolve which feature keys receive the fixed spatial crop.

    ``select`` is either the literal ``all`` (case-insensitive) or a comma-separated list of
    tokens. Each token matches either a full key in ``camera_keys`` or the unique last segment
    suffix (e.g. ``base`` for ``observation.images.base``).
    """
    s = select.strip()
    if s.lower() == "all":
        return frozenset(camera_keys)
    parts = [p.strip() for p in s.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError("'crop_camera_select' must be non-empty and must not contain empty tokens.")
    resolved: set[str] = set()
    for p in parts:
        if p in camera_keys:
            resolved.add(p)
            continue
        matches = [k for k in camera_keys if k.rsplit(".", 1)[-1] == p]
        if len(matches) == 0:
            suffixes = sorted({k.rsplit(".", 1)[-1] for k in camera_keys})
            raise ValueError(
                f"No camera matches crop_camera_select token {p!r}. "
                f"Known keys: {camera_keys}. Suffixes: {suffixes}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous crop_camera_select token {p!r}; matches more than one key: {matches}"
            )
        resolved.add(matches[0])
    return frozenset(resolved)


def _spatial_hw_for_crop(inpt: Any) -> tuple[int, int]:
    """Return (height, width) for a single PIL image or rank-3 tensor (CHW or HWC)."""
    from PIL import Image as PILImage

    if isinstance(inpt, PILImage.Image):
        return inpt.height, inpt.width
    if isinstance(inpt, torch.Tensor):
        if inpt.dim() != 3:
            raise ValueError(f"Expected rank-3 image tensor, got shape={tuple(inpt.shape)}")
        if inpt.shape[0] in (1, 3, 4):
            return int(inpt.shape[1]), int(inpt.shape[2])
        if inpt.shape[-1] in (1, 3, 4):
            return int(inpt.shape[0]), int(inpt.shape[1])
    raise TypeError(f"Unsupported image type for crop: {type(inpt)}")


class FixedSpatialCrop:
    """Fixed ROI in decoded pixel space; the same box is applied to each selected camera stream."""

    def __init__(self, top: int, left: int, height: int, width: int) -> None:
        self.top = int(top)
        self.left = int(left)
        self.height = int(height)
        self.width = int(width)

    def __call__(self, inpt: Any) -> Any:
        h, w = _spatial_hw_for_crop(inpt)
        if self.left + self.width > w or self.top + self.height > h:
            raise ValueError(
                f"Crop box (left={self.left}, top={self.top}, width={self.width}, height={self.height}) "
                f"exceeds image bounds (height={h}, width={w})."
            )
        return F.crop(inpt, self.top, self.left, self.height, self.width)


class CropThenAugment:
    """Pickle-friendly pipeline: optional `FixedSpatialCrop` then `ImageTransforms`.

    Use `apply_image(cam_key, img)` so the crop can be applied only to selected camera streams.
    `__call__(img)` applies crop only when it applies to every camera (global) or when crop is off;
    otherwise only augmentations run (camera unknown).
    """

    __slots__ = ("crop", "aug", "crop_target_keys", "crop_applies_globally")

    def __init__(
        self,
        crop: FixedSpatialCrop | None,
        aug: ImageTransforms,
        crop_target_keys: frozenset[str] | None = None,
        crop_applies_globally: bool = True,
    ) -> None:
        self.crop = crop
        self.aug = aug
        self.crop_target_keys = crop_target_keys if crop_target_keys is not None else frozenset()
        self.crop_applies_globally = crop_applies_globally

    def apply_image(self, cam_key: str, img: Any) -> Any:
        if self.crop is not None and cam_key in self.crop_target_keys:
            img = self.crop(img)
        return self.aug(img)

    def __call__(self, img: Any) -> Any:
        if self.crop is not None and self.crop_applies_globally:
            img = self.crop(img)
        return self.aug(img)


def build_dataset_image_transform(
    dataset_cfg: Any, camera_keys: list[str] | None = None
) -> Any | None:
    """Chain optional fixed crop (decoded image space) then configured ImageTransforms.

    When ``crop_image`` is true, ``camera_keys`` (from dataset metadata) is required.

    Returns ``None`` when neither crop nor augmentations are enabled.
    """
    use_crop = bool(getattr(dataset_cfg, "crop_image", False))
    aug = ImageTransforms(dataset_cfg.image_transforms)
    if not use_crop and not dataset_cfg.image_transforms.enable:
        return None
    crop_tf = None
    crop_target_keys: frozenset[str] = frozenset()
    crop_applies_globally = True
    if use_crop:
        if camera_keys is None:
            raise ValueError(
                "'camera_keys' must be provided when 'crop_image' is true (from dataset metadata)."
            )
        select = getattr(dataset_cfg, "crop_camera_select", "base")
        crop_target_keys = resolve_crop_camera_keys(camera_keys, select)
        crop_applies_globally = frozenset(camera_keys) == crop_target_keys
        cw = dataset_cfg.crop_w
        ch = dataset_cfg.crop_h
        if cw is None or ch is None:
            raise ValueError("'crop_w' and 'crop_h' must be set when crop_image is true.")
        crop_tf = FixedSpatialCrop(
            top=dataset_cfg.crop_y,
            left=dataset_cfg.crop_x,
            height=ch,
            width=cw,
        )

    return CropThenAugment(
        crop_tf,
        aug,
        crop_target_keys=crop_target_keys,
        crop_applies_globally=crop_applies_globally,
    )
