#!/usr/bin/env python

import numpy as np
import pytest
import torch
from PIL import Image

from lerobot.configs.default import DatasetConfig
from lerobot.datasets.transforms import (
    FixedSpatialCrop,
    build_dataset_image_transform,
    resolve_crop_camera_keys,
)


def test_fixed_spatial_crop_tensor_chw():
    img = torch.zeros(3, 100, 200, dtype=torch.float32)
    crop = FixedSpatialCrop(top=10, left=20, height=30, width=40)
    out = crop(img)
    assert out.shape == (3, 30, 40)


def test_fixed_spatial_crop_pil():
    arr = np.zeros((80, 120, 3), dtype=np.uint8)
    pil = Image.fromarray(arr)
    crop = FixedSpatialCrop(top=5, left=10, height=20, width=30)
    out = crop(pil)
    assert out.size == (30, 20)


def test_fixed_spatial_crop_out_of_bounds():
    img = torch.zeros(3, 50, 50)
    crop = FixedSpatialCrop(top=0, left=0, height=60, width=10)
    with pytest.raises(ValueError, match="exceeds image bounds"):
        crop(img)


def test_build_dataset_image_transform_none_when_disabled():
    d = DatasetConfig(repo_id="x/y")
    assert build_dataset_image_transform(d) is None


def test_dataset_config_validate_crop():
    d = DatasetConfig(repo_id="x/y", crop_image=True, crop_w=8, crop_h=6)
    d.validate()
    bad = DatasetConfig(repo_id="x/y", crop_image=True, crop_w=None, crop_h=6)
    with pytest.raises(ValueError):
        bad.validate()


def test_dataset_config_validate_empty_crop_camera_select():
    d = DatasetConfig(repo_id="x/y", crop_image=True, crop_w=8, crop_h=6, crop_camera_select="   ")
    with pytest.raises(ValueError, match="crop_camera_select"):
        d.validate()
    d2 = DatasetConfig(repo_id="x/y", crop_image=True, crop_w=8, crop_h=6, crop_camera_select="base,,wrist")
    with pytest.raises(ValueError, match="empty token"):
        d2.validate()


def test_resolve_crop_camera_keys_all():
    keys = ["observation.images.base", "observation.images.wrist"]
    assert resolve_crop_camera_keys(keys, "all") == frozenset(keys)
    assert resolve_crop_camera_keys(keys, " ALL ") == frozenset(keys)


def test_resolve_crop_camera_keys_suffix():
    keys = ["observation.images.base", "observation.images.left_wrist"]
    assert resolve_crop_camera_keys(keys, "base") == frozenset({"observation.images.base"})


def test_resolve_crop_camera_keys_multi_and_full_key():
    keys = [
        "observation.images.base",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    ]
    r = resolve_crop_camera_keys(keys, "base, observation.images.left_wrist")
    assert r == frozenset({"observation.images.base", "observation.images.left_wrist"})


def test_resolve_crop_camera_keys_no_match():
    keys = ["observation.images.base"]
    with pytest.raises(ValueError, match="No camera matches"):
        resolve_crop_camera_keys(keys, "nope")


def test_resolve_crop_camera_keys_ambiguous():
    keys = ["a.base", "b.base"]
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_crop_camera_keys(keys, "base")


def test_resolve_crop_camera_keys_empty_token_in_select():
    with pytest.raises(ValueError, match="empty token"):
        resolve_crop_camera_keys(["observation.images.base"], "base,")


def test_build_dataset_image_transform_crop_requires_camera_keys():
    d = DatasetConfig(repo_id="x/y", crop_image=True, crop_w=30, crop_h=20)
    with pytest.raises(ValueError, match="camera_keys"):
        build_dataset_image_transform(d, camera_keys=None)


def test_build_dataset_image_transform_selective_apply_image():
    d = DatasetConfig(
        repo_id="x/y",
        crop_image=True,
        crop_x=0,
        crop_y=0,
        crop_w=50,
        crop_h=40,
    )
    camera_keys = ["observation.images.base", "observation.images.wrist"]
    pipe = build_dataset_image_transform(d, camera_keys=camera_keys)
    assert pipe is not None
    base = torch.zeros(3, 100, 80)
    wrist = torch.zeros(3, 100, 80)
    ob = pipe.apply_image("observation.images.base", base)
    ow = pipe.apply_image("observation.images.wrist", wrist)
    assert ob.shape == (3, 40, 50)
    assert ow.shape == (3, 100, 80)


def test_build_dataset_image_transform_all_cameras():
    d = DatasetConfig(
        repo_id="x/y",
        crop_image=True,
        crop_camera_select="all",
        crop_x=0,
        crop_y=0,
        crop_w=20,
        crop_h=10,
    )
    camera_keys = ["observation.images.base", "observation.images.wrist"]
    pipe = build_dataset_image_transform(d, camera_keys=camera_keys)
    base = torch.zeros(3, 30, 40)
    wrist = torch.zeros(3, 30, 40)
    assert pipe.apply_image(camera_keys[0], base).shape == (3, 10, 20)
    assert pipe.apply_image(camera_keys[1], wrist).shape == (3, 10, 20)

