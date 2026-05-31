#!/usr/bin/env python

import numpy as np
import torch

from lerobot.utils.utils import tensor_to_numpy_f32


def test_tensor_to_numpy_f32_from_bfloat16():
    tensor = torch.tensor([1.0, 2.5], dtype=torch.bfloat16)
    array = tensor_to_numpy_f32(tensor)
    assert array.dtype == np.float32
    np.testing.assert_allclose(array, [1.0, 2.5], rtol=1e-3)


def test_tensor_to_numpy_f32_from_float32():
    tensor = torch.tensor([3.0, 4.0], dtype=torch.float32)
    array = tensor_to_numpy_f32(tensor)
    assert array.dtype == np.float32
    np.testing.assert_allclose(array, [3.0, 4.0], rtol=1e-6)
