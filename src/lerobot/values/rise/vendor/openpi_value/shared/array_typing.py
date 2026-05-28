from typing import Any, TypeVar

import numpy as np
import torch

Array = np.ndarray | torch.Tensor
Params = Any
KeyArrayLike = Any

T = TypeVar("T")
Float = Any
Int = Any
Bool = Any
UInt8 = Any


class PyTree:
    @classmethod
    def __class_getitem__(cls, _item):
        return Any


def typecheck(func):
    return func


def disable_typechecking():
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _Ctx()
