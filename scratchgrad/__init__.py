"""scratchgrad: reverse-mode autograd in NumPy, and a GPT built with it."""

from .tensor import Tensor, no_grad
from . import nn, optim, tasks

__all__ = ["Tensor", "no_grad", "nn", "optim", "tasks"]
