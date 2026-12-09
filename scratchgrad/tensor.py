"""Reverse-mode automatic differentiation on NumPy arrays.

Every operation on a Tensor records its inputs and a closure that, given the gradient of the final
scalar with respect to the operation's output, adds the gradient with respect to each input
(the vector-Jacobian product). backward() visits the recorded graph in reverse topological order
and runs those closures, so one pass gives the gradient of the loss with respect to every tensor.
"""

from __future__ import annotations

import numpy as np

DEFAULT_DTYPE = np.float32
_grad_enabled = True


class no_grad:
    """Context manager that stops graph recording (for evaluation)."""

    def __enter__(self):
        global _grad_enabled
        self.prev = _grad_enabled
        _grad_enabled = False

    def __exit__(self, *exc):
        global _grad_enabled
        _grad_enabled = self.prev


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum a gradient back down to `shape`, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 100  # so ndarray + Tensor calls Tensor.__radd__

    def __init__(self, data, requires_grad: bool = False, _parents: tuple = (), _op: str = ""):
        if isinstance(data, Tensor):
            data = data.data
        arr = np.asarray(data)
        if arr.dtype.kind != "f":
            arr = arr.astype(DEFAULT_DTYPE)
        self.data = arr
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._parents = _parents
        self._backward = None
        self._op = _op

    # ------------------------------------------------------------------ basics
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    def __repr__(self):
        return f"Tensor({self.data!r}{', requires_grad=True' if self.requires_grad else ''})"

    def numpy(self):
        return self.data

    def item(self):
        return self.data.item()

    def detach(self):
        return Tensor(self.data)

    def zero_grad(self):
        self.grad = None

    @staticmethod
    def _lift(x, like: "Tensor") -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=like.dtype))

    def _make(self, data, parents, backward, op):
        """Create the output of an operation and, if any input needs a gradient, record how to get it."""
        needs = _grad_enabled and any(p.requires_grad for p in parents)
        out = Tensor(data, requires_grad=needs, _parents=parents if needs else (), _op=op)
        if needs:
            out._backward = backward
        return out

    def _accumulate(self, g: np.ndarray):
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.array(g, dtype=self.dtype, copy=True)
        else:
            self.grad += g

    # ------------------------------------------------------------------ backward
    def backward(self, grad=None):
        if grad is None:
            if self.data.size != 1:
                raise ValueError("backward() without an argument needs a scalar output")
            grad = np.ones_like(self.data)
        order, seen = [], set()

        # iterative depth-first search (deep graphs would overflow Python's recursion limit)
        stack = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))

        self._accumulate(np.asarray(grad, dtype=self.dtype))
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)
                if node._parents:  # free intermediate gradients and the graph as we go
                    node._backward = None

    # ------------------------------------------------------------------ elementwise arithmetic
    def __add__(self, other):
        other = self._lift(other, self)
        a, b = self, other

        def backward(g):
            a._accumulate(_unbroadcast(g, a.shape))
            b._accumulate(_unbroadcast(g, b.shape))

        return self._make(a.data + b.data, (a, b), backward, "+")

    __radd__ = __add__

    def __neg__(self):
        a = self
        return self._make(-a.data, (a,), lambda g: a._accumulate(-g), "neg")

    def __sub__(self, other):
        return self + (-self._lift(other, self))

    def __rsub__(self, other):
        return self._lift(other, self) + (-self)

    def __mul__(self, other):
        other = self._lift(other, self)
        a, b = self, other

        def backward(g):
            if a.requires_grad:
                a._accumulate(_unbroadcast(g * b.data, a.shape))
            if b.requires_grad:
                b._accumulate(_unbroadcast(g * a.data, b.shape))

        return self._make(a.data * b.data, (a, b), backward, "*")

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._lift(other, self)
        a, b = self, other

        def backward(g):
            if a.requires_grad:
                a._accumulate(_unbroadcast(g / b.data, a.shape))
            if b.requires_grad:
                b._accumulate(_unbroadcast(-g * a.data / (b.data * b.data), b.shape))

        return self._make(a.data / b.data, (a, b), backward, "/")

    def __rtruediv__(self, other):
        return self._lift(other, self) / self

    def __pow__(self, p: float):
        assert isinstance(p, (int, float)), "only constant exponents"
        a = self
        return self._make(a.data**p, (a,), lambda g: a._accumulate(g * p * a.data ** (p - 1)), f"**{p}")

    def __matmul__(self, other):
        other = self._lift(other, self)
        a, b = self, other

        def backward(g):
            # works for batched matmul too: (..., n, k) @ (..., k, m)
            if a.requires_grad:
                ga = g @ np.swapaxes(b.data, -1, -2) if b.ndim > 1 else np.multiply.outer(g, b.data)
                a._accumulate(_unbroadcast(ga, a.shape))
            if b.requires_grad:
                if a.ndim == 1:
                    gb = np.multiply.outer(a.data, g)
                else:
                    gb = np.swapaxes(a.data, -1, -2) @ g
                b._accumulate(_unbroadcast(gb, b.shape))

        return self._make(a.data @ b.data, (a, b), backward, "@")

    # ------------------------------------------------------------------ elementwise functions
    def exp(self):
        a = self
        out_data = np.exp(a.data)
        return self._make(out_data, (a,), lambda g: a._accumulate(g * out_data), "exp")

    def log(self):
        a = self
        return self._make(np.log(a.data), (a,), lambda g: a._accumulate(g / a.data), "log")

    def tanh(self):
        a = self
        t = np.tanh(a.data)
        return self._make(t, (a,), lambda g: a._accumulate(g * (1 - t * t)), "tanh")

    def sigmoid(self):
        a = self
        s = 1 / (1 + np.exp(-a.data))
        return self._make(s, (a,), lambda g: a._accumulate(g * s * (1 - s)), "sigmoid")

    def relu(self):
        a = self
        mask = a.data > 0
        return self._make(a.data * mask, (a,), lambda g: a._accumulate(g * mask), "relu")

    def gelu(self):
        """GELU with the tanh approximation (as in GPT-2)."""
        a = self
        x = a.data
        c = np.sqrt(2 / np.pi).astype(x.dtype)
        u = c * (x + 0.044715 * x**3)
        t = np.tanh(u)
        out = 0.5 * x * (1 + t)

        def backward(g):
            du = c * (1 + 3 * 0.044715 * x * x)
            a._accumulate(g * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du))

        return self._make(out, (a,), backward, "gelu")

    def sqrt(self):
        return self**0.5

    # ------------------------------------------------------------------ reductions
    def sum(self, axis=None, keepdims=False):
        a = self

        def backward(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            a._accumulate(np.broadcast_to(g, a.shape))

        return self._make(a.data.sum(axis=axis, keepdims=keepdims), (a,), backward, "sum")

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.shape[i] for i in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis=None, keepdims=False):
        a = self
        out = a.data.max(axis=axis, keepdims=True)

        def backward(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            mask = a.data == out
            # split the gradient evenly between ties
            a._accumulate(mask * g / mask.sum(axis=axis, keepdims=True))

        data = out if keepdims else (out.squeeze(axis) if axis is not None else out.reshape(()))
        return self._make(data, (a,), backward, "max")

    def var(self, axis=-1, keepdims=False):
        mu = self.mean(axis=axis, keepdims=True)
        return ((self - mu) ** 2).mean(axis=axis, keepdims=keepdims)

    # ------------------------------------------------------------------ shape
    def reshape(self, *shape):
        a = self
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._make(a.data.reshape(shape), (a,), lambda g: a._accumulate(g.reshape(a.shape)), "reshape")

    def transpose(self, *axes):
        a = self
        if not axes:
            axes = tuple(reversed(range(a.ndim)))
        inv = np.argsort(axes)
        return self._make(a.data.transpose(axes), (a,), lambda g: a._accumulate(g.transpose(inv)), "transpose")

    def swapaxes(self, i, j):
        axes = list(range(self.ndim))
        axes[i], axes[j] = axes[j], axes[i]
        return self.transpose(*axes)

    @property
    def T(self):
        return self.transpose()

    def __getitem__(self, idx):
        a = self
        if isinstance(idx, Tensor):
            idx = idx.data.astype(np.int64)

        def backward(g):
            full = np.zeros_like(a.data)
            np.add.at(full, idx, g)  # add.at handles repeated indices (e.g. the same token twice)
            a._accumulate(full)

        return self._make(a.data[idx], (a,), backward, "getitem")

    @staticmethod
    def concat(tensors, axis=0):
        tensors = list(tensors)
        sizes = [t.shape[axis] for t in tensors]
        splits = np.cumsum(sizes)[:-1]

        def backward(g):
            for t, piece in zip(tensors, np.split(g, splits, axis=axis)):
                t._accumulate(piece)

        return tensors[0]._make(np.concatenate([t.data for t in tensors], axis=axis), tuple(tensors), backward, "concat")

    def masked_fill(self, mask: np.ndarray, value: float):
        a = self
        mask = np.asarray(mask, dtype=bool)
        return self._make(np.where(mask, value, a.data).astype(a.dtype), (a,), lambda g: a._accumulate(np.where(mask, 0, g)), "masked_fill")

    # ------------------------------------------------------------------ fused operations
    # These could be written from the primitives above (and the tests check they agree), but
    # fused versions are faster and numerically safer.
    def softmax(self, axis=-1):
        a = self
        z = a.data - a.data.max(axis=axis, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)

        def backward(g):
            a._accumulate(s * (g - (g * s).sum(axis=axis, keepdims=True)))

        return self._make(s, (a,), backward, "softmax")

    def log_softmax(self, axis=-1):
        a = self
        z = a.data - a.data.max(axis=axis, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
        out = z - lse

        def backward(g):
            a._accumulate(g - np.exp(out) * g.sum(axis=axis, keepdims=True))

        return self._make(out, (a,), backward, "log_softmax")

    def cross_entropy(self, targets, mask=None):
        """Mean negative log-likelihood of integer `targets` under logits `self` (last axis = classes).

        Positions where `mask` is 0 are left out of the mean.
        """
        a = self
        logits = a.data.reshape(-1, a.shape[-1])
        t = np.asarray(targets).reshape(-1).astype(np.int64)
        m = np.ones(t.shape, dtype=a.dtype) if mask is None else np.asarray(mask, dtype=a.dtype).reshape(-1)
        z = logits - logits.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        nll = lse - z[np.arange(len(t)), t]
        count = max(m.sum(), 1)
        loss = (nll * m).sum() / count

        def backward(g):
            p = np.exp(z - lse[:, None])
            p[np.arange(len(t)), t] -= 1
            a._accumulate((g * p * (m / count)[:, None]).reshape(a.shape))

        return self._make(np.asarray(loss, dtype=a.dtype), (a,), backward, "cross_entropy")

    def layer_norm(self, weight: "Tensor", bias: "Tensor", eps: float = 1e-5):
        """Normalise over the last axis, then scale and shift."""
        a = self
        x = a.data
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=-1, keepdims=True)
        rstd = 1 / np.sqrt(var + eps)
        xhat = xc * rstd
        out = xhat * weight.data + bias.data

        def backward(g):
            if weight.requires_grad:
                weight._accumulate((g * xhat).reshape(-1, x.shape[-1]).sum(axis=0))
            if bias.requires_grad:
                bias._accumulate(g.reshape(-1, x.shape[-1]).sum(axis=0))
            if a.requires_grad:
                gx = g * weight.data
                n = x.shape[-1]
                a._accumulate(rstd / n * (n * gx - gx.sum(axis=-1, keepdims=True) - xhat * (gx * xhat).sum(axis=-1, keepdims=True)))

        return self._make(out, (a, weight, bias), backward, "layer_norm")


def tensor(data, requires_grad=False, dtype=None):
    arr = np.array(data, dtype=dtype or DEFAULT_DTYPE)
    return Tensor(arr, requires_grad=requires_grad)
