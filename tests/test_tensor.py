"""Every operation's gradient against central finite differences, in float64."""

import numpy as np
import pytest

from scratchgrad import Tensor

rng = np.random.default_rng(0)


def numeric_grad(f, x: np.ndarray, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def check(fn, *shapes, positive=False, tol=1e-6):
    """fn maps Tensors to a Tensor; compare d(sum(fn * w))/d(inputs) with finite differences."""
    arrays = [rng.normal(size=s) for s in shapes]
    if positive:
        arrays = [np.abs(a) + 0.5 for a in arrays]
    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    out = fn(*tensors)
    w = rng.normal(size=out.shape)  # a random projection, so every output element matters
    (out * Tensor(w)).sum().backward()
    for t in tensors:
        num = numeric_grad(lambda: float((fn(*[Tensor(x.data) for x in tensors]).data * w).sum()), t.data)
        np.testing.assert_allclose(t.grad, num, rtol=tol, atol=tol)


CASES = {
    "add broadcast": (lambda a, b: a + b, (3, 4), (4,)),
    "sub broadcast": (lambda a, b: a - b, (3, 1), (1, 4)),
    "mul broadcast": (lambda a, b: a * b, (2, 3, 4), (3, 1)),
    "div": (lambda a, b: a / b, (3, 4), (3, 4)),
    "rdiv scalar": (lambda a: 2.0 / a, (5,)),
    "pow": (lambda a: a**3, (4, 3)),
    "matmul": (lambda a, b: a @ b, (3, 4), (4, 5)),
    "batched matmul": (lambda a, b: a @ b, (2, 3, 4), (2, 4, 5)),
    "broadcast matmul": (lambda a, b: a @ b, (2, 3, 4), (4, 5)),
    "matrix-vector": (lambda a, b: a @ b, (3, 4), (4,)),
    "vector-matrix": (lambda a, b: a @ b, (4,), (4, 3)),
    "exp": (lambda a: a.exp(), (3, 4)),
    "tanh": (lambda a: a.tanh(), (3, 4)),
    "sigmoid": (lambda a: a.sigmoid(), (3, 4)),
    "gelu": (lambda a: a.gelu(), (3, 4)),
    "sum all": (lambda a: a.sum(), (3, 4)),
    "sum axis": (lambda a: a.sum(axis=1), (3, 4, 2)),
    "sum keepdims": (lambda a: a.sum(axis=0, keepdims=True), (3, 4)),
    "mean": (lambda a: a.mean(axis=-1), (3, 4)),
    "var": (lambda a: a.var(axis=-1), (3, 5)),
    "max axis": (lambda a: a.max(axis=1), (3, 5)),
    "reshape": (lambda a: a.reshape(4, 3) * a.reshape(4, 3), (3, 4)),
    "transpose": (lambda a: a.transpose(2, 0, 1), (2, 3, 4)),
    "swapaxes": (lambda a: a.swapaxes(-1, -2), (2, 3, 4)),
    "getitem slice": (lambda a: a[1:, ::2], (4, 5)),
    "getitem repeated index": (lambda a: a[np.array([0, 2, 0, 0])], (3, 4)),
    "concat": (lambda a, b: Tensor.concat([a, b], axis=1), (2, 3), (2, 2)),
    "masked_fill": (lambda a: a.masked_fill(np.eye(3, dtype=bool), 0.0), (3, 3)),
    "softmax": (lambda a: a.softmax(axis=-1), (3, 5)),
    "log_softmax": (lambda a: a.log_softmax(axis=-1), (3, 5)),
    "layer_norm": (lambda a, w, b: a.layer_norm(w, b), (2, 3, 6), (6,), (6,)),
    "reused input": (lambda a: a * a + a.exp() * a, (3,)),
}


@pytest.mark.parametrize("name", CASES)
def test_gradient(name):
    fn, *shapes = CASES[name]
    check(fn, *shapes)


def test_log_and_sqrt_on_positive_inputs():
    check(lambda a: a.log(), (3, 4), positive=True)
    check(lambda a: a.sqrt(), (3, 4), positive=True)


def test_relu():
    check(lambda a: a.relu(), (20,))  # random normals never land exactly on the kink


def test_cross_entropy_with_mask():
    logits = Tensor(rng.normal(size=(4, 3, 5)), requires_grad=True)
    targets = rng.integers(0, 5, size=(4, 3))
    mask = (rng.random((4, 3)) > 0.4).astype(float)
    loss = logits.cross_entropy(targets, mask)
    loss.backward()
    f = lambda: float(Tensor(logits.data).cross_entropy(targets, mask).data)
    np.testing.assert_allclose(logits.grad, numeric_grad(f, logits.data), atol=1e-7)
    # the masked loss equals the mean of -log softmax at the targets, over unmasked positions
    lp = Tensor(logits.data).log_softmax().data
    nll = -np.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
    assert np.isclose(loss.item(), (nll * mask).sum() / mask.sum())


def test_fused_operations_agree_with_their_definitions():
    x = rng.normal(size=(3, 7))
    ta, tb = Tensor(x, requires_grad=True), Tensor(x, requires_grad=True)
    w = rng.normal(size=(3, 7))
    (ta.softmax() * w).sum().backward()
    e = (tb - tb.max(axis=-1, keepdims=True)).exp()
    ((e / e.sum(axis=-1, keepdims=True)) * w).sum().backward()
    np.testing.assert_allclose(ta.grad, tb.grad, atol=1e-12)

    ta, tb = Tensor(x, requires_grad=True), Tensor(x, requires_grad=True)
    g, b = Tensor(rng.normal(size=7)), Tensor(rng.normal(size=7))
    (ta.layer_norm(g, b) * w).sum().backward()
    composed = (tb - tb.mean(axis=-1, keepdims=True)) / (tb.var(axis=-1, keepdims=True) + 1e-5).sqrt() * g + b
    (composed * w).sum().backward()
    np.testing.assert_allclose(ta.grad, tb.grad, atol=1e-10)


def test_gradients_accumulate_and_no_grad_records_nothing():
    from scratchgrad import no_grad

    a = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    (a * 3).sum().backward()
    (a * 4).sum().backward()
    np.testing.assert_allclose(a.grad, [7, 7])
    with no_grad():
        y = a * 2
    assert not y.requires_grad and y._parents == ()


def test_deep_graph_does_not_hit_the_recursion_limit():
    x = Tensor(np.array(1.0), requires_grad=True)
    y = x
    for _ in range(20_000):
        y = y * 1.0001
    y.backward()
    assert np.isclose(x.grad, 1.0001**20_000)
