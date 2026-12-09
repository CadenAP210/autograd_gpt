"""The whole GPT, and AdamW, against a PyTorch reference given identical weights (float64)."""

import numpy as np
import pytest

import scratchgrad.tensor as sgt
from scratchgrad import nn, optim

torch = pytest.importorskip("torch")
F = torch.nn.functional
from scratchgrad.torch_reference import torch_gpt  # noqa: E402


@pytest.fixture
def float64():
    old = sgt.DEFAULT_DTYPE
    sgt.DEFAULT_DTYPE = np.float64
    nn.DEFAULT_DTYPE = np.float64
    yield
    sgt.DEFAULT_DTYPE = old
    nn.DEFAULT_DTYPE = old


def make(seed=0):
    model = nn.GPT(vocab_size=13, block_size=10, dim=32, n_layers=2, n_heads=4, seed=seed)
    # move every weight away from its initial value so no gradient is trivially zero
    r = np.random.default_rng(1)
    for _, v in model.named_parameters():
        v.data += r.normal(0, 0.1, v.shape)
    tparams = {k: torch.tensor(v.data, requires_grad=True) for k, v in model.named_parameters()}
    return model, tparams


def test_gpt_forward_and_backward_match_pytorch(float64):
    model, tparams = make()
    r = np.random.default_rng(2)
    idx = r.integers(0, 13, size=(3, 10))
    targets = r.integers(0, 13, size=(3, 10))
    mask = (r.random((3, 10)) > 0.3).astype(float)

    logits = model(idx)
    loss = logits.cross_entropy(targets, mask)
    loss.backward()

    tlogits = torch_gpt(tparams, torch.tensor(idx), 2, 4)
    tm = torch.tensor(mask)
    tnll = F.cross_entropy(tlogits.reshape(-1, 13), torch.tensor(targets).reshape(-1), reduction="none")
    tloss = (tnll * tm.reshape(-1)).sum() / tm.sum()
    tloss.backward()

    np.testing.assert_allclose(logits.data, tlogits.detach().numpy(), rtol=1e-10, atol=1e-12)
    assert abs(loss.item() - tloss.item()) < 1e-12
    for name, p in model.named_parameters():
        np.testing.assert_allclose(p.grad, tparams[name].grad.numpy(), rtol=1e-8, atol=1e-12, err_msg=name)


def test_adamw_matches_pytorch_over_many_steps(float64):
    model, tparams = make(seed=3)
    names = [k for k, _ in model.named_parameters()]
    decay = [tparams[k] for k in names if tparams[k].ndim >= 2]
    no_decay = [tparams[k] for k in names if tparams[k].ndim < 2]
    topt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=3e-3, betas=(0.9, 0.98), eps=1e-8)
    params = [p for _, p in model.named_parameters()]
    opt = optim.AdamW(params, lr=3e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1)
    r = np.random.default_rng(4)
    for _ in range(20):
        idx = r.integers(0, 13, size=(4, 10))
        y = r.integers(0, 13, size=(4, 10))
        opt.zero_grad()
        model(idx).cross_entropy(y).backward()
        opt.step()
        topt.zero_grad()
        F.cross_entropy(torch_gpt(tparams, torch.tensor(idx), 2, 4).reshape(-1, 13), torch.tensor(y).reshape(-1)).backward()
        topt.step()
    for name, p in model.named_parameters():
        np.testing.assert_allclose(p.data, tparams[name].detach().numpy(), rtol=1e-7, atol=1e-10, err_msg=name)
