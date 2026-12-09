"""A training loop for the sequence tasks."""

from __future__ import annotations

import time

import numpy as np

from .nn import GPT
from .optim import AdamW, clip_grad_norm, cosine_schedule


def train(task, steps=6000, batch=128, dim=64, n_layers=2, n_heads=4, lr=1e-3, warmup=200, weight_decay=0.1,
          seed=0, eval_every=250, eval_n=500, log=print):
    """Train a GPT on `task`. Returns the model and a history of (step, mean training loss since the
    last evaluation, accuracy on held-out problems)."""
    rng = np.random.default_rng(seed)
    model = GPT(task.vocab_size, task.block_size, dim=dim, n_layers=n_layers, n_heads=n_heads, seed=seed)
    opt = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    history = []
    losses = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            model.eval()
            acc, _ = task.accuracy(model, np.random.default_rng(10_000 + seed), n=eval_n)
            model.train()
            loss = float(np.mean(losses)) if losses else None
            losses = []
            history.append({"step": step, "loss": loss, "test_accuracy": acc, "seconds": time.time() - t0})
            if log:
                log(f"  step {step:5d}  loss {loss if loss is not None else float('nan'):.4f}  test accuracy {acc:6.1%}  ({time.time() - t0:.0f} s)")
        if step == steps:
            break
        x, y, mask = task.batch(rng, batch)
        loss = model(x).cross_entropy(y, mask)
        opt.zero_grad()
        loss.backward()
        clip_grad_norm(opt.params, 1.0)
        opt.lr = cosine_schedule(step, steps, lr, warmup)
        opt.step()
        losses.append(float(loss.data))
    return model, history
