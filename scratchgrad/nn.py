"""Neural network layers and a GPT-style decoder-only transformer built on scratchgrad.Tensor."""

from __future__ import annotations

import numpy as np

from .tensor import DEFAULT_DTYPE, Tensor


class Module:
    training = True

    def parameters(self) -> list[Tensor]:
        """All trainable tensors, found by walking attributes (in a fixed order)."""
        out, seen = [], set()

        def walk(obj):
            if isinstance(obj, Tensor):
                if obj.requires_grad and id(obj) not in seen:
                    seen.add(id(obj))
                    out.append(obj)
            elif isinstance(obj, Module):
                for v in vars(obj).values():
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)

        walk(self)
        return out

    def named_parameters(self, prefix=""):
        for name, v in vars(self).items():
            full = f"{prefix}{name}"
            if isinstance(v, Tensor) and v.requires_grad:
                yield full, v
            elif isinstance(v, Module):
                yield from v.named_parameters(full + ".")
            elif isinstance(v, (list, tuple)):
                for i, m in enumerate(v):
                    if isinstance(m, Module):
                        yield from m.named_parameters(f"{full}.{i}.")

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def train(self, mode=True):
        def walk(obj):
            if isinstance(obj, Module):
                obj.training = mode
                for v in vars(obj).values():
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)

        walk(self)
        return self

    def eval(self):
        return self.train(False)

    def num_parameters(self):
        return sum(p.data.size for p in self.parameters())

    def state_dict(self):
        return {k: v.data.copy() for k, v in self.named_parameters()}

    def load_state_dict(self, state):
        for k, v in self.named_parameters():
            v.data[...] = state[k]

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def _param(arr):
    return Tensor(np.asarray(arr, dtype=DEFAULT_DTYPE), requires_grad=True)


class Linear(Module):
    def __init__(self, n_in, n_out, rng, bias=True, std=0.02):
        self.weight = _param(rng.normal(0, std, (n_in, n_out)))
        self.bias = _param(np.zeros(n_out)) if bias else None

    def forward(self, x):
        y = x @ self.weight
        return y + self.bias if self.bias is not None else y


class Embedding(Module):
    def __init__(self, n, dim, rng, std=0.02):
        self.weight = _param(rng.normal(0, std, (n, dim)))

    def forward(self, idx):
        return self.weight[np.asarray(idx, dtype=np.int64)]


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        self.weight = _param(np.ones(dim))
        self.bias = _param(np.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return x.layer_norm(self.weight, self.bias, self.eps)


class Dropout(Module):
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1 - self.p)
        return x * keep


class CausalSelfAttention(Module):
    def __init__(self, dim, n_heads, rng, dropout=0.0, n_layers=1):
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.qkv = Linear(dim, 3 * dim, rng)
        # scale the residual projections down with depth (GPT-2)
        self.proj = Linear(dim, dim, rng, std=0.02 / np.sqrt(2 * n_layers))
        self.drop = Dropout(dropout, rng)
        self.last_attention = None

    def forward(self, x):
        B, T, C = x.shape
        H = self.n_heads
        qkv = self.qkv(x).reshape(B, T, 3, H, C // H)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, T, D)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        att = (q @ k.swapaxes(-1, -2)) * (1.0 / np.sqrt(C // H))
        future = np.triu(np.ones((T, T), dtype=bool), k=1)
        att = att.masked_fill(future, -1e9).softmax(axis=-1)
        self.last_attention = att.data
        y = self.drop(att) @ v  # (B, H, T, D)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.drop(self.proj(y))


class MLP(Module):
    def __init__(self, dim, rng, dropout=0.0, n_layers=1):
        self.fc = Linear(dim, 4 * dim, rng)
        self.proj = Linear(4 * dim, dim, rng, std=0.02 / np.sqrt(2 * n_layers))
        self.drop = Dropout(dropout, rng)

    def forward(self, x):
        return self.drop(self.proj(self.fc(x).gelu()))


class Block(Module):
    """Pre-norm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, dim, n_heads, rng, dropout=0.0, n_layers=1):
        self.ln1 = LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, rng, dropout, n_layers)
        self.ln2 = LayerNorm(dim)
        self.mlp = MLP(dim, rng, dropout, n_layers)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(Module):
    """A decoder-only transformer with learned position embeddings and a tied output layer."""

    def __init__(self, vocab_size, block_size, dim=64, n_layers=2, n_heads=4, dropout=0.0, seed=0):
        rng = np.random.default_rng(seed)
        self.block_size = block_size
        self.tok = Embedding(vocab_size, dim, rng)
        self.pos = Embedding(block_size, dim, rng)
        self.drop = Dropout(dropout, rng)
        self.blocks = [Block(dim, n_heads, rng, dropout, n_layers) for _ in range(n_layers)]
        self.ln_f = LayerNorm(dim)

    def forward(self, idx):
        idx = np.asarray(idx)
        B, T = idx.shape
        assert T <= self.block_size
        x = self.drop(self.tok(idx) + self.pos(np.arange(T)))
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        return x @ self.tok.weight.T  # weight tying: the output layer reuses the token embeddings

    def generate(self, idx, n_new, temperature=0.0, rng=None):
        """Extend each row of `idx` by n_new tokens. temperature 0 means greedy."""
        from .tensor import no_grad

        idx = np.array(idx)
        with no_grad():
            for _ in range(n_new):
                logits = self.forward(idx[:, -self.block_size :]).data[:, -1, :]
                if temperature == 0:
                    nxt = logits.argmax(axis=-1)
                else:
                    z = logits / temperature
                    p = np.exp(z - z.max(axis=-1, keepdims=True))
                    p /= p.sum(axis=-1, keepdims=True)
                    nxt = np.array([rng.choice(len(row), p=row) for row in p])
                idx = np.concatenate([idx, nxt[:, None]], axis=1)
        return idx
