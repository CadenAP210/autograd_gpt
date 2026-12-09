"""The same GPT written directly in PyTorch, used by the tests and the speed comparison (needs torch)."""

import numpy as np
import torch

F = torch.nn.functional


def torch_gpt(params, idx, n_layers, n_heads):
    """The same architecture written directly in PyTorch, reading weights from a dict of tensors."""
    p = params
    B, T = idx.shape
    x = p["tok.weight"][idx] + p["pos.weight"][torch.arange(T)]
    C = x.shape[-1]
    H = n_heads
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    for i in range(n_layers):
        pre = f"blocks.{i}."
        h = F.layer_norm(x, (C,), p[pre + "ln1.weight"], p[pre + "ln1.bias"], 1e-5)
        qkv = (h @ p[pre + "attn.qkv.weight"] + p[pre + "attn.qkv.bias"]).view(B, T, 3, H, C // H)
        q, k, v = (qkv[:, :, j].transpose(1, 2) for j in range(3))
        att = (q @ k.transpose(-1, -2)) / np.sqrt(C // H)
        att = att.masked_fill(mask, -1e9).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + y @ p[pre + "attn.proj.weight"] + p[pre + "attn.proj.bias"]
        h = F.layer_norm(x, (C,), p[pre + "ln2.weight"], p[pre + "ln2.bias"], 1e-5)
        h = F.gelu(h @ p[pre + "mlp.fc.weight"] + p[pre + "mlp.fc.bias"], approximate="tanh")
        x = x + h @ p[pre + "mlp.proj.weight"] + p[pre + "mlp.proj.bias"]
    x = F.layer_norm(x, (C,), p["ln_f.weight"], p["ln_f.bias"], 1e-5)
    return x @ p["tok.weight"].T
