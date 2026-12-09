# Autograd and a Tiny GPT from Scratch

This is a reverse-mode automatic differentiation engine in about 400 lines of NumPy, with a
GPT-style transformer built on top of it. The GPT learns to add 5-digit numbers and sort lists,
and gets problems it has never seen 100% right. The engine is checked against PyTorch: given the
same weights, the whole GPT's logits and every parameter gradient agree to about 1e-10.

## Quick start

```bash
pip install -e ".[dev]"
pytest                              # 42 tests, a few seconds (the PyTorch comparisons need torch)
python examples/add.py 48213 90577  # ask the trained adder (results/adder.npz)
python examples/experiments.py      # retrain everything below (~15 min on 8 cores)
```

```python
from scratchgrad import Tensor
x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = (x @ x.T).tanh().sum()
y.backward()
x.grad        # dy/dx
```

## What's inside

| File | Contents |
|---|---|
| `scratchgrad/tensor.py` | `Tensor` with broadcasting arithmetic, batched matmul, reductions, indexing, reshaping and activations, plus fused softmax, log-softmax, cross-entropy and layer norm; `backward()` |
| `scratchgrad/nn.py` | Linear, Embedding, LayerNorm, Dropout, causal multi-head attention, transformer block, `GPT` (pre-norm, learned positions, tied output layer) |
| `scratchgrad/optim.py` | SGD, AdamW (decoupled weight decay), gradient clipping, warm-up + cosine schedule |
| `scratchgrad/tasks.py` | Addition and sorting as token sequences, with a held-out test split |
| `scratchgrad/train.py` | Training loop |

Every operation stores a closure that computes its vector-Jacobian product. `backward()` sorts
the graph topologically (iteratively, so a 20,000-step chain doesn't hit Python's recursion
limit) and runs the closures in reverse. Gradients are summed back over broadcast dimensions,
and indexing with repeated indices uses `np.add.at`, so an embedding row used twice gets both
gradients.

## How it's tested

- **Every operation against finite differences** (float64, 34 cases): broadcasting in each
  direction, batched and broadcast matmul, reductions with and without `keepdims`, slicing,
  repeated indices, concatenation, masking, and the fused ops.
- **Fused ops against their definitions:** softmax and layer norm agree with the same thing
  built from primitive ops, to 1e-12.
- **The whole GPT against PyTorch:** the same architecture is written independently with
  `torch.nn.functional`, and both are run with identical weights. Logits agree to 1e-10, and the
  gradient of a masked cross-entropy loss agrees for every one of the 26 parameter tensors.
- **AdamW against `torch.optim.AdamW`:** after 20 training steps, the weights still agree to 1e-7.
- **Learning end to end:** a small model learns to sort 4-digit lists in 600 steps.

## Results

All models: dimension 64, 4 heads, batch 128, AdamW at 1e-3 with warm-up and cosine decay,
6,000 steps. Accuracy means the whole answer is right, scored on 2,000 problems held out from
training. Train and test problems are separated by a hash of the operands.

### Addition: the order of the digits matters

Addition is posed as `04213+90577=` and the model writes the sum. "Reversed" writes it units
digit first, the way long addition is done by hand, so each digit depends only on two input
digits and a carry the model has already produced. "Forward" writes the most significant digit
first, which needs every carry decided before the first digit is written.

| Task (2 layers, 102k parameters) | Held-out accuracy, 3 seeds | Steps to 99% |
|---|---|---|
| 3 digits, reversed | 100%, 100%, 99.95% | 1750, 1500, 2250 |
| 3 digits, forward | 100%, 100%, 100% | 2000, 2250, 4500 |
| 5 digits, reversed | 100%, 100%, 100% | 2250, 2000, 3500 |
| 5 digits, forward | 100%, 98.9%, 97.95% | 3750, 5250, never |

![Accuracy during training](results/addition.svg)

With 3 digits either order works. With 5 digits the reversed format learns about twice as fast
and solves every problem with every seed; the forward format is slower and less reliable.

### What the trained adder looks at

![Attention patterns](results/attention.svg)

This is attention in the 3-digit reversed adder, averaged over 500 test problems. In layer 1,
when the model writes sum digit *i*, three of the four heads put most of their attention on
digit *i* of both numbers, about 50/50. Head 3 also looks at digits *i − 1*: the column the carry
comes from. Layer 2 mostly attends to the sum digit it just wrote. That matches how long
addition is done by hand: add the two aligned digits and bring in the carry from the column
before.

### Depth

| 5-digit reversed addition | Parameters | Held-out accuracy (2 seeds) |
|---|---|---|
| 1 layer | 52k | 11.6%, 9.8% |
| 2 layers | 102k | 100%, 100% |
| 4 layers | 202k | 100%, 1.2% |

![Effect of depth](results/depth.svg)

One layer isn't enough: attention can gather the aligned digits, but carrying needs a second
step. Four layers can learn the task, but one of the two seeds had not taken off within 6,000
steps at this learning rate. Deeper isn't automatically better at a fixed training budget.

### Sorting

Sorting 8 digits (`53190427|` → `01234579`) reaches 100% held-out accuracy within 500 steps
for both seeds.

### Speed

One training step (5-digit addition, batch 128, 2 layers, one CPU core): **28.6 ms** for
scratchgrad, against **21.2 ms** for the same model in PyTorch. The engine does its heavy work in
NumPy's matrix multiply, so a pure-Python graph comes within 1.4× of PyTorch at this size.

## License

MIT. See [LICENSE](LICENSE).
