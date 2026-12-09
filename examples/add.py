"""Ask the trained 5-digit adder (results/adder.npz) to add numbers.

    python examples/add.py 12345 67890
    python examples/add.py            # 10 random problems it never saw in training
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratchgrad import nn, tasks  # noqa: E402

task = tasks.Addition(5)
model = nn.GPT(task.vocab_size, task.block_size, dim=64, n_layers=2, n_heads=4)
state = np.load(Path(__file__).resolve().parent.parent / "results" / "adder.npz")
model.load_state_dict({k: state[k] for k in state.files})
model.eval()


def add(a: int, b: int) -> int:
    prompt = task.format(a, b)[: task.prompt_len]
    out = model.generate(np.array([task.encode(prompt)]), task.answer_len)[0]
    return int(task.decode(out[task.prompt_len :])[::-1])


if len(sys.argv) == 3:
    a, b = int(sys.argv[1]), int(sys.argv[2])
    print(f"{a} + {b} = {add(a, b)}")
else:
    rng = np.random.default_rng()
    for s in task.sample(rng, 10, split="test"):
        a, b = int(s[:5]), int(s[6:11])
        got = add(a, b)
        print(f"{a:5d} + {b:5d} = {got:6d}  {'ok' if got == a + b else f'WRONG (should be {a + b})'}")
