"""Algorithmic sequence tasks with exact answers, so a trained model can be graded right or wrong.

Each task turns a problem into a string of tokens (prompt then answer) and says which positions
belong to the answer: training only scores the model on those, and evaluation asks the model to
write the answer greedily and checks it character by character.
"""

from __future__ import annotations

import numpy as np


class Task:
    vocab: str
    prompt_len: int
    answer_len: int

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def block_size(self):
        return self.prompt_len + self.answer_len - 1

    def encode(self, s: str) -> list[int]:
        return [self.vocab.index(c) for c in s]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)

    def sample(self, rng, n, split="train") -> list[str]:
        raise NotImplementedError

    def batch(self, rng, n, split="train"):
        """Inputs x, next-token targets y and a mask that is 1 on answer positions."""
        seqs = np.array([self.encode(s) for s in self.sample(rng, n, split)])
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        mask = np.zeros_like(y, dtype=np.float32)
        mask[:, self.prompt_len - 1 :] = 1
        return x, y, mask

    def accuracy(self, model, rng, n=1000, split="test", batch=500):
        """Fraction of problems whose whole answer the model writes correctly (greedy decoding)."""
        correct = 0
        examples = []
        for start in range(0, n, batch):
            strs = self.sample(rng, min(batch, n - start), split)
            seqs = np.array([self.encode(s) for s in strs])
            out = model.generate(seqs[:, : self.prompt_len], self.answer_len)
            ok = (out[:, self.prompt_len :] == seqs[:, self.prompt_len :]).all(axis=1)
            correct += int(ok.sum())
            for s, row, good in zip(strs, out, ok):
                if len(examples) < 8:
                    examples.append((s, self.decode(row), bool(good)))
        return correct / n, examples


class Addition(Task):
    """`a+b=` followed by the digits of a+b written backwards (least significant first, like
    long addition by hand, so each digit depends only on digits already seen plus a carry).

    Example with 3 digits: 042+519= then 1650, the reversed form of 0561.
    With reverse=False the sum is written normally, most significant digit first.
    Problems are split into train and test by a hash of (a, b), so test problems are never seen.
    """

    vocab = "0123456789+="

    def __init__(self, digits=3, test_fraction=0.1, reverse=True):
        self.digits = digits
        self.reverse = reverse
        self.prompt_len = 2 * digits + 2
        self.answer_len = digits + 1
        self.test_fraction = test_fraction

    def _is_test(self, a, b):
        h = (a * 1_000_003 + b * 999_983 + 12345) % 1_000_000_007
        h = (h * 2654435761) % 4294967296
        return h / 4294967296 < self.test_fraction

    def format(self, a, b):
        d = self.digits
        answer = f"{a + b:0{d + 1}d}"
        return f"{a:0{d}d}+{b:0{d}d}=" + (answer[::-1] if self.reverse else answer)

    def sample(self, rng, n, split="train"):
        out = []
        want_test = split == "test"
        hi = 10**self.digits
        while len(out) < n:
            a, b = rng.integers(0, hi, size=2)
            if self._is_test(int(a), int(b)) == want_test:
                out.append(self.format(int(a), int(b)))
        return out


class Sorting(Task):
    """`digits|` followed by the same digits in ascending order."""

    vocab = "0123456789|"

    def __init__(self, length=8):
        self.length = length
        self.prompt_len = length + 1
        self.answer_len = length

    def sample(self, rng, n, split="train"):
        # sequences are so many (10^8) that train and test overlap negligibly; the split only changes the seed stream
        out = []
        for _ in range(n):
            d = rng.integers(0, 10, size=self.length)
            out.append("".join(map(str, d)) + "|" + "".join(map(str, np.sort(d))))
        return out
