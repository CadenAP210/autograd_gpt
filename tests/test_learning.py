"""End-to-end: the GPT actually learns a task, quickly enough for CI."""

import numpy as np

from scratchgrad import tasks
from scratchgrad.train import train


def test_gpt_learns_to_sort_short_lists():
    task = tasks.Sorting(4)
    model, hist = train(task, steps=600, batch=64, dim=32, n_layers=2, lr=3e-3, warmup=50, eval_every=600, log=None)
    assert hist[0]["test_accuracy"] < 0.05
    assert hist[-1]["test_accuracy"] > 0.9
    acc, _ = task.accuracy(model, np.random.default_rng(1), n=500)
    assert acc > 0.9


def test_addition_split_is_disjoint_and_formatted():
    task = tasks.Addition(3)
    rng = np.random.default_rng(0)
    train_set = set(task.sample(rng, 3000, "train"))
    test_set = set(task.sample(rng, 300, "test"))
    assert not train_set & test_set
    assert task.format(42, 519) == "042+519=1650"
    assert tasks.Addition(3, reverse=False).format(42, 519) == "042+519=0561"
