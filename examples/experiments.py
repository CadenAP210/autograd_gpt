"""Reproduces every number and figure in the README:  python examples/experiments.py

Trains small GPTs on addition and sorting in parallel (one process per run), then times scratchgrad
against PyTorch and draws the attention patterns of a trained adder. About 15 minutes on 8 cores.
Writes results/results.json, results/*.svg and results/adder.npz.
"""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # one core per training run; runs go in parallel instead

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratchgrad import nn, no_grad, tasks  # noqa: E402
from scratchgrad.optim import AdamW  # noqa: E402
from scratchgrad.train import train  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)


def make_task(spec):
    kind, arg, rev = spec
    return tasks.Addition(arg, reverse=rev) if kind == "add" else tasks.Sorting(arg)


def run(job):
    name, spec, kw = job
    task = make_task(spec)
    model, hist = train(task, log=None, **kw)
    acc, examples = task.accuracy(model, np.random.default_rng(99), n=2000)
    return {"name": name, "task": spec, "config": kw, "history": hist, "final_accuracy": acc,
            "examples": examples, "parameters": model.num_parameters(), "state": model.state_dict()}


def jobs():
    out = []
    for digits in (3, 5):
        for rev in (True, False):
            for seed in range(3):
                out.append((f"add{digits}-{'reversed' if rev else 'forward'}-s{seed}", ("add", digits, rev),
                            dict(seed=seed, steps=6000, eval_every=250)))
    for layers in (1, 2, 4):
        for seed in range(2):
            out.append((f"add5-reversed-L{layers}-s{seed}", ("add", 5, True), dict(seed=seed, n_layers=layers, steps=6000, eval_every=250)))
    for seed in range(2):
        out.append((f"sort8-s{seed}", ("sort", 8, None), dict(seed=seed, steps=4000, eval_every=250)))
    return out


# ---------------------------------------------------------------------------- speed vs PyTorch
def speed(steps=50):
    task = tasks.Addition(5)
    rng = np.random.default_rng(0)
    batches = [task.batch(rng, 128) for _ in range(steps + 5)]
    model = nn.GPT(task.vocab_size, task.block_size, dim=64, n_layers=2, n_heads=4)
    opt = AdamW(model.parameters(), lr=1e-3)
    res = {}
    for i, (x, y, m) in enumerate(batches):
        if i == 5:
            t0 = time.perf_counter()
        opt.zero_grad()
        model(x).cross_entropy(y, m).backward()
        opt.step()
    res["scratchgrad"] = (time.perf_counter() - t0) / steps * 1000
    try:
        import torch

        from scratchgrad.torch_reference import torch_gpt

        torch.set_num_threads(1)
        params = {k: torch.tensor(v.data, requires_grad=True) for k, v in model.named_parameters()}
        topt = torch.optim.AdamW(params.values(), lr=1e-3)
        for i, (x, y, m) in enumerate(batches):
            if i == 5:
                t0 = time.perf_counter()
            topt.zero_grad()
            logits = torch_gpt(params, torch.tensor(x), 2, 4)
            tm = torch.tensor(m).reshape(-1)
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, task.vocab_size), torch.tensor(y).reshape(-1), reduction="none")
            ((nll * tm).sum() / tm.sum()).backward()
            topt.step()
        res["pytorch"] = (time.perf_counter() - t0) / steps * 1000
    except ImportError:
        pass
    return res


# ---------------------------------------------------------------------------- figures
COLORS = {"reversed": "#2e86ab", "forward": "#e07a5f", "L1": "#e07a5f", "L2": "#2e86ab", "L4": "#3b9c6e"}


def line_chart(series, title, ylabel, path, y_max=1.0, percent=True):
    """series: list of (label, color, [(x, y), ...], dashed)."""
    W, H, l, r, t, b = 560, 320, 64, 150, 34, 46
    x_max = max(x for _, _, pts, _ in series for x, _ in pts)
    px = lambda x: l + x / x_max * (W - l - r)
    py = lambda y: t + (1 - y / y_max) * (H - t - b)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{(l + W - r) / 2}" y="20" text-anchor="middle" font-size="13">{title}</text>']
    for k in range(6):
        y = y_max * k / 5
        s.append(f'<line x1="{l}" x2="{W - r}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="#e5e5e5"/>')
        s.append(f'<text x="{l - 6}" y="{py(y) + 4:.1f}" text-anchor="end">{y * 100:.0f}%</text>' if percent else
                 f'<text x="{l - 6}" y="{py(y) + 4:.1f}" text-anchor="end">{y:.1f}</text>')
    for k in range(0, int(x_max) + 1, 1000):
        s.append(f'<text x="{px(k):.1f}" y="{H - b + 16}" text-anchor="middle">{k}</text>')
    s.append(f'<text x="{(l + W - r) / 2}" y="{H - 10}" text-anchor="middle">training step</text>')
    s.append(f'<text transform="translate(16,{(t + H - b) / 2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    legend = {}
    for label, color, pts, dashed in series:
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        s.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-opacity="0.85"{dash} points="'
                 + " ".join(f"{px(x):.1f},{py(min(y, y_max)):.1f}" for x, y in pts) + '"/>')
        legend[label] = (color, dashed)
    for i, (label, (color, dashed)) in enumerate(legend.items()):
        y = t + 14 + 20 * i
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        s.append(f'<line x1="{W - r + 12}" x2="{W - r + 36}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"{dash}/>')
        s.append(f'<text x="{W - r + 42}" y="{y + 4}">{label}</text>')
    s.append("</svg>")
    path.write_text("\n".join(s))


def attention_figure(model, task, path):
    """Average attention from each answer position to every earlier position, per layer and head."""
    rng = np.random.default_rng(5)
    x, _, _ = task.batch(rng, 500, split="test")
    with no_grad():
        model.eval()
        model(x)
    maps = [blk.attn.last_attention.mean(axis=0) for blk in model.blocks]  # (H, T, T) per layer
    labels = [f"a{task.digits - 1 - i}" for i in range(task.digits)] + ["+"] + [f"b{task.digits - 1 - i}" for i in range(task.digits)] + ["="]
    labels += [f"s{i}" for i in range(task.answer_len - 1)]
    rows = list(range(task.prompt_len - 1, task.block_size))  # positions that predict answer digits
    cell = 15
    L, Hh = len(maps), maps[0].shape[0]
    pw = len(labels) * cell
    ph = len(rows) * cell
    gap = 26
    W = 60 + Hh * (pw + gap)
    Hgt = 60 + L * (ph + 50)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hgt}" font-family="sans-serif" font-size="9">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{W / 2}" y="18" text-anchor="middle" font-size="13">Where a trained {task.digits}-digit adder looks when writing each digit of the sum</text>']
    for li, m in enumerate(maps):
        for h in range(Hh):
            ox = 50 + h * (pw + gap)
            oy = 50 + li * (ph + 50)
            s.append(f'<text x="{ox + pw / 2}" y="{oy - 18}" text-anchor="middle" font-size="11">layer {li + 1}, head {h + 1}</text>')
            for ri, row in enumerate(rows):
                for c in range(len(labels)):
                    v = m[h, row, c] if c <= row else 0
                    shade = int(255 - 225 * v)
                    s.append(f'<rect x="{ox + c * cell}" y="{oy + ri * cell}" width="{cell - 1}" height="{cell - 1}" fill="rgb({shade},{shade + int(15 * v)},255)"/>')
            for c, lab in enumerate(labels):
                s.append(f'<text x="{ox + c * cell + cell / 2}" y="{oy - 4}" text-anchor="middle">{lab}</text>')
            if h == 0:
                for ri in range(len(rows)):
                    s.append(f'<text x="{ox - 4}" y="{oy + ri * cell + 11}" text-anchor="end">s{ri}</text>')
    s.append(f'<text x="50" y="{Hgt - 10}" font-size="10">Rows: the output digit being written (s0 = units). Columns: input positions (a2 = hundreds digit of a). Darker = more attention.</text>')
    s.append("</svg>")
    path.write_text("\n".join(s))


def main():
    t0 = time.time()
    js = jobs()
    print(f"training {len(js)} models on {os.cpu_count()} cores ...", flush=True)
    with Pool(min(len(js), os.cpu_count())) as pool:
        runs = pool.map(run, js, chunksize=1)
    print(f"  done in {time.time() - t0:.0f} s\n")
    by = {r["name"]: r for r in runs}

    def steps_to(hist, thr=0.99):
        return next((h["step"] for h in hist if h["test_accuracy"] >= thr), None)

    summary = {}
    print("== Addition: answer written reversed (units first) vs normal order ==")
    for d in (3, 5):
        for rev in ("reversed", "forward"):
            rs = [by[f"add{d}-{rev}-s{s}"] for s in range(3)]
            accs = [r["final_accuracy"] for r in rs]
            st = [steps_to(r["history"]) for r in rs]
            summary[f"add{d}-{rev}"] = {"final_accuracy": accs, "steps_to_99": st, "parameters": rs[0]["parameters"]}
            print(f"  {d} digits, {rev:8s}: held-out accuracy {', '.join(f'{a:.2%}' for a in accs)};  steps to 99%: {st}")
    print("\n== 5-digit reversed addition vs depth ==")
    for L in (1, 2, 4):
        rs = [by[f"add5-reversed-L{L}-s{s}"] for s in range(2)]
        summary[f"add5-L{L}"] = {"final_accuracy": [r["final_accuracy"] for r in rs], "steps_to_99": [steps_to(r["history"]) for r in rs], "parameters": rs[0]["parameters"]}
        print(f"  {L} layer(s), {rs[0]['parameters']} parameters: accuracy {', '.join(f'{r['final_accuracy']:.2%}' for r in rs)}; steps to 99%: {[steps_to(r['history']) for r in rs]}")
    print("\n== Sorting 8 digits ==")
    for s in range(2):
        r = by[f"sort8-s{s}"]
        print(f"  seed {s}: accuracy {r['final_accuracy']:.2%}, steps to 99%: {steps_to(r['history'])}")
    summary["sort8"] = {"final_accuracy": [by[f"sort8-s{s}"]["final_accuracy"] for s in range(2)], "steps_to_99": [steps_to(by[f"sort8-s{s}"]["history"]) for s in range(2)]}

    print("\n== Time per training step (5-digit addition, batch 128, 2 layers, one core) ==")
    sp = speed()
    for k, v in sp.items():
        print(f"  {k:12s} {v:.1f} ms")
    summary["ms_per_step"] = sp

    # figures
    series = []
    for d, dashed in ((3, True), (5, False)):
        for rev in ("reversed", "forward"):
            for s in range(3):
                h = by[f"add{d}-{rev}-s{s}"]["history"]
                series.append((f"{d} digits, {rev}", COLORS[rev], [(e["step"], e["test_accuracy"]) for e in h], dashed))
    line_chart(series, "Held-out accuracy on addition (3 seeds each)", "problems fully correct", OUT / "addition.svg")
    series = []
    for L in (1, 2, 4):
        for s in range(2):
            h = by[f"add5-reversed-L{L}-s{s}"]["history"]
            series.append((f"{L} layer{'s' if L > 1 else ''}", COLORS[f"L{L}"], [(e["step"], e["test_accuracy"]) for e in h], False))
    line_chart(series, "5-digit addition: effect of depth (2 seeds each)", "problems fully correct", OUT / "depth.svg")

    best = by["add3-reversed-s0"]
    task = make_task(best["task"])
    model = nn.GPT(task.vocab_size, task.block_size, **{k: best["config"].get(k, v) for k, v in dict(dim=64, n_layers=2, n_heads=4).items()}, seed=0)
    model.load_state_dict(best["state"])
    attention_figure(model, task, OUT / "attention.svg")

    adder = by["add5-reversed-s0"]
    np.savez_compressed(OUT / "adder.npz", **adder["state"])

    for r in runs:
        del r["state"]
    (OUT / "results.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=1, default=float))
    print(f"\nwrote results/ in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
