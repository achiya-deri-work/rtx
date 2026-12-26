"""Matched 3K-step continuation of the fixed-pool screens from identical seeds."""

import time

import torch

from .compare_masked_updates import interleave, order, paired
from .masked_precision_tail import additional_holdout


def train(a, task, keys, reverse, create, check):
    assert a.steps == 3000 and a.seed in (741, 742, 743) and a.seq == 512
    arms = {}

    def init(k):
        arms[k] = create(k)
        return arms[k]

    result = interleave(keys, reverse, init, check)
    assert all(len(r.history) == r.cursor == 524 for r in arms.values())
    extra, window = additional_holdout(a)
    rows = []
    for i in range(5):
        count = 119 if i == 0 else 125
        if i > 1:
            time.sleep(4)
        for k in order(keys, max(i - 1, 0), reverse):
            r = arms[k]
            start = time.perf_counter()
            gpu = r.advance(count)
            wall = 1000 * (time.perf_counter() - start) / count
            rows.append(
                {
                    "group": i - 1,
                    "key": k,
                    "step": r.cursor,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "count": count,
                }
            )
        step = 1000 + i * 500
        assert all(
            len(r.history) == r.cursor == r.opt.step.item() == r.replay.count == step
            for r in arms.values()
        )
        assert all(torch.isfinite(torch.tensor(r.history)).all() for r in arms.values())
        scores = check(arms)
        result["checks"].append({"step": step, "scores": scores})
        print("checked", step, scores, flush=True)
    wide = check(arms, extra)
    assert all(torch.isfinite(torch.tensor(v)).all() for v in wide.values())
    assert check(arms) == scores
    print("wide", wide, flush=True)
    speed = paired(rows, *keys)
    print("late speed", speed, flush=True)
    return dict(
        result,
        task=task,
        extra=window,
        wide=wide,
        steps=a.steps,
        seed=a.seed,
        init=arms[keys[0]].init,
        history={k: r.history for k, r in arms.items()},
        late_rows=rows,
        late_speed=speed,
    )
