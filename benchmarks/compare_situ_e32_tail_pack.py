"""Recheck fresh weight packing vs AdamW writers with the same E32 gate schedule."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32_pack as pack
from . import compare_situ_e32_tail as task


def run(idx, reverse, mirror):
    key = task.PLANS[idx]

    def build(plan, *args):
        assert plan == task.trial.PLAN
        return task.search.build(key, *args)

    orders = {i: list(pack.order(i, reverse)) for i in range(-1, 4)}
    keys = pack.KEYS[::-1] if mirror else pack.KEYS
    with (
        patch.object(pack.screen, "build", build),
        patch.object(pack, "KEYS", keys),
        patch.object(pack, "order", lambda i, rev: orders[i]),
    ):
        d = pack.run(idx, reverse)
    assert list(d["setup"]) == ["separate", *(keys[::-1] if reverse else keys)]
    d.update(
        driver=task.signature(Path(__file__)),
        tail_sources=task.sources(),
        tail_plan=key,
        mirror=mirror,
    )
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0, 5) if a.reverse else (5, 0):
            dst = a.out / f"{'swap' if a.mirror else 'pack'}{i}gpu{int(a.reverse)}.json"
            if dst.exists():
                raise FileExistsError(dst)
            d = run(i, a.reverse, a.mirror)
            with dst.open("x") as f:
                json.dump(d, f, allow_nan=False)
