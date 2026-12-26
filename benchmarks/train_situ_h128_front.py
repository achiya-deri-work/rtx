"""Matched 3,000-step check of the H128 decoder and selected kernel schedules."""

import argparse
import gc
import json
from pathlib import Path

import torch

from .report_situ_h128_front import ROOT, select
from .train_situ_h128_learning import (
    LIMIT,
    TOKENS,
    Schedule,
    Training,
    make_ids,
    settings,
    write,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--experts", type=int, choices=(64, 128), required=True)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    e = a.experts
    a.seed = 711
    a.opt = "muon"
    a.depth = 4
    a.seq = 512
    a.batch = e // 8
    a.steps = LIMIT
    a.front = "both"
    a.study = ROOT
    a.tuning = select(json.loads((ROOT / f"hopt{e}.json").read_text()))
    a.wide = True
    a.schedules = (Schedule(gram_k=32),) * 2
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = make_ids(a, TOKENS, False)
        ref = None
        for arm in ("mx", "publish"):
            dst = a.out / f"learn{e}{arm}.json"
            if dst.exists():
                raise FileExistsError(dst)
            gc.collect()
            torch.cuda.empty_cache()
            result = Training(a, arm, ids, ref).run()
            result.update(front=a.front, selected=a.tuning)
            prev = json.loads(
                (ROOT.parent / "learning" / f"e{e}_muon" / f"{arm}711.json").read_text()
            )
            for key in (
                "init",
                "data",
                "zero",
                "validation",
                "torch",
                "device",
                "tokens",
                "params",
            ):
                assert result[key] == prev[key], key
            write(dst, result)
            ref = result


if __name__ == "__main__":
    main()
