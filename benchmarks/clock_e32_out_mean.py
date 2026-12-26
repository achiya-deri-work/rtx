"""Evaluate the verified E32 MXFP8 trajectory at NVFP4 training-time budgets."""

import argparse
import json
from pathlib import Path

import torch

from . import report_e32_out_mean as audit
from . import train_e32_out_mean as train


def replay(board, root):
    mx = None
    opt = audit.OPTS[board]
    for seed in audit.SEEDS:
        path = root / f"{opt}{seed}.json"
        dest = root / f"clock_{opt}{seed}.json"
        if dest.exists():
            raise FileExistsError(dest)
        d = json.loads(path.read_bytes())
        audit.verify(d, opt, seed)
        a, ids, ref, meta, plan = train.prior.setup(board, seed)
        extra, window = train.base.prior.additional_holdout(a)
        assert meta == d["meta"] and window == d["extra"] and plan == d["plan"]
        if mx is None:
            mx, _ = train.capture(a, ids, ref, "mx")
        else:
            train.base.reuse(mx, a, ids, ref)
        targets = audit.budgets(d)
        steps = {t for seq in targets.values() for t in seq}
        scores = {}
        for step in sorted(steps | {1500}):
            while mx.cursor < step:
                mx.advance(min(93, step - mx.cursor))
            assert mx.history == d["history"]["mx"][:step]
            row = {"held": mx.check(ids[a.steps :])}
            if step == 1500 or any(step == seq[-1] for seq in targets.values()):
                row["extra"] = mx.check(extra)
            scores[str(step)] = row
        assert scores["1500"]["extra"] == d["final"]["mx"]["native"]
        assert scores["1500"]["held"] == d["checks"][-1]["scores"]["mx"]
        record = {
            "source": audit.audit.digest(Path(__file__)),
            "archive": audit.audit.digest(path),
            "targets": targets,
            "scores": scores,
        }
        with dest.open("x") as f:
            json.dump(record, f, allow_nan=False)
        print("verified", opt, seed, targets, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    train.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        replay(args.board, args.root)
