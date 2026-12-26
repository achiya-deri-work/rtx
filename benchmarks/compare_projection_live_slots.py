"""Validate independently selected one- and eight-call compiled schedules."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch

from . import compare_projection_replay_depth as depth
from . import probe_projection_live_slots as live

supply = live.supply


def run(path, reverse):
    screen = json.loads(path.read_bytes())
    assert screen["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert (
        screen["torch"] == str(torch.__version__)
        and screen["cutlass"] == cutlass.__version__
    )
    assert screen["source"] == {
        **live.slots.sources(),
        Path(live.__file__).name: sha256(Path(live.__file__).read_bytes()).hexdigest(),
    }
    plans = {"_".join(map(str, s)): s for s in live.slots.plans()}
    selected = {}
    for n in (1, 8):
        scores = screen["us"][f"{n}_1"]
        assert scores.keys() == plans.keys()
        selected[n] = plans[
            min(scores, key=lambda k, scores=scores: median(r[0] for r in scores[k]))
        ]

    def capture(key, inputs, depths):
        torch.compiler.reset()
        if key == "mx":
            op, _ = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
            return depth.capture_set(op, inputs, depths)
        op = torch.compile(
            partial(
                supply.direct_projection,
                fwd=supply.Pipeline(stages=2, unroll=3, stripe=2).key,
                dx="coop_3",
                dw="64x64",
                parallel="dw_first",
                prepack=False,
            ),
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        result = {}
        choices = selected if key == "early" else dict.fromkeys(depths, live.slots.BASE)
        for spec in dict.fromkeys(choices[n] for n in depths):
            graphs = live.capture(inputs, op, spec)
            for n in depths:
                if spec == choices[n]:
                    f, b, buf = graphs[n]
                    assert len(buf) == 3 * n
                    grads = tuple(zip(buf[n::2], buf[n + 1 :: 2], strict=True))
                    result[n] = f, b, buf[:n], grads
        return result

    with patch.object(depth, "capture", capture):
        result = depth.run(reverse, compare_control=True)
    result.update(
        choice=selected,
        base=live.slots.BASE,
        uuid=screen["device"],
        cutlass=cutlass.__version__,
        screen=sha256(path.read_bytes()).hexdigest(),
        source={
            **screen["source"],
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.screen, args.reverse)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
