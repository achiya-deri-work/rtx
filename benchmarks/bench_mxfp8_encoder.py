"""Compare the bidirectional MHA64 encoder with schedule 6 and dense FA2/FA4."""

import argparse
import json
from pathlib import Path

import torch

import coverage_mxfp8_projected as coverage
from rtx.autotune.mxfp8_attention import compare, tune


def cases():
    lengths = {**coverage.LENGTHS, "256": (256,) * 16, "4k": (4096,) * 8, "8k": (8192,) * 4}
    return {name: coverage.Case(True, seq, seq, 8, 8, 64, False) for name, seq in lengths.items()}


def tune_case(case, root, budget):
    """Tune one exact packed length vector. Keep the same numerical recipe."""
    recipe = "mx_square_decoded"
    seed = f"{recipe}@0"

    def evaluate(schedule):
        candidate = f"{recipe}@{schedule}"

        def paired(graphs, outputs):
            relative, absolute = coverage.differences(outputs[candidate], outputs[seed])
            if max(relative.values()) > .001:
                raise RuntimeError(f"schedule changed gradients {relative}")
            timing = compare(graphs[seed], graphs[candidate], repeats=1)
            return dict(timing, relative_l2=relative, max_abs=absolute)

        return coverage.measure(case, (seed, candidate), paired=paired)

    with torch.cuda.stream(torch.cuda.Stream()):
        winner, trials = tune(lengths=case.q_lengths, heads=case.hq, kv_heads=case.hkv, width=case.d,
                              causal=False, recipe=recipe, evaluate=evaluate, root=root, budget=budget)
    return dict(winner=winner, trials=trials, lengths=case.q_lengths, causal=False, gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fa4-source", type=Path)
    mode.add_argument("--tune", type=Path)
    parser.add_argument("--budget", type=int, choices=(2, 3, 4), default=2)
    args = parser.parse_args()
    laptop = torch.cuda.get_device_properties(0).total_memory < 12 * 2**30
    torch.cuda.set_per_process_memory_fraction(.22 if laptop else .15)
    case = cases()[args.case]
    if args.tune is not None:
        result = tune_case(case, args.tune, args.budget)
    else:
        result = coverage.run(args, case=case, reserve_mib=2048 if laptop else 6144,
                              arms=("mx_square_decoded@6", "mx_square_decoded@7"))
        result["causal"] = False
    print(json.dumps(result, allow_nan=False))
