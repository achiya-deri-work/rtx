"""Profile a warmed public RTX_FA4 training graph using cudaProfilerApi capture."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from bench_rtx_fa4 import CASES, backend_api, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--rtx-source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    args.rtx_source = args.rtx_source.resolve()
    case = CASES[args.case]
    seed = 1234 + list(CASES).index(args.case)
    torch.set_float32_matmul_precision("highest")
    api, env = backend_api("rtx", args)
    graphs, keepalive, info = prepare("rtx", api, case, seed, phases=("training",))
    graph = graphs["training"]
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    args.metadata.write_text(json.dumps(dict(case=args.case, shape=asdict(case), seed=seed,
        env=env, device=props.name, uuid=str(props.uuid), torch=torch.__version__,
        cuda=torch.version.cuda, setup=info, replays=args.replays), indent=2))
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.replays):
        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
