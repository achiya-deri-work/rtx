"""Check local Inductor graph caching on the shortest dense training workload."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import torch
from torch._dynamo.utils import counters
from torch._inductor import config

from . import deploy_tuned_encoder as deploy

setup = deploy.setup


def run(board, folder, kind, stage):
    result = folder / f"{kind}.fx-{stage}.json"
    if result.exists():
        raise FileExistsError(result)
    root = folder / f"compiler-{kind}"
    assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).resolve() == root.resolve()
    if stage == "reload":
        assert (folder / f"{kind}.fx-fill.json").exists()
    else:
        assert not (root / "fxgraph").exists()
    log = setup.metadata(board, 512, kind)
    log.update(stage=stage, bindings=[])
    expected = setup.read(folder / f"{kind}.live.json")
    with (
        deploy.dense_model(512, log["opt"], kind, folder) as (ref, make, finish, rule),
        config.patch(fx_graph_cache=True, fx_graph_remote_cache=False),
    ):
        assert config.fx_graph_cache
        start = setup.stamp()
        arm = make(log)
        log["startup"] = setup.stamp() - start
        assert arm.init == expected["init"] == ref["init"] and arm.cursor == 12
        assert arm.replay.graph is not None
        assert arm.history == expected["history"][:12]
        stats = {
            k: {name: int(v) for name, v in counters[k].items() if "cache" in name}
            for k in ("inductor", "aot_autograd")
        }
        print("compiler", stage, kind, stats, log["startup"], flush=True)
        t = setup.stamp()
        for _ in range(16):
            arm.advance(93)
        seconds = setup.stamp() - t
        assert arm.cursor == 1500 and arm.history == expected["history"]
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        score = finish(arm)
        assert score == expected["score"]
        log.update(
            seconds=seconds,
            stats=stats,
            score=score,
            counts=dict(rule.counts),
            history_digest=sha256(
                torch.tensor(arm.history, dtype=torch.float64).numpy()
            ).hexdigest(),
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    setup.save(result, log)
    print("compiler_done", stage, kind, seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=("mx", "nv"))
    p.add_argument("stage", choices=("fill", "reload"))
    args = p.parse_args()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.folder, args.kind, args.stage)
