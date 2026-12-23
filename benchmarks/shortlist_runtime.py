"""Export training-only GEMM winners and test them through the actual effort tuner."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from rtx.autotune.adapters import make_mxfp8_fully_prequant_adapter
from rtx.autotune.core import stable_id
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.prior import SCHEMA_VERSION, SCOPED_FEATURE_REVISION, semantic_contract
from rtx.inference_autotune import fully_prequant_config_to_dict, tune_mxfp8_inference_state
from rtx.kernels.mxfp8 import MXFP8Problem
from .shortlist_pool import SEED, digest, gemm_fixture, measure, panel, sample
from .shortlist_study import observations

# A third split. Every K differs from both the fit and tournament sets.
PROBES = ((768, 256, 896), (1536, 512, 1280), (1536, 1024, 896), (3072, 768, 896),
          (4096, 1280, 1280), (6144, 1024, 1280), (2048, 1536, 896), (7168, 2048, 1280))


def export(folder, path):
    pools = json.loads((folder / "pools.json").read_text())
    orders = json.loads((folder / "orders.json").read_text())
    model = json.loads((folder / "retrieval.json").read_text())
    train = observations(folder, pools, "train")
    env = train[0]["env"]
    if (orders["train"] != digest(train) or orders["pools"] != digest(pools)
            or orders["policies"]["retrieval"]["model"] != digest(model)):
        raise ValueError("incompatible training records")
    winners = []
    for spec, (shape, ids) in zip(pools["train"], model, strict=True):
        if shape != spec["shape"]:
            raise ValueError("missing or reordered training context")
        adapter = make_mxfp8_fully_prequant_adapter(MXFP8Problem(*shape), None, regime="hot")
        seed = adapter.deserialize(spec["candidates"][0]["config"])
        config = next(c["config"] for c in spec["candidates"] if c["id"] == ids[0])
        donor = adapter.deserialize(config)
        if donor.operand_scale_layouts != seed.operand_scale_layouts or adapter.rejection(donor):
            raise ValueError("incompatible donor")
        winners.append(dict(config=config, config_id=adapter.config_id(donor),
                            features={f"context.workload.{k}": v for k, v in zip("mnk", shape)}))
    contract = semantic_contract(adapter.context.family, adapter.context.kernel_revision,
                                 adapter.context.features())
    scope = dict(initial_config_id=adapter.config_id(seed),
                 device=dict(name=env["gpu"], torch_version=env["torch"],
                             cutlass_dsl_version=env["cutlass"], cute_compiler="extension"),
                 bounds={k: [min(vals), max(vals), 128] for k, vals in
                         zip("mnk", zip(*(shape for shape, _ in model)))})
    bundle = dict(contract=contract, scope=scope, training_ids_hash=digest(train), winners=winners)
    panel.write(path, dict(schema_version=SCHEMA_VERSION, feature_revision=SCOPED_FEATURE_REVISION,
                           deployment_enabled=False, bundles={stable_id(contract): bundle}))


def run(root, artifact, arm, index, mode):
    shape = PROBES[index]
    path = root / f"{arm}-{index}"
    path.mkdir(parents=True, exist_ok=False)
    policy = AutotunePolicy.preset("quick", forward_measurement_mode=mode)
    if arm == "retrieve":
        policy = AutotunePolicy.preset("quick", max_trials=4, forward_measurement_mode=mode, prior_artifact=str(artifact),
            allow_research_prior=True, prior_search="retrieval", initial_neighborhood_trials=1)
    elif arm == "four":
        policy = AutotunePolicy.preset("quick", max_trials=4, forward_measurement_mode=mode)
    torch.manual_seed(SEED + index)
    env = panel.metadata()
    env.pop("uuid")
    torch.cuda.synchronize()
    start = time.perf_counter()
    config = tune_mxfp8_inference_state(MXFP8Problem(*shape), state="fully_prequantized",
        activation_layout="row_major", weight_layout="row_major", cache_dir=path, policy=policy)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    log, = path.rglob("observations.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    attempts = [dict(strategy=r["strategy"], id=digest(r["config"])[:20],
                     status=r["outcome"]["status"]) for r in rows]
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        cfg = fully_prequant_config_to_dict(config)
        checks = []
        for _ in range(2):
            prepare, _ = gemm_fixture(shape)
            fn, error = prepare(cfg)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                owner = fn()
            checks.append(dict(max_abs=error, timing=sample(graph)))
            graph.reset()
            del owner
    panel.write(path / "direct.json", dict(arm=arm, index=index, shape=shape, env=env,
        mode=mode, seconds=elapsed, attempts=attempts, winner=digest(cfg)[:20], config=cfg, checks=checks))
    print("RESULT", index, arm, round(elapsed, 3), [r["strategy"] for r in attempts],
          [round(c["timing"]["ms"], 6) for c in checks])


def verify(root, indices):
    env = panel.metadata()
    env.pop("uuid")
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        for i in indices:
            rows = [json.loads((root / f"{a}-{i}/direct.json").read_text())
                    for a in ("quick", "retrieve")]
            if any(r["env"] != env or tuple(r["shape"]) != PROBES[i]
                   or r["winner"] != digest(r["config"])[:20] for r in rows):
                raise ValueError("direct comparison mismatch")
            if rows[0]["winner"] == rows[1]["winner"]:
                continue
            torch.manual_seed(SEED + i)
            prepare, targets = gemm_fixture(PROBES[i])
            arms = [measure(prepare, targets, r["config"]) for r in rows]
            reps = max(5, math.ceil(5 / min(r["first"]["ms"] for r, _ in arms)))
            timing = panel.evaluate_timing(arms[0][1][0], arms[1][1][0], reps, 4.)
            panel.write(root / f"verified-{i}.json", dict(inputs=digest(rows), timing=timing))
            for _, (graph, _, _) in arms:
                graph.reset()
            del arms
            print(i, timing["speedup"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("arm", choices=("export", "quick", "retrieve", "four", "verify"))
    p.add_argument("indices", type=int, nargs="*")
    p.add_argument("--mode", choices=("host", "cuda_graph"), default="host")
    a = p.parse_args()
    if a.arm == "export":
        export(a.root / "gemm", a.artifact)
    elif a.arm == "verify" and a.indices:
        verify(a.root, a.indices)
    elif a.arm in ("quick", "retrieve", "four") and len(a.indices) == 1:
        run(a.root, a.artifact, a.arm, a.indices[0], a.mode)
    else:
        p.error("specify one probe index for a run or one or more for verification")


if __name__ == "__main__":
    main()
