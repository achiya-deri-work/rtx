"""Offline assignment quality on restored log affinities, under alternate segmentations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rtx._routing_pooled import segmented_transport
from rtx._routing_sequence import _Transport, reference_transport
from rtx.routing import BalancedRouter, SinkhornKernelConfig


def retention(mass, ids, lengths):
    """Use pre-selection mass. Ignore empty samples in sequence reductions."""
    k = ids.shape[1]
    best, greedy = mass.topk(k, dim=1)
    optimum = best.sum(1)
    selected = mass.gather(1, ids).sum(1)
    if not bool((optimum > 0).all() and torch.isfinite(mass).all()):
        raise ValueError("Expected finite mass with positive top-k in every row")
    ratio = selected / optimum
    ceiling = optimum.sum()
    baseline = mass.sum() * (k / mass.shape[1])
    excess = ceiling - baseline
    seq = torch.stack([x.mean() for x in ratio.split(lengths) if len(x)])
    p1, p5, median = ratio.quantile(ratio.new_tensor([0.01, 0.05, 0.5]))
    return {
        "mass": float(selected.sum() / ceiling),
        "excess": float((selected.sum() - baseline) / excess)
        if float(excess) > 1e-7 * float(ceiling)
        else None,
        "mean": float(ratio.mean()),
        "p1": float(p1),
        "p5": float(p5),
        "median": float(median),
        "under90": float((ratio < 0.9).float().mean()),
        "mean_seq": float(seq.mean()),
        "worst_seq": float(seq.min()),
        "overlap": float((ids[:, :, None] == greedy[:, None, :]).any(2).float().mean()),
    }


def solve(router, logp, prob):
    route = router._assign_pool(logp, tuple(router.config.to_token()), len(logp), prob)
    slots = route.expert_ids.size(1)
    ids = route.inverse // slots
    assert bool((ids.sort(1).values.diff(dim=1) > 0).all())
    assert bool((torch.bincount(ids.flatten(), minlength=logp.size(1)) == slots).all())
    assert torch.equal(
        route.expert_ids.flatten()[route.inverse],
        torch.arange(len(ids), device=ids.device)[:, None].expand_as(ids),
    )
    return ids


def capacity_ceiling(p, k):
    """Any prices upper-bound the best feasible total, even at early termination."""
    from scipy.optimize import minimize

    n, e = p.shape
    capacity = n * k // e
    assert n * k == capacity * e

    def dual(prices):
        v = torch.as_tensor(prices, dtype=p.dtype, device=p.device)
        values, idx = (p - v).topk(k, dim=1)
        loads = torch.bincount(idx.flatten(), minlength=e)
        return float(values.sum() + capacity * v.sum()), (
            capacity - loads
        ).double().cpu().numpy()

    result = minimize(
        dual, [0.0] * e, jac=True, method="L-BFGS-B", options={"maxiter": 100}
    )
    return float(result.fun / float(p.topk(k, dim=1).values.sum()))


@torch.no_grad()
def audit(folder, ceiling=False, schedule=None):
    k, steps = 4, 5
    router = BalancedRouter(
        1024,
        100,
        top_k=k,
        device="cuda",
        autotune="off",
        routing_scope="sequence_sinkhorn_pooled",
    )
    config = router.config
    if schedule is not None:
        threads, groups = schedule
        config = replace(config, forward=SinkhornKernelConfig(threads, 1, groups))
    cases = {
        "uniform": [512] * 100,
        "ragged": [0, 63, 704, 1281] * 25,
        "image_like": [196, 256, 576, 1020] * 25,
    }
    rows = []
    for i in range(12):
        scores = torch.load(
            folder / f"affinity-{i:02}.pt", weights_only=True, map_location="cuda"
        )
        assert scores.shape == (51200, 100)
        for name, lengths in cases.items():
            cu = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(
                0, dtype=torch.int32
            )
            logp, p = segmented_transport(scores, cu, k, steps, config)
            block = 1 if name == "uniform" else 4
            # The fixture repeats the same short length pattern. Solve in
            # FP64 across repetitions without padding or row-map arithmetic.
            pattern = lengths[:block]
            chunks = scores.double().view(-1, sum(pattern), 100).split(pattern, dim=1)
            ref = torch.cat(
                [
                    reference_transport(x.reshape(-1, 100), n, k, steps).reshape_as(x)
                    for x, n in zip(chunks, pattern, strict=True)
                    if n
                ],
                dim=1,
            ).reshape_as(scores)
            torch.testing.assert_close(logp, ref.float(), atol=1e-5, rtol=2e-6)
            oracle = ref.exp()
            ids = solve(router, logp, p)
            control = solve(router, ref.float(), oracle.float())
            changes = None
            if schedule is not None:
                baseline = solve(
                    router, *segmented_transport(scores, cu, k, steps, router.config)
                )
                changes = float(
                    (ids[:, :, None] != baseline[:, None, :]).all(2).float().mean()
                )
            elif name == "uniform":
                old = _Transport.apply(
                    scores, 512, k, steps, tuple(config.to_token()), True
                )
                assert torch.equal(ids, solve(router, *old))
            candidate = retention(oracle, ids, lengths)
            target = retention(oracle, control, lengths)
            upper = capacity_ceiling(oracle, k) if ceiling else None
            if upper is not None:
                assert upper + 1e-9 >= candidate["mass"]
            rows.append(
                {
                    "ceiling": upper,
                    "layer": i,
                    "pack": name,
                    "candidate": candidate,
                    "changed_fraction": changes,
                    "reference": target,
                    "raw": retention(scores.double().exp(), ids, lengths),
                    "max_log_error": float((logp - ref).abs().max()),
                    "passed": all(
                        candidate[key] + slack >= target[key]
                        for key, slack in (("mass", 0.001), ("p5", 0.005), ("p1", 0.01))
                    ),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--ceiling",
        action="store_true",
        help="Bound the best balanced solution with SciPy",
    )
    parser.add_argument("--schedule", type=int, nargs=2, metavar=("THREADS", "GROUPS"))
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = audit(args.fixture, args.ceiling, args.schedule)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("passed", sum(row["passed"] for row in report), "of", len(report))
    assert all(row["passed"] for row in report)
