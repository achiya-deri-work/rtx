"""Profile the 2,048-slot 1B run at the continuation boundary on one idle SM120.

Use the original continuation work directory and pass the first and second
2048 run directories as --previous and --continuation. Copy the matching
nv-cache to the output root for warm schedule reuse. Never modify the source run.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import time
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch

from rtx._mxfp8_cute_batch import packed_qkv
from rtx._routing_hard import HardRoutingPlan
from rtx.optim._muon_schedule import options

from . import train_packed_batch as batch
from .train_packed_batch import ARM, base


def memory_breakdown():
    """Separate CUDA graph address reservations from ordinary allocator cache."""
    torch.cuda.synchronize()
    snapshot = torch.cuda.memory_snapshot()
    sizes = {}
    for segment in snapshot:
        pool = segment.get("segment_pool_id")
        kind = "graph" if pool and any(pool) else "ordinary"
        for key in ("total_size", "allocated_size", "active_size"):
            sizes[kind + "_" + key] = sizes.get(kind + "_" + key, 0) + segment[key]
    free, total = torch.cuda.mem_get_info()
    sizes.update(
        free=free,
        total=total,
        live=torch.cuda.memory_allocated(),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )
    return {k: round(v / 2**30, 4) for k, v in sizes.items()}


def replay_tables():
    """Two groups of 50 slots each. Keep 25,600 tokens per attention group."""
    lengths = ([0, 1024, 63, 961, 196, 828, 256, 768, 577, 447] * 5
               + [384, 640, 1, 1023, 511, 513, 0, 1024, 95, 929] * 5)
    offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    positions = torch.cat([torch.arange(n) for n in lengths]).to("cuda")
    angle = positions.float()[:, None] * (10000.0 ** (-torch.arange(32, device="cuda").float() / 32))
    return offsets, angle.sin(), angle.cos()


def fused_attention(self, x, cu, sin, cos):
    """Let training consume the inverse prologue in the direct gradient packer."""
    from rtx.optim._prenorm import _project_norm

    a = self.attn
    packed = (a.qk_weight, a.log_gain, sin, cos, cu, self.ragged_bound, a.eps, self.plan)
    out = _project_norm(x, a, self.pre.weight, self.pre.eps, packed=packed)
    return a.out_proj(out.flatten(1))


def joint_attention(self, x, cu, sin, cos):
    """Keep dQ, dK and dV in the final contiguous projection-gradient buffer."""
    a = self.attn
    qkv = batch.rmsnorm_linear(x, a, self.pre.weight, self.pre.eps)
    out = packed_qkv(
        qkv.view(len(x), -1, 64),
        a.qk_weight,
        a.log_gain,
        sin,
        cos,
        cu,
        self.ragged_bound,
        a.eps,
        self.plan,
    )
    return a.out_proj(out.flatten(1))


def full_attention(self, x, cu, sin, cos):
    # 100 independent sequences in one launch, including the two QK transforms.
    a = self.attn
    qkv = batch.rmsnorm_linear(x, a, self.pre.weight, self.pre.eps)
    out = batch.mx._apply(
        *(t.view(len(x), -1, 64) for t in qkv.chunk(3, -1)),
        cu,
        getattr(self, "ragged_bound", 512),
        0,
        False,
        a.eps,
        self.plan,
        None,
        0,
        a.qk_weight,
        a.log_gain,
        sin,
        cos,
    )
    return a.out_proj(out.flatten(1))


def eager_repair(plan, scores, out):
    # Nsight Compute cannot replay a CUDA graph with conditional nodes.
    plan.scores.copy_(scores)
    plan.initialize()
    for i in range(256):
        if bool((plan.loads == plan.n * plan.k // plan.e).all()):
            break
        plan.body(plan.early_op if i < 16 else None)
    else:
        raise ValueError("unbalanced diagnostic replay")
    out.copy_(plan.current)


def run(a, stack):
    memory_probe = None
    if a.vram:
        from .packed_vram import Memory

        memory_probe = Memory(a.out)
        memory_probe.track(stack, a.vram_share_route)
    start = time.perf_counter()
    marks = {}

    def mark(name):
        if memory_probe:
            memory_probe.stage(name)
        torch.cuda.synchronize()
        marks[name] = time.perf_counter() - start
        print(name, round(marks[name], 3), round(torch.cuda.memory_allocated() / 2**30, 3), flush=True)

    meta = json.loads((a.work / "common.json").read_text())
    old = json.loads((a.previous / "manifest.json").read_text())
    cfg = (
        dict(old, start_step=0, start_tokens=0)
        if a.fresh
        else json.loads((a.continuation / "manifest.json").read_text())
    )
    load = cfg["load"] if a.vram and a.fresh else 2048
    size = load * base.E // 4
    assert load in batch.LOADS and cfg["arm"] == ARM and cfg["load"] == load and cfg["batch_tokens"] == size
    assert cfg["lr"] == 0.0003 and cfg["init"] == old["init"] == meta["init"]
    assert cfg["train"] == meta["train"] and cfg["val"] == meta["val"] == old["val"]
    assert cfg["start_tokens"] == (0 if a.fresh else old["tokens"])
    assert old["tokens"] == batch.TOKENS
    assert tuple(meta["spec"]) == tuple(base.SPEC)
    model = base.build(ARM)
    for layer in model.layers:
        layer.ffn.router.sinkhorn_history = a.sinkhorn_history
        if a.ragged_replay or a.loose_bound:
            layer.ragged_bound = 1024
        if a.segmented_routing:
            layer.ffn.router.routing_scope = "sequence_sinkhorn_pooled"
    weights = torch.load(a.work / "init.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(weights, strict=True)
    assert base.digest(*model.state_dict().values()) == meta["init"]
    del weights
    if memory_probe:
        memory_probe.stage("init")
    for layer in model.layers:
        if a.backward is not None or a.inverse is not None:
            old_plan = batch.mx.Plan(*layer.plan)
            layer.plan = tuple(
                old_plan._replace(
                    backward=a.backward if a.backward is not None else old_plan.backward,
                    inverse=a.inverse if a.inverse is not None else old_plan.inverse,
                )
            )
        layer.attention = MethodType(
            full_attention
            if a.single_attention
            else batch.joint_attention
            if a.joint
            else batch.wide_attention,
            layer,
        )
    if a.profile_cache:
        from rtx.routing import SinkhornKernelConfig

        from .benchmark_packed_profiles import calibrate

        with torch.random.fork_rng(devices=[0]):
            selected = calibrate(a.profile_cache)
        base.write(a.out / "profile.json", selected)
        fwd, bwd = (SinkhornKernelConfig(t, 1, g) for t, g in selected["transport"])
        for layer in model.layers:
            router = layer.ffn.router
            router._pooled_plans[(0, size, 100, True)] = replace(router.config, forward=fwd, backward=bwd)
            layer.plan = tuple(selected["attention"])
    data = batch.rebatch(base.inputs(a.work, meta, "train", host=a.stage_inputs), load)
    val = base.inputs(a.work, meta, "val")
    tab, valtab = batch.tables(size), base.tables()
    if a.ragged_replay:
        variants = (tuple(t.clone() for t in tab), replay_tables())
    mark("inputs")
    opt = base.bind(model, ARM, a.out)
    if memory_probe:
        memory_probe.stage("packed")
    x = torch.randn(size, base.D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    counter = a.mode == "counter"
    with patch.object(HardRoutingPlan, "launch_into", eager_repair) if counter else nullcontext():
        for layer in model.layers:
            opt.autotune_(lambda layer=layer, x=x: layer(x, *tab))
    del x
    reference = json.loads((a.continuation / "plans.json").read_text())
    prev = reference["muon"]["delayed"]
    plan = options(opt._delayed)[prev["winner"]]
    assert repr(plan) == prev["selected"]
    assert opt._delayed.worker is not None and prev["winner"]
    opt._delayed.schedule = plan
    opt.muon_results["delayed"] = prev

    panel_plans = []
    for u in opt._units:
        if u.kind != "eden_experts":
            continue
        key = (size, True, 3, load, 4)
        # Keep the matched control schedule fixed in memory ablations.
        if a.save_tokens:
            u.save_tokens = True
        choice = u.search.by_shape[key]
        if a.panels == "half":
            choice = replace(choice, half_panel=True)
            u.search.by_shape[key] = choice
        panel_plans.append(repr(choice))
    assert len(panel_plans) == base.DEPTH
    base.write(a.out / "panels.json", panel_plans)
    print("experts with 64-column scratch", sum("half_panel=True" in s for s in panel_plans))
    if a.panels == "auto" and load == 2048:
        for name, group in reference["training"].items():
            if name.endswith(".ffn.gate_up.weight"):
                group["training"].pop(str(key))

    def check_plans(a, b):
        for k, v in a.items():
            if k in ("selected", "winner"):
                assert v == b[k], (k, v, b[k])
            if isinstance(v, dict) and k not in ("median_us", "confirmation_us", "rejected"):
                check_plans(v, b[k])

    actual = {
        "gram": opt.gram_results,
        "training": opt.tuning_results,
        "muon": opt.muon_results,
        "storage": opt.packed_weights(),
    }
    if load == 2048:
        check_plans(reference, json.loads(json.dumps(actual)))
    else:
        # Fresh shape probes tune model schedules locally. Keep the same optimizer.
        check_plans({k: reference[k] for k in ("gram", "muon")}, json.loads(json.dumps(actual)))
    base.write(a.out / "plans.json", actual)
    mark("plans")

    def objective(ids, idx, labels):
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *tab)
        return base.head(model, h, idx, labels)

    compiled = torch.compile(objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    if not a.fresh:
        record = torch.load(a.previous / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
        assert (
            record["step"] == cfg["start_step"] and record["arm"] == ARM and record["init"] == cfg["init"]
        )
        with torch.no_grad():
            for k, p in model.named_parameters():
                if p not in opt._slots:
                    p.copy_(record["ordinary"][k])
            opt.load_state_dict(record["optimizer"])
    if a.routing_fixture:
        # Offline diagnostic on the restored model, before capture. Never
        # retain the layer activations or time the extra forward.
        with torch.no_grad():
            hidden = model.embed(data[0][0].to(device="cuda", dtype=torch.long))
            def save_scores(router, inputs):
                scores = router.log_affinities(inputs[0]).detach().cpu()
                torch.save(scores, a.out / f"affinity-{index:02}.pt")
            for index, layer in enumerate(model.layers):
                with layer.ffn.router.register_forward_pre_hook(save_scores):
                    hidden = layer(hidden, *tab)
            del hidden
    if a.split_experts:
        from .packed_split_muon import enable

        enable(opt)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    mark("restore")
    plans = []
    counts = {}
    original = eager_repair if counter else HardRoutingPlan.launch_into

    def observe(plan, scores, out):
        if all(x is not plan for x in plans):
            plans.append(plan)
        if counter and torch.cuda.is_current_stream_capturing():
            plan.scores.copy_(scores)
            plan.initialize()
            for i in range(counts[id(plan)]):
                plan.body(plan.early_op if i < 16 else None)
            out.copy_(plan.current)
        else:
            original(plan, scores, out)
            if counter:
                counts[id(plan)] = int(plan.phase)

    def signature():
        digest = hashlib.sha256()
        rounds = []
        assert len(plans) == base.DEPTH, len(plans)
        for plan in plans:
            assert bool((plan.loads == load).all())
            digest.update(plan.current.cpu().numpy().tobytes())
            rounds.append(int(plan.phase))
        return {"rounds": rounds, "assignments": digest.hexdigest()}

    if memory_probe:
        compiled = memory_probe.call(compiled)
    with patch.object(HardRoutingPlan, "launch_into", observe):
        if memory_probe:
            memory_probe.start("training")
        apply = base.capture_training(opt, compiled, data)
        if memory_probe:
            memory_probe.stop()
    gold = signature()
    if a.fresh:
        torch.manual_seed(933)
    else:
        torch.cuda.set_rng_state(record["rng"])
        torch.set_rng_state(record["cpu_rng"])
        del record
    mark("train_capture")
    if counter:
        expected = json.loads(a.signature.read_text())
        assert gold["assignments"] == expected["assignments"] and gold["rounds"] == expected["rounds"]
        pred = apply(data, 0)
        torch.cuda.synchronize()
        assert signature() == gold and pred.tolist() == expected["pred"]
        opt.capture_step_()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.cudart().cudaProfilerStart()
        pred = apply(data, 0)
        opt.step(max_grad_norm=1.0)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert signature() == gold and pred.tolist() == expected["pred"]
        assert math.isfinite(opt.last_grad_norm.item()) and opt.expert_repairs == 0
        print("counter replay", gold, pred.tolist(), flush=True)
        base.write(a.out / "verified.json", dict(**gold, pred=pred.tolist()))
        return
    check_args = [x[0].long().clone() for x in val]

    def check():
        ids, idx, labels = check_args
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *valtab)
        return torch.stack(base.head(model, h, idx, labels))

    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        first = check()
        if memory_probe:
            memory_probe.start("validation")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = check()
        if memory_probe:
            memory_probe.stop()
        graph.replay()
        torch.testing.assert_close(first, result, rtol=1e-6, atol=0)
    mark("val_capture")

    @torch.no_grad()
    def validate():
        start_val = time.perf_counter()
        metrics = []
        with torch.random.fork_rng(devices=[0]):
            for i in range(base.VAL):
                for arg, column in zip(check_args, val, strict=True):
                    arg.copy_(column[i])
                graph.replay()
                metrics.append(result.clone())
            values = torch.stack(metrics).mean(0).tolist()
        elapsed = time.perf_counter() - start_val
        print("validation", values, elapsed, flush=True)
        return [*values, elapsed]

    initial = validate()
    if a.train_eval:
        base.write(
            a.out / "experiment.json",
            {
                "checkpoint_step": cfg["start_step"],
                "train": cfg["train"],
                "val": cfg["val"],
                "init": cfg["init"],
                "steps": a.steps,
                "recipe": ARM,
                "sequences": size // 512,
                "routed_block": 128 if a.split_experts else 256,
                "gpu": str(torch.cuda.get_device_properties(0).uuid),
                "torch": str(torch.__version__),
                "lr": cfg["lr"],
                "tokens_per_step": size,
                "initial": initial,
            },
        )
    if not a.fresh:
        ref = next(
            json.loads(line)
            for line in (a.continuation / "metrics.jsonl").read_text().splitlines()
            if '"validation"' in line
        )
        assert abs(initial[0] - ref["val_loss"]) < 0.001 and abs(initial[1] - ref["val_accuracy"]) < 0.001
    mark("val")
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    samples = []
    memory = {"pre_step": memory_breakdown()} if a.train_eval else {}
    torch.cuda.reset_peak_memory_stats()
    for i in range(a.steps if a.mode == "time" else 6):
        t = time.perf_counter()
        events[0].record()
        if a.ragged_replay:
            for target, src in zip(tab, variants[i % 2], strict=True):
                target.copy_(src)
        y = apply(data, i)
        events[1].record()
        opt.step(max_grad_norm=1.0)
        events[2].record()
        values = torch.cat((y, opt.last_grad_norm.view(1), opt._clip.view(1))).tolist()
        wall = (time.perf_counter() - t) * 1000
        if not all(map(math.isfinite, values)):
            raise ValueError(values)
        fb, update = [l.elapsed_time(r) for l, r in itertools.pairwise(events)]
        samples.append([i + 1, wall, fb, update, *values, opt.expert_repairs])
        if i == 0:
            assert signature() == gold
            measured = dict(**gold, pred=values[:2])
            if a.signature:
                assert measured == json.loads(a.signature.read_text())
            base.write(a.out / "signature.json", measured)
            mark("first_update")
            if memory_probe:
                memory_probe.start("optimizer")
            opt.capture_step_()
            if memory_probe:
                memory_probe.stop()
                memory_probe.inventory(
                    model, opt, plans, data=data, val=val, tables=(tab, valtab), check_args=check_args
                )
            mark("opt_capture")
            if a.train_eval:
                memory["captured"] = memory_breakdown()
                base.write(a.out / "memory.json", memory)
                print("allocator GiB", memory, flush=True)
            print("first", samples[0], flush=True)
        if (i + 1) % 25 == 0:
            print(i + 1, statistics.median(z[1] for z in samples[-25:]), values, flush=True)
        if a.train_eval and ((i + 1) % 75 == 0 or i + 1 == a.steps):
            metrics = validate()
            if not all(map(math.isfinite, metrics)) or opt.expert_repairs:
                raise RuntimeError("Nonfinite validation or delayed scale violation")
            with (a.out / "validation.jsonl").open("a") as f:
                print(
                    json.dumps(
                        {"step": i + 1, "validation": metrics, "train_ms": sum(row[1] for row in samples)}
                    ),
                    file=f,
                )
    if a.mode != "time":
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(6, 6 + a.replays):
            y = apply(data, i)
            opt.step(max_grad_norm=1.0)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print("profile", a.mode, y.tolist(), opt.last_grad_norm.item(), flush=True)
        return
    with (a.out / "samples.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["step", "wall_ms", "fb_ms", "optimizer_ms", "loss", "acc", "norm", "clip", "repairs"])
        w.writerows(samples)
    mark("measured")
    final = metrics if a.train_eval else validate()
    if memory_probe:
        memory_probe.stage("replay_end")
        torch.cuda.empty_cache()
        memory_probe.stage("unused_cache_released")
        if a.vram_share_route:
            memory_probe.check_routes(eager_repair)
        return
    base.write(
        a.out / "stats.json",
        {
            "marks": marks,
            "initial": initial,
            "final": final,
            "peak": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "live": torch.cuda.memory_allocated(),
            "params": meta["params"],
            "active": meta["active"],
        },
    )
    if a.train_eval:
        base.save_checkpoint(a.out, model, opt, cfg["start_step"] + a.steps, ARM, a.work)
        print("saved", cfg["start_step"] + a.steps, flush=True)
        return
    for i in range(a.steps, a.steps + 3):
        for name in ("model", "opt"):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                if name == "model":
                    y = apply(data, i)
                else:
                    opt.step(max_grad_norm=1.0)
                torch.cuda.synchronize()
            rows = sorted(
                (ev.time_range.start, ev.device_time_total, ev.name)
                for ev in prof.events()
                if ev.device_type == torch.autograd.DeviceType.CUDA
            )
            (a.out / f"{name}{i - a.steps}.json").write_text(json.dumps(rows))
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "previous", "continuation", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--mode", choices=["time", "both", "counter"], default="time")
    p.add_argument("--signature", type=Path)
    p.add_argument("--profile-cache", type=Path, help="Calibrate 100-slot rotary attention and pooled transport.")
    p.add_argument("--stage-inputs", action="store_true")
    p.add_argument("--save-tokens", action="store_true")
    p.add_argument("--ragged-replay", action="store_true", help="Alternate offsets and RoPE within two equal-token attention groups.")
    p.add_argument("--loose-bound", action="store_true", help="Fixed 512 control with the ragged replay attention bound.")
    p.add_argument("--segmented-routing", action="store_true", help="Use real offsets and compact pooled transport.")
    p.add_argument("--routing-fixture", action="store_true", help="Save router log affinities for an offline audit.")
    p.add_argument("--sinkhorn-history", choices=("full", "factors"), default="full")
    p.add_argument("--vram", action="store_true", help="Trace allocations during a disposable time replay.")
    p.add_argument(
        "--vram-share-route", action="store_true", help="Profile per-stage pools across serial layers."
    )
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--replays", type=int, default=1)
    p.add_argument(
        "--legacy-qb",
        action="store_true",
        help="Reproduce the old unfused E100 price selector.",
    )
    p.add_argument(
        "--single-attention", action="store_true", help="Probe 100 independent sequences per MXFP8 launch."
    )
    p.add_argument("--panels", choices=("original", "half", "auto"), default="original")
    p.add_argument("--joint", action="store_true", help="Write directly into joint dQKV storage.")
    p.add_argument("--backward", type=int, default=None)
    p.add_argument("--inverse", type=int, default=None)
    p.add_argument(
        "--train-eval", action="store_true", help="Validate every 75 steps and save final state."
    )
    p.add_argument(
        "--fresh", action="store_true", help="Use original initialization and first data segment."
    )
    p.add_argument("--split-experts", action="store_true", help="Two H128 Muon blocks per routed matrix.")
    args = p.parse_args()
    if args.profile_cache and not (args.ragged_replay and args.single_attention):
        p.error("--profile-cache needs --ragged-replay and --single-attention")
    if args.ragged_replay and (not args.segmented_routing or args.loose_bound):
        p.error("Use --segmented-routing with --ragged-replay and reserve --loose-bound for the control")
    if args.ragged_replay or args.loose_bound:
        if not args.vram or args.joint or args.fresh or args.backward not in (None, 29):
            p.error("The 1024 bound needs --vram, wide attention and backward 29")
        args.backward = 29
    if args.vram_share_route and not (args.vram and args.signature):
        p.error("Shared route probe requires --vram and a baseline --signature")
    if args.vram and (args.mode != "time" or args.train_eval):
        p.error("Memory profiling requires disposable time mode without --train-eval")
    if args.fresh and not (args.train_eval or args.vram):
        p.error("Use --fresh with --train-eval")
    if args.train_eval and (args.mode != "time" or (args.out / "experiment.json").exists()):
        p.error("Training comparisons need a fresh output directory in time mode")
    if args.single_attention and args.joint:
        p.error("Select one attention grouping")
    if args.mode == "counter" and args.signature is None:
        p.error("counter requires --signature from the live graph")
    if not 11 <= args.steps <= (2499 if args.train_eval else 2496) or not 1 <= args.replays <= 2493:
        p.error("range exceeds the continuation data or misses warmup")
    args.out.mkdir(parents=True, exist_ok=True)
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with ExitStack() as stack, torch.cuda.stream(stream):
        if args.panels != "auto":
            # Reproduce the original tuning space and cache key before isolating scratch width.
            from rtx.optim import _tuning

            original = _tuning._choices

            def replay_choices(unit, seed, shape):
                for option in original(unit, seed, shape):
                    if unit.kind == "eden_experts" and not unit.square and option.half_panel:
                        continue
                    yield option

            stack.enter_context(patch.object(_tuning, "_choices", replay_choices))
        if args.legacy_qb:
            from rtx import _routing_hard, routing

            production = routing._fused_columns

            def probe(rows, experts):
                return (rows, experts) != (51200, 100) and production(rows, experts)

            for module in (routing, _routing_hard):
                stack.enter_context(patch.object(module, "_fused_columns", probe))
        run(args, stack)
