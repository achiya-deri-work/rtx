"""Compare public training boundaries with paired forward and backward replays.

Examples and timing protocol are in docs/transformer_stack/training_review.md.
Use one visible GPU. The ViT case reads an existing checkpoint and image cache.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import rtx
from .bench_rtx_fa4 import Case, backend_api, input_data
from .profile_transformer_stack import PACKS

try:
    from paired_bench import measure
except ModuleNotFoundError:
    from .profile_transformer_stack import paired as measure


def attention_case(name):
    images = tuple(PACKS["images"])
    text = tuple(PACKS["text"])
    mixed = (0, 2048, 911, 1137, 1664, 384, 1493, 555) * 2
    return {
        "mixed": Case(True, mixed, mixed, 8, 8, 64, False),
        "images": Case(True, images, images, 8, 8, 64, False),
        "images128": Case(True, images, images, 8, 8, 128, False),
        "text64": Case(True, text, text, 8, 2, 64, True),
        "dense": Case(False, (1024,)*16, (1024,)*16, 8, 8, 64, False),
        "cross": Case(True, (256,)*16, images, 8, 8, 64, False),
        "text": Case(True, text, text, 8, 2, 128, True),
        "causal64": Case(False, (2048,)*4, (2048,)*4, 8, 2, 64, True),
    }[name]


def profile(graph):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    us, count = Counter(), Counter()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            us[e.name] += e.device_time_total / 3
            count[e.name] += 1
    return [(name, count[name] / 3, v) for name, v in us.most_common()]


def capture(fn, leaves, dy):
    def step():
        y = fn()
        return (y.detach(), *torch.autograd.grad(y, leaves, dy))

    start = time.monotonic()
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    setup = time.monotonic() - start
    gc.collect()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        values = step()
    graph.replay()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    return graph, values, dict(warmup_s=setup, peak_bytes=peak)


def observe():
    index = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    keys = "uuid,power.draw,clocks.sm,memory.free,temperature.gpu,driver_version"
    line = subprocess.check_output(["nvidia-smi", "-i", index, "--query-gpu="+keys,
                                    "--format=csv,noheader,nounits"], text=True)
    return dict(zip(keys.split(","), line.strip().split(", "), strict=True))


def summarize(record):
    """Describe the paired distribution. Tails come from just 16 observations."""
    result = {}
    for key in "AB":
        times = sorted(t for group in record["groups"] for t in group[key])
        quantiles = statistics.quantiles(times, n=100, method="inclusive")
        result[key] = dict(n=len(times), p50=statistics.median(times), p95=quantiles[94], p99=quantiles[98])
    return result


def pair(a, b, metadata):
    graphs, values, arms = zip(a, b, strict=True)
    err = []
    for ref, actual in zip(*values, strict=True):
        delta = (actual.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12)
        if not torch.isfinite(delta):
            raise ArithmeticError("nonfinite output or gradient")
        err.append(delta.item())
    metadata.update(relative_l2=err, arms=arms, before=observe())
    result = measure(graphs[0].replay, graphs[1].replay, metadata=metadata)
    result["metadata"]["after"] = observe()
    for g, arm in zip(graphs, arms):
        arm["kernels_us"] = profile(g)
    print(metadata["case"], result["summary"]["median_ms"], result["summary"]["speedup_a_over_b"],
          "max relative L2", max(err), flush=True)
    return result


def raw(shape, cache, *, panels=False):
    from rtx.autotune import tune_flash_attention
    case = attention_case(shape)
    inputs, dy, kw = input_data(case, 7319)
    if not panels:
        fa2, _ = backend_api("fa2", None)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            a = capture(lambda: fa2(*inputs, **kw), inputs, dy)
    start = time.monotonic()
    plan = tune_flash_attention(*inputs, **kw, autotune_cache_dir=cache,
                                tuning_policy=rtx.AutotunePolicy.preset("quick", max_seconds=90))
    meta = dict(case=shape, workload=asdict(case), A="torch_flash", B="rtx_bf16_tuned",
                plan=[plan.tile, plan.backward_tile], plan_s=time.monotonic()-start)
    b = capture(lambda: rtx.flash_attention(*inputs, **kw, plan=plan), inputs, dy)
    if panels:
        meta.update(A="rtx_bf16_tuned", B="mxfp8_flash_attention")
        return pair(b, capture(lambda: rtx.mxfp8_flash_attention(*inputs, **kw), inputs, dy), meta)
    return pair(a, b, meta)


def projected(shape, cache, *, boundary=None):
    case = attention_case(shape)
    cross = shape == "cross"
    width = 8*case.d
    def data(lengths):
        return torch.randn(sum(lengths), width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x = data(case.q_lengths)
    memory = data(case.k_lengths) if cross else None
    layer = rtx.MXFP8Attention(width, device="cuda", num_kv_heads=case.hkv, causal=case.causal,
                               autotune="balanced", autotune_cache_dir=cache,
                               tuning_policy=rtx.AutotunePolicy.preset("quick", max_seconds=90))
    if shape == "text64" and boundary in ("portable", "calibrated"):
        layer.config = rtx.MXFP8AttentionConfig(max_extra_scratch_bytes=48 << 20)
    from .profile_transformer_stack import positions
    sin, cos, cu, _ = positions(case.q_lengths, case.d)
    kw = dict(cu_seqlens=cu, max_seqlen=max(case.q_lengths), sin=sin, cos=cos)
    if cross:
        sk, co, ck, _ = positions(case.k_lengths, case.d)
        kw.update(cu_seqlens_k=ck, max_seqlen_k=max(case.k_lengths), sin_k=sk, cos_k=co, memory=memory)
    leaves = (x, *((memory,) if cross else ()), *layer.parameters())
    dy = torch.randn_like(x)
    weights = (layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight, layer.out_proj.weight)
    options = dict(qk_weight=layer.qk_weight, log_gain=layer.log_gain, head_dim=case.d,
                   causal=case.causal, config=layer.config, **kw)

    def function(plan=None):
        return rtx.mxfp8_attention(x, *weights, **options, plan=plan)

    if boundary in ("portable", "calibrated"):
        from rtx.autotune import tune_mxfp8_attention
        from .compiled_packed_imagenette import OPTIONS
        # Reserve the original order for confirmation. Alternate pack lengths
        # preserve token counts, slot count and bounds on both sides.
        lengths = case.k_lengths
        alternate = list(lengths)
        change = min(127, alternate[0], max(lengths) - alternate[1])
        alternate[0] -= change
        alternate[1] += change
        samples = [lengths[::-1], alternate]
        if shape == "mixed":
            samples = [(513, 1025, 2047, 511) * 4, (0, 2048, 0, 2048, 257, 1791, 1792, 256) * 2]
        if cross:
            samples = [(case.q_lengths, sample) for sample in samples]
        start = time.monotonic()
        compile_options = OPTIONS if boundary == "calibrated" else None
        plan = tune_mxfp8_attention(x, *weights, **options, workload_samples=samples,
                                     autotune_cache_dir=cache, tuning_policy=layer.tuning_policy,
                                     compile_options=compile_options)
        elapsed = time.monotonic() - start
        layer.autotune_(x, **kw, workload_samples=samples, compile_options=compile_options)
        assert layer.plan_for(x, **kw) == plan

        def arm(selected):
            compiled = torch.compile(lambda: function(selected), dynamic=False, fullgraph=True, options=OPTIONS)
            return capture(compiled, leaves, dy)
        return pair(arm(None), arm(plan), dict(case=shape, workload=asdict(case), options=OPTIONS,
                                               A="default", B=plan.name, plan=plan.index,
                                               plan_s=elapsed, workload_samples=samples, calibration=boundary,
                                               scratch_bytes=layer.config.max_extra_scratch_bytes))
    if boundary:
        return compose(case, shape, x, memory, layer, kw, leaves, dy, boundary, cache)
    a = capture(function, leaves, dy)
    start = time.monotonic()
    layer.autotune_(x, **kw)
    meta = dict(case=shape, workload=asdict(case), A="functional", B="tuned_module",
                plan=list(layer._plans.values()), plan_s=time.monotonic()-start)
    b = capture(lambda: layer(x, **kw), leaves, dy)
    return pair(a, b, meta)


def compose(case, shape, x, memory, layer, kw, leaves, dy, boundary, cache):
    from .compiled_packed_imagenette import OPTIONS
    from rtx.autotune import tune_flash_attention

    context = x if memory is None else memory
    attn = dict(cu_seqlens_q=kw["cu_seqlens"], cu_seqlens_k=kw.get("cu_seqlens_k", kw["cu_seqlens"]),
                max_seqlen_q=kw["max_seqlen"], max_seqlen_k=kw.get("max_seqlen_k", kw["max_seqlen"]),
                causal=case.causal)

    def operands(fmt):
        q = layer.q_proj(x).unflatten(-1, (8, case.d))
        k = layer.k_proj(context).unflatten(-1, (case.hkv, case.d))
        v = layer.v_proj(context).unflatten(-1, (case.hkv, case.d))
        q, k = rtx.qknorm_rope_scale(q, k, layer.qk_weight, layer.log_gain, kw["sin"], kw["cos"],
                                    k_sin=kw.get("sin_k"), k_cos=kw.get("cos_k"),
                                    output_format=fmt, tuning_policy=False)
        return q, k, v

    plans = []
    def arm(fmt):
        if fmt == "integrated":
            layer.autotune_(x, **kw)
            plans.append(list(layer._plans.values()))
            def forward():
                return layer(x, **kw)
        elif fmt == "panels":
            def forward():
                out = rtx.mxfp8_flash_attention(*operands("dense"), **attn)
                return layer.out_proj(out.flatten(1))
        else:
            if fmt == "qkseed":
                fmt, plan = "mxfp8", None
                plans.append([0, 0])
            else:
                plan = tune_flash_attention(*operands(fmt), **attn, autotune_cache_dir=cache,
                                            tuning_policy=layer.tuning_policy)
                plans.append([plan.tile, plan.backward_tile])
            def forward():
                out = rtx.flash_attention(*operands(fmt), plan=plan, **attn)
                return layer.out_proj(out.flatten(1))
        compiled = torch.compile(forward, dynamic=False, fullgraph=True, options=OPTIONS)
        return capture(compiled, leaves, dy)

    if boundary == "ragged":
        return pair(arm("qkseed"), arm("mxfp8"), dict(case=shape, workload=asdict(case), options=OPTIONS,
                                                     A="qkseed", B="qktuned", plans=plans))
    return pair(arm("dense"), arm(boundary), dict(case=shape, workload=asdict(case), options=OPTIONS,
                                                 A="bf16", B=boundary, plans=plans))


def classifier(args, *, compare_defaults=False):
    from .compiled_packed_imagenette import build, OPTIONS
    from .probe_packed_imagenette import compare
    from .qualify_vit_swiglu import memory
    from .train_packed_imagenette import Images, stage

    images = Images(args.data)
    ids, _, aug, count = next(images.epoch(98326))
    inputs = tuple(t.clone() for t in images.batch(ids, 0, aug))
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    plan = json.loads(args.plan.read_text())
    snapshot["mlp_config"] = plan
    def default(mlp):
        mlp.config = rtx.MXFP8MLPConfig()
        mlp.backward_state = "recompute"
        return mlp

    def implicit(mlp):
        mlp.config = None
        mlp.backward_state = "recompute"
        return mlp

    arms, checks = {}, {}
    for name, factory in (("A", default), ("B", implicit if compare_defaults else None)):
        arms[name], sizes = memory(lambda: build(snapshot, inputs, None, None, mlp_factory=factory))
        checks[name] = dict(sizes=sizes, check=arms[name][3]())
    checks["between_logits"] = compare(arms["A"][2][1], arms["B"][2][1])

    def step(name):
        stage(inputs, images, (ids, 0, aug, count))
        arms[name][1].replay()
    result = measure(lambda: step("A"), lambda: step("B"), prepare=lambda name: arms[name][0](),
                     metadata=dict(case="mixed", A="onchip", B="implicit" if compare_defaults else "saved_tuned",
                                   checks=checks, before=observe(), plan=None if compare_defaults else plan, options=OPTIONS))
    result["metadata"]["after"] = observe()
    for name, arm in arms.items():
        arm[0]()
        checks[name]["kernels_us"] = profile(arm[1])
    print(result["summary"], flush=True)
    return result


def projection(shape, cache):
    from .compiled_packed_imagenette import OPTIONS
    from .diagnose_vit_swiglu import DenseSwiGLU
    import torch.nn.functional as F

    kind, tokens, width, features = shape.split("_")
    n, k, h = map(int, (tokens, width, features))
    x = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    policy = rtx.AutotunePolicy(max_trials=12, max_seconds=90, allow_bf16_dw=False)
    plan = None
    start = time.monotonic()
    if kind in ("linear", "fp4linear"):
        constructor = rtx.MXFP8Linear if kind == "linear" else rtx.NVFP4Linear
        layer = constructor(k, h, device="cuda", autotune="balanced",
                            tuning_policy=policy, autotune_cache_dir=cache)
        ref = torch.nn.Linear(k, h, device="cuda", dtype=x.dtype, bias=False)
        ref.weight.detach().copy_(layer.weight.detach())
        dy = torch.randn(n, h, device="cuda", dtype=x.dtype)
        y = layer(x)
        torch.autograd.grad(y, (x, layer.weight), dy)
    elif kind in ("situsaved", "situbf16", "gatesaved", "gatebf16"):
        state = "bf16" if kind.endswith("bf16") else "mxfp8"
        gate = kind.startswith("gate")
        cls = rtx.MXFP8GLU if gate else rtx.NVFP4MLP
        layer = cls(k, h, device="cuda", backward_state=state)
        ref = cls(k, h, device="cuda", backward_state=state)
        ref.load_state_dict(layer.state_dict())
        dy = torch.randn(n, h if gate else k, device="cuda", dtype=x.dtype)
        if gate:
            from rtx.autotune.glu import tune_mxfp8_glu
            ref.config = tune_mxfp8_glu(x, ref.weight, output_dir=cache/"forward", tuning_policy=policy).config
        else:
            from rtx.autotune.nvfp4_mlp import tune_nvfp4_mlp
            previous = tune_nvfp4_mlp(x, ref.gate_up_weight, ref.down_weight, output_dir=cache/"recompute",
                                       tuning_policy=policy)
            ref.configure_shape_(x, config=previous.config)
        layer.autotune_(x, output_dir=cache/shape, tuning_policy=policy)
        plan = dict(state=state, previous=asdict(ref.config if gate else ref.policy_for(x)),
                    selected=asdict(layer.tuning_result.config))
    elif kind == "situ":
        layer = rtx.NVFP4MLP(k, h, device="cuda")
        beta, cap = layer.config.beta, layer.config.linear_beta

        class DenseSiTU(DenseSwiGLU):
            def forward(self, value):
                gate, up = F.linear(value, self.gate_up_weight).float().chunk(2, dim=-1)
                act = beta*torch.tanh(gate/beta)*torch.sigmoid(gate)*cap*torch.tanh(up/cap)
                return F.linear(act.bfloat16(), self.down_weight)

        ref = DenseSiTU(layer)
        dy = torch.randn_like(x)
        layer.autotune_(x, output_dir=cache/shape, tuning_policy=policy)
        plan = layer.policy_for(x).to_dict()
    elif kind == "gate":
        class Gate(torch.nn.Linear):
            def forward(self, value):
                gate, up = F.linear(value, self.weight).chunk(2, dim=-1)
                return F.silu(gate)*up

        layer = rtx.MXFP8GLU(k, h, device="cuda", backward_state="mxfp8")
        ref = Gate(k, 2*h, bias=False, device="cuda", dtype=x.dtype)
        ref.weight.detach().copy_(layer.weight.detach())
        dy = torch.randn(n, h, device="cuda", dtype=x.dtype)
        layer.autotune_(x, output_dir=cache/shape, tuning_policy=policy, max_trials=12)
        plan = asdict(layer.config)
    elif kind == "glu":
        class Down(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(h, k//2, device="cuda", dtype=x.dtype)/(k//2)**.5)

            def forward(self, value):
                gate, up = value.chunk(2, dim=-1)
                return F.linear(F.silu(gate)*up, self.weight)

        class RTXDown(Down):
            def forward(self, value):
                return rtx.glu_down(value, self.weight)

        ref, layer = Down(), RTXDown()
        layer.load_state_dict(ref.state_dict())
        dy = torch.randn(n, h, device="cuda", dtype=x.dtype)
    else:
        state = {"default": "recompute", "recompute": "recompute", "saved": "mxfp8",
                 "prequant": "recompute", "auto": "mxfp8",
                 "implicit": "recompute", "compare": "recompute"}[kind]
        config = None if kind in ("implicit", "compare") else rtx.MXFP8MLPConfig()
        if kind == "prequant":
            config = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                                        recompute_backend="prequant", backward_overlap=True)
        layer = rtx.MXFP8MLP(k, h, device="cuda", backward_state=state, config=config,
                             autotune="balanced" if kind == "auto" else "off",
                             tuning_policy=policy, autotune_cache_dir=cache)
        ref = DenseSwiGLU(layer)
        if kind == "compare":
            ref = rtx.MXFP8MLP(k, h, device="cuda", config=rtx.MXFP8MLPConfig())
            ref.load_state_dict(layer.state_dict())
        dy = torch.randn_like(x)
        if kind in ("recompute", "saved"):
            layer.autotune_(x, output_dir=cache/shape, measurement_mode="outer_capture", tuning_policy=policy)
        if kind == "auto":
            torch.autograd.grad(layer(x), (x, *layer.parameters()), dy)
        plan = layer.policy_for(x)[0].to_dict()
    torch.cuda.synchronize()
    meta = dict(case=shape, A="onchip" if kind=="compare" else "bf16", B=kind,
                plan_s=time.monotonic()-start, plan=plan, options=OPTIONS)
    if kind in ("situsaved", "situbf16", "gatesaved", "gatebf16"):
        meta.update(A="forward_tuned" if gate else "recompute_tuned", B="state_tuned")
    def arm(module):
        compiled = torch.compile(module, fullgraph=True, dynamic=False, options=OPTIONS)
        return capture(lambda: compiled(x), (x, *module.parameters()), dy)
    return pair(arm(ref), arm(layer), meta)


def experts(shape, cache, *, shared_only=False, challenger=None):
    from .bench_moe_saved_product import prepare
    from .profile_transformer_stack import positions
    lengths = PACKS[shape]
    x = torch.randn(sum(lengths), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    _, _, cu, _ = positions(lengths, 64)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=8, max_seconds=120, calls_per_sample=24,
                                       allow_bf16_dw=False, backward_measurement_mode="cuda_graph")
    extra = {}
    if shared_only:
        from rtx.routing import RoutingKernelConfig
        report = json.loads((cache.parent/f"moe-{shape}.json").read_text())
        bound = report["metadata"]["plans"][1]
        extra = dict(config=rtx.MXFP8MoEConfig.from_dict(bound["routed"]),
                     router_options=dict(config=RoutingKernelConfig.from_dict(bound["router"])))
        shared = rtx.MXFP8MLPConfig.from_dict(bound["shared"])
        alt = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                                  recompute_backend="prequant", backward_overlap=True)
        if challenger is not None:
            qualification = json.loads(challenger.read_text())["deployment_qualification"]
            if rtx.MXFP8MLPConfig.from_dict(qualification["incumbent"]) != shared:
                raise ValueError("the qualification must match the selected shared expert")
            alt = rtx.MXFP8MLPConfig.from_dict(qualification["challenger"])
        settings = [("off", shared), ("off", alt)]
    else:
        settings = [("off", None), ("balanced", None)]
    layers = [rtx.BalancedMoE(512, 16, 128, top_k=4, shared_hidden_features=256, device="cuda",
                              autotune=mode, autotune_cache_dir=cache, tuning_policy=policy,
                              shared_config=config, **extra) for mode, config in settings]
    with torch.no_grad():
        layers[0].router.projection_weight.normal_(0, .01)
    layers[1].load_state_dict(layers[0].state_dict())
    plans = [prepare(layer, x, cu, mode == "balanced") for layer, (mode, _) in zip(layers, settings)]
    owners = [torch.compile(layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
              for layer in layers]
    arms = [capture(lambda: fn(x, cu_seqlens=cu), (x, *fn.parameters()), dy) for fn in owners]
    labels = ("bound_shared", "challenger" if challenger else "prequant_shared") if shared_only else ("off", "balanced")
    return pair(*arms, dict(case=shape, A=labels[0], B=labels[1], plans=plans))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for flag in ("data", "checkpoint", "plan", "qualification"):
        parser.add_argument("--"+flag, type=Path)
    parser.add_argument("cases", nargs="+", help="e.g. raw-images projected-cross op-saved_16384_512_1024")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for key in args.cases:
        kind, shape = key.split("-", 1)
        print("Starting", key, flush=True)
        torch.manual_seed(7319)
        if kind == "vit" and not all((args.data, args.checkpoint, args.plan)):
            parser.error("vit-mixed needs --data, --checkpoint and --plan")
        with torch.cuda.stream(torch.cuda.Stream()):
            if kind == "vit":
                if shape not in ("mixed", "defaults"):
                    parser.error("the ViT benchmark supports vit-mixed and vit-defaults")
                result = classifier(args, compare_defaults=shape=="defaults")
            elif kind in ("integrated", "mxfp8", "panels", "portable", "calibrated", "ragged"):
                result = projected(shape, args.output/"cache", boundary=kind)
            elif kind == "unprojected":
                result = raw(shape, args.output/"cache", panels=True)
            elif kind == "shared":
                result = experts(shape, args.output/"cache", shared_only=True)
            elif kind == "challenger":
                if not args.qualification:
                    parser.error("challenger-images needs --qualification")
                result = experts(shape, args.output/"cache", shared_only=True, challenger=args.qualification)
            else:
                result = {"raw": raw, "projected": projected, "op": projection,
                          "moe": experts}[kind](shape, args.output/"cache")
            torch.cuda.synchronize()
        result["latency_ms"] = summarize(result)
        result["metadata"].update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                                  device_name=torch.cuda.get_device_name(), seed=7319)
        (args.output/(key+".json")).write_text(json.dumps(result, allow_nan=False))
        gc.collect()


if __name__ == "__main__":
    main()
