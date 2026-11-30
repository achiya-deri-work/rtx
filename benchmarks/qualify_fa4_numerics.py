"""Check BF16 RTX attention and all requested gradients against query-chunked FP32 attention."""
import argparse
import itertools
import json
import math
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Case:
    packed: bool
    q_lengths: tuple[int, ...]
    k_lengths: tuple[int, ...]
    hq: int
    hkv: int
    d: int
    causal: bool
    sink: str
    scale: float | None
    amplitudes: tuple[float, float, float]


CASES = {
    "dense_mqa": Case(False, (263, 263), (193, 193), 8, 1, 64, True, "tensor", None, (1.4, 1.2, 0.7)),
    "dense_gqa3": Case(False, (191, 191), (287, 287), 9, 3, 128, False, "zero", -0.0625, (0.8, 0.6, 1.6)),
    "dense_32h": Case(False, (513,), (513,), 32, 8, 128, True, "none", None, (1.0, 1.0, 1.0)),
    "one_query_8k": Case(False, (1,), (8193,), 16, 1, 128, True, "tensor", None, (1.0, 1.0, 1.0)),
    "packed_32": Case(True, (0, 1, 7, 63) * 8, (5, 0, 9, 65) * 8,
                      16, 4, 64, False, "tensor", None, (1.0, 1.0, 1.0)),
    "dense_4k": Case(False, (4097,), (4159,), 4, 4, 64, False, "none", None, (1.0, 1.0, 1.0)),
    "packed_10": Case(True, (0, 1, 16, 37, 0, 79, 127, 211, 17, 53),
                      (5, 0, 21, 17, 13, 54, 199, 77, 16, 81),
                      6, 2, 64, True, "tensor", 1.0, (0.125, 1.0, 1.0)),
    "packed_flat": Case(True, (17, 257), (0, 113), 5, 1, 64, True, "zero", 0.0, (1.0, 1.0, 0.5)),
    **{f"packed_{n}": Case(True, (511, n - 511), (511, n - 511), 8, 2, 128,
                            True, "none", None, (1.0, 1.0, 1.0)) for n in (1023, 1024, 1025)},
    "packed_mqa_4k": Case(True, (13, 4099, 0, 33), (0, 4171, 59, 1), 4, 1, 128,
                          True, "tensor", 0.1, (1.35, 1.2, 1.0)),
}


def fixture(case, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)

    def make(lengths, heads, amplitude):
        prefix = (sum(lengths),) if case.packed else (len(lengths), lengths[0])
        x = torch.randn((*prefix, heads, case.d), dtype=torch.float32, device=device, generator=generator)
        return x.mul_(amplitude).bfloat16()

    q = make(case.q_lengths, case.hq, case.amplitudes[0]).requires_grad_()
    k = make(case.k_lengths, case.hkv, case.amplitudes[1]).requires_grad_()
    v = make(case.k_lengths, case.hkv, case.amplitudes[2]).requires_grad_()
    dout = make(case.q_lengths, case.hq, 1.0)
    sink = None
    if case.sink == "zero":
        sink = 0.0
    elif case.sink == "tensor":
        # Center ordinary sink logits near log(sum exp(real-key logits)).
        # Disabled, dominant, and negligible sinks share the same launch.
        bias = torch.tensor([math.log(max(1, nk)) for nk in case.k_lengths], device=device)
        counts = torch.tensor(case.q_lengths, device=device)
        bias = torch.repeat_interleave(bias, counts, output_size=sum(case.q_lengths))
        sink = torch.randn((sum(case.q_lengths), case.hq), generator=generator, device=device)
        sink.mul_(2.0).add_(bias[:, None])
        sink[::7, 0] = -math.inf
        sink[1::7, 1] = 32.0
        sink[2::7, -1] = -32.0
        sink = sink.reshape(q.shape[:-1]).requires_grad_()
    return (q, k, v), dout, sink


def segment_views(tensor, lengths, packed):
    return tensor.split(lengths, 0) if packed else tensor.unbind(0)


def reference(case, inputs, dout, sink, chunk_size):
    """Chunked FP32 attention. Supplying dout also evaluates the independent gradients."""
    q, k, v = [t.detach().float() for t in inputs]
    out = torch.zeros_like(q)
    gradients = dout is not None
    rows = [segment_views(t, case.q_lengths, case.packed) for t in (q, out)]
    kv = [segment_views(t, case.k_lengths, case.packed) for t in (k, v)]
    sink_segments = segment_views(sink.detach(), case.q_lengths, case.packed) if torch.is_tensor(sink) else None
    if gradients:
        dq, dk, dv = [torch.zeros_like(t) for t in (q, k, v)]
        dqs, gos = [segment_views(t, case.q_lengths, case.packed) for t in (dq, dout)]
        dks, dvs = [segment_views(t, case.k_lengths, case.packed) for t in (dk, dv)]
        ds = torch.zeros_like(sink) if torch.is_tensor(sink) else None
        ds_segments = segment_views(ds, case.q_lengths, case.packed) if ds is not None else None
    scale = case.d ** -0.5 if case.scale is None else case.scale
    for i, (qs, os, ks, vs) in enumerate(zip(*rows, *kv, strict=True)):
        nq, nk = len(qs), len(ks)
        if not nq or not nk:
            continue  # A zero-value sink alone also produces zero O and derivatives.
        ks, vs = ks.detach().requires_grad_(gradients), vs.detach().requires_grad_(gradients)
        key_pos = torch.arange(nk, device=q.device)
        for start in range(0, nq, chunk_size):
            sl = slice(start, min(start + chunk_size, nq))
            query = qs[sl].detach().requires_grad_(gradients)
            variables = [query, ks, vs]
            group = case.hq // case.hkv
            keys = ks.transpose(0, 1).repeat_interleave(group, 0)
            values = vs.transpose(0, 1).repeat_interleave(group, 0)
            logits = (query.transpose(0, 1) @ keys.transpose(1, 2)) * scale
            if case.causal:
                query_pos = torch.arange(sl.start, sl.stop, device=q.device)
                visible = key_pos[None, :] <= query_pos[:, None] + nk - nq
                logits = logits.masked_fill(~visible, -math.inf)
            if sink is not None:
                extra = logits.new_zeros((*logits.shape[:-1], 1))
                if sink_segments is not None:
                    chunk_sink = sink_segments[i][sl].detach().requires_grad_(gradients)
                    variables.append(chunk_sink)
                    extra = chunk_sink.T.unsqueeze(-1)
                logits = torch.cat((logits, extra), dim=-1)
            valid = torch.isfinite(logits).any(-1, keepdim=True)
            weights = torch.where(valid, logits, 0.0).softmax(-1) * valid
            result = (weights[..., :nk] @ values).transpose(0, 1)
            os[sl].copy_(result.detach())
            if gradients:
                grads = torch.autograd.grad(result, variables, gos[i][sl].float())
                dqs[i][sl].copy_(grads[0])
                dks[i].add_(grads[1])
                dvs[i].add_(grads[2])
                if ds_segments is not None:
                    ds_segments[i][sl].copy_(grads[3])
    if not gradients:
        return (out,)
    return (out, dq, dk, dv) if ds is None else (out, dq, dk, dv, ds)


def metrics(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch {actual.shape} versus {expected.shape}")
    difference = actual.detach().float() - expected
    norm, reference_norm, max_abs, reference_max = (
        x.item() for x in (difference.norm(), expected.norm(), difference.abs().max(), expected.abs().max())
    )
    finite = all(math.isfinite(x) for x in (norm, reference_norm, max_abs, reference_max))
    return dict(
        finite=finite, relative_l2=norm / reference_norm if finite and reference_norm else (0.0 if norm == 0 else None),
        max_abs=max_abs if finite else None, reference_max_abs=reference_max if finite else None,
        passed=finite and norm <= 0.025 * reference_norm + 2e-5 and max_abs <= 0.06 * reference_max + 2e-5,
    )


def qualify(api, case, seed, chunk_size):
    tensors, dout, sink = fixture(case, seed, "cuda")
    kwargs = dict(causal=case.causal, scale=case.scale, sink_logit=sink)
    if case.packed:
        def offsets(lengths):
            return torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
        kwargs.update(cu_seqlens_q=offsets(case.q_lengths), cu_seqlens_k=offsets(case.k_lengths),
                      max_seqlen_q=max(case.q_lengths), max_seqlen_k=max(case.k_lengths))
    variables = (*tensors, sink) if torch.is_tensor(sink) else tensors
    output = api(*tensors, **kwargs)
    actual = (output, *torch.autograd.grad(output, variables, dout))
    expected = reference(case, tensors, dout, sink, chunk_size)
    names = ("o", "dq", "dk", "dv", "dsink")[:len(variables) + 1]
    return {name: metrics(a, r) for name, a, r in zip(names, actual, expected, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[173, 911, 2027])
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    import rtx

    torch.set_float32_matmul_precision("highest")
    report = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                  capability=torch.cuda.get_device_capability(), rtx_path=rtx.__file__, command=sys.argv,
                  chunk_size=args.chunk_size, seeds=args.seeds,
                  gates={"l2": "error_norm <= 0.025 * reference_norm + 2e-5",
                         "max_abs": "max_error <= 0.06 * reference_max + 2e-5"}, results=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)

    for key in args.cases:
        for seed in args.seeds:
            row = {"case": key, "shape": asdict(CASES[key]), "seed": seed}
            report["results"].append(row)
            try:
                torch.cuda.reset_peak_memory_stats()
                row["errors"] = qualify(rtx.flash_attention, CASES[key], seed, args.chunk_size)
                row["passed"] = all(m["passed"] for m in row["errors"].values())
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            except Exception:
                row["exception"] = traceback.format_exc()
                row["passed"] = False
                save()
                raise
            save()
            print(key, seed, "PASS" if row["passed"] else "FAIL", flush=True)
    report["passed"] = all(row["passed"] for row in report["results"])
    save()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
