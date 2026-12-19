"""Screen CuTe schedules for packed MXFP8 training, including the prologue.

Run from the checkout with python -m benchmarks.study_cute_panels. This is
an offline screen. Production winner caches are never changed.
"""

import argparse
import json
import statistics
from itertools import accumulate
from pathlib import Path

import torch

from rtx import _mxfp8_cute as mx
from rtx.autotune.attention_plans import _capture, _errors
from rtx.autotune.measurement import measure_graph_batches

CONTROL = mx.CONTROL
CASES = {
    "images": [196, 256, 400, 576, 784, 1024, 1296, 1600, 196, 256, 400, 576, 784, 1024, 1296, 1600],
    "long": [4096] * 4,
    "extended": [8192] * 2,
    "medium": [1024] * 16,
    "ragged": [511, 0, 768, 1024, 1025, 1536, 2047, 3072] * 2,
    "short": [512] * 32,
    "mixed": [512, 2048, 1024, 4096, 2048, 512, 1024, 512, 2048, 1024, 1024, 512],
}


class Example:
    def __init__(self, lengths, h, d, causal, mode, rotary):
        self.t = t = sum(lengths)
        self.bound = max(lengths)
        self.mode, self.causal = mode, causal
        self.cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
        x = torch.randn(t, 8 + 2 * h, d, dtype=torch.bfloat16, device="cuda")
        self.q, self.k, self.v = [a.requires_grad_() for a in x.split([8, h, h], 1)]
        self.dy = torch.randn_like(self.q, memory_format=torch.contiguous_format)
        self.tables = []
        if rotary:
            w = torch.ones(2, 1, d, device="cuda", requires_grad=True)
            g = torch.zeros(8, 1, 1, device="cuda", requires_grad=True)
            ang = torch.randn(t, d // 2, device="cuda")
            self.tables = [w, g, ang.sin(), ang.cos()]
        self.inputs = (self.q, self.k, self.v, *self.tables[:2])
        self.state = mx._forward(
            self.q.detach(),
            self.k.detach(),
            self.v.detach(),
            self.cu,
            self.bound,
            mode,
            causal,
            [a.detach() for a in self.tables],
            1.0e-6,
            list(CONTROL),
        )
        self.grad = mx._grad(self.dy, self.cu, self.state, self.bound, self.mode, self.causal, CONTROL)

    def geometry(self):
        return {
            "hk": self.k.size(1),
            "causal": self.causal,
            "bound": self.bound,
            "batch": self.cu.numel() - 1,
        }

    def native(self):
        return mx.native_plan(self.q.size(2), bool(self.tables), **self.geometry())

    def run(self, plan, *, mode=None):
        out = mx.attention(
            self.q,
            self.k,
            self.v,
            self.cu,
            self.bound,
            mode=self.mode if mode is None else mode,
            causal=self.causal,
            tables=tuple(self.tables),
            plan=plan,
        )
        return (out.detach(), *torch.autograd.grad(out, self.inputs, self.dy))

    @torch.no_grad()
    def pack(self, i):
        a = b = None
        if self.tables:
            w, g, s, c = self.tables
            a, b = (w[0], s, c, 1.0e-6, g.flatten()), (w[1], s, c, 1.0e-6, None)

        def pack(x, fit, rot):
            return mx._pack(x, self.cu, self.bound, fit, mx.PACK[i], rot)

        return (*pack(self.q, self.mode == 2, a), *pack(self.k, self.mode > 0, b), *pack(self.v, False, None))

    def forward(self, i):
        return mx._attention(
            (*self.state[3:9], self.cu), self.bound, self.causal, self.mode, i, self.state[9 : 9 + self.mode]
        )

    def backward(self, i):
        return mx._grad(
            self.dy, self.cu, self.state, self.bound, self.mode, self.causal, CONTROL._replace(backward=i)
        )

    def prepare(self, i):
        return mx._prepare(self.dy, self.cu, self.state, self.bound, i)

    @torch.no_grad()
    def inverse(self, i):
        return mx._inverse(*self.grad[:2], self.tables, self.state, i)


def screen(case, samples):
    from rtx.autotune._cute_panels import candidates

    allowed = candidates(bool(case.tables), case.q.size(2), mode=case.mode, **case.geometry())
    results = {}
    selected = {}
    for name, choices in zip(mx.Plan._fields, (mx.PACK, mx.FWD, mx.PACK, mx.BWD, mx.ROWS)):
        if name == "inverse" and not case.tables:
            continue
        run = getattr(case, name)
        rows = []
        ref = None
        for i in sorted({getattr(plan, name) for plan in allowed}):
            graph, values = _capture(run, i, 2)
            times, quality = measure_graph_batches(
                graph, samples=samples, calls_per_sample=4, device=case.q.device
            )
            us = statistics.median(times) * 1000
            if ref is None:
                ref = values
            errors = _errors(ref, values, 0.005)
            stable = quality["sampling"]["collection"]["stationary"]
            print(
                name, i, round(us, 2), stable, None if errors is None else round(max(errors), 6), flush=True
            )
            rows.append(
                {
                    "id": i,
                    "spec": None if i == 0 else choices[i]._asdict(),
                    "median_us": us,
                    "times_ms": times,
                    "quality": quality,
                    "errors": errors,
                }
            )
            del graph
        best = min(
            (
                i
                for i, r in enumerate(rows)
                if i and r["errors"] is not None and r["quality"]["sampling"]["collection"]["stationary"]
            ),
            key=lambda i: rows[i]["median_us"],
            default=0,
        )
        selected[name] = rows[best]["id"] if rows[best]["median_us"] < 0.98 * rows[0]["median_us"] else 0
        results[name] = rows
    candidate = CONTROL._replace(**selected)
    return candidate, results


def paired(case, variant):
    from rtx.autotune.mxfp8_attention import compare

    native = case.native()
    if variant == "gain":
        if case.mode != 1:
            raise ValueError("compare gain expects --mode 1")

        # Hold the schedule, offsets, QKV storage, tables and dO fixed.
        # Check each arm against the corresponding numerical policy.
        def plain(plan):
            return case.run(plan, mode=0)

        def checked(run):
            graph, out = _capture(run, native, 4)
            _ref_graph, ref = _capture(run, CONTROL, 4)
            errors = _errors(ref, out, 0.005)
            if errors is None:
                raise RuntimeError("candidate failed the relative L2 gate")
            return graph, out, errors

        a, _plain_out, plain_errors = checked(plain)
        b, _fit_out, fit_errors = checked(case.run)
        timing = compare(a, b, repeats=12, gap=4.0)
        return {
            "control": native,
            "plan": native,
            "schedule": mx.describe(native),
            "modes": {"A": 0, "B": 1},
            "errors": {"A": plain_errors, "B": fit_errors},
            "timing": timing,
            "overhead_pct": 100 * (1 / timing["paired_speedup"] - 1),
        }
    control = CONTROL
    if variant == "stats":
        if case.causal or case.k.size(1) != 8:
            raise ValueError("statistics prefetch is a bidirectional MHA study")
        if case.q.size(2) == 128 and case.t == case.bound * (case.cu.numel() - 1) and case.bound % 128 == 0:
            raise ValueError("full D128 panels use direct loads in both arms")
        plan = native
        control = native._replace(backward=9 if case.q.size(2) == 128 else 8)
    elif variant == "tuned":
        from rtx.autotune._cute_panels import tune

        plan = tune(
            case.q,
            case.k,
            case.v,
            case.cu,
            case.bound,
            mode=case.mode,
            causal=case.causal,
            tables=case.tables,
        )
    else:
        plan = native if variant == "native" else CONTROL._replace(backward=native.backward)
    a, ref = _capture(case.run, control, 4)
    b, out = _capture(case.run, plan, 4)
    errors = _errors(ref, out, 0.005)
    if errors is None:
        raise RuntimeError("candidate failed the relative L2 gate")
    timing = compare(a, b, repeats=12, gap=4.0)
    return {
        "control": control,
        "control_schedule": mx.describe(control),
        "plan": plan,
        "schedule": mx.describe(plan),
        "errors": errors,
        "timing": timing,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--case", choices=CASES, default="images")
    p.add_argument("--kv", type=int, choices=(8, 2), default=8)
    p.add_argument("--width", type=int, choices=(64, 128), default=64)
    p.add_argument("--mode", type=int, choices=(0, 1, 2), default=1)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--no-rope", action="store_true")
    p.add_argument("--samples", type=int, default=9)
    p.add_argument(
        "--compare",
        choices=("native", "hybrid", "tuned", "gain", "stats"),
        help="compare to Triton, or isolate CuTe K correction (gain) or backward prefetch (stats)",
    )
    a = p.parse_args()
    torch.manual_seed(778)
    lengths = CASES[a.case]
    with torch.cuda.stream(torch.cuda.Stream()):
        case = Example(lengths, a.kv, a.width, a.causal, a.mode, not a.no_rope)
        if a.compare:
            result = paired(case, a.compare)
            result.update(
                args=vars(a), lengths=lengths, device=torch.cuda.get_device_name(), torch=torch.__version__
            )
            a.output.write_text(json.dumps(result, default=str, indent=2))
            print(result["timing"]["median_us"], result["timing"]["paired_speedup"])
            if "overhead_pct" in result:
                print(f"K fit overhead {result['overhead_pct']:+.2f}%")
            return
        plan, rows = screen(case, a.samples)
        timings = []
        for choice in dict.fromkeys([CONTROL, case.native(), plan]):
            graph, out = _capture(case.run, choice, 3)
            if not timings:
                ref = out
            errors = _errors(ref, out, 0.005)
            times, quality = measure_graph_batches(
                graph, samples=a.samples, calls_per_sample=4, device=case.q.device
            )
            timings.append(
                {
                    "plan": choice,
                    "schedule": mx.describe(choice),
                    "times_ms": times,
                    "quality": quality,
                    "errors": errors,
                }
            )
            print(choice, statistics.median(times), errors, flush=True)
    a.output.write_text(
        json.dumps(
            {
                "args": vars(a),
                "lengths": lengths,
                "plan": plan,
                "rows": rows,
                "training": timings,
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
