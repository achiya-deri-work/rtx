"""Time a complete static compiled execution mix after checking every returned gradient."""
from functools import lru_cache
from pathlib import Path
import hashlib
import statistics
import time

import torch

from .core import stable_id
from .measurement import measure_graph_batches
from .preparation_runtime import _warm_measurement_graph
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error


@lru_cache(maxsize=1)
def source_identity():
    root=Path(__file__).resolve().parents[1]
    return stable_id({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(root.rglob('*.py'))})


def compiled_evaluator(bind, values, dy, oracle, mix, policy, *, limits=None):
    x = values[0]
    # A pure inference mix returns just the first entry of the training oracle.
    if not mix.training_pairs:
        oracle = oracle[:1]
    limits = limits or (.03,) * len(oracle)
    stream = torch.cuda.Stream(device=x.device)
    held = {}

    def evaluate(c, *, validate_only=False):
        stage="compile"
        started=time.monotonic()
        try:
            held.clear()
            forward=bind(c)
            # Reset only this disposable benchmark closure, never the user's
            # compiled model or global Dynamo state as the budget increases.
            torch._dynamo.reset_code(forward.__code__)
            function=torch.compile(forward,fullgraph=True,dynamic=False)

            def run():
                return mix.execute(function, values, lambda y: torch.autograd.grad(y, values, dy),
                                   torch.set_grad_enabled)

            actual=run()
            metrics=[]
            for a,r in zip(actual,oracle,strict=True):
                delta=a.detach().float()-r.float()
                rms=float(delta.square().mean().sqrt())
                rr=float(r.float().square().mean().sqrt())
                metrics.append(dict(finite=bool(a.isfinite().all()),rms=rms,reference_rms=rr,
                    relative_l2=rms/max(rr,1e-12),max_abs=float(delta.abs().max())))
            if any(not v['finite'] or not v['relative_l2'] <= limit for v,limit in zip(metrics,limits,strict=True)):
                return TrialOutcome("correctness_error",error=str(metrics),metadata={"numerics":metrics})
            maximum=max(v["max_abs"] for v in metrics)
            if validate_only:
                return TrialOutcome("ok", max_abs_error=maximum, metadata={"numerics":metrics})
            # Do not keep a default-stream grad_fn / AccumulateGrad alive
            # while warming and capturing this candidate on its own stream.
            del actual
            for _ in range(policy.warmup):
                run()
            caller=torch.cuda.current_stream(x.device)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                run()
            stream.synchronize()
            graph=torch.cuda.CUDAGraph()
            # Group short training steps to amortize WDDM graph submission.
            # Bound graph size even for policies with many repetitions.
            steps=min(4, policy.calls_per_sample)
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(steps-1):
                    run()
                outputs=run()
            caller.wait_stream(stream)
            compile_ms=(time.monotonic()-started)*1000
            stage="runtime"
            warmup = _warm_measurement_graph(graph)
            timings, batching = measure_graph_batches(
                graph, samples=policy.samples, calls_per_sample=policy.calls_per_sample, device=x.device,
                steps_per_replay=steps)
            held.update(function=function, graph=graph, outputs=outputs)
            return TrialOutcome("ok",median_ms=statistics.median(timings),timings_ms=timings,
                max_abs_error=maximum, compile_ms=compile_ms,
                metadata={"numerics":metrics,"measurement":"complete_default_compile_graph_replay",
                          "graph_warmup":warmup, **batching})
        except Exception as exc:
            raise_if_fatal_device_context_error(exc)
            return TrialOutcome("compile_error" if stage=="compile" else "runtime_error",error=str(exc),
                                compile_ms=(time.monotonic()-started)*1000)
    return evaluate
