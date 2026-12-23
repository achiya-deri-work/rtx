"""Scoped CPU-only CuTe export for first-hit searches on a single GPU."""

import math
import os
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from multiprocessing.connection import Connection
from pathlib import Path

from ._compile_jobs import jobs
from ._compile_queue import ExportQueue, concurrency, cpu_limit

_active = ContextVar("rtx_compile_ahead", default=None)


def _inherit(fn):
    """Propagate just the pool to a synchronous first-hit worker."""
    pool = _active.get()
    if pool is None:
        return fn

    def call():
        token = _active.set(pool)
        try:
            return fn()
        finally:
            _active.reset(token)

    return call


class _Worker:
    def __init__(self, target):
        # Never fork the CUDA-owning interpreter or import the user's __main__.
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        parent, child = socket.socketpair()
        with parent, child:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "from rtx.autotune._export_worker import serve; "
                        "import sys; serve(int(sys.argv[1]))"
                    ),
                    str(child.fileno()),
                ],
                env=env,
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
            )
            self.channel = Connection(parent.detach())
        self.channel.send(target)

    def run(self, job):
        self.channel.send(job)
        if not self.channel.poll(90):
            self.process.kill()
            raise TimeoutError("CPU compiler timeout")
        return self.channel.recv()

    def join(self):
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def start_initial(adapter):
    """Overlap the initial export with CPU construction of the search space."""
    pool = _active.get()
    if getattr(pool, "speculate", False):
        pool.deadline = math.inf
        pool.last_predictions.clear()
        pool.prefetch(adapter.context, adapter.initial_config)


# Cold-start estimates in seconds. Replace them with local build times when known.
_COST = {"compile_prequant_glu": 3., "compile_quota": 2., "compile_quota_cached": 1.5,
         "compile_expert_joint_recompute": 1., "compile_expert_packed_gemm": .55,
         "compile_mxfp8_gemm": .45, "compile_expert_quant": .35}


class _Pool:
    def __init__(self, workers, depth, target, *, speculate=False, advisor=None):
        self.speculate = speculate
        self.advisor = advisor
        self.costs = {}
        self.forecast_jobs = set()
        self.last_predictions = {}
        self.attempts = Counter()
        self.hits = Counter()
        self.depth = depth
        self.auto = workers == "auto"
        self.cpus = cpu_limit() if self.auto else None
        self.worker_count = min(12, max(1, self.cpus - 1)) if self.auto else workers
        self.trace = None
        self.jobs_log = {}
        self.origin = time.monotonic()
        self.target = target
        self.queue = ExportQueue(self.worker_count, self._export) if speculate or self.auto else None
        if self.queue is None:
            self.executor = ThreadPoolExecutor(workers, thread_name_prefix="rtx-export")
        self.deadline = math.inf
        self.local = threading.local()
        self.workers = []
        self.pending = {}
        self.used = set()
        self.stats = Counter()
        self.errors = []
        self.lock = threading.Lock()

    def _export(self, job):
        if self.trace is not None:
            self.jobs_log[job]["start"] = time.monotonic() - self.origin
        try:
            if not hasattr(self.local, "worker"):
                self.local.worker = _Worker(self.target)
                self.workers.append(self.local.worker)
            started = time.monotonic()
            counts, error = self.local.worker.run(job)
            if counts.get("builds") and not error:
                duration = time.monotonic() - started
                with self.lock:
                    mean = self.costs.get(job.symbol, duration)
                    self.costs[job.symbol] = .75 * mean + .25 * duration
        except (OSError, EOFError, ValueError, TypeError) as exc:
            counts, error = {}, repr(exc)
        with self.lock:
            if self.trace is not None:
                self.jobs_log[job].update(end=time.monotonic() - self.origin, counts=counts, failed=bool(error))
            self.stats.update(counts)
            if error:
                self.stats["errors"] += 1
                if len(self.errors) < 5:
                    self.errors.append((job.symbol, error))

    def _cost(self, job):
        return self.costs.get(job.symbol, _COST.get(job.symbol, .18))

    def _resize(self, requests):
        backlog = sum(not f.done() for f in self.pending.values())
        added = len(set(requests) - self.pending.keys())
        if not added:
            return
        waste = len(self.forecast_jobs) / max(10, self.stats["predicted"])
        try:
            load = os.getloadavg()[0]
        except OSError:
            load = self.cpus
        limit = concurrency(self.cpus, load, backlog + added, waste=waste,
                            seconds=self.deadline - time.monotonic())
        self.queue.resize(limit)
        self.stats[f"waves_{limit}"] += 1
        self.stats["peak_limit"] = max(limit, self.stats["peak_limit"])

    def submit(self, requests, *, required=False, speculative=False):
        if self.auto:
            requests = tuple(requests)
            self._resize(requests)
        if self.speculate:
            requests = sorted(requests, key=self._cost, reverse=True)
        result = []
        for job in requests:
            if job not in self.pending:
                if self.trace is not None:
                    self.jobs_log[job] = {
                        "index": len(self.jobs_log), "symbol": job.symbol, "module": job.module,
                        "submitted": time.monotonic() - self.origin, "prefetch": not required,
                    }
                if self.queue is None:
                    self.pending[job] = self.executor.submit(self._export, job)
                else:
                    priority = (0 if required else 2 if speculative else 1, -self._cost(job))
                    self.pending[job] = self.queue.enqueue(job, priority)
                self.stats["submitted"] += 1
            else:
                self.stats["reused"] += 1
            if required:
                if self.queue is not None and not self.pending[job].done():
                    self.queue.promote(job)
                self.used.add(job)
            result.append(self.pending[job])
        return result

    def prefetch_experts(self, shape, config):
        from ._compile_jobs import experts

        try:
            self.submit(tuple(experts(shape, config, True)))
        except (TypeError, ValueError, AttributeError, ImportError) as exc:
            self._problem("experts", exc)

    def _problem(self, source, exc):
        self.stats["plan_errors"] += 1
        if len(self.errors) < 5:
            self.errors.append((source, repr(exc)))

    def prefetch(self, context, config):
        """Enqueue a known next layer in this scope. Never start a GPU trial."""
        try:
            self.submit(tuple(jobs(context, config)))
        except Exception as exc:
            self._problem("prefetch", exc)

    def _predict(self, context, forecast, deadline):
        # Bound speculation independently of the number of jobs in a recipe.
        outstanding = sum(not self.pending[j].done() for j in self.forecast_jobs)
        slots = min(3, self.worker_count) - outstanding
        if slots <= 0 or deadline - time.monotonic() < .2:
            return
        scores = Counter()
        for rank, arm, config in forecast:
            if time.monotonic() >= deadline:
                break
            fresh = tuple(dict.fromkeys(j for j in jobs(context, config) if j not in self.pending))
            if not fresh:
                continue
            key = (context.family, rank, arm)
            prior = .75 if rank == 0 else .15
            probability = (4 * prior + self.hits[key]) / (4 + self.attempts[key])
            gain = 1. if self.advisor is None else float(self.advisor(context, config))
            if not math.isfinite(gain) or gain < 0:
                continue
            cost = sum(map(self._cost, fresh))
            for j in fresh:
                # Shared exports receive credit from every interested arm.
                scores[j] += probability * (.1 + gain) / cost
            self.last_predictions[key] = fresh
        for job, _ in scores.most_common(slots):
            if time.monotonic() + self._cost(job) >= deadline:
                continue
            self.submit((job,), speculative=True)
            self.forecast_jobs.add(job)
            self.stats["predicted"] += 1
            if self.trace is not None:
                self.jobs_log[job]["speculative"] = True

    def prepare(self, context, config, upcoming=(), *, forecast=None, deadline=math.inf):
        # Only the owner's regular evaluator may admit, validate or time a trial.
        # Prefetch failures always fall through to that same evaluator.
        start = time.monotonic()
        self.deadline = deadline
        try:
            requests = tuple(jobs(context, config))
            if self.trace is not None:
                distinct = set(requests)
                record = {
                    "at": start - self.origin,
                    "new": len(distinct - self.pending.keys()),
                    "ready": sum(self.pending[j].done() for j in distinct if j in self.pending),
                    "pending": sum(not f.done() for f in self.pending.values()),
                }
            if self.speculate:
                for key, predicted in self.last_predictions.items():
                    if key[0] == context.family:
                        self.attempts[key] += 1
                        self.hits[key] += not set(requests).isdisjoint(predicted)
                self.last_predictions.clear()
                for j in self.forecast_jobs.intersection(requests):
                    self.stats["forecast_hits"] += 1
                    self.stats["forecast_ready"] += self.pending[j].done()
                    self.forecast_jobs.remove(j)
            required = self.submit(requests, required=True)
            if self.trace is not None:
                record["jobs"] = sorted(self.jobs_log[j]["index"] for j in distinct)
                self.trace.append(record)
            for candidate in upcoming:
                self.submit(tuple(jobs(context, candidate)))
            if forecast is not None:
                try:
                    self._predict(context, forecast, deadline)
                except Exception as exc:
                    self._problem("forecast", exc)
            for future in required:
                future.result()
        except (ValueError, AttributeError, KeyError, TypeError, ImportError) as exc:
            self._problem(context.family, exc)
        self.stats["wait_s"] += time.monotonic() - start

    def close(self):
        if self.queue is None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        else:
            self.queue.close()
        for worker in self.workers:
            worker.channel.close()
        for worker in self.workers:
            worker.join()
        self.stats["unused"] = sum(
            job not in self.used and not f.cancelled()
            for job, f in self.pending.items()
        )
        self.stats["cancelled"] = sum(f.cancelled() for f in self.pending.values())
        if self.trace is not None:
            for job, info in self.jobs_log.items():
                info.update(used=job in self.used, cancelled=self.pending[job].cancelled())
        self.pending.clear()
        self.used.clear()


@contextmanager
def compile_ahead(*, workers=4, depth=2, speculate=False, advisor=None):
    """Opt in to parallel object export across searches on the current device.

    Set RTX_CUTE_OBJECT_CACHE_DIR to a private directory before entering.
    workers="auto" adjusts the active export limit to CPU availability, queue
    size, deadline and unused predictions. With speculate=True the pool
    predicts adaptive demand on cloned search state. An optional
    advisor(context, config) supplies nonnegative expected benefit for ranking
    CPU exports only. Depth includes the current trial. Place the scope outside graph capture.
    """
    import torch

    from ..kernels import _expert_cache
    from ..runtime import load_kernel_symbol

    if _active.get() is not None:
        raise RuntimeError("nested compile_ahead scopes are unsupported")
    valid_workers = workers == "auto" or type(workers) is int and 1 <= workers <= 16
    if not valid_workers or type(depth) is not int or not 1 <= depth <= 8:
        raise ValueError("expected auto or 1–16 workers and depth 1–8")
    if advisor is not None and (not speculate or not callable(advisor)):
        raise ValueError("advisor requires speculate=True and a callable")
    directory = os.environ.get("RTX_CUTE_OBJECT_CACHE_DIR")
    if not directory or os.name != "posix" or os.getenv("RTX_EXPERT_CUTE_CACHE_DIR"):
        raise ValueError("set only RTX_CUTE_OBJECT_CACHE_DIR for CPU export on POSIX")
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        root.is_symlink()
        or not root.is_dir()
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o077
    ):
        raise PermissionError("need a private user-owned CuTe object directory")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("enter compile_ahead outside CUDA capture")
    load_kernel_symbol("routing_sinkhorn", "compile_sinkhorn_stage")
    pool = _Pool(workers, depth, _expert_cache._target(), speculate=speculate, advisor=advisor)
    token = _active.set(pool)
    try:
        yield pool
    finally:
        _active.reset(token)
        pool.close()
