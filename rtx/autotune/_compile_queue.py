"""Bound the number of active CPU exports without interrupting a compiler."""

from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import threading


def cpu_limit():
    try:
        available = len(os.sched_getaffinity(0))
    except (OSError, AttributeError):
        available = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            available = min(available, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return available


def concurrency(cpus, load, backlog, *, waste, seconds):
    """Leave a core for the GPU owner. Avoid cold starts near a deadline."""
    ceiling = max(1, cpus - 1)
    if load > .85 * cpus or seconds < 2 or waste > .5:
        return min(4, ceiling)
    demand = 12 if backlog >= 48 else 8 if backlog >= 20 else 6 if backlog >= 6 else 4
    return max((n for n in (1, 2, 4, 6, 8, 12) if n <= min(ceiling, demand)))


class ExportQueue:
    """One producer, persistent workers. Required jobs bypass queued guesses."""

    def __init__(self, workers, export):
        self.export = export
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="rtx-export")
        self.limit = workers
        self.active = 0
        self.waiting = {}
        self.lock = threading.Lock()

    def enqueue(self, job, priority):
        with self.lock:
            if job in self.waiting:
                old, future = self.waiting[job]
                self.waiting[job] = min(old, priority), future
                return future
            future = Future()
            self.waiting[job] = priority, future
            self._start()
            return future

    def promote(self, job):
        with self.lock:
            if job in self.waiting:
                (_, cost), future = self.waiting[job]
                self.waiting[job] = (0, cost), future

    def resize(self, limit):
        with self.lock:
            self.limit = limit
            self._start()

    def _start(self):
        while self.active < self.limit and self.waiting:
            job = min(self.waiting, key=lambda j: self.waiting[j][0])
            _, future = self.waiting.pop(job)
            self.active += 1
            self.executor.submit(self._run, job, future)

    def _run(self, job, future):
        try:
            if future.set_running_or_notify_cancel():
                future.set_result(self.export(job))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            with self.lock:
                self.active -= 1
                self._start()

    def close(self):
        with self.lock:
            for _, future in self.waiting.values():
                future.cancel()
            self.waiting.clear()
        self.executor.shutdown(wait=True)
