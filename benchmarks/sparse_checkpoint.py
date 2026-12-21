"""Single-flight snapshots for the sparse MLM trainer."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils._pytree import tree_iter

from benchmarks.archive_sparse_checkpoints import pending
from benchmarks.train_decoder import _atomic_torch_save


@torch.no_grad()
def _snapshot(payload):
    # Copy all live tensors on the training stream before the next graph replay.
    # Memoization also shares the model between latest and best and preserves
    # state_dict metadata and Parameter types without copying their gradients.
    memo = {}
    streams = set()
    for x in tree_iter(payload):
        if not isinstance(x, torch.Tensor) or id(x) in memo:
            continue
        if x.is_cuda:
            streams.add(torch.cuda.current_stream(x.device))
            dst = torch.empty_like(x, device="cpu", pin_memory=True)
            dst.copy_(x, non_blocking=True)
        else:
            dst = x.detach().clone()
        if isinstance(x, torch.nn.Parameter):
            dst = torch.nn.Parameter(dst, requires_grad=x.requires_grad)
        memo[id(x)] = dst
    for stream in streams:
        stream.synchronize()
    return copy.deepcopy(payload, memo)


class CheckpointWriter:
    """Bound host memory to one save. Surface I/O errors before publishing done."""

    def __init__(self, path, *, background, retain, archive=None, max_pending=16):
        self.path = path
        self.retain = retain
        if archive is not None and (not retain or max_pending < 1 or archive.resolve() == path.resolve()):
            raise ValueError("Archival requires retained steps, a separate archive and a positive queue limit")
        self.archive = archive
        self.max_pending = max_pending
        self.worker = None
        self.pool = ThreadPoolExecutor(max_workers=1) if background else None
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.flush()
        finally:
            if self.pool:
                self.pool.shutdown()
            if self.worker:
                # The child owns its log and finishes copying independently.
                self.worker.stdin.close()

    def _check_worker(self):
        if self.worker and self.worker.poll() is not None:
            raise RuntimeError(f"Checkpoint archive worker exited. See {self.path / 'archive.log'}")

    def _reserve_slot(self):
        if not self.worker:
            script = Path(__file__).with_name("archive_sparse_checkpoints.py")
            with (self.path / "archive.log").open("a") as log:
                self.worker = subprocess.Popen(
                    [sys.executable, str(script), str(self.path), str(self.archive), "--follow"],
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        while len(pending(self.path)) >= self.max_pending:
            self._check_worker()
            time.sleep(0.25)
        self._check_worker()

    def flush(self):
        if self.pending is not None:
            future, self.pending = self.pending, None
            future.result()
        self._check_worker()

    def submit(self, best, latest):
        if best is None and latest is None:
            return
        if self.pool is None:
            self._write(best, latest, 0, 0)
            return
        start = time.monotonic()
        self.flush()
        ready = time.monotonic()
        best, latest = _snapshot((best, latest))
        self.pending = self.pool.submit(
            self._write, best, latest, ready - start, time.monotonic() - ready
        )

    def _write(self, best, latest, wait, stage):
        start = time.monotonic()
        if self.archive is not None and latest is not None:
            self._reserve_slot()
        ready = time.monotonic()
        if best is not None:
            _atomic_torch_save(self.path / "best.pt", best)
        if latest is not None:
            target = self.path / "latest.pt"
            _atomic_torch_save(target, latest)
            if self.retain:
                # Replacing latest on the next save leaves this inode intact.
                os.link(target, self.path / f"step-{latest['step']}.pt")
        row = {
            "step": (latest or best)["step"],
            "wait_s": wait,
            "stage_s": stage,
            "archive_wait_s": ready - start if self.archive is not None else 0,
            "write_s": time.monotonic() - ready,
        }
        with (self.path / "checkpoint_times.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
