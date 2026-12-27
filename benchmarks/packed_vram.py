"""Allocation lifetimes from a real packed graph capture. Never retain experiment tensors."""

import json
import pickle
import weakref
from unittest.mock import patch

import torch


def desc(x):
    s = x.untyped_storage()
    return (s.data_ptr(), s.nbytes(), list(x.shape), str(x.dtype), x.storage_offset(), list(x.stride()))


class Memory:
    def __init__(self, folder):
        self.path = folder
        self.phases = []
        self.saves = []
        self.owners = {}
        self.key = None
        self.stage("context")

    def track(self, stack, share):
        from rtx._routing_graph import ConditionalRoutingGraph
        from rtx._routing_hard import HardRoutingPlan

        plans = []
        self.routes = []
        self.plans = plans
        original = HardRoutingPlan.__init__
        if share:
            from rtx.routing_workspace import serial_routing_workspace

            stack.enter_context(serial_routing_workspace())
        original_graph = ConditionalRoutingGraph.__init__

        def track_plan(obj, *args, **kwargs):
            original(obj, *args, **kwargs)
            plans.append(weakref.ref(obj))

        def track_graph(obj, initializer, body, loads, phase, e, capacity, rounds, device, **kwargs):
            original_graph(obj, initializer, body, loads, phase, e, capacity, rounds, device, **kwargs)
            early = kwargs.get("early")
            self.routes.append(
                {
                    "capacity": capacity,
                    "experts": e,
                    "init": initializer.pool(),
                    "late": body.pool(),
                    "early": early[0].pool() if early else None,
                }
            )

        stack.enter_context(patch.object(HardRoutingPlan, "__init__", track_plan))
        stack.enter_context(patch.object(ConditionalRoutingGraph, "__init__", track_graph))

    @torch.no_grad()
    def check_routes(self, reference):
        # Destructive to plan scratch. Run only after the last model replay.
        rows = []
        for case in ("resident", "random", "perturbed"):
            for layer, ref in enumerate(self.plans):
                p = ref()
                assert p is not None
                with torch.cuda.stream(p.stream):
                    scores = p.scores.clone()
                    if case == "random":
                        scores = torch.randn_like(scores).softmax(1)
                    elif case == "perturbed":
                        scores[:, ::5] *= 1.1
                    actual = p(scores)
                    phase = int(p.phase)
                    expected = torch.empty_like(actual)
                    reference(p, scores, expected)
                    errors = int((actual != expected).sum())
                    rows.append(
                        {
                            "case": case,
                            "plan": layer,
                            "tokens": p.n,
                            "rounds": phase,
                            "expected_rounds": int(p.phase),
                            "ids": actual.numel(),
                            "errors": errors,
                        }
                    )
                    assert errors == 0 and int(p.phase) == phase, rows[-1]
        assert len(rows) == 3 * len(self.routes) > 0
        (self.path / "route_checks.json").write_text(json.dumps(rows, indent=2))
        print("route checks", len(rows), sum(r["ids"] for r in rows), max(r["rounds"] for r in rows))

    def stage(self, name):
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        pools = {}
        for seg in torch.cuda.memory_snapshot():
            pool = str(seg.get("segment_pool_id", (0, 0)))
            p = pools.setdefault(
                pool, {"total": 0, "allocated": 0, "active": 0, "largest_free": 0, "entirely_free": 0}
            )
            p["total"] += seg["total_size"]
            p["allocated"] += seg["allocated_size"]
            p["active"] += seg["active_size"]
            if not seg["active_size"]:
                p["entirely_free"] += seg["total_size"]
            for b in seg["blocks"]:
                if b["state"] == "inactive":
                    p["largest_free"] = max(p["largest_free"], b["size"])
        phase = dict(
            name=name,
            free=free,
            total=total,
            pools=pools,
            **{
                k: stats.get(k)
                for k in (
                    "allocated_bytes.all.current",
                    "allocated_bytes.all.peak",
                    "reserved_bytes.all.current",
                    "reserved_bytes.all.peak",
                    "requested_bytes.all.current",
                    "num_alloc_retries",
                    "num_ooms",
                    "num_device_alloc",
                    "allocation.all.allocated",
                )
            },
        )
        self.phases.append(phase)
        print(
            "memory",
            name,
            round((total - free) / 2**30, 3),
            round(stats["allocated_bytes.all.peak"] / 2**30, 3),
            flush=True,
        )
        (self.path / "phases.json").write_text(json.dumps(self.phases, indent=2))
        torch.cuda.reset_peak_memory_stats()

    def start(self, key):
        self.stage("before_" + key)
        self.key = key
        torch.cuda.memory._record_memory_history(
            enabled="all", context="alloc", stacks="python", max_entries=150000, clear_history=True
        )

    def stop(self):
        torch.cuda.synchronize()
        snap = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        with (self.path / (self.key + ".pkl")).open("wb") as f:
            pickle.dump(snap, f, protocol=5)
        self.stage("after_" + self.key)

    def pack(self, x):
        if x.is_cuda:
            self.saves.append(desc(x))
        return x.detach()

    def call(self, fn):
        def run(*args):
            if not torch.cuda.is_current_stream_capturing():
                return fn(*args)
            start = torch.cuda.memory_stats()["allocation.all.allocated"]
            with torch.autograd.graph.saved_tensors_hooks(self.pack, lambda x: x):
                y = fn(*args)
            self.boundary = {
                "events": torch.cuda.memory_stats()["allocation.all.allocated"] - start,
                "live": torch.cuda.memory_allocated(),
                "peak": torch.cuda.max_memory_allocated(),
            }
            return y

        return run

    def inventory(self, model, opt, plans, **objects):
        def put(name, x):
            if isinstance(x, torch.Tensor) and x.is_cuda:
                item = desc(x)
                if item[1]:
                    self.owners.setdefault(item[0], []).append([name, *item[1:]])

        seen = set()

        def walk(name, x, depth=0):
            if isinstance(x, torch.Tensor):
                put(name, x)
                return
            if id(x) in seen or depth > 7:
                return
            seen.add(id(x))
            if isinstance(x, dict):
                for k, y in x.items():
                    walk(name + "." + (str(k) if type(k) in (str, int) else "key"), y, depth + 1)
            elif isinstance(x, (list, tuple)):
                for i, y in enumerate(x):
                    walk(f"{name}.{i}", y, depth + 1)
            elif (
                type(x).__module__.startswith("rtx")
                and hasattr(x, "__dict__")
                and not isinstance(x, torch.nn.Module)
            ):
                walk(name, vars(x), depth + 1)

        for name, p in model.named_parameters():
            put("param." + name, p)
            put("grad." + name, p.grad)
            for k, v in opt.state.get(p, {}).items():
                put("state." + k + "." + name, v)
        for name, p in model.named_buffers():
            put("buffer." + name, p)
        for i, (_, w) in enumerate(opt._delayed.writers):
            put(f"packed.routed.{i}", w.payload)
        walk("inputs", objects)
        walk("routes", plans)
        walk("other_routes", [r() for r in self.plans])
        walk("units", opt._units)
        walk("delayed", opt._delayed)
        walk("optimizer", vars(opt))
        (self.path / "inventory.json").write_text(
            json.dumps(
                {
                    "routes": self.routes,
                    "owners": self.owners,
                    "saves": self.saves,
                    "boundary": self.boundary,
                }
            )
        )
