import sys
import threading
from types import FunctionType

import pytest

from benchmarks.profile_tuning_startup import Trace, _partition


def test_partition_nested_and_crossing_intervals():
    spans = [("root", 0, 21), ("cpu", 2, 16), ("jit", 3, 8), ("worker", 7, 18)]
    assert _partition(spans) == {"root": 5, "cpu": 1, "jit": 4, "worker": 11}


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python monitoring")
def test_worker_accounting_releases_hooks_and_rejects_incomplete_trace():
    def nested():
        return 5

    def worker():
        return nested()

    def prepare():
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        return nested()

    functions = {"prepare": prepare, "worker": worker, "nested": nested}
    for _ in range(2):
        trace = Trace()
        with trace.watch(functions):
            assert prepare() == 5
        report = trace.report()
        assert sum(report["exclusive_ns"].values()) == report["prepare_ns"]
        assert report["calls"] == {"nested": 2, "worker": 1, "prepare": 1}
    with pytest.raises(RuntimeError, match="incomplete"):
        Trace().report()


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python monitoring")
def test_caught_exception_cannot_publish_partial_timings():
    def nested():
        raise ValueError

    def prepare():
        with pytest.raises(ValueError):
            nested()

    trace = Trace()
    with trace.watch({"prepare": prepare, "nested": nested}):
        prepare()
    with pytest.raises(RuntimeError, match="incomplete"):
        trace.report()


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python monitoring")
def test_cute_request_attributes_outer_factory_without_double_counting():
    def compile_call():
        return 42

    def invoke(fn):
        return fn()

    adapter = FunctionType(invoke.__code__, {"__name__": "rtx.kernels._expert_cache"})
    factory = FunctionType(invoke.__code__, {"__name__": "rtx.kernels.example"})

    def prepare():
        return factory(lambda: adapter(compile_call))

    trace = Trace()
    with trace.watch({"prepare": prepare, "cute_compile": compile_call}):
        assert prepare() == 42
    report = trace.report()
    (request,) = report["cute_requests"]
    assert request["factory"] == f"rtx.kernels.example.{invoke.__qualname__}"
    assert request["inclusive_ns"] == report["exclusive_ns"]["cute_compile"]
    assert sum(report["exclusive_ns"].values()) == report["prepare_ns"]
