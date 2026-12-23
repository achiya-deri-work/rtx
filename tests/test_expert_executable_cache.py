"""Cache integrity and cold-path failures, without requiring CUDA."""
from contextlib import nullcontext
from pathlib import Path

import pytest

from rtx.autotune.outcomes import FatalDeviceContextError
from rtx.kernels import _expert_cache as cache


class Kernel:
    def export_to_c(self, *, object_file_path, function_name):
        assert function_name == "func"
        Path(object_file_path).write_bytes(b"object")


@pytest.fixture
def lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_stats", cache.Counter())

    def run(key="one", build=Kernel, load=Path.read_bytes):
        return cache._lookup(tmp_path, key, load, build, lambda *a, **kw: nullcontext())

    return run


def test_expert_build_identity():
    args = ("gpu+compiler", (32, (512, 128, 512), "glu", True), "-O3")
    digest = cache._identity(*args)
    assert digest == cache._identity(*args)
    for i, new in enumerate(("another target", (*args[1], 2), "-O2")):
        assert digest != cache._identity(*args[:i], new, *args[i+1:])


def test_reuse_and_damaged_entry(lookup, tmp_path):
    assert isinstance(lookup(), Kernel)
    assert lookup(build=lambda: pytest.fail("rebuilt")) == b"object"
    (tmp_path / "one.o").write_bytes(b"truncated")
    assert isinstance(lookup(load=lambda _: pytest.fail("loaded corrupt object")), Kernel)
    assert lookup() == b"object"
    (tmp_path / "two.o").write_bytes(b"object")
    (tmp_path / "two.sha256").write_bytes((tmp_path / "one.sha256").read_bytes())
    assert isinstance(lookup("two"), Kernel)
    assert cache._stats == {"hits": 2, "invalid": 2, "exports": 3}


def test_bad_export_and_incompatible_loader(lookup, tmp_path):
    class Bad(Kernel):
        def export_to_c(self, **kw):
            raise RuntimeError("export unsupported")

    def incompatible(_):
        raise RuntimeError("wrong ABI")

    assert isinstance(lookup(build=Bad), Bad)
    assert not (tmp_path / "one.o").exists()
    assert isinstance(lookup(), Kernel)
    assert isinstance(lookup(load=incompatible), Kernel)
    assert lookup() == b"object"


def test_reject_shared_directory(lookup, tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(PermissionError):
        lookup()


def test_sticky_failure_is_not_cache_miss(lookup):
    def fatal(_):
        raise RuntimeError("CUDA illegal memory access")

    lookup()
    with pytest.raises(FatalDeviceContextError):
        lookup(load=fatal)


def test_compile_failure_is_never_retried(monkeypatch, tmp_path):
    from cutlass import cute

    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise OSError("compiler failed")

    monkeypatch.setenv("RTX_EXPERT_CUTE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_target", lambda: "target")
    monkeypatch.setattr(cute, "compile", fail)
    with pytest.raises(OSError, match="compiler failed"):
        cache.compile_packed(("test",), options="opts")
    assert calls == [1]


def test_build_identity_survives_equal_values_with_different_object_sharing():
    import pickle
    from rtx.autotune._compile_jobs import Job

    mode = "a repeated runtime option"
    job = Job("mod", "compile", (mode, mode))
    copy = pickle.loads(pickle.dumps(job))
    assert job == copy and job.args[0] is not copy.args[0]
    target = ("device", mode)
    assert cache._identity(target, job, mode) == cache._identity(target, copy, mode)
    assert cache._identity(target, (1,), mode) != cache._identity(target, (True,), mode)
