"""Opt-in local CuTe object reuse for audited static TVM-FFI factories."""
from collections import Counter
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import pickle
import stat
import tempfile

# Only touched on a factory miss, never on a kernel launch.
_stats = Counter()
# Set only in a CUDA-hidden export subprocess. Never load an object there.
_export_device = None


@lru_cache(maxsize=1)
def _source():
    # Include helpers and local imports as well as the kernel class itself.
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def device_info():
    import torch

    device = _export_device
    if device is None:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        device = (props.major, props.minor, str(props.uuid), props.multi_processor_count)
    return device


def _target():
    import torch
    from .._fa4.cache_utils import _compute_source_fingerprint

    device = device_info()
    flags = tuple(sorted((k, v) for k, v in os.environ.items()
                         if k.startswith(("CUTE_DSL_", "CUDA_JIT_", "PTXAS_"))
                         and not k.endswith("_CACHE_DIR")))
    return (_source(), _compute_source_fingerprint(), str(torch.__version__),
            torch.version.cuda, *device, flags)


def multiprocessor_count():
    if _export_device is not None:
        return _export_device[3]
    from cutlass.utils import HardwareInfo
    return HardwareInfo().get_device_multiprocessor_count()


def _identity(target, signature, options):
    # Serialization is only used for hashing. No pickle is loaded from disk.
    # These are acyclic value descriptions. IPC and JSON reconstruct equal
    # strings with different sharing. Memo references in ordinary pickle
    # would give those equivalent schedules different executable keys.
    buffer = io.BytesIO()
    encoder = pickle.Pickler(buffer, protocol=5)
    encoder.fast = True
    encoder.dump(("expert-gemm-v2", target, signature, options))
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    import cutlass.cute as cute
    fn = cute.runtime.load_module(str(path), enable_tvm_ffi=True).func
    # Exported TVM functions have no Python defaults. The stream is implicit,
    # but the trailing static active_capacity argument is still required.
    def launch(*operands):
        return fn(*operands, None)

    return launch


def _lookup(root, key, load, build, lock):
    from ..autotune.outcomes import raise_if_fatal_device_context_error

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o077):
        raise PermissionError("expert cache must be a private, user-owned directory")
    obj = root / f"{key}.o"
    check = obj.with_suffix(".sha256")
    with lock(obj.with_suffix(".lock"), exclusive=True, timeout=2, label=key):
        if obj.is_file() and check.is_file():
            try:
                if check.read_text() == key + _digest(obj):
                    fn = load(obj) if _export_device is None else None
                    _stats["hits"] += 1
                    return fn
            except Exception as exc:
                raise_if_fatal_device_context_error(exc)
            _stats["invalid"] += 1
        fn = build()
        try:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp) / obj.name
                fn.export_to_c(object_file_path=str(staged), function_name="func")
                if not staged.stat().st_size:
                    raise OSError("empty expert object")
                stamp = staged.with_suffix(".sha256")
                stamp.write_text(key + _digest(staged))
                os.replace(staged, obj)
                os.replace(stamp, check)
                _stats["exports"] += 1
        except Exception as exc:
            raise_if_fatal_device_context_error(exc)
            _stats["export_errors"] += 1
        return fn


def _plain_load(path):
    import cutlass.cute as cute
    return cute.runtime.load_module(str(path), enable_tvm_ffi=True).func


def compile_packed(signature, *args, options):
    directory = os.environ.get("RTX_EXPERT_CUTE_CACHE_DIR") or os.environ.get("RTX_CUTE_OBJECT_CACHE_DIR")
    return _compile(directory, signature, _load, args, options)


def compile_static(signature, *args, options, capacity_default=False, enabled=True):
    """For factories with only runtime operands and an implicit TVM stream."""
    directory = os.environ.get("RTX_CUTE_OBJECT_CACHE_DIR") if enabled else None
    load = _load if capacity_default else _plain_load
    return _compile(directory, ("static-v2", capacity_default, *signature), load, args, options)


def _compile(directory, signature, load, args, options):
    import cutlass.cute as cute

    if not directory or os.name != "posix":
        return cute.compile(*args, options=options)

    from ..autotune.outcomes import raise_if_fatal_device_context_error
    started = False

    def build():
        nonlocal started
        started = True
        _stats["builds"] += 1
        return cute.compile(*args, options=options)

    try:
        from .._fa4.cache_utils import FileLock

        key = _identity(_target(), signature, options)
        return _lookup(Path(directory), key, load, build, FileLock)
    except (OSError, RuntimeError, ImportError, pickle.PickleError) as exc:
        if started:
            raise
        raise_if_fatal_device_context_error(exc)
        _stats["bypass"] += 1
    return build()
