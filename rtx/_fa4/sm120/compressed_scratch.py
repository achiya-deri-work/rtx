"""Optional native CUDA-compressed FP32 scratch for FA4.

The packaged C++ file depends on the public CUDA driver ABI and Torch's
CUDAPluggableAllocator callback ABI. Only the host C++ compiler is used.
"""

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from threading import RLock
from weakref import WeakValueDictionary

import torch

from rtx import _resources
from rtx.runtime import _retain_resource


_log = logging.getLogger(__name__)
_lock = RLock()
_uninitialized = object()
_backend = _uninitialized
_devices = {}
_eager_pools = {}
_capture_pools = WeakValueDictionary()

_source = Path(__file__).with_name("vmm_allocator.cpp")
_flags = ("-std=c++17", "-O2", "-fPIC", "-shared", "-pthread", "-Wl,-z,defs")
_supported_torch = {"2.14.1", "2.15.0"}
_unsupported = 1
_native_oom = 2


def _cuda_header():
    directories = []
    for name in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(name)
        if root:
            directories.append(Path(root) / "include")
    directories.extend(Path(path) / "nvidia" / "cu13" / "include" for path in sys.path)
    directories.extend((Path("/usr/local/cuda/include"), Path("/usr/include")))
    for directory in directories:
        header = directory / "cuda.h"
        if header.is_file():
            return header.resolve()
    raise FileNotFoundError("CUDA driver header cuda.h was not found")


def _cache_root():
    configured = os.environ.get("RTX_FA4_VMM_CACHE_DIR")
    default = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "rtx"
    root = Path(configured or default).expanduser().absolute() / "fa4-vmm"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_cache_path(root, stat.S_ISDIR)
    return root


def _check_cache_path(path, kind):
    info = path.lstat()
    if not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise OSError(f"unsafe FA4 allocator cache path {path}")


def _open_library(path):
    library = ctypes.CDLL(str(path))
    for name, args, result in (
        ("rtx_vmm_can_compress", [ctypes.c_int], ctypes.c_int),
        ("rtx_vmm_clear_failure", [], None),
        ("rtx_vmm_failure", [], ctypes.c_int),
    ):
        function = getattr(library, name)
        function.argtypes = args
        function.restype = result
    allocator = torch.cuda.memory.CUDAPluggableAllocator(
        str(path), "rtx_vmm_alloc", "rtx_vmm_free"
    )
    return library, allocator


def _compile(command, source, tmp, header):
    args = [*command, *_flags, f"-I{header.parent}", str(source), "-o", str(tmp)]
    result = subprocess.run(
        [*args, "-l:libcuda.so.1"], capture_output=True, text=True, timeout=90,
    )
    if result.returncode == 0:
        return
    root = header.parent.parent
    link_libraries = (
        Path("/usr/lib/wsl/lib/libcuda.so.1"),
        Path("/usr/local/cuda/lib64/stubs/libcuda.so"),
        root / "lib64" / "stubs" / "libcuda.so",
        root / "lib" / "stubs" / "libcuda.so",
        root / "targets" / f"{platform.machine()}-linux" / "lib" / "stubs" / "libcuda.so",
    )
    driver = next((path for path in link_libraries if path.is_file()), None)
    if driver is None:
        raise OSError(result.stderr.strip() or "linking libcuda.so.1 failed")
    subprocess.run([*args, str(driver)], capture_output=True, text=True, timeout=90, check=True)


def _load_allocator():
    # A missing or incompatible runtime driver should skip building entirely.
    ctypes.CDLL("libcuda.so.1")
    header = _cuda_header()
    invocation = shlex.split(os.environ.get("CXX") or "c++")
    executable = shutil.which(invocation[0]) if invocation else None
    if executable is None:
        raise FileNotFoundError("host C++ compiler for FA4 compressed scratch was not found")
    command = [str(Path(executable).resolve()), *invocation[1:]]
    compiler = subprocess.check_output([*command, "--version"], timeout=10)
    source = _source.read_bytes()
    fingerprint = hashlib.sha256()
    for identity in (
        b"rtx-fa4-vmm-callback-v1",
        source,
        header.read_bytes(),
        repr((command, _flags, platform.machine(), platform.libc_ver(),
              ctypes.sizeof(ctypes.c_void_p), torch.__version__, torch.version.cuda)).encode(),
        compiler,
    ):
        fingerprint.update(len(identity).to_bytes(8, "big"))
        fingerprint.update(identity)
    target = _cache_root() / f"{fingerprint.hexdigest()}.so"

    import fcntl

    lock_path = target.with_suffix(".lock")
    fd = os.open(lock_path, os.O_NOFOLLOW | os.O_CLOEXEC | os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "rb") as lock:
        _check_cache_path(lock_path, stat.S_ISREG)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            _check_cache_path(target, stat.S_ISREG)
        except FileNotFoundError:
            with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                staged_source = Path(staging) / _source.name
                staged_source.write_bytes(source)
                tmp = Path(staging) / "allocator.so"
                _compile(command, staged_source, tmp, header)
                tmp.chmod(0o600)
                os.replace(tmp, target)
        return _open_library(target)


def _prepare_device(index):
    global _backend

    # Serializes lazy setup against public PyTorch capture and reset.
    with _resources._capture_gate:
        if _resources._captures or _resources._retiring_thread is not None:
            return False
        with _lock:
            if index in _devices:
                return _devices[index]
            if _backend is _uninitialized:
                if (sys.platform != "linux" or torch.version.cuda is None
                        or torch.__version__.split("+")[0] not in _supported_torch
                        or torch.cuda.memory.get_allocator_backend() != "native"):
                    _backend = None
                else:
                    try:
                        _backend = _load_allocator()
                    except (OSError, ValueError, AttributeError, RuntimeError, subprocess.SubprocessError) as error:
                        _log.debug("FA4 compressed scratch unavailable: %s", error)
                        _backend = None
                    else:
                        _resources.install_graph_resource_tracking()
            capable = _backend is not None and bool(_backend[0].rtx_vmm_can_compress(index))
            _devices[index] = capable
            return capable


class _CapturePool:
    def __init__(self, pool):
        self.tensors = []
        self.pool = pool

    def __del__(self):
        # Drop native storage before the pool destructor trims inactive segments.
        self.tensors.clear()


def _capture_pool(device):
    try:
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    except RuntimeError:
        return None
    if getattr(graph, "_rtx_current_owners", None) is None:
        return None
    # The durable owner dictionary survives capture_end and stays with this graph.
    key = (id(graph._rtx_resource_owners), device)
    owner = _capture_pools.get(key)
    if owner is None:
        owner = _CapturePool(torch.cuda.MemPool(_backend[1].allocator()))
        _capture_pools[key] = owner
    _retain_resource(owner)
    return owner


def try_scratch(shape, device):
    """Return private compressed FP32 scratch, or None for the ordinary path.

    Eager warmup may build the allocator and qualify the device. Scratch is
    consumed on its allocation stream. Captured addresses are kept until RTX
    has retired the graph and completed any outstanding replay.
    """
    device = torch.device(device)
    if (device.type != "cuda" or sys.platform != "linux" or torch.version.cuda is None
            or not torch.cuda.is_initialized()):
        return None
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        capturing = torch.cuda.is_current_stream_capturing()
        eligible = _devices.get(index)
        if eligible is None and not capturing:
            eligible = _prepare_device(index)
        if not eligible:
            return None

        # Current-thread routing rejects overlapping registrations of one pool.
        with _lock:
            if capturing:
                owner = _capture_pool(index)
                if owner is None:
                    return None
                pool = owner.pool
            else:
                if _resources._captures:
                    return None
                owner = None
                pool = _eager_pools.get(index)
                if pool is None:
                    pool = torch.cuda.MemPool(_backend[1].allocator())
                    _eager_pools[index] = pool

            library = _backend[0]
            library.rtx_vmm_clear_failure()
            try:
                with torch.cuda.use_mem_pool(pool, device=index):
                    scratch = torch.empty(shape, dtype=torch.float32, device=device)
            except RuntimeError as error:
                reason = library.rtx_vmm_failure()
                if reason == _unsupported:
                    _devices[index] = False
                    return None
                if reason == _native_oom or (
                    reason == 0 and isinstance(error, torch.OutOfMemoryError)
                ):
                    return None
                raise

            scratch._rtx_compressed_pool = pool
            if owner is not None:
                owner.tensors.append(scratch)
            return scratch


def clear_eager_pools():
    """Release eager pools after the caller establishes a quiescent boundary."""
    with _lock:
        _eager_pools.clear()
