"""Drain immutable step checkpoints to an archive. No Torch or CUDA dependency."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import sys
import tempfile
import time


def pending(source):
    """The trainer publishes each complete step file with one atomic link."""
    rows = []
    for entry in source.iterdir():
        m = re.fullmatch(r"step-([0-9]+)\.pt", entry.name)
        if m and not entry.is_symlink() and entry.is_file():
            rows.append((int(m[1]), entry))
    return [path for _, path in sorted(rows)]


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def move_checkpoint(src, archive):
    """Publish a durable, verified copy before atomically replacing the SSD name."""
    start = time.monotonic()
    dest = archive / src.name
    before = src.lstat()
    if src.is_symlink() or dest.is_symlink() or src.parent.samefile(archive):
        raise ValueError(f"Unsafe archive mapping: {src} -> {dest}")
    if dest.exists():
        # Recovery after the HDD copy committed but before the SSD link changed.
        digest = checksum(src)
        if checksum(dest) != digest:
            raise IOError(f"Archive content mismatch: {dest}")
    else:
        hasher = hashlib.sha256()
        with tempfile.TemporaryDirectory(dir=archive, prefix=".copy-") as tmp:
            staged = Path(tmp) / src.name
            with src.open("rb") as reader, staged.open("xb") as writer:
                os.fchmod(writer.fileno(), 0o600)
                while chunk := reader.read(8 << 20):
                    hasher.update(chunk)
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            digest = hasher.hexdigest()
            if checksum(staged) != digest:
                raise IOError(f"Archive verification failed: {src}")
            # No replacement of an unrelated existing archive file.
            os.link(staged, dest)
    sync_directory(archive)
    if dest.stat().st_size != before.st_size:
        raise IOError(f"Archive size mismatch: {dest}")
    with tempfile.TemporaryDirectory(dir=src.parent, prefix=".link-") as tmp:
        pointer = Path(tmp) / src.name
        pointer.symlink_to(dest.resolve())
        after = src.lstat()
        if not os.path.samestat(before, after) or (
            before.st_size, before.st_mtime_ns
        ) != (after.st_size, after.st_mtime_ns):
            raise IOError(f"Source changed during archive: {src}")
        os.replace(pointer, src)
    sync_directory(src.parent)
    return dict(file=src.name, size=before.st_size, sha256=digest,
                seconds=time.monotonic() - start)


def drain(source, archive, *, follow=False):
    source = source.resolve(strict=True)
    archive = archive.resolve()
    if source == archive:
        raise ValueError("Archive must differ from the training directory")
    archive.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (source / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for src in pending(source):
                print(json.dumps(move_checkpoint(src, archive)), flush=True)
            if not follow:
                break
            # EOF marks trainer shutdown. Scan again to catch the last publication.
            if select.select([sys.stdin], [], [], 1.0)[0]:
                follow = False
        print(json.dumps({"drained": str(archive)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--follow", action="store_true", help="Run until stdin closes")
    args = parser.parse_args()
    os.nice(10)
    drain(args.source, args.archive, follow=args.follow)
