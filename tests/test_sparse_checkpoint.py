"""An optimizer step must never race an in-flight checkpoint."""

import threading

import pytest
import torch

from benchmarks import sparse_checkpoint as ckpt


def test_atomic_save_uses_open_stream_and_preserves_mmap(tmp_path, monkeypatch):
    target = tmp_path / "latest.pt"
    tensor = torch.arange(16)
    save = torch.save
    streams = []

    def inspect(payload, stream):
        # Reopening a temporary filename puts native zip close on the GIL.
        assert stream.writable() and stream.tell() == 0
        streams.append(stream)
        save(payload, stream)

    monkeypatch.setattr(torch, "save", inspect)
    ckpt._atomic_torch_save(target, dict(x=tensor, view=tensor[2:]))
    first = torch.load(target, mmap=True, weights_only=True)
    ckpt._atomic_torch_save(target, dict(x=tensor + 1))
    assert len(streams) == 2 and all(s.closed for s in streams)
    assert torch.equal(first["x"], tensor)
    assert first["view"].data_ptr() == first["x"][2:].data_ptr()
    assert torch.equal(torch.load(target, mmap=True, weights_only=True)["x"], tensor + 1)
    assert list(tmp_path.iterdir()) == [target]


def test_partial_save_cannot_replace_good_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "latest.pt"
    ckpt._atomic_torch_save(target, {"step": 500})

    def fail(payload, stream):
        stream.write(b"partial checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        with ckpt.CheckpointWriter(tmp_path, background=True, retain=True) as writer:
            writer.submit(None, {"step": 1000})
    assert torch.load(target, weights_only=True)["step"] == 500
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_staged_checkpoint_is_immutable_and_retained(tmp_path, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    model = torch.nn.Linear(2, 3, device=device)
    master = torch.nn.Parameter(model.weight.detach().clone())
    momentum = torch.ones_like(master)
    original = master.detach().cpu().clone()
    ready, release = threading.Event(), threading.Event()
    save = ckpt._atomic_torch_save

    def stalled(path, value):
        ready.set()
        assert release.wait(10)
        save(path, value)

    monkeypatch.setattr(ckpt, "_atomic_torch_save", stalled)
    with ckpt.CheckpointWriter(tmp_path, background=True, retain=True) as writer:
        weights = model.state_dict()
        state = dict(step=500, model=weights, master=[master], optimizer={0: momentum})
        writer.submit(dict(step=500, model=weights), state)
        try:
            assert ready.wait(5)
            with torch.no_grad():
                master.zero_()
                model.weight.zero_()
                momentum.zero_()
            state["step"] = 1000
        finally:
            release.set()
        writer.submit(None, state)
    old = torch.load(tmp_path / "step-500.pt", weights_only=True)
    assert old["step"] == 500 and isinstance(old["master"][0], torch.nn.Parameter)
    assert old["model"]._metadata == weights._metadata
    assert torch.equal(old["model"]["weight"], original)
    assert torch.equal(old["master"][0], original)
    assert old["optimizer"][0].eq(1).all()
    assert torch.equal(torch.load(tmp_path / "best.pt")["model"]["weight"], original)
    assert torch.load(tmp_path / "latest.pt")["master"][0].eq(0).all()
    assert (tmp_path / "latest.pt").samefile(tmp_path / "step-1000.pt")


def test_background_failure_reaches_trainer(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(ckpt, "_atomic_torch_save", fail)
    with pytest.raises(OSError, match="disk full"):
        with ckpt.CheckpointWriter(tmp_path, background=True, retain=True) as writer:
            writer.submit(None, {"step": 500})
    assert not (tmp_path / "step-500.pt").exists()


def test_archive_process_drains_final_save_and_keeps_hot_files(tmp_path):
    from benchmarks.archive_sparse_checkpoints import pending

    source = tmp_path / "ssd"
    source.mkdir()
    archive = tmp_path / "hdd"
    writer = ckpt.CheckpointWriter(
        source, background=True, retain=True, archive=archive, max_pending=1
    )
    with writer:
        for step in (500, 1000, 1500):
            data = {"step": step, "weights": torch.tensor([step])}
            writer.submit(data, data)
        writer.flush()
        assert writer.worker.poll() is None
        assert len(pending(source)) <= 1
    assert writer.worker.wait(timeout=15) == 0
    assert not pending(source)
    for step in (500, 1000, 1500):
        path = source / f"step-{step}.pt"
        assert path.is_symlink() and path.samefile(archive / path.name)
        assert torch.load(path, weights_only=True)["weights"].item() == step
    for name in ("latest.pt", "best.pt"):
        path = source / name
        assert not path.is_symlink() and torch.load(path)["step"] == 1500


def test_archive_restart_and_collision(tmp_path):
    from benchmarks.archive_sparse_checkpoints import drain, pending

    archive = tmp_path / "hdd"
    archive.mkdir()
    step = tmp_path / "step-500.pt"
    step.write_bytes(b"current")
    other = archive / step.name
    other.write_bytes(b"conflicting")
    with pytest.raises(IOError, match="mismatch"):
        drain(tmp_path, archive)
    assert not step.is_symlink() and step.read_bytes() == b"current"
    assert other.read_bytes() == b"conflicting"
    other.write_bytes(step.read_bytes())
    (tmp_path / ".latest.pt.partial").write_bytes(b"unfinished")
    assert pending(tmp_path) == [step]
    drain(tmp_path, archive)
    drain(tmp_path, archive)
    assert step.is_symlink() and step.read_bytes() == b"current"


def test_archive_rejects_bad_copy_without_unlinking(tmp_path, monkeypatch):
    from benchmarks import archive_sparse_checkpoints as arch

    step = tmp_path / "step-1000.pt"
    step.write_bytes(b"training data")
    archive = tmp_path / "hdd"
    monkeypatch.setattr(arch, "checksum", lambda _: "wrong")
    with pytest.raises(IOError, match="verification"):
        arch.drain(tmp_path, archive)
    assert not list(archive.iterdir())
    assert not step.is_symlink() and step.read_bytes() == b"training data"


def test_archive_worker_error_surfaces_at_flush(tmp_path):
    archive = tmp_path / "hdd"
    archive.mkdir()
    (archive / "step-500.pt").write_bytes(b"other")
    writer = ckpt.CheckpointWriter(
        tmp_path, background=True, retain=True, archive=archive
    )
    with pytest.raises(RuntimeError, match="archive worker exited"):
        with writer:
            writer.submit(None, {"step": 500})
            writer.flush()
            assert writer.worker.wait(timeout=10) != 0
    path = tmp_path / "step-500.pt"
    assert not path.is_symlink() and torch.load(path)["step"] == 500
