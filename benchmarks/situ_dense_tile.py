"""Probe alternate partner geometries independently before full registration."""

from contextlib import contextmanager
from unittest.mock import patch

from rtx.kernels import situ_eden
from rtx.kernels.situ_partner_tile import DenseJoint


@contextmanager
def tile(name):
    if name == "base":
        yield
        return
    original = situ_eden.JointPartners

    def choose(*args):
        part = name.split("_")
        if len(part) > 1 and args[0].interleaved != (part[1] == "gu"):
            return original(*args)
        return DenseJoint(*args, *map(int, part[0].split("x")))

    with patch.object(situ_eden, "JointPartners", choose):
        yield
