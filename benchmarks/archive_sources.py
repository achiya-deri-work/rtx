"""Check recorded source manifests after the measured kernels have evolved."""

import hashlib
import json


def same_sources(recorded, current, *archives):
    """Accept the live manifest or an exact, explicitly pinned historical one.

    Only Python file digests may have changed. Protocols, input hashes and the
    set of source files still have to match this particular comparison.
    """
    if recorded == current:
        return True
    digest = hashlib.sha256(json.dumps(recorded, sort_keys=True).encode()).hexdigest()
    return digest in archives and _same_inputs(recorded, current)


def _same_inputs(recorded, current):
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return recorded == current
    return recorded.keys() == current.keys() and all(
        (
            name.endswith(".py")
            and isinstance(value, str)
            and isinstance(current[name], str)
        )
        or _same_inputs(value, current[name])
        for name, value in recorded.items()
    )


# Older projection traces store individual file hashes rather than a single manifest.
_REVISIONS = {
    "masked_e32_nearest.py": "abac93d9b8175877aeeac7dfd94ff023ae6e8cbeb41d0e3bfff88c7cd930eb9c",
    "compare_situ_published_model.py": "ba193784e38f2670ef278e3802cfcd3834b2fe3d55ed6ec7390fc918a11fb82e",
    "d512_rotary.py": "726f4e99b79c94983eea708af5b8f60e5baee0094fd1e125d4207d1c05514dc7",
    "e32_rotary.py": "3604d921edcf17f977a3859acb570d5db4f98ad202cb9664fe0b830c067222cd",
    "eden_dual_gradient.py": "1d767487d683a1f8655f0215aa61b61d8666faf90abd198f957f3e54326d590a",
    "eden_projection.py": "e68d4519759309817a59197368879d5d3eb37dcb167b989cb1ee1a53635a9d6d",
    "experimental_dense_inductor.py": "be028aad46e299c89d987c1718d230dfedaedc076d5a9ad8fa68f430f4ec43be",
    "experimental_direct_projection.py": "8333d7b682793a734a45ccdbe621ad4504a326074583fa136673fae5a4180e8e",
    "experimental_situ_eden.py": "013259d0d1fd7b9a819ac03185e2958e7df54d0d1a5fa85c42bbf902e4b0e496",
    "pingpong.py": "364b7d492883201b37e96ca3fe6e35c5ec58e8a934a6689443784dc15d9b4820",
    "situ_eden_adjoint.py": "ef14d419a5fdf94d81b8697d03271c89b70f55318cf28648d9808e86b0a34662",
    "train_masked_e128.py": "24067039d9c944a2019b0018a79e836d3771bc5061c0d9754f4917a99c68bb7b",
}


def same_revision(filename, recorded, current):
    return recorded == current or (
        filename in _REVISIONS and recorded == _REVISIONS[filename]
    )
