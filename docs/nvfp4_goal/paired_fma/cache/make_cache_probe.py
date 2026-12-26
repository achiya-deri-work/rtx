"""Generate CuTe probe modules in a new scratch folder, keeping RTX intact."""

import re
import sys
from pathlib import Path


def cache(s):
    def hint(m):
        load = m[1].replace("ld.global.", "ld.global.L2::cache_hint.")
        return (
            '"{.reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; '
            + load
            + ', [{$r0}], policy;}"'
        )

    return re.sub(r'"(ld.global.v[48].[bf]32 .*?), \[\{\$r0\}\];"', hint, s)


for name, count in (("situ_scatter_dy", 1), ("situ_eden_adjoint", 4)):
    src = (
        Path("rtx/kernels/" + name + ".py")
        .read_text()
        .replace("from ..configs.", "from rtx.configs.")
        .replace("from .", "from rtx.kernels.")
    )
    new = cache(src)
    if new.count("createpolicy") != count:
        raise RuntimeError("Unexpected source layout")
    with (Path(sys.argv[1]) / (name + "stream.py")).open("x") as f:
        f.write(new)
