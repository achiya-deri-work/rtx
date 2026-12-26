"""Independent checks on directional isolation and the same-state solve."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from benchmarks import e32_v_solver as run
from benchmarks import report_e32_v_solver as audit


def test_spectral_intervention():
    # Nontrivial left and right singular vectors with one low-energy mode.
    u = torch.tensor([[0.8, -0.6], [0.6, 0.8]])
    s = torch.diag(torch.tensor([8.0, 0.5]))
    x = (u @ s @ u.T).unsqueeze(0)
    noise = torch.tensor([[[0.1, -0.3], [0.2, 0.7]]])
    y = x + noise
    basis, weak, live = run.solve.weak_basis(run.solve.unit(x))
    assert live.all() and weak.tolist() == [[True, False]]
    major, minor = run.split(x, y, basis, weak)
    torch.testing.assert_close(minor - x, u[:, 1:] @ u[:, 1:].T @ noise)
    torch.testing.assert_close(major - x, u[:, :1] @ u[:, :1].T @ noise)
    torch.testing.assert_close(major + minor, x + y)
    assert ((major - x) * (minor - x)).sum().abs() < 1e-6

    def solve(t):
        # Apply the degree-five polynomial on the singular values.
        l, v, r = torch.linalg.svd(t / torch.linalg.norm(t))
        for _ in range(5):
            v = 3.4445 * v - 4.775 * v**3 + 2.0315 * v**5
        return l @ torch.diag_embed(v) @ r

    ref = solve(x)
    m, t = run.replay(x, ref, [(y, solve(y))])
    assert m.shape == (1, 8, 1, 9) and t.shape == (1, 1, 6)
    np.testing.assert_allclose(
        t[0, 0, :4],
        [
            (major - x).square().sum(),
            (minor - x).square().sum(),
            (solve(major) - ref).square().sum(),
            (solve(minor) - ref).square().sum(),
        ],
        rtol=5e-4,
        atol=2e-6,
    )
    assert t[0, 0, 4:].max() < 1e-8


@pytest.mark.parametrize(
    "case", ["axes", "reference", "energy", "control", "look", "split"]
)
def test_reject(case):
    seed = 741
    z, fields, _ = audit.trace.read(audit.trace.ROOT, "muon", seed)
    with np.load(audit.ROOT / "paths741.npz", allow_pickle=False) as f:
        r = f["v"].astype(float)
        s = f["v_split"].astype(float)
        assert json.loads(f["metadata"].item())["source"] == run.sources()
    if case == "axes":
        r = r[:, :2]
    if case == "reference":
        r[1, 0, 1, 1, 0] += 1
    if case == "energy":
        r[1, 0, 1, 1, 5] += 1e8
    if case == "control":
        r[0, 2, 2, 2, 1] += 1
    if case == "look":
        r[0, 0, 0, 0, 1] += 1
    if case == "split":
        s[0, 0, 0, 1] += 1
    with (
        np.load(audit.periods.ROOT / "spectrum741.npz", allow_pickle=False) as ref,
        pytest.raises(AssertionError),
    ):
        audit.verify("v", r, s, ref, z, fields)


def test_solver_archive(tmp_path):
    tables = audit.report()
    assert {k: len(v) for k, v in tables.items()} == {
        "paths": 154,
        "depth": 528,
        "solver": 32,
        "subspaces": 12,
        "states": 720,
    }
    # Check the seed and step mapping independently of the median across states.
    for seed in audit.SEEDS:
        with np.load(audit.ROOT / f"paths{seed}.npz", allow_pickle=False) as f:
            for role in ("v", "o"):
                raw = f[role].astype(float)
                subset = [
                    r
                    for r in tables["states"]
                    if r["role"] == role and r["seed"] == seed
                ]
                assert len({(r["step"], r["stage"]) for r in subset}) == 120
                for row in subset:
                    i = audit.STEPS.index(row["step"])
                    j = audit.periods.STAGES.index(row["stage"])
                    v = raw[i, :, j].sum(axis=1)
                    np.testing.assert_allclose(
                        [row[k] for k in audit.KEYS], np.sqrt(v[:, 2] / v[:, 0])
                    )
    for name, rows in tables.items():
        path = tmp_path / f"{name}.csv"
        audit.write(path, rows)
        assert path.read_bytes() == (audit.ROOT / path.name).read_bytes()

    assert audit.render(tables) == (audit.ROOT / "solver.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const vm=require("vm"),fs=require("fs"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={};
for(const [k,v] of Object.entries({win:"late",role:"v",legend:"",graph:"",depth:"",stages:"",paths:"",parts:""}))
 nodes[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for(const role of ["v","o"])for(const win of ["early","late"]){
 nodes.role.value=role;nodes.win.value=win;
 nodes.role.onchange();
 assert.equal(nodes.graph.innerHTML.match(/<circle/g).length,24);
 assert.equal(nodes.depth.innerHTML.match(/<tr>/g).length,7);
 assert.equal(nodes.paths.innerHTML.match(/<tr>/g).length,12);
 assert.equal(nodes.parts.innerHTML.match(/<tr>/g).length,4);
 assert.equal(nodes.stages.innerHTML.match(/<tr>/g).length,9);
 for(const k of ["stages","graph","parts","paths"])assert(!/undefined|NaN/.test(nodes[k].innerHTML));
}
"""
    subprocess.run(["node", "-e", code, str(audit.ROOT / "solver.html")], check=True)
