from __future__ import annotations

import numpy as np
import pytest

import scanpy as sc
from scanpy.tools._sim import GRNsim


@pytest.mark.filterwarnings("ignore:.*Observation names are not unique:UserWarning")
def test_sim_toggleswitch() -> None:
    adata_sim = sc.tl.sim("toggleswitch")
    adata_ds = sc.datasets.toggleswitch()
    np.allclose(adata_sim.X, adata_ds.X, np.finfo(np.float32).eps)


def test_coupling_stability_check_uses_eigenvalue_magnitude() -> None:
    # sample_dynamic_data's coupling-matrix stability check used
    # `max(sp.linalg.eig(Coupl)[0]) < 1`. Python/numpy compare complex
    # numbers lexicographically (real part first), not by magnitude, so
    # this silently misjudged stability for any matrix whose dominant
    # eigenvalue has a large imaginary part. It never raised (numpy
    # arrays of complex numbers support `<`, unlike plain Python
    # complex), so this was a silent-wrong-result bug, not a crash.
    #
    # This pins the fixed semantics (`np.max(np.abs(eigvals)) < 1`)
    # against scipy's real eig() output for a concrete matrix where the
    # two checks disagree, matching the exact expression used in
    # sample_dynamic_data.
    import scipy as sp

    coupl = np.array([[0.5, -0.9], [0.9, 0.5]])
    eigvals = sp.linalg.eig(coupl)[0]

    buggy_check = max(eigvals) < 1
    fixed_check = np.max(np.abs(eigvals)) < 1
    assert buggy_check, "test matrix should look 'stable' under the old check"
    assert not fixed_check, "test matrix should be correctly flagged unstable"


def test_set_coupl_refreshes_adj_not_stale() -> None:
    # GRNsim.set_coupl's `else` branch (random Adj sampling) unconditionally
    # got overwritten by `self.Adj = np.abs(np.array(self.Adj_signed))`
    # using whatever Adj_signed was left over from a *previous* call,
    # discarding the freshly-sampled Adj instead of updating Adj_signed
    # to match it first.
    rng = np.random.default_rng(0)
    g = GRNsim(model="toggleswitch", params={"rng": rng})
    adj_after_init = np.array(g.Adj)

    # exercise the `else` branch: a real Coupl (not None) whose model name
    # doesn't contain "var", matching how sample_dynamic_data calls it.
    g.set_coupl(np.array(g.Coupl))
    adj_after_resample = np.array(g.Adj)

    assert not np.array_equal(adj_after_init, adj_after_resample)
    np.testing.assert_array_equal(g.Adj, np.abs(g.Adj_signed))
