from __future__ import annotations

import numpy as np
import pytest

import scanpy as sc
from scanpy.tools._dpt import DPT
from testing.scanpy._helpers.data import pbmc68k_reduced


def test_kendall_tau_split_rejects_non_1d_arrays():
    # the ndim check used a chained comparison, `a.ndim != b.ndim != 1`,
    # which parses as `(a.ndim != b.ndim) and (b.ndim != 1)`. For two
    # arrays with matching but non-1D shapes (e.g. both 2D), the first
    # half of that expression is False, so the whole check was skipped
    # and non-1D input was never rejected as documented.
    adata = pbmc68k_reduced()
    sc.pp.neighbors(adata)
    dpt = DPT(adata)

    rng = np.random.default_rng(0)
    a = rng.random((5, 3))
    b = rng.random((5, 3))
    with pytest.raises(ValueError, match="one-dimensional"):
        dpt.kendall_tau_split(a, b)
