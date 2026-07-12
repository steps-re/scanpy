from __future__ import annotations

from pathlib import Path

import anndata as ad
import pytest
import scipy.sparse as sp

import scanpy.external as sce
from testing.scanpy._helpers.data import pbmc68k_reduced


def test_spring_project_default_subplot_dir(tmp_path: Path) -> None:
    """`subplot_name=None` should write into `project_dir`, not its parent.

    https://github.com/scverse/scanpy - spring_project used
    `project_dir.parent` as the subplot directory when `subplot_name` was
    left at its default of `None`, so output files were written outside
    the directory the caller asked for (and `project_dir` itself was never
    created, since only the subplot directory gets `mkdir`).
    """
    pbmc = pbmc68k_reduced()
    pbmc.X = sp.csr_matrix(pbmc.X)
    if pbmc.raw is not None:
        pbmc.raw = ad.AnnData(sp.csr_matrix(pbmc.raw.X), var=pbmc.raw.var, obs=pbmc.obs)

    project_dir = tmp_path / "spring_out"

    # `spring_project` hits an unrelated `ndarray.ptp` removal bug later on
    # (numpy >=2.0), but only after writing several files into subplot_dir.
    # That's enough to exercise the directory-resolution bug this test
    # targets; the ptp issue is out of scope here.
    with pytest.raises(AttributeError, match="ptp"):
        sce.exporting.spring_project(pbmc, project_dir, "X_pca", overwrite=True)

    assert project_dir.is_dir()
    assert (project_dir / "color_stats.json").is_file()
    assert (project_dir / "categorical_coloring_data.json").is_file()
    assert (project_dir / "graph_data.json").is_file()
    # nothing should have been written directly into tmp_path
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spring_out"]
