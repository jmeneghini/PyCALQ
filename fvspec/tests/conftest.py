import os

import pytest

# Bound BLAS threads for numerical tests (set before NumPy is imported by tests).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


@pytest.fixture
def project_root(tmp_path):
    from fixture import make_project

    return make_project(tmp_path / "proj")


@pytest.fixture
def project(project_root):
    from fvspec import Project

    return Project(project_root)
