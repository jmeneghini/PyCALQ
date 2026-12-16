"""A small generated fvspec project: averaged bins with an averaging manifest.

The bins hold a three-level complex Hermitian spectrum with per-bin noise. They
are written with the slat writers (upper triangle, HermMat keys) plus an
``AveragingManifest`` carrying the ordered sample IDs, matching the layout of
the archived MDWF averaged file.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import h5py
import numpy as np

CHANNEL = "isotriplet S=0 P=(0,0,0) T1up"
N_OPS = 4
N_BINS = 12
TIMES = list(range(10))
ENSEMBLE = "fvspec_test"


def operator_keys(n: int = N_OPS) -> list[str]:
    return [f"{CHANNEL} TEST {i}" for i in range(n)]


def bins_matrix(seed: int = 271, n_ops: int = N_OPS, n_bins: int = N_BINS, scale: float = 1.0):
    """A bins :class:`CorrelatorMatrix` of a known complex spectrum."""
    from sigmondsamplings.correlators import (
        CorrelatorMatrix,
        CorrelatorMatrixInfo,
        GenIrrepOperator,
    )
    from sigmondsamplings.correlators.matrix import _matrix_infos
    from sigmondsamplings.data import SigmondData
    from sigmondsamplings.info import EnsembleInfo, ObservableInfo

    ens = EnsembleInfo(ENSEMBLE, n_bins, spatial_extent=8, temporal_extent=20, num_streams=1)
    ops = tuple(GenIrrepOperator.from_sigmond(key) for key in operator_keys(n_ops))
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_ops, n_ops)) + 2 * np.eye(n_ops) + .3j * rng.normal(size=(n_ops, n_ops))
    energies = .3 + .2 * np.arange(n_ops)
    buf = np.einsum("in,tn,jn->tij", z, np.exp(-np.outer(TIMES, energies)), z.conj()) * scale
    noise = rng.normal(size=buf.shape + (n_bins,)) + 1j * rng.normal(size=buf.shape + (n_bins,))
    noise = (noise + noise.swapaxes(1, 2).conj()) / 2
    data = buf[..., None] * (1 + .01 * noise.real) + .002 * abs(buf[..., None]) * 1j * noise.imag
    data = (data + data.swapaxes(1, 2).conj()) / 2
    info = CorrelatorMatrixInfo(ops, True, False)
    coords = {"time": TIMES, "sink": list(info.coordinates), "source": list(info.coordinates)}
    values = SigmondData.from_data(data, ObservableInfo("fixture", ensemble_info=ens), None,
                                   dim_names=("time", "sink", "source"), coords=coords,
                                   is_complex=True,
                                   infos=_matrix_infos(ops, TIMES, True, False, ens))
    return CorrelatorMatrix(info, values, None)


def sample_ids(n_bins: int = N_BINS) -> list[str]:
    return [f"r0:{100 + 4 * i}" for i in range(n_bins)]


def write_bins(path: Path, *, matrix=None, ids=None, group: str = "averaged",
               drop: tuple[int, int, int] | None = None) -> Path:
    """Write averaged bins (optionally without the ``(time, sink, source)`` cell)."""
    from sigmondsamplings.io.writer import SigmondWriter

    matrix = bins_matrix() if matrix is None else matrix
    items = list(matrix.to_collection(include_vevs=False, upper_triangle_only=True))
    if drop is not None:
        t, i, j = drop
        ops = [str(op) for op in matrix.operators]
        keep = []
        for item in items:
            name = str(item.observable_info)
            hit = (f"time={t} " in name and f"{{{ops[i]}}} GI{{{ops[j]}}}" in name)
            if not hit:
                keep.append(item)
        assert len(keep) < len(items), "drop matched nothing"
        items = keep
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    SigmondWriter(create_backups=False).write_bins_hdf5(str(path), items, group=group)
    manifest = {"kind": "fixture", "sample_ids": sample_ids() if ids is None else ids}
    with h5py.File(path, "r+") as handle:
        handle[group].create_dataset("AveragingManifest", data=json.dumps(manifest),
                                     dtype=h5py.string_dtype("utf-8"))
        handle[group].attrs["ss_averaging_manifest"] = "AveragingManifest"
    return path


def write_jackknife(path: Path, bins_path: Path, *, group: str = "averaged") -> Path:
    """Jackknife the bins file through the public index API and write the samplings."""
    from slat.io import SigmondLoader
    from slat.sampling import SamplingInfo

    index = SigmondLoader(str(bins_path), group=group).correlators
    ops = [op for op in index.operators]
    matrix = index.matrix(ops, hermitian=True,
                          sampling_info=SamplingInfo.jackknife_for(index.ensemble_info))
    matrix.write(path, group=group, upper_triangle_only=True)
    return path


def make_project(root: Path, *, data: Path | None = None, basis_order=None,
                 with_reference: bool = False, pin: bool = True) -> Path:
    """Create a complete project under ``root`` reading ``data`` (generated if absent)."""
    from fvspec.identity import digest_value, file_digest

    root.mkdir(parents=True, exist_ok=True)
    data = write_bins(root / "data" / "bins.hdf5") if data is None else data
    (root / "project.toml").write_text(textwrap.dedent("""\
        [fvspec]
        kind = "fvspec.project"
        schema_version = 1

        [project]
        name = "fixture"
        """))
    for sub in ("inputs", "configs/basis", "specs", "profiles"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    pins = ""
    if pin:
        pins = (f'sha256 = "{file_digest(data)}"\n'
                f'sample_ids_sha256 = "{digest_value(sample_ids())}"\n')
    (root / "inputs" / "bins.toml").write_text(
        'schema_version = 1\nname = "bins"\n'
        f'path = "{data}"\ngroup = "averaged"\ndata = "bins"\n{pins}'
        f'\n[ensemble]\nid = "{ENSEMBLE}"\nL = 8\nT = 20\nnum_bins = {N_BINS}\n')
    keys = operator_keys()
    order = list(range(N_OPS)) if basis_order is None else basis_order
    ops = "".join(f'\n[[operators]]\nindex = {i}\nkey = "{keys[i]}"\n' for i in order)
    (root / "configs" / "basis" / "all.toml").write_text(
        f'schema_version = 1\nname = "all"\n{ops}')
    reference = ""
    if with_reference:
        jk = write_jackknife(root / "data" / "jk.hdf5", data)
        (root / "inputs" / "jk.toml").write_text(
            'schema_version = 1\nname = "jk"\n'
            f'path = "{jk}"\ngroup = "averaged"\ndata = "samplings"\nsample_ids = "none"\n')
        reference = 'reference = "jk"\n'
    (root / "specs" / "rotate.toml").write_text(textwrap.dedent(f"""\
        schema_version = 1
        name = "fixture-rotate"

        [ensemble]
        id = "{ENSEMBLE}"
        L = 8
        T = 20

        [channel]
        isospin = "isotriplet"
        strangeness = 0
        momentum_squared = 0
        irrep = "T1up"

        [input]
        ref = "bins"
        group = "averaged"

        [sampling]
        method = "jackknife"
        {reference}
        [basis]
        ref = "all"

        [rotation]
        kind = "single-pivot"
        arithmetic = "complex"
        td = 4
        t0 = 2
        tN = 1
        min_inv_condition = 0.0001
        write_rotated_bins = true
        rotated_name = "FIXROT"
        """))
    (root / "profiles" / "local.toml").write_text(
        'schema_version = 1\nname = "local"\nthreads = 1\n')
    return root
