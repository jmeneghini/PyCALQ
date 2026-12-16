"""Small synthetic SS energy sources shaped like the φ–ρ converted spectra.

Each ensemble file holds, for two particles φ and ρ, the single hadrons at
``psq = 0, 1`` in lattice units and in φ units (``*_ref``), and three levels in
each of ``psq0 A1g`` and ``psq1 A1`` in ``ecm``, ``elab`` and ``delab``, again
in both units. Level 0 is the single φ. The arrays satisfy the converted
spectra's identities replica by replica: ``X_ref = X / m_phi``,
``ecm = sqrt(elab^2 - P^2)`` and ``delab = elab - sum_NI sqrt(m_i^2 + p_i^2)``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

N_BOOT = 64
BLOCKS = {(0, "A1g"): [("phi", 0)], (1, "A1"): [("phi", 1)]}
#: NI assignment per (psq, level_index).
NI = {
    (0, 0): [("phi", 0)], (0, 1): [("phi", 0), ("phi", 0)], (0, 2): [("rho", 0)],
    (1, 0): [("phi", 1)], (1, 1): [("phi", 0), ("phi", 1)], (1, 2): [("rho", 1)],
}
IRREP = {0: "A1g", 1: "A1"}


def ensemble_name(L: int) -> str:
    return f"toy_s{L}_t32"


def make_samplings(L: int = 12, *, seed: int = 7, method: str = "bootstrap",
                   mutate=None) -> list:
    """The samplings of one toy ensemble; ``mutate(arrays)`` may edit them first."""
    from sigmondsamplings.energy.levels import EnergyObsInfo, Particle, SHEnergyObsInfo
    from sigmondsamplings.info import EnsembleInfo, SamplingInfo
    from sigmondsamplings.sampling import SigmondSampling

    rng = np.random.default_rng(seed + L)
    n = N_BOOT + 1
    ens = EnsembleInfo(ensemble_name(L), 400, spatial_extent=L, temporal_extent=32)
    sampling = SamplingInfo(method, N_BOOT) if method == "bootstrap" else \
        SamplingInfo("jackknife", N_BOOT)
    k = (2 * np.pi / L) ** 2
    m = 0.30 * (1 + 0.004 * rng.standard_normal(n))
    masses = {"phi": m, "rho": 0.80 * (1 + 0.006 * rng.standard_normal(n))}

    def free(p, psq):
        return np.sqrt(masses[p] ** 2 + k * psq)

    arrays: dict[tuple, np.ndarray] = {}
    for p in masses:
        for psq in (0, 1):
            arrays[("single", p, psq, None)] = free(p, psq)
    for (psq, irrep) in BLOCKS:
        for level in range(3):
            ni = NI[(psq, level)]
            shift = 0.0 if level == 0 else 0.01 * level * (1 + 0.05 * rng.standard_normal(n))
            elab = sum(free(p, q) for p, q in ni) + shift
            arrays[("level", psq, level, "elab")] = elab
            arrays[("level", psq, level, "ecm")] = np.sqrt(elab**2 - k * psq)
            arrays[("level", psq, level, "delab")] = elab - sum(free(p, q) for p, q in ni)
    rel = {key: x / m for key, x in arrays.items()}
    if mutate is not None:
        mutate(arrays, rel)

    out = []
    index = 0
    for unit, table in ((None, arrays), ("phi", rel)):
        suffix = "" if unit is None else "_ref"
        for key, x in table.items():
            if key[0] == "single":
                _, p, psq, _ = key
                info = SHEnergyObsInfo(f"PSQ{psq}_{p}{suffix}", index, ens, psq=psq,
                                       energy_type="elab", particle=p, ref_particle=unit)
            else:
                _, psq, level, et = key
                info = EnergyObsInfo(
                    f"PSQ{psq}_{IRREP[psq]}_{et}_{level}{suffix}", index, ens,
                    irrep=IRREP[psq], psq=psq, energy_type=et, level_index=level,
                    ref_particle=unit,
                    ni_particles=[Particle(p, psq=q) for p, q in NI[(psq, level)]])
            out.append(SigmondSampling(np.asarray(x, dtype=float), info, sampling))
            index += 1
    return out


def write_source(path: Path, samplings: list) -> str:
    from sigmondsamplings.energy_level_collection import SingleEnsembleEnergyCollection

    path.parent.mkdir(parents=True, exist_ok=True)
    SingleEnsembleEnergyCollection(samplings).to_hdf5(str(path), overwrite=True, group="data",
                                                      mode="w", create_backups=False)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def request_text(ensembles: list[tuple[str, Path, str]], levels: list[dict], *,
                 relative_psq=(0, 1), energy_types=("ecm", "elab", "delab"),
                 method: str = "bootstrap") -> str:
    lines = ["[export]", 'kind = "fvspec.kbfit-input-request"', "schema_version = 1",
             'name = "toy"', "", "[sampling]", f'method = "{method}"',
             f"num_resamplings = {N_BOOT}", "", "[units]", 'interacting = "phi"',
             f"energy_types = {list(energy_types)!r}".replace("'", '"'),
             'reference = { particle = "phi", psq = 0 }', "", "[support]",
             f'relative = {{ particles = ["phi", "rho"], psq = {list(relative_psq)} }}',
             'absolute = { particles = ["phi"], psq = [0, 1] }', ""]
    for name, path, digest in ensembles:
        lines += ["[[ensembles]]", f'name = "{name}"', f'source = "{path}"',
                  f'sha256 = "{digest}"', ""]
    for block in levels:
        lines += ["[[levels]]"]
        for key, value in block.items():
            text = f'"{value}"' if isinstance(value, str) else repr(value).replace("'", '"')
            lines.append(f"{key} = {text}")
        lines.append("")
    return "\n".join(lines)


def default_levels(L: int) -> list[dict]:
    return [{"ensemble": ensemble_name(L), "psq": 0, "irrep": "A1g", "levels": [1, 2]},
            {"ensemble": ensemble_name(L), "psq": 1, "irrep": "A1", "levels": [1, 2]}]


def make_request(tmp: Path, Ls=(12, 14), *, mutate=None, methods=None, levels=None,
                 **request_kwargs) -> Path:
    """Write toy sources for *Ls* and a request selecting levels 1, 2 of each block."""
    ensembles = []
    for i, L in enumerate(Ls):
        method = (methods or {}).get(L, "bootstrap")
        mut = (mutate or {}).get(L)
        path = tmp / "sources" / f"s{L}.h5"
        digest = write_source(path, make_samplings(L, method=method, mutate=mut))
        ensembles.append((ensemble_name(L), path, digest))
    if levels is None:
        levels = [b for L in Ls for b in default_levels(L)]
    req = tmp / "request.toml"
    req.write_text(request_text(ensembles, levels, **request_kwargs))
    return req
