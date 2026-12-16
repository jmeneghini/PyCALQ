"""The kbfit input export fails clearly, with a separate stored outcome per check."""

from __future__ import annotations

import json

import numpy as np
from kbfit_fixture import N_BOOT, ensemble_name, make_request

from fvspec.cli import main
from fvspec.kbfit_input import CHECKS, MANIFEST_NAME, OUTCOME_NAME

A, B = ensemble_name(12), ensemble_name(14)


def _fail(tmp_path, req, check, ensemble=A, contains=""):
    """Run the CLI; require exit 1, only outcome.json, and *check* failed for *ensemble*."""
    out = tmp_path / "out"
    assert main(["kbfit-input", str(req), "--out", str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == [OUTCOME_NAME]
    assert not (out / MANIFEST_NAME).exists()
    outcome = json.loads((out / OUTCOME_NAME).read_text())
    assert outcome["passed"] is False
    assert outcome["checks"][check] == "failed"
    records = outcome["ensembles"][ensemble]
    assert records[check]["status"] == "failed"
    assert any(contains in f for f in records[check]["failures"]), records[check]["failures"]
    # Earlier checks passed; later ones were not run.
    position = CHECKS.index(check)
    assert all(records[c]["status"] == "passed" for c in CHECKS[:position])
    assert all(records[c]["status"] == "not-run" for c in CHECKS[position + 1:])
    return outcome


def _shuffle(*keys, which="level", seed=3):
    """Permute the resamplings of *keys*.

    ``which="level"``: the producer misordered the level itself, so its
    absolute array is shuffled and its reference-unit copy recomputed from it
    (the units still agree). ``which="rel"``: only the reference-unit copy.
    """
    perm = np.random.default_rng(seed).permutation(N_BOOT) + 1

    def mutate(arrays, rel):
        m = arrays[("single", "phi", 0, None)]
        for key in keys:
            table = arrays if which == "level" else rel
            table[key] = table[key].copy()
            table[key][1:] = table[key][perm]
            if which == "level":
                rel[key] = arrays[key] / m
    return mutate


def test_changed_source_fails_loading(tmp_path):
    req = make_request(tmp_path)
    (tmp_path / "sources" / "s12.h5").write_bytes(b"not the pinned file")
    _fail(tmp_path, req, "loading", contains="differs from pinned")


def test_missing_level_fails_selection(tmp_path):
    req = make_request(tmp_path, Ls=(12,), levels=[
        {"ensemble": A, "psq": 0, "irrep": "A1g", "levels": [1, 2, 5]}])
    _fail(tmp_path, req, "level_selection", contains="missing level psq0 A1g #5 ecm")


def test_duplicate_requested_level_fails_selection(tmp_path):
    req = make_request(tmp_path, Ls=(12,), levels=[
        {"ensemble": A, "psq": 0, "irrep": "A1g", "levels": [1, 2]},
        {"ensemble": A, "psq": 0, "irrep": "A1g", "levels": [2]}])
    _fail(tmp_path, req, "level_selection", contains="requested twice")


def test_duplicate_source_level_fails_selection(tmp_path):
    from fvspec.kbfit_input import KbfitInputRequest, _Ensemble, _load, _select, load_request

    req_path = make_request(tmp_path, Ls=(12,))
    req, _ = load_request(req_path)
    assert isinstance(req, KbfitInputRequest)
    ens = _Ensemble(req.ensembles[0], req.levels, req_path.parent)
    _load(ens)
    assert ens.checks["loading"].passed
    # A second observable carrying the same typed key (another name) is ambiguous.
    twin = next(s for s in ens.observables if s.observable_info.name == "PSQ0_A1g_ecm_2_ref")
    info = twin.observable_info
    from sigmondsamplings.energy.levels import EnergyObsInfo
    from sigmondsamplings.sampling import SigmondSampling

    copy = EnergyObsInfo("PSQ0_A1g_ecm_2b_ref", 999, info.ensemble_info, irrep="A1g", psq=0,
                         energy_type="ecm", level_index=2, ref_particle="phi",
                         ni_particles=info.ni_particles)
    ens.observables.append(SigmondSampling(np.asarray(twin.data), copy, twin.sampling_info))
    _select(ens, req)
    assert any("duplicate level psq0 A1g #2 ecm" in f for f in ens.checks["level_selection"]
               .failures)


def test_wrong_ni_assignment_fails_selection(tmp_path):
    req = make_request(tmp_path, Ls=(12,), levels=[
        {"ensemble": A, "psq": 1, "irrep": "A1", "levels": [1, 2],
         "ni": [["phi(0)", "phi(1)"], ["phi(1)"]]}])
    _fail(tmp_path, req, "level_selection", contains="differs from the requested")


def test_missing_support_fails_selection(tmp_path):
    req = make_request(tmp_path, relative_psq=(0, 1, 2))
    _fail(tmp_path, req, "level_selection", contains="missing relative support phi psq2")


def test_empty_selection_fails(tmp_path):
    req = make_request(tmp_path, levels=[
        {"ensemble": A, "psq": 0, "irrep": "A1g", "levels": [1, 2]}])
    _fail(tmp_path, req, "level_selection", ensemble=B, contains="empty selection")


def test_wrong_reference_fails_normalization(tmp_path):
    def by_rho(arrays, rel):
        # Relative energies divided by m_rho but still labeled as phi units.
        m_rho = arrays[("single", "rho", 0, None)]
        for key, x in arrays.items():
            rel[key] = x / m_rho

    req = make_request(tmp_path, mutate={12: by_rho})
    _fail(tmp_path, req, "normalization", contains="wrong reference: PSQ0_phi_ref")


def test_wrong_units_fail_normalization(tmp_path):
    def absolute_as_ref(arrays, rel):
        # One level's "_ref" arrays hold lattice-unit energies.
        for et in ("ecm", "elab", "delab"):
            rel[("level", 1, 2, et)] = arrays[("level", 1, 2, et)].copy()

    req = make_request(tmp_path, mutate={12: absolute_as_ref})
    _fail(tmp_path, req, "normalization", contains="PSQ1_A1_ecm_2_ref: relative x m_phi")


def test_shuffled_relative_replicas_fail_normalization(tmp_path):
    req = make_request(tmp_path, mutate={14: _shuffle(("level", 0, 1, "elab"), which="rel")})
    _fail(tmp_path, req, "normalization", ensemble=B, contains="PSQ0_A1g_elab_1_ref")


def test_shuffled_level_replicas_fail_alignment(tmp_path):
    # The producer misordered one level's ecm replicas in both units: the units
    # still agree, but ecm no longer matches elab replica by replica.
    req = make_request(tmp_path, mutate={12: _shuffle(("level", 1, 2, "ecm"))})
    _fail(tmp_path, req, "sample_alignment", contains="PSQ1_A1_elab_2_ref: ecm != sqrt")


def test_shuffled_delab_fails_alignment(tmp_path):
    req = make_request(tmp_path, mutate={12: _shuffle(("level", 0, 2, "delab"))})
    _fail(tmp_path, req, "sample_alignment", contains="delab != elab")


def test_mixed_sampling_methods_fail_alignment(tmp_path):
    req = make_request(tmp_path, methods={14: "jackknife"})
    outcome = _fail(tmp_path, req, "sample_alignment", ensemble=B, contains="mixed sampling")
    assert outcome["ensembles"][A]["sample_alignment"]["status"] == "failed"


def test_sampling_differs_from_request_fails_alignment(tmp_path):
    req = make_request(tmp_path, methods={12: "jackknife", 14: "jackknife"})
    _fail(tmp_path, req, "sample_alignment", contains="differs from the requested")


def test_singular_covariance_fails(tmp_path):
    def copy_level(arrays, rel):
        # Level 2 of psq0 repeats level 1 replica for replica (same NI): every
        # identity holds, but the selected ecm covariance is singular.
        for table in (arrays, rel):
            for et in ("ecm", "elab", "delab"):
                table[("level", 0, 2, et)] = table[("level", 0, 1, et)].copy()

    from kbfit_fixture import NI

    saved = NI[(0, 2)]
    NI[(0, 2)] = NI[(0, 1)]
    try:
        req = make_request(tmp_path, mutate={12: copy_level})
    finally:
        NI[(0, 2)] = saved
    _fail(tmp_path, req, "covariance", contains="not positive definite")
