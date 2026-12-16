"""The separate kbfit input export (plan §9, step 4): writer, keys and units."""

from __future__ import annotations

import json

import numpy as np
import pytest
from kbfit_fixture import N_BOOT, ensemble_name, make_request, make_samplings

from fvspec.cli import main
from fvspec.kbfit_input import CHECKS, MANIFEST_NAME, OUTCOME_NAME, export_kbfit_input


def _slots(path):
    from sigmondsamplings import SigmondLoader

    out = {}
    for s in SigmondLoader(str(path), group="data").observables:
        oi = s.observable_info
        key = ("support", oi.name) if oi.is_single_hadron else \
            (int(oi.psq), oi.irrep, int(oi.level_index), oi.energy_type)
        assert key not in out
        out[key] = s
    return out


def _source(L=12):
    return {s.observable_info.name: s for s in make_samplings(L)}


def test_export_copies_typed_levels_support_and_sampling(tmp_path):
    req = make_request(tmp_path)
    outcome = export_kbfit_input(req, tmp_path / "out")
    assert outcome["passed"], outcome
    assert outcome["checks"] == {name: "passed" for name in CHECKS}
    manifest = json.loads((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert not (tmp_path / "out" / OUTCOME_NAME).exists()

    slots = _slots(tmp_path / "out" / f"{ensemble_name(12)}.h5")
    source = _source(12)
    levels = {k for k in slots if k[0] != "support"}
    # Requested levels in every energy type, nothing else; never the single phi.
    assert levels == {(psq, irrep, lv, et) for psq, irrep in ((0, "A1g"), (1, "A1"))
                      for lv in (1, 2) for et in ("ecm", "elab", "delab")}
    for key, s in slots.items():
        oi = s.observable_info
        if key[0] != "support":
            # Only reference units; bitwise copies with the NI assignment preserved.
            assert oi.ref_particle == "phi" and oi.name.endswith("_ref")
            src = source[oi.name]
            assert np.array_equal(np.asarray(s.data), np.asarray(src.data))
            assert [(p.name, p.psq) for p in oi.ni_particles] == \
                [(p.name, p.psq) for p in src.observable_info.ni_particles]
        assert str(s.sampling_info) == f"SamplingInfo('bootstrap', n={N_BOOT}, seed=0, " \
                                       "boot_skip=0)"
        assert np.asarray(s.data).shape == (N_BOOT + 1,)
    # Moving frame kept: psq1 elab and ecm differ (no rest-frame rewrite).
    assert not np.array_equal(np.asarray(slots[(1, "A1", 1, "elab")].data),
                              np.asarray(slots[(1, "A1", 1, "ecm")].data))
    support = sorted(k[1] for k in slots if k[0] == "support")
    assert support == ["PSQ0_phi", "PSQ0_phi_ref", "PSQ0_rho_ref", "PSQ1_phi", "PSQ1_phi_ref",
                       "PSQ1_rho_ref"]
    ens = manifest["ensembles"][ensemble_name(12)]
    assert ens["covariance_order"] == [[0, "A1g", 1], [0, "A1g", 2], [1, "A1", 1], [1, "A1", 2]]
    assert len(ens["arrays"]) == 12 + 6
    assert manifest["sampling"]["method"] == "bootstrap"
    assert manifest["files"][ensemble_name(12)]["group"] == "data"
    assert manifest["code"]["fvspec"]["commit"] and "_diff" not in json.dumps(manifest["code"])


def test_kbfit_derives_its_inputs_from_the_candidate(tmp_path):
    inputs = pytest.importorskip("kbfit.assemble.inputs")
    from sigmondsamplings import SigmondLoader, SingleEnsembleEnergyCollection

    req = make_request(tmp_path)
    assert export_kbfit_input(req, tmp_path / "out")["passed"]
    name = ensemble_name(14)
    coll = SingleEnsembleEnergyCollection.from_collection(
        SigmondLoader(str(tmp_path / "out" / f"{name}.h5"), group="data").observables)
    ei = inputs.ensemble_inputs_from(coll, name)
    assert ei.reference_particle == "phi"
    assert ei.reference_mass.observable_info.name == "PSQ0_phi"
    assert sorted(ei.particle_masses) == ["phi", "rho"]
    assert str(ei.sampling_info).startswith("SamplingInfo('bootstrap'")


def test_rot_identity_and_request_order_are_not_keys(tmp_path):
    L = 12
    name = ensemble_name(L)
    a = make_request(tmp_path / "a", Ls=(L,))
    b = make_request(tmp_path / "b", Ls=(L,), levels=[
        {"ensemble": name, "psq": 0, "irrep": "A1g", "levels": [2, 1], "rot_idx": [7, 3]},
        {"ensemble": name, "psq": 1, "irrep": "A1", "levels": [2, 1], "rot_idx": [9, 4]}])
    assert export_kbfit_input(a, tmp_path / "a" / "out")["passed"]
    assert export_kbfit_input(b, tmp_path / "b" / "out")["passed"]
    sa, sb = (_slots(tmp_path / x / "out" / f"{name}.h5") for x in "ab")
    assert sa.keys() == sb.keys()
    assert all(np.array_equal(np.asarray(sa[k].data), np.asarray(sb[k].data)) for k in sa)
    mb = json.loads((tmp_path / "b" / "out" / MANIFEST_NAME).read_text())["ensembles"][name]
    # Covariance rows ascend by level index whatever the request order or ROT ids.
    assert mb["covariance_order"] == [[0, "A1g", 1], [0, "A1g", 2], [1, "A1", 1], [1, "A1", 2]]
    ident = {(i["psq"], i["level_index"]): (i["rot_idx"], i["request_position"])
             for i in mb["identity"]}
    assert ident == {(0, 2): (7, 0), (0, 1): (3, 1), (1, 2): (9, 2), (1, 1): (4, 3)}


def test_cli_exit_status(tmp_path):
    req = make_request(tmp_path)
    assert main(["kbfit-input", str(req), "--out", str(tmp_path / "ok")]) == 0
    # The output directory is claimed exclusively.
    assert main(["kbfit-input", str(req), "--out", str(tmp_path / "ok")]) == 2
    bad = make_request(tmp_path / "bad", energy_types=("elab", "delab"))
    assert main(["kbfit-input", str(bad), "--out", str(tmp_path / "bad" / "out")]) == 2
    assert not (tmp_path / "bad" / "out").exists()
