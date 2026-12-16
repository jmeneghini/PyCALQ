"""Read-only check: can kbfit's existing source/fit-data code load the fvspec export?

Runs in its own process (kbfit native imports stay apart from other work). It
uses only kbfit as installed and ``~/code/lqcd/kbfit`` read-only. It never
edits kbfit or runs a scattering fit:

1. read the export through ``SigmondLoader(...).energy_observables()``, the
   call kbfit's ``ProjectDataSource`` makes for each sampling source;
2. check the collection kbfit receives: ensemble, interacting levels and their
   ROT identities and samples;
3. run kbfit's own ``select_fit_data`` with a ``LevelSelectionResolved`` that
   asks for the exported levels by index, and record what it selects. kbfit
   selects by ``(psq, irrep, level_index)``; the spectroscopy export assigns no
   ``level_index`` (no physical level ranks are claimed, §8), so that step
   documents the remaining handoff requirement rather than passing or failing.

Usage: python scripts/check_kbfit_load.py EXPORT_DIR --out FILE
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export = Path(args.export_dir)
    meta = json.loads((export / "spectrum.json").read_text())
    report: dict = {"export": str(export), "steps": {}}
    steps = report["steps"]

    import kbfit
    from kbfit.assemble.inputs import select_fit_data
    from kbfit.project.spec import LevelSelectionResolved, LevelSelectResolved
    from sigmondsamplings import SigmondLoader, SingleEnsembleEnergyCollection

    report["kbfit"] = {"module": kbfit.__file__}
    loader = SigmondLoader(str(export / "spectrum.hdf5"), group=meta["hdf5"]["group"])
    collection = loader.energy_observables()
    interacting = collection.interacting_spectra
    infos = [s.observable_info for s in interacting]
    by_rot = {i.rot_idx: s for i, s in zip(infos, interacting, strict=True)}
    expected = sorted(level["rot_idx"] for level in meta["levels"])
    steps["load"] = {
        "passed": isinstance(collection, SingleEnsembleEnergyCollection)
        and sorted(by_rot) == expected,
        "collection_type": type(collection).__name__,
        "interacting_levels": len(infos), "rot_idx": sorted(by_rot),
        "level_index": sorted({str(i.level_index) for i in infos}),
        "ensemble": sorted({i.ensemble_info.name for i in infos}),
        "sector": sorted({f"psq={i.psq} irrep={i.irrep}" for i in infos}),
    }
    samples_ok = all(np.isclose(np.asarray(by_rot[lv["rot_idx"]].data)[0],
                                lv["estimate"]["value"], rtol=0, atol=0)
                     for lv in meta["levels"])
    steps["samples"] = {"passed": bool(samples_ok)}

    ensemble = meta["ensemble"]["id"]
    try:
        selection = LevelSelectionResolved(select=(LevelSelectResolved(
            ensemble=ensemble, psq=meta["sector"]["psq"], irrep=meta["sector"]["irrep"],
            levels=tuple(range(len(expected)))),))
        selected = select_fit_data(collection, selection, ensemble)
        n = len(list(selected.interacting_spectra))
        steps["kbfit_select_fit_data"] = {
            "ran": True, "selected_interacting": n,
            "note": "kbfit selects by (psq, irrep, level_index); the export assigns no "
                    "level_index, so a kbfit handoff must add explicit level assignments (§9)."}
    except Exception as exc:  # noqa: BLE001 - recorded as the finding
        steps["kbfit_select_fit_data"] = {"ran": False, "error": f"{type(exc).__name__}: {exc}",
                                          "traceback": traceback.format_exc(limit=4)}
    report["passed"] = steps["load"]["passed"] and steps["samples"]["passed"]
    Path(args.out).write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
