"""Write the step 5 candidate scan specs from a published matching comparison.

    python scripts/make_stability_fit_specs.py s5-matching

For every published candidate of the comparison, each chosen or provisional
baseline fit (choices file of the comparison) is refitted on the candidate's
**matched** level with the same window and model, using the
``two-exp-unscreened`` preset (the archived pivot refits resampled every
window). A baseline level without a counterpart gets no fit. The rotation
section is copied from the candidate's own spec, so the scan resolves only
against that rotation. Existing files are never overwritten.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fvspec import Project
from fvspec.stages import compare


def main(selector: str) -> int:
    project = Project(".")
    doc = compare.load_comparison(project.run(selector))
    written = []
    for cand in doc["candidates"]:
        if cand["status"] != "published":
            continue
        run = project.run(cand["rotation_run"])
        spec_file = Path(run.manifest["spec"]["file"])
        text = spec_file.read_text()
        stem = spec_file.stem.replace("a12m375-retained20-", "")
        windows: dict[int, tuple[int, int, str]] = {}
        for fit in cand["fits"]:
            if fit.get("match") is None:
                continue
            tmin, tmax = fit["baseline"]["window"]
            windows[fit["match"]["candidate"]] = (tmin, tmax, fit["baseline"]["model"])
        models = sorted({m for *_, m in windows.values()})
        levels = sorted(windows)
        first = levels[0]
        name = f"a12m375-retained20-fits-{stem}"
        body = text.replace(f'name = "a12m375-retained20-{stem}"', f'name = "{name}"')
        assert body != text, "spec name not found"
        body = body[body.index("schema_version"):]
        out = [f"# Plan step 5: baseline (choices/full.toml) windows refitted on the levels "
               f"matched in comparison\n# {doc['run_id']} ({selector}); written by "
               f"scripts/make_stability_fit_specs.py.\n# Matched candidate level <- baseline "
               f"level: "
               + ", ".join(f"{f['match']['candidate']}<-{f['level']}" for f in cand["fits"]
                           if f.get("match")) + "\n",
               body.rstrip() + "\n",
               f'\n[fit]\npreset = "two-exp-unscreened"\nmodels = {models!r}\n'.replace("'", '"'),
               f"\n[scan]\nlevels = [{first}]\nwindows = [[{windows[first][0]}, "
               f"{windows[first][1]}]]\n"]
        for lv in levels[1:]:
            tmin, tmax, model = windows[lv]
            out.append(f'\n[[scan.blocks]]\npurpose = "pivot-stability"\nlevels = [{lv}]\n'
                       f'tmin = [{tmin}]\ntmax = [{tmax}]\nmodels = ["{model}"]\n')
        dest = Path("specs") / f"{name}.toml"
        with dest.open("x") as handle:
            handle.write("".join(out))
        written.append(str(dest))
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
