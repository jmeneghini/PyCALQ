"""Write fvspec choices from the archived primary selection, plus an ambiguity check.

Reads ``A/fit_scans/two_exp_primary/{selection.json,chosen_energies.csv}`` and
writes ``choices/TAG.toml`` against the fvspec primary scan:

* the ten archived candidates, each pinned to the fvspec fit with the same
  ROT, window and form. Status is ``provisional`` when the archive calls the
  candidate "tentative", otherwise ``chosen``. The archived assessment becomes
  the qualification and the archived rationale is kept verbatim.
* ROT 5-8 as ``unset``, with the archived reasons.

It also exercises an ambiguous choice on real data. ``rot12-forward2-6-12`` has
competing central minima in the archive ("At6 the fit develops competing
low-energy minima"). Choosing it must be refused without an acknowledgement.
With one (and a qualification) it is written to ``choices/TAG-ambiguity.toml``
and must reload.

Usage (inside a job, from the project root):
    python scripts/import_archived_selection.py PRIMARY_SCAN TAG
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from fvspec import Project
from fvspec.choices import make_choice, make_unset_choice, write_choices
from fvspec.errors import SelectionError

ARCHIVE = Path("/latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/analysis/a12m375/"
               "fit_scans/two_exp_primary")
REVIEWER = "archived selection (fit_scans/two_exp_primary/selection.json), imported by fvspec"
AMBIGUOUS = "rot12-forward2-6-12"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("tag")
    args = ap.parse_args()
    project = Project.discover()
    selection = json.loads((ARCHIVE / "selection.json").read_text())
    rows = {int(r["level"]): r for r in csv.DictReader((ARCHIVE / "chosen_energies.csv").open())}
    choices = []
    for c in selection["comparison"]:
        level = int(c["level"])
        assert rows[level]["status"] == c["status"], level
        fid = f"rot{level}-{c['form']}-{c['start']}-{c['stop']}"
        status = "provisional" if "tentative" in c["status"] else "chosen"
        choices.append(make_choice(project, args.scan, fid, reviewer=REVIEWER, status=status,
                                   rationale=c["rationale"], qualification=c["status"]))
    for level, reason in sorted(selection["unselected_modes"].items(), key=lambda x: int(x[0])):
        choices.append(make_unset_choice(project, args.scan, int(level), reviewer=REVIEWER,
                                         rationale=reason))
    choices.sort(key=lambda c: c.level)
    path = write_choices(project, args.tag, choices)
    report = {"choices": str(path), "chosen": [c.fit_id for c in choices if c.fit_id],
              "unset": [c.level for c in choices if c.status == "unset"]}

    try:
        make_choice(project, args.scan, AMBIGUOUS, reviewer="fvspec gate", status="provisional")
        report["ambiguous_refused_without_ack"] = False
    except SelectionError as exc:
        report["ambiguous_refused_without_ack"] = True
        report["ambiguous_refusal"] = str(exc)
    ambiguous = make_choice(project, args.scan, AMBIGUOUS, reviewer="fvspec gate",
                            status="provisional", acknowledge=["competing-minima"],
                            qualification="competing central minima acknowledged; gate exercise "
                                          "only, not a physics selection",
                            rationale="exercise of an explicitly acknowledged ambiguous fit")
    amb_path = write_choices(project, f"{args.tag}-ambiguity", [ambiguous])
    (resolved,) = project.choices(f"{args.tag}-ambiguity")["resolved"].values()
    report["ambiguous_choice"] = {"file": str(amb_path), "fit_id": resolved.choice.fit_id,
                                  "acknowledged": resolved.choice.acknowledged,
                                  "competing_seeds": resolved.row["central"]["competing_seeds"]}
    print(json.dumps(report, indent=2))
    return 0 if report["ambiguous_refused_without_ack"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
