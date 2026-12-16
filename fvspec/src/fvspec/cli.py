"""``fvspec`` command line: project check → plan → run → validate.

Exit status: 0 success, 1 validation failure, 2 usage or project error.
Numerical work runs in the local worker; on a cluster, call ``fvspec run``
inside the batch job.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .errors import FvspecError


def _emit(value: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(value, indent=2, default=str))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                print(f"{key}:")
                print("  " + json.dumps(item, indent=2, default=str).replace("\n", "\n  "))
            else:
                print(f"{key}: {item}")
    else:
        print(value)


def _project(args):
    from .project import Project

    return Project(args.project) if args.project else Project.discover()


def cmd_project_init(args) -> int:
    from slat.toml_config import dump_toml

    from .publish import publish_new

    root = Path(args.directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    project_file = root / "project.toml"
    if project_file.exists():
        raise FvspecError(f"{project_file} already exists")
    doc = {"fvspec": {"kind": "fvspec.project", "schema_version": 1},
           "project": {"name": args.name, **({"description": args.description}
                                              if args.description else {})}}
    for sub in ("configs/basis", "configs/ensembles", "profiles", "inputs", "specs", "choices",
                "plans", "runs", "reviews", "exports", "historical"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    try:  # atomic and no-clobber: a concurrent init that won keeps its file
        publish_new(project_file, dump_toml(doc))
    except FileExistsError as exc:
        raise FvspecError(f"{project_file} already exists") from exc
    print(f"created fvspec project {args.name!r} at {root}")
    return 0


def cmd_project_check(args) -> int:
    report = _project(args).check()
    _emit(report.to_dict(), args.json)
    return 0 if report.ok else 2


def cmd_inputs_verify(args) -> int:
    project = _project(args)
    if args.metadata_only:
        path, spec = project.load_input(args.name)
        obs = project._observe_input(spec, project.paths.relative(path))
        _emit(obs, args.json)
        return 0 if obs["exists"] and obs.get("group_present") else 2
    from .resolve import resolve_input

    resolved = resolve_input(project, "correlators", args.name)
    _emit({**resolved.record(), "verification": "content digest and index metadata"}, args.json)
    return 0


def cmd_plan(args) -> int:
    from .planning import plan_document
    from .publish import atomic_write, dumps_json

    project = _project(args)
    runs = project.plan(args.spec, through=args.through, label=args.label,
                        request={"argv": ["fvspec", *sys.argv[1:]]}, rotation=args.rotation)
    document = plan_document(project, args.spec, args.through, runs)
    if args.out:
        out = project.paths.authored(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(out, dumps_json(document))
        document["written"] = str(out)
    _emit(document, args.json)
    return 0


def _apply_profile(project, name: str | None) -> dict[str, Any] | None:
    if name is None:
        return None
    from .identity import file_digest

    path, profile = project.load_profile(name)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(profile.threads))
    return {"name": profile.name, "file": project.paths.relative(path),
            "sha256": file_digest(path), "content": profile.model_dump(mode="json")}


def cmd_run(args) -> int:
    project = _project(args)
    profile = _apply_profile(project, args.profile)
    if args.plan:
        plan = json.loads(project.paths.authored(args.plan).read_text())
        run_ids = [entry["run_id"] for entry in plan["runs"]]
    elif args.run:
        run_ids = [project.run(args.run).run_id]
    else:
        raise FvspecError("give a run selector or --plan")
    outcomes = []
    for run_id in run_ids:
        run = project.run(run_id)
        if run.is_published and args.plan:
            outcomes.append({"run_id": run_id, "status": "already-published",
                             "attempt_id": run.results["attempt_id"]})
            continue
        worker = _stage_module(run.stage)
        outcomes.append(worker.execute(run, profile=profile, argv=["fvspec", *sys.argv[1:]],
                                       accept_code_change=args.accept_code_change))
    _emit({"outcomes": outcomes}, args.json)
    return 0


def _stage_module(stage: str):
    from .stages import compare, export, rotate, scan

    modules = {"rotate": rotate, "scan": scan, "export": export, "compare": compare}
    if stage not in modules:
        raise FvspecError(f"no worker for stage {stage!r}")
    return modules[stage]


def cmd_validate(args) -> int:
    run = _project(args).run(args.run)
    report = _stage_module(run.stage).validate_published(run)
    _emit(report, args.json)
    return 0 if report["passed"] else 1


def cmd_show(args) -> int:
    run = _project(args).run(args.run)
    out = run.identities()
    out["attempts"] = [{"id": a["id"], "status": (a["outcome"] or {}).get("status"),
                        "job_id": ((a["execution"] or {}).get("scheduler") or {}).get("job_id"),
                        "host": (a["execution"] or {}).get("host")} for a in run.attempts()]
    _emit(out, args.json)
    return 0


def cmd_fits(args) -> int:
    from .stages.scan import load_index

    run = _project(args).run(args.run)
    rows = []
    for row in load_index(run)["rows"]:
        central = row.get("central", {})
        energy = row.get("parameters", {}).get("E", {})
        rows.append({"fit_id": row["fit_id"], "status": row["status"],
                     "chi2_per_dof": central.get("chi2_per_dof"), "Q": central.get("Q"),
                     "E": energy.get("value", central.get("params", {}).get("E")),
                     "E_error": energy.get("error"), "reason": row.get("reason")})
    if args.json:
        _emit(rows, True)
    else:
        for r in rows:
            err = "" if r["E_error"] is None else f" +- {r['E_error']:.6g}"
            e = "" if r["E"] is None else f"  E={r['E']:.9g}{err}"
            q = "" if r["Q"] is None else f"  Q={r['Q']:.4g}"
            print(f"{r['fit_id']}  {r['status']}{q}{e}" + (f"  ({r['reason']})" if r["reason"]
                                                          else ""))
    return 0


def cmd_choose(args) -> int:
    from .choices import make_choice, write_choices

    project = _project(args)
    choice = make_choice(project, args.scan, args.fit_id, reviewer=args.reviewer,
                         status=args.status, rationale=args.rationale,
                         qualification=args.qualification, acknowledge=args.acknowledge)
    path = write_choices(project, args.name, [choice])
    _emit({"written": str(path), **choice.model_dump(exclude_none=True)}, args.json)
    return 0


def cmd_export(args) -> int:
    from .stages import export

    project = _project(args)
    profile = _apply_profile(project, args.profile)
    (run,) = project.plan(args.choices, through="export", label=args.label,
                          request={"argv": ["fvspec", *sys.argv[1:]]})
    outcome = export.execute(run, profile=profile, argv=["fvspec", *sys.argv[1:]])
    run = project.run(run.run_id)
    report = export.validate_published(run)
    dest = export.link_export(run, args.label) if report["passed"] else None
    _emit({"outcome": outcome, "validate_passed": report["passed"],
           "exported": None if dest is None else str(dest)}, args.json)
    return 0 if report["passed"] else 1


def cmd_kbfit_input(args) -> int:
    from .kbfit_input import export_kbfit_input

    outcome = export_kbfit_input(args.request, args.out, argv=["fvspec", *sys.argv[1:]])
    if args.json:
        _emit(outcome, True)
    else:
        _emit({"passed": outcome["passed"], "out": str(Path(args.out).resolve()),
               "checks": outcome["checks"],
               "failures": {ens: {name: c["failures"] for name, c in checks.items()
                                  if c["failures"]}
                            for ens, checks in outcome["ensembles"].items()
                            if any(c["failures"] for c in checks.values())}}, False)
    return 0 if outcome["passed"] else 1


def cmd_choice_show(args) -> int:
    loaded = _project(args).choices(args.name)
    out = {"path": str(loaded["path"]), "policy": loaded["file"].policy,
           "review_required": loaded["review_required"],
           "resolved": {k: (None if v is None else v.to_dict())
                        for k, v in loaded["resolved"].items()}}
    _emit(out, args.json)
    return 0


def cmd_publication(args) -> int:
    from .stages.common import publication_status, release_claim

    run = _project(args).run(args.run)
    if args.release:
        if not args.writer_stopped:
            raise FvspecError("--release needs --writer-stopped EVIDENCE (e.g. the sacct state of "
                              "the claiming job)")
        record = release_claim(run, args.release, writer_stopped=args.writer_stopped)
        _emit({"released": args.release, "record": str(record),
               **publication_status(run)}, args.json)
        return 0
    _emit(publication_status(run), args.json)
    return 0


def cmd_stability(args) -> int:
    from .stages import compare

    run = _project(args).run(args.run)
    if run.stage != "compare":
        raise FvspecError(f"{args.run!r} is a {run.stage} run, not a compare run")
    view = compare.view(compare.load_comparison(run))
    if args.json:
        _emit(view, True)
    else:
        print(compare.format_view(view))
    return 0


def cmd_review(args) -> int:
    from .review import Review

    project = _project(args)
    if args.serve:
        from .app import serve

        serve(project, port=args.port)
        return 0
    review = Review(project)
    if args.spectrum:
        _emit(review.spectrum(args.spectrum), True)
    elif args.target and args.fit_id:
        _emit(review.evidence(review.fit_key(args.target, args.fit_id)), True)
    else:
        raise FvspecError("give SCAN FIT_ID, --spectrum SOURCE or --serve")
    return 0


def cmd_runs(args) -> int:
    rows = []
    for run in _project(args).runs():
        rows.append({"run_id": run.run_id, "label": run.label, "frozen": run.is_frozen,
                     "stage": run.stage if run.is_frozen else None,
                     "published": run.is_published})
    _emit(rows if args.json else "\n".join(
        f"{r['run_id']}  label={r['label']}  published={r['published']}" for r in rows), args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project", default=argparse.SUPPRESS,
                        help="project root (default: discover from the cwd)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="machine-readable output")
    parser = argparse.ArgumentParser(prog="fvspec", description=__doc__.splitlines()[0],
                                     parents=[common])
    _add = argparse._SubParsersAction.add_parser

    def add_parser(self, name, **kwargs):
        kwargs.setdefault("parents", [common])
        return _add(self, name, **kwargs)

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser = add_parser.__get__(sub)

    project = sub.add_parser("project", help="project-level commands")
    psub = project.add_subparsers(dest="project_command", required=True)
    psub.add_parser = add_parser.__get__(psub)
    p = psub.add_parser("check", help="validate authored files; observe inputs by metadata")
    p.set_defaults(func=cmd_project_check)
    p = psub.add_parser("init", help="create a new project directory")
    p.add_argument("directory")
    p.add_argument("--name", required=True)
    p.add_argument("--description")
    p.set_defaults(func=cmd_project_init)

    inputs = sub.add_parser("inputs", help="named inputs")
    isub = inputs.add_subparsers(dest="inputs_command", required=True)
    isub.add_parser = add_parser.__get__(isub)
    p = isub.add_parser("verify", help="check a named input's identity")
    p.add_argument("name")
    p.add_argument("--metadata-only", action="store_true")
    p.set_defaults(func=cmd_inputs_verify)

    p = sub.add_parser("plan", help="resolve a spec and freeze runs")
    p.add_argument("spec")
    p.add_argument("--through", default="rotate")
    p.add_argument("--label", help="unique human label for the run")
    p.add_argument("--out", help="write the plan JSON here (project-relative)")
    p.add_argument("--rotation", help="published rotate run a scan consumes (ID, prefix, label)")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="execute a new attempt of frozen runs")
    p.add_argument("run", nargs="?", help="run ID, unique prefix or label")
    p.add_argument("--plan", help="plan JSON from `fvspec plan --out`")
    p.add_argument("--profile", help="execution profile name")
    p.add_argument("--accept-code-change", metavar="REASON",
                   help="run although fvspec/slat or key packages differ from the plan; the "
                        "reason is recorded in execution.json and results.toml")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("validate", help="re-check a published run from its files")
    p.add_argument("run")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("show", help="identities and attempts of a run")
    p.add_argument("run")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("fits", help="list the fits of a published scan run")
    p.add_argument("run")
    p.set_defaults(func=cmd_fits)

    p = sub.add_parser("choose", help="record a reviewed fit choice (new choices file)")
    p.add_argument("scan", help="published scan run")
    p.add_argument("fit_id")
    p.add_argument("--name", required=True, help="choices file name (choices/<name>.toml)")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--status", choices=("chosen", "provisional"), default="chosen")
    p.add_argument("--rationale")
    p.add_argument("--qualification")
    p.add_argument("--acknowledge", action="append", default=[],
                   help="accept a flagged diagnostic (competing-minima, central-boundary)")
    p.set_defaults(func=cmd_choose)

    p = sub.add_parser("export", help="plan, run and link a spectroscopy export of a choices file")
    p.add_argument("choices", help="choices file name")
    p.add_argument("--label", required=True, help="run label and exports/<label>/ name")
    p.add_argument("--profile", help="execution profile name")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("kbfit-input", help="check typed SS spectra and write a kbfit input "
                                          "(separate from the spectroscopy export)")
    p.add_argument("request", help="kbfit input request TOML")
    p.add_argument("--out", required=True, help="new output directory (must not exist)")
    p.set_defaults(func=cmd_kbfit_input)

    choice = sub.add_parser("choice", help="reviewed choices")
    csub = choice.add_subparsers(dest="choice_command", required=True)
    csub.add_parser = add_parser.__get__(csub)
    p = csub.add_parser("show", help="verify and resolve a choices file")
    p.add_argument("name")
    p.set_defaults(func=cmd_choice_show)

    p = sub.add_parser("publication", help="publication claim and owner of a run; release an "
                                          "abandoned claim")
    p.add_argument("run")
    p.add_argument("--release", metavar="ATTEMPT", help="release the claim held by ATTEMPT")
    p.add_argument("--writer-stopped", metavar="EVIDENCE",
                   help="required with --release: how you confirmed the writer has stopped")
    p.set_defaults(func=cmd_publication)

    p = sub.add_parser("stability", help="review a published stability comparison")
    p.add_argument("run", help="compare run ID, unique prefix or label")
    p.set_defaults(func=cmd_stability)

    p = sub.add_parser("review", help="saved-results review: a fit's evidence, a spectrum's "
                                     "points, or the browser app (--serve; needs Dash)")
    p.add_argument("target", nargs="?", help="published scan run (ID, label or prefix)")
    p.add_argument("fit_id", nargs="?")
    p.add_argument("--spectrum", metavar="SOURCE", help="export:RUN or choices:NAME")
    p.add_argument("--serve", action="store_true", help="run the review app on 127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("runs", help="list runs")
    p.set_defaults(func=cmd_runs)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Shared option actions keep SUPPRESS defaults so a subcommand never resets a
    # value given before it; fill the defaults here.
    args.project = getattr(args, "project", None)
    args.json = getattr(args, "json", False)
    try:
        return args.func(args)
    except FvspecError as exc:
        print(f"fvspec: error: {exc}", file=sys.stderr)
        return 2
