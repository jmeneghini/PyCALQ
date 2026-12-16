"""Stability comparisons (plan step 5): pivot matching, subspaces, paired differences,
window dependence, and the compare stage that publishes them without touching choices."""

import json
import textwrap

import numpy as np
import pytest
from fixture import make_project
from test_run import cli
from test_scan import add_scan

from fvspec import Project
from fvspec.choices import make_choice, make_unset_choice, write_choices
from fvspec.errors import ResolutionError
from fvspec.identity import file_digest
from fvspec.stages import compare, rotate, scan

# ---------------------------------------------------------------------------
# Pure numerics: fvspec.stability
# ---------------------------------------------------------------------------


def _metric(n=4, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return z @ z.conj().T + n * np.eye(n)


def _orthonormal(metric, n_cols, seed=5):
    """Columns that are metric-orthonormal (T^H M T = 1)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(metric.shape[0], n_cols)) + 1j * rng.normal(size=(metric.shape[0], n_cols))
    w, v = np.linalg.eigh(a.conj().T @ metric @ a)
    return a @ v @ np.diag(1 / np.sqrt(w))


def test_overlaps_are_phase_invariant_and_identity_for_the_same_pivot():
    from fvspec.stability import overlap_matrix

    m = _metric()
    t = _orthonormal(m, 3)
    same = overlap_matrix(t, t * np.exp(1j * np.array([.3, -1.2, 2.])), m)
    np.testing.assert_allclose(same, np.eye(3), atol=1e-12)


def test_matching_records_ranks_missing_counterparts_and_the_ambiguity_rule():
    from fvspec.stability import match_states

    overlaps = np.array([[.95, .03],
                         [.10, .70],     # best .70 < .8: ambiguous
                         [.05, .65]])    # unassigned: candidate rank 2 < baseline rank 3
    out = match_states(overlaps, ambiguous_overlap_below=.8, ambiguous_gap_below=.2)
    assert out["baseline_rank"] == 3 and out["candidate_rank"] == 2
    rows = {m["baseline"]: m for m in out["matching"]}
    assert rows[0] == {"baseline": 0, "candidate": 0, "overlap_squared": .95, "second_best": .03,
                       "ambiguous": False, "is_row_best": True}
    assert rows[1]["candidate"] == 1 and rows[1]["ambiguous"] is True
    assert out["missing_matches"] == [2]
    assert "rank" in out["missing_reasons"]["2"]
    # A small best-minus-second gap is ambiguous even with a large overlap.
    close = match_states(np.array([[.85, .70], [.1, .9]]), ambiguous_overlap_below=.8,
                         ambiguous_gap_below=.2)
    assert close["matching"][0]["ambiguous"] is True
    assert close["matching"][0]["second_best"] == .70


def test_subspace_cosines_see_through_mixing_and_report_missing_modes():
    from fvspec.stability import subspace_record

    m = _metric()
    base = _orthonormal(m, 3)
    theta = .6  # mix columns 0 and 1: individual overlaps drop, the span is unchanged
    mix = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0],
                    [0, 0, 1]])
    cand = base @ mix
    rec = subspace_record(base, cand, m, cluster=[0, 1], mapping={0: 0, 1: 1})
    np.testing.assert_allclose(rec["cosines_squared"], [1, 1], atol=1e-12)
    assert rec["same_dimension"] and rec["missing_modes"] == []
    partial = subspace_record(base, cand[:, :2], m, cluster=[0, 1, 2], mapping={0: 0, 1: 1})
    assert partial["candidate_modes"] == [0, 1] and partial["missing_modes"] == [2]
    assert partial["same_dimension"] is False and len(partial["cosines_squared"]) == 2


def test_paired_difference_needs_identical_replica_order():
    from fvspec.stability import paired_difference

    rng = np.random.default_rng(1)
    a = rng.normal(size=12)
    b = a + .01 * rng.normal(size=12)
    order = {"sample_ids_sha256": "sha256:x", "num_resamplings": 11, "full_sample_slot": 0}
    out = paired_difference(a, b, order, dict(order))
    d = b - a
    assert out["delta"] == d[0]
    assert out["paired_error"] == pytest.approx(np.sqrt(10 / 11 * np.sum((d[1:] - d[1:].mean()) ** 2)),
                                                rel=1e-14)
    assert out["z"] == pytest.approx(d[0] / out["paired_error"], rel=1e-14)
    refused = paired_difference(a, b, order, {**order, "sample_ids_sha256": "sha256:y"})
    assert refused["status"] == "refused" and "delta" not in refused
    assert "replica order" in refused["reason"]


def test_review_flags_never_depend_on_fit_quality():
    from fvspec.stability import review_flags

    good_fit = {"status": "complete", "Q": .9}
    assert "ambiguous-identity" in review_flags({"ambiguous": True}, good_fit, None,
                                                min_q=.05, paired_z=2)
    shifted = review_flags({"ambiguous": False}, good_fit, {"z": -2.28}, min_q=.05, paired_z=2)
    assert shifted == ["paired-shift"]
    bad = review_flags({"ambiguous": False}, {"status": "complete", "Q": .001}, None,
                       min_q=.05, paired_z=2)
    assert bad == ["low-Q"]


def test_alarm_eigenvalue_is_read_from_the_failure_text():
    from fvspec.stability import alarm_eigenvalue

    text = "PivotError: GEVP failed: matrix: eigenvalue -0.0421638 below alarm -0.0333333"
    assert alarm_eigenvalue(text) == (-0.0421638, -0.0333333)
    assert alarm_eigenvalue("ValueError: something else") is None


# ---------------------------------------------------------------------------
# The compare stage on a generated project
# ---------------------------------------------------------------------------

def _rotation_spec(root, name, *, td, t0=2, tN=1, cut="0.0001"):
    text = (root / "specs" / "rotate.toml").read_text()
    text = text.replace('name = "fixture-rotate"', f'name = "fixture-{name}"')
    text = text.replace("td = 4", f"td = {td}").replace("t0 = 2", f"t0 = {t0}")
    text = text.replace("tN = 1", f"tN = {tN}").replace("min_inv_condition = 0.0001",
                                                        f"min_inv_condition = {cut}")
    (root / "specs" / f"{name}.toml").write_text(text)
    return f"specs/{name}.toml"


def _scan_spec(root, name, rotation_spec, windows_by_level):
    """A forward2 scan with one block per level (like the pivot-stability refits)."""
    text = (root / "specs" / rotation_spec).read_text()
    text = text.replace("name = \"fixture-", f"name = \"fixture-{name}-", 1)
    levels = sorted(windows_by_level)
    first = levels[0]
    text += textwrap.dedent(f"""
        [fit]
        preset = "cmp"
        models = ["forward2"]

        [scan]
        levels = [{first}]
        windows = [{list(windows_by_level[first])}]
        """)
    for level in levels[1:]:
        tmin, tmax = windows_by_level[level]
        text += textwrap.dedent(f"""
            [[scan.blocks]]
            purpose = "pivot-stability"
            levels = [{level}]
            tmin = [{tmin}]
            tmax = [{tmax}]
            """)
    (root / "specs" / f"{name}.toml").write_text(text)
    return f"specs/{name}.toml"


@pytest.fixture(scope="module")
def stability(tmp_path_factory):
    """Baseline rotation + scan + choices; candidates: a repeat, td=5, and an alarm failure."""
    import slat.correlators as correlators

    root = make_project(tmp_path_factory.mktemp("cmp") / "proj")
    project = Project(root)
    # Baseline: rotation, a scan with main and endpoint windows, reviewed choices.
    add_scan(root, "cmp", windows="[[1, 8], [2, 8]]", levels="[0, 1, 2]", min_q=0.0,
             models='["forward2"]', extra="""
             [[scan.blocks]]
             purpose = "endpoint"
             levels = [0, 1]
             tmin = [1]
             tmax = [6, 7]
             """)
    (base,) = project.plan("specs/rotate.toml", through="rotate", label="rot")
    assert rotate.execute(base)["status"] == "published"
    (run,) = project.plan("specs/cmp.toml", through="scan", label="base-scan", rotation="rot")
    assert scan.execute(run)["status"] == "published"
    index = scan.load_index(Project(root).run("base-scan"))

    def pick(fid, status):
        row = scan.find_row(index, fid)
        assert row["status"] == "complete", row
        flags = scan.row_flags(row)
        return make_choice(project, "base-scan", fid, reviewer="t", status=status,
                           rationale="fixture", acknowledge=flags,
                           qualification="tentative" if flags or status != "chosen" else None)
    choices = [pick("rot0-forward2-1-8", "chosen"), pick("rot1-forward2-1-8", "provisional"),
               make_unset_choice(project, "base-scan", 2, reviewer="t", rationale="not resolved")]
    write_choices(project, "base", choices)

    # Candidates: a repeat of the baseline pivot and a td=5 pivot, each with refits.
    windows = {0: (1, 8), 1: (1, 8)}
    for name, td in (("rep", 4), ("td5", 5)):
        spec = _rotation_spec(root, name, td=td)
        (r,) = project.plan(spec, through="rotate", label=f"rot-{name}")
        assert rotate.execute(r)["status"] == "published"
    # Refit the baseline windows on each candidate's levels as matched (identity here).
    for name in ("rep", "td5"):
        spec = _scan_spec(root, f"fits-{name}", f"{name}.toml", windows)
        (r,) = project.plan(spec, through="scan", label=f"fits-{name}", rotation=f"rot-{name}")
        assert scan.execute(r)["status"] == "published"
    # An endpoint extension on the baseline rotation.
    ext = _scan_spec(root, "ext", "rotate.toml", {0: (1, 9), 1: (1, 9)})
    (r,) = project.plan(ext, through="scan", label="ext", rotation="rot")
    assert scan.execute(r)["status"] == "published"

    # A rotation that trips the negative-eigenvalue alarm (cut and alarm unchanged).
    spec = _rotation_spec(root, "td6", td=6)
    (r,) = project.plan(spec, through="rotate", label="rot-td6")
    original = correlators.SinglePivot.from_matrix

    def alarm(*args, **kwargs):
        raise correlators.PivotError("GEVP failed: matrix: eigenvalue -0.0421638 below alarm "
                                     "-0.0005")
    correlators.SinglePivot.from_matrix = alarm
    try:
        with pytest.raises(correlators.PivotError, match="below alarm"):
            rotate.execute(r)
    finally:
        correlators.SinglePivot.from_matrix = original

    (root / "configs" / "compare").mkdir(parents=True)
    (root / "configs" / "compare" / "stab.toml").write_text(textwrap.dedent("""\
        schema_version = 1
        name = "stab"
        choices = "base"
        subspaces = [[0, 1], [2, 3]]

        [matching]
        method = "common-metric-overlap"
        metric_time = 2
        assignment = "max-total-overlap"
        ambiguous_overlap_below = 0.8
        ambiguous_gap_below = 0.2

        [review]
        min_Q = 0.05
        paired_z = 2.0

        [windows]
        model = "forward2"
        endpoint_scans = ["ext"]

        [[candidates]]
        rotation = "rot-rep"
        scan = "fits-rep"
        role = "repeat of the baseline pivot"

        [[candidates]]
        rotation = "rot-td5"
        scan = "fits-td5"
        role = "td=5"

        [[candidates]]
        rotation = "rot-td6"
        role = "alarm control"
        """))
    choices_digest = file_digest(project.paths.choice("base"))
    (cmp_run,) = project.plan("configs/compare/stab.toml", through="compare", label="stab")
    outcome = compare.execute(cmp_run)
    assert outcome["status"] == "published", outcome
    run = Project(root).run("stab")
    return root, run, compare.load_comparison(run), choices_digest


def test_compare_stage_publishes_matching_for_every_candidate(stability):
    root, run, doc, _ = stability
    assert run.stage == "compare"
    assert doc["schema"] == "fvspec.comparison/1"
    assert doc["matching_method"]["method"] == "common-metric-overlap"
    assert doc["matching_method"]["metric_time"] == 2
    base = doc["baseline"]
    assert base["rotation_run"] == Project(root).run("rot").run_id
    assert base["scan_run"] == Project(root).run("base-scan").run_id
    rep, td5, td6 = doc["candidates"]
    # Both source IDs are stored with every candidate.
    assert rep["rotation_run"] == Project(root).run("rot-rep").run_id
    assert rep["pivot_id"] == base["pivot_id"]           # same settings, same pivot
    assert rep["rank"] == base["rank"]
    for m in rep["matching"]:
        assert m["candidate"] == m["baseline"] and m["overlap_squared"] == pytest.approx(1, abs=1e-10)
        assert m["ambiguous"] is False
    assert td5["pivot_id"] != base["pivot_id"]
    assert {"rank", "matching", "missing_matches", "subspaces",
            "first_pair_subspace_cosines_squared", "summary"} <= set(td5)
    assert [s["baseline_modes"] for s in td5["subspaces"]] == [[0, 1], [2, 3]]


def test_failed_candidate_records_the_alarm_without_changing_the_cut(stability):
    root, _, doc, _ = stability
    td6 = doc["candidates"][2]
    assert td6["status"] == "failed"
    assert td6["alarm"] == {"eigenvalue": -0.0421638, "alarm": -0.0005}
    assert "PivotError" in td6["failure"]
    assert td6["cut_unchanged"] is True
    assert td6["settings"]["min_inv_condition"] == doc["baseline"]["settings"]["min_inv_condition"]
    assert "matching" not in td6 and td6["fits"] == []


def test_fits_carry_both_windows_sources_and_paired_differences(stability):
    root, _, doc, _ = stability
    rep, td5, _ = doc["candidates"]
    assert doc["replica_order"]["verified"] is True
    fits = {f["level"]: f for f in rep["fits"]}
    assert sorted(fits) == [0, 1]                      # unset level 2 is not compared
    f0 = fits[0]
    assert f0["baseline"]["fit_id"] == "rot0-forward2-1-8"
    assert f0["baseline"]["scan_run"] == Project(root).run("base-scan").run_id
    assert f0["candidate"]["scan_run"] == Project(root).run("fits-rep").run_id
    assert f0["candidate"]["window"] == f0["baseline"]["window"] == [1, 8]
    assert f0["paired"]["delta"] == 0.0 and f0["paired"]["paired_error"] == 0.0
    assert "reused_from" not in f0["baseline"]          # fitted in this scan, not reused
    for f in td5["fits"]:
        assert f["paired"]["status"] == "paired"
        assert set(f["paired"]) >= {"delta", "paired_error", "z"}
        assert isinstance(f["review_flags"], list)


def test_window_dependence_and_bound_sides(stability):
    root, _, doc, _ = stability
    w = doc["windows"]
    endpoint = {(r["level"], r["tmax"]): r for r in w["endpoint"]}
    # Baseline main/endpoint rows plus the extension scan, at the chosen start.
    assert sorted(t for (lv, t) in endpoint if lv == 0) == [6, 7, 8, 9]
    chosen = endpoint[(0, 8)]
    assert chosen["delta_from_primary"] == 0.0
    assert endpoint[(0, 9)]["scan_run"] == Project(root).run("ext").run_id
    for r in w["endpoint"]:
        assert set(r["bound_hits"]) == {"A", "E", "B", "gap"}
        for sides in r["bound_hits"].values():
            assert set(sides) == {"lower", "upper"}
    starts = [r for r in w["start_time"] if r["level"] == 0]
    assert sorted(r["tmin"] for r in starts) == [1, 2]
    pairs = [p for p in w["paired_start_differences"] if p["level"] == 0]
    assert [(p["first"], p["second"]) for p in pairs] == [(1, 2)]


def test_selection_is_untouched_and_unset_levels_stay_unset(stability):
    root, run, doc, digest = stability
    project = Project(root)
    assert file_digest(project.paths.choice("base")) == digest
    sel = doc["selection"]
    assert sel["unset_levels"] == [2]
    assert sel["statuses"] == {"0": "chosen", "1": "provisional", "2": "unset"}
    assert sel["promotes"] is False
    assert sorted(p.name for p in project.paths.choices.glob("*.toml")) == ["base.toml"]


def test_compare_validates_and_reviews_from_the_cli(stability, capsys):
    root, run, doc, _ = stability
    code, report = cli(root, "validate", "stab", capsys=capsys)
    assert code == 0 and report["passed"], report
    code, view = cli(root, "stability", "stab", capsys=capsys)
    assert code == 0
    assert [c["rotation_run"] for c in view["candidates"]] == [c["rotation_run"]
                                                               for c in doc["candidates"]]
    code = cli(root, "stability", "stab", capsys=None)[0]
    assert code == 0
    capsys.readouterr()


def test_candidate_with_a_changed_cut_is_refused_at_plan(stability):
    root, *_ = stability
    project = Project(root)
    spec = _rotation_spec(root, "cut", td=5, cut="0.01")
    (r,) = project.plan(spec, through="rotate", label="rot-cut")
    assert rotate.execute(r)["status"] == "published"
    text = (root / "configs" / "compare" / "stab.toml").read_text()
    text = text.replace('name = "stab"', 'name = "stab-cut"').replace(
        'rotation = "rot-td6"', 'rotation = "rot-cut"')
    (root / "configs" / "compare" / "stab-cut.toml").write_text(text)
    with pytest.raises(ResolutionError, match="cut"):
        project.plan("configs/compare/stab-cut.toml", through="compare", label="stab-cut")


def test_matched_level_without_a_candidate_fit_is_reported(stability, monkeypatch):
    """A candidate scan that did not fit the matched level leaves a missing fit, never a
    pairing with some other level."""
    from fvspec import stability as numerics

    root, *_ = stability
    project = Project(root)
    original = numerics.match_states

    def swapped(overlaps, **kw):
        out = original(overlaps, **kw)
        for m in out["matching"]:
            if m["baseline"] == 0:
                m["candidate"] = 2
            elif m["baseline"] == 2:
                m["candidate"] = 0
        return out
    monkeypatch.setattr(numerics, "match_states", swapped)
    text = (root / "configs" / "compare" / "stab.toml").read_text()
    text = text.replace('name = "stab"', 'name = "stab-swap"')
    (root / "configs" / "compare" / "stab-swap.toml").write_text(text)
    (r,) = project.plan("configs/compare/stab-swap.toml", through="compare", label="stab-swap")
    assert compare.execute(r)["status"] == "published"
    doc = compare.load_comparison(Project(root).run("stab-swap"))
    fits = {f["level"]: f for f in doc["candidates"][0]["fits"]}
    assert fits[0]["candidate"]["level"] == 2
    assert fits[0]["candidate"]["status"] == "not-fitted"
    assert fits[0]["paired"]["status"] == "refused" and "delta" not in fits[0]["paired"]
    assert "not-fitted" in fits[0]["review_flags"]
