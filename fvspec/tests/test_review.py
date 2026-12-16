"""Saved-results review (redesign §12, plan step 6): loaders, app callbacks, and the
choice round trip app → CLI. Dash callbacks are called as plain functions."""

import json

import numpy as np
import pytest
from test_compare import stability  # noqa: F401 - module fixture: rotations, scans, choices, compare
from test_run import cli
from test_scan import add_scan

from fvspec import Project
from fvspec.errors import FvspecError, InputIdentityError, SelectionError, SpecError
from fvspec.identity import file_digest
from fvspec.review import BoundedCache, FitKey, Review, category, fit_curve, snap_window
from fvspec.stages import export, scan


@pytest.fixture(scope="module")
def reviewed(stability):  # noqa: F811
    """The stability project plus a published export of ``base`` and a flagged scan."""
    root, cmp_run, _, _ = stability
    project = Project(root)
    (run,) = project.plan("base", through="export", label="base-spectrum")
    assert export.execute(run)["status"] == "published"
    spec = add_scan(root, "flag", windows="[[1, 8]]", levels="[0]", models='["forward2"]',
                    boundary_below="{ E = 10.0 }")
    (run,) = project.plan(spec, through="scan", label="flag", rotation="rot")
    assert scan.execute(run)["status"] == "published"
    return root


def _review(root, **kw):
    return Review(Project(root), **kw)


# -- loaders ----------------------------------------------------------------------------


def test_sources_list_exports_and_choices_with_ensemble_and_channel(reviewed):
    sources = {s["source"]: s for s in _review(reviewed).sources()}
    run_id = Project(reviewed).run("base-spectrum").run_id
    assert sources[f"export:{run_id}"]["ensemble"] == "fvspec_test"
    assert sources["choices:base"]["channel"] == sources[f"export:{run_id}"]["channel"]


def test_every_export_point_resolves_to_its_fit_evidence(reviewed):
    review = _review(reviewed)
    run = Project(reviewed).run("base-spectrum")
    spectrum = review.spectrum(f"export:{run.run_id}")
    assert {p["rot_idx"] for p in spectrum["points"]} == {0, 1}
    assert [u["rot_idx"] for u in spectrum["unselected"]] == [2]
    rot = Project(reviewed).run("rot")
    for point in spectrum["points"]:
        ev = review.evidence(point["fit"])
        assert ev["key"] == point["fit"]
        assert ev["observable"] == point["observable"] == point["key"]["observable"]
        assert ev["rotation"]["run_id"] == rot.run_id
        assert ev["rotation"]["artifact_sha256"] == point["key"]["rotation_artifact_sha256"]
        assert ev["rotation"]["artifact_sha256"] == rot.artifact("rotated-samplings")["sha256"]
        assert ev["times"] == list(range(ev["tmin"], ev["tmax"] + 1))
        assert ev["model"] == point["model"] and ev["status"] == "complete"
        assert ev["estimate"] == point["estimate"]
        assert ev["hdf5"]["group"] == ev["key"]["fit_id"]
        assert ev["fit_record"]["fit_id"] == ev["key"]["fit_id"]
        assert ev["fit_record"]["status"] == "complete"
        assert ev["replicas"]["replicas"] == 12 and ev["replicas"]["failed_replicas"] == []
        assert ev["settings_fingerprint"].startswith("sha256:")
        pins = {c["name"]: c for c in ev["choices"]}
        assert pins["base"]["status"] == point["status"] and pins["base"]["index_pin_matches"]


def test_evidence_matches_what_the_cli_resolves(reviewed, capsys):
    review = _review(reviewed)
    code, shown = cli(reviewed, "choice", "show", "base", capsys=capsys)
    assert code == 0
    for obs, resolved in shown["resolved"].items():
        if resolved is None:
            continue
        c = resolved["choice"]
        ev = review.evidence(FitKey(c["scan_run"], c["scan_index_sha256"], c["fit_id"]))
        assert ev["fit_record"] == resolved["fit_record"]
        assert ev["estimate"]["value"] == resolved["row"]["parameters"]["E"]["value"]
        assert ev["observable"] == obs


def test_cli_review_prints_the_same_evidence(reviewed, capsys):
    review = _review(reviewed)
    key = review.fit_key("base-scan", "rot0-forward2-1-8")
    code, out = cli(reviewed, "review", "base-scan", "rot0-forward2-1-8", capsys=capsys)
    assert code == 0
    assert out["key"] == key.to_dict()
    assert out["fit_record"] == review.evidence(key)["fit_record"]
    code, spec = cli(reviewed, "review", "--spectrum", "choices:base", capsys=capsys)
    assert code == 0 and {p["rot_idx"] for p in spec["points"]} == {0, 1}


def test_a_stale_or_inexact_key_is_refused(reviewed):
    review = _review(reviewed)
    key = review.fit_key("base-scan", "rot0-forward2-1-8")
    with pytest.raises(InputIdentityError):
        review.evidence(FitKey(key.scan_run, "sha256:" + "0" * 64, key.fit_id))
    with pytest.raises(SelectionError):
        review.evidence(FitKey(key.scan_run, key.scan_index_sha256, "rot0-forward2-3-4"))


def test_loaders_read_only_the_needed_group_and_cache_by_digest(reviewed):
    review = _review(reviewed)
    key = review.fit_key("base-scan", "rot0-forward2-1-8")
    review.evidence(key)
    records = [k for k in review.cache.keys() if k[0] == "fit-record"]
    params_sha = Project(reviewed).run("base-scan").artifact("fit-parameters")["sha256"]
    assert records == [("fit-record", params_sha, "rot0-forward2-1-8")]
    misses = review.cache.misses
    review.evidence(key)
    assert review.cache.misses == misses          # cached by digest and selector
    ev = review.evidence(key)
    diag = review.diagonal(ev["rotation"]["run_id"], ev["observable"])
    assert ("diagonal", ev["rotation"]["artifact_sha256"], ev["observable"]) in review.cache.keys()
    assert ("rotated-index", ev["rotation"]["artifact_sha256"]) in review.cache.keys()
    other = review.spectrum("choices:base")["points"][1]["observable"]
    misses = review.cache.misses
    review.diagonal(ev["rotation"]["run_id"], other)
    assert review.cache.misses == misses + 1     # a second level reuses the file index
    assert diag["times"] == list(range(10))
    eff = diag["effective_energy"]
    assert eff["convention"]["plot_offset"] == 0.5 and eff["convention"]["T"] == 20
    # The fixture's lowest level has E = 0.3.
    assert abs(np.nanmedian([v for v in eff["value"][:6] if v is not None]) - 0.3) < 0.05
    curve = fit_curve(ev, diag)
    assert len(curve["residuals"]) == len(ev["times"])
    assert all(r is not None and abs(r) < 10 for r in curve["residuals"])
    # The model's effective energy follows the data's over the window (this fixture fit puts
    # E on its lower bound and carries the 0.3 state in B/gap: flagged central-boundary).
    data = dict(zip(eff["times"], eff["value"]))
    assert ev["flags"] == ["central-boundary"]
    assert np.median([abs(m - data[t]) for t, m in zip(curve["effective_times"],
                                                       curve["effective"])]) < 0.02


def test_cache_is_bounded():
    cache = BoundedCache(3)
    for i in range(10):
        cache.get(i, lambda i=i: i * i)
    assert len(cache) == 3 and cache.keys() == [7, 8, 9]


def test_window_snapping_and_categories():
    assert snap_window([0, 1, 2, 3, 5, 8], 7.6, 1.4) == (1, 8)
    assert snap_window([0, 1, 2, 3, 5, 8], 4.0, 4.0) == (3, 3)
    assert [category(s) for s in (None, "complete", "central-only", "replica-failures",
                                  "insufficient-dof")] == \
        ["untested", "complete", "central-only", "failed", "failed"]


def test_scan_grid_states_saved_vs_untested_and_chosen_vs_provisional(reviewed):
    review = _review(reviewed)
    grid = review.scan_grid("base-scan", 0, "forward2")
    assert grid["times"] == list(range(10))
    assert {(c["tmin"], c["tmax"]) for c in grid["cells"]} == {(1, 8), (2, 8), (1, 6), (1, 7)}
    chosen = review.window_state(grid, 1.3, 7.8, choices="base")
    assert (chosen["tmin"], chosen["tmax"], chosen["tested"]) == (1, 8, True)
    assert chosen["choice_state"] == "chosen" and chosen["category"] == "complete"
    other = review.window_state(grid, 2, 8, choices="base")
    assert other["tested"] and other["choice_state"] == "other-window (chosen)"
    untested = review.window_state(grid, 5, 3, choices="base")
    assert (untested["tmin"], untested["tmax"]) == (3, 5)
    assert not untested["tested"] and untested["category"] == "untested"
    assert untested["fit"] is None
    provisional = review.window_state(review.scan_grid("base-scan", 1, "forward2"), 1, 8,
                                      choices="base")
    assert provisional["choice_state"] == "provisional"
    unset = review.window_state(review.scan_grid("base-scan", 2, "forward2"), 1, 8,
                                choices="base")
    assert unset["choice_state"] == "unset"


def test_stability_view_keeps_matches_overlaps_missing_and_failures(reviewed):
    view = _review(reviewed).stability("stab")
    rep, td5, td6 = view["candidates"]
    assert td6["status"] == "failed"
    assert all(m["overlap_squared"] == pytest.approx(1, abs=1e-10) for m in rep["matching"])
    assert {"missing_matches", "missing_reasons", "matching"} <= set(td5)
    assert {f["level"] for f in td5["fits"]} == {0, 1}
    for f in td5["fits"]:
        assert f["baseline_fit"]["scan_run"] == Project(reviewed).run("base-scan").run_id
        assert "ambiguous" in f and "overlap_squared" in f


def test_save_choice_writes_a_new_revision_that_the_cli_resolves(reviewed, capsys):
    review = _review(reviewed)
    base_sha = file_digest(Project(reviewed).paths.choice("base"))
    key = review.fit_key("base-scan", "rot0-forward2-2-8")
    flags = review.evidence(key)["flags"]
    with pytest.raises(SelectionError, match="acknowledge"):
        review.save_choice("rev-unacked", reviewer="t", fit=key, rationale="x", base="base")
    assert not Project(reviewed).paths.choice("rev-unacked").exists()
    out = review.save_choice("rev-loader", reviewer="t", fit=key, status="provisional",
                             rationale="later start", base="base", acknowledge=flags,
                             qualification="tentative" if flags else None)
    assert out["count"] == 3
    code, shown = cli(reviewed, "choice", "show", "rev-loader", capsys=capsys)
    assert code == 0 and shown["review_required"] == {}
    resolved = shown["resolved"][out["observable"]]
    assert resolved["choice"]["fit_id"] == key.fit_id
    assert resolved["choice"]["status"] == "provisional"
    assert resolved["row"] == out["resolved"]["row"]
    assert resolved["fit_record"] == review.evidence(key)["fit_record"]
    with pytest.raises(SpecError, match="already exists"):
        review.save_choice("rev-loader", reviewer="t", fit=key)
    assert file_digest(Project(reviewed).paths.choice("base")) == base_sha


# -- app callbacks (plain functions; no browser) ------------------------------------------

def _need_dash():
    pytest.importorskip("dash")
    pytest.importorskip("plotly")


@pytest.fixture
def callbacks(reviewed):
    _need_dash()
    from fvspec.app import Callbacks

    return Callbacks(_review(reviewed))


def _spectrum(callbacks, root):
    return callbacks.load_spectrum(f"export:{Project(root).run('base-spectrum').run_id}")


def _click(fig, observable):
    """The click Plotly would send for the point of ``observable``."""
    for n, trace in enumerate(fig.data):
        for i, (cd,) in enumerate(trace.customdata or []):
            if json.loads(cd)["observable"] == observable:
                return {"points": [{"curveNumber": n, "pointIndex": i, "x": trace.x[i],
                                    "customdata": [cd]}]}
    raise AssertionError(f"{observable} not plotted")


def test_app_builds_its_layout(reviewed):
    _need_dash()
    from fvspec.app import create_app

    app = create_app(Project(reviewed))
    assert app.layout is not None and app.fvspec_callbacks


def test_click_after_reorder_or_filter_opens_the_same_typed_key(callbacks, reviewed):
    spec = _spectrum(callbacks, reviewed)
    obs = next(p["observable"] for p in spec["points"] if p["rot_idx"] == 1)
    keys = set()
    for order, statuses in (("energy", None), ("rot", None), ("rot", ["provisional"]),
                            ("energy", ["chosen", "provisional"])):
        fig = callbacks.spectrum_figure(spec, order, statuses)
        sel = callbacks.select("spectrum", _click(fig, obs), None, spec, None, None)
        keys.add(json.dumps([sel["point"], sel["fit"]], sort_keys=True))
        assert sel["point"]["observable"] == obs
    assert len(keys) == 1
    fig = callbacks.spectrum_figure(spec, "rot", ["chosen"])
    with pytest.raises(AssertionError):
        _click(fig, obs)                         # filtered out: not clickable at all


def test_a_late_detail_never_replaces_the_current_selection(callbacks, reviewed):
    from fvspec.app import Stale

    spec = _spectrum(callbacks, reviewed)
    fig = callbacks.spectrum_figure(spec)
    a, b = (p["observable"] for p in sorted(spec["points"], key=lambda p: p["rot_idx"]))
    first = callbacks.select("spectrum", _click(fig, a), None, spec, None, None)
    second = callbacks.select("spectrum", _click(fig, b), None, spec, None, first)
    assert second["seq"] == first["seq"] + 1 and second["token"] != first["token"]
    late = callbacks.load_detail(first)          # the request for `a` returns after `b` began
    current = callbacks.load_detail(second)
    with pytest.raises(Stale):
        callbacks.render_detail(late, second)
    with pytest.raises(Stale):
        callbacks.load_grid(late, second)
    eff, res, info = callbacks.render_detail(current, second)
    assert info["observable"] == b and info["fit"] == second["fit"]
    # A clicked-again point gets a new token: its own older response is stale too.
    again = callbacks.select("spectrum", _click(fig, b), None, spec, None, second)
    with pytest.raises(Stale):
        callbacks.render_detail(current, again)


def test_two_tabs_inspect_different_fits_independently(callbacks, reviewed):
    spec = _spectrum(callbacks, reviewed)
    fig = callbacks.spectrum_figure(spec)
    a, b = (p["observable"] for p in sorted(spec["points"], key=lambda p: p["rot_idx"]))
    tab1 = callbacks.select("spectrum", _click(fig, a), None, spec, None, None)
    tab2 = callbacks.select("spectrum", _click(fig, b), None, spec, None, None)
    assert tab1["token"] != tab2["token"]
    d2 = callbacks.load_detail(tab2)             # interleaved server work
    d1 = callbacks.load_detail(tab1)
    assert callbacks.render_detail(d1, tab1)[2]["observable"] == a
    assert callbacks.render_detail(d2, tab2)[2]["observable"] == b
    g1, g2 = callbacks.load_grid(d1, tab1), callbacks.load_grid(d2, tab2)
    assert (g1["level"], g2["level"]) == (0, 1)
    w1 = callbacks.update_window("slider", [2, 8], None, None, None, g1)
    w2 = callbacks.update_window("inputs", None, 1, 6, None, g2)
    assert (w1["tmin"], w1["tmax"], w2["tmin"], w2["tmax"]) == (2, 8, 1, 6)
    assert callbacks.window_view(w1, g1, "base")[1]["fit"]["fit_id"] == "rot0-forward2-2-8"
    assert callbacks.window_view(w2, g2, "base")[1]["fit"]["fit_id"] == "rot1-forward2-1-6"
    # Server state holds only digest-keyed summaries, no tab selection.
    tokens = {tab1["token"], tab2["token"]}
    assert not any(t in json.dumps(k, default=str) for k in callbacks.review.cache.keys()
                   for t in tokens)
    assert not hasattr(callbacks, "selection")


def test_window_controls_snap_to_time_coordinates_and_grid_click_selects(callbacks, reviewed):
    spec = _spectrum(callbacks, reviewed)
    fig = callbacks.spectrum_figure(spec)
    obs = next(p["observable"] for p in spec["points"] if p["rot_idx"] == 0)
    sel = callbacks.select("spectrum", _click(fig, obs), None, spec, None, None)
    grid = callbacks.load_grid(callbacks.load_detail(sel), sel)
    lo, hi, marks, value = callbacks.slider(grid)
    assert (lo, hi, sorted(marks), value) == (0, 9, list(range(10)), [1, 8])
    w = callbacks.update_window("slider", [1.4, 6.6], None, None, None, grid)
    assert (w["tmin"], w["tmax"]) == (1, 7)
    gfig, state, flags = callbacks.window_view(w, grid, "base")
    assert state["tested"] and state["choice_state"] == "other-window (chosen)"
    # Click a tested cell: both endpoints move and the selection opens that exact record.
    cell = next(t for t in gfig.data if t.name == "complete")
    i = list(zip(cell.x, cell.y)).index((2, 8))
    click = {"points": [{"x": 2, "y": 8, "customdata": list(cell.customdata[i])}]}
    w2 = callbacks.update_window("grid", None, None, None, click, grid)
    assert (w2["tmin"], w2["tmax"]) == (2, 8)
    sel2 = callbacks.select("grid", None, click, spec, None, sel)
    assert sel2["fit"] == {**sel["fit"], "fit_id": "rot0-forward2-2-8"}
    # An untested cell sets the window but opens no record.
    untested = next(t for t in gfig.data if t.name == "untested")
    j = list(zip(untested.x, untested.y)).index((3, 5))
    uclick = {"points": [{"x": 3, "y": 5, "customdata": list(untested.customdata[j])}]}
    w3 = callbacks.update_window("grid", None, None, None, uclick, grid)
    assert (w3["tmin"], w3["tmax"]) == (3, 5)
    assert not callbacks.window_view(w3, grid, "base")[1]["tested"]


def test_app_save_round_trips_through_the_cli(callbacks, reviewed, capsys):
    root = reviewed
    spec = _spectrum(callbacks, root)
    fig = callbacks.spectrum_figure(spec)
    obs = next(p["observable"] for p in spec["points"] if p["rot_idx"] == 1)
    sel = callbacks.select("spectrum", _click(fig, obs), None, spec, None, None)
    grid = callbacks.load_grid(callbacks.load_detail(sel), sel)
    window = callbacks.update_window("inputs", None, 1, 7, None, grid)
    _, _, flags = callbacks.window_view(window, grid, "base")
    out = callbacks.save("app-rev", "t", "chosen", "endpoint 7 agrees",
                         "reviewed" if flags else None, flags, "base", window, grid)
    assert out["ok"], out
    code, shown = cli(root, "choice", "show", "app-rev", capsys=capsys)
    assert code == 0
    resolved = shown["resolved"][obs]
    state = callbacks.review.window_state(grid, 1, 7)
    ev = callbacks.review.evidence(state["fit"])
    assert resolved["choice"]["fit_id"] == "rot1-forward2-1-7" == ev["key"]["fit_id"]
    assert resolved["choice"]["scan_index_sha256"] == ev["key"]["scan_index_sha256"]
    assert resolved["fit_record"] == ev["fit_record"]
    assert resolved["row"]["parameters"]["E"] == ev["parameters"]["E"]
    assert shown["resolved"][next(p["observable"] for p in spec["points"]
                                  if p["rot_idx"] == 0)]["choice"]["fit_id"] == \
        "rot0-forward2-1-8"                      # carried from the base file
    # Never overwrite; untested windows cannot be saved.
    before = file_digest(Project(root).paths.choice("app-rev"))
    again = callbacks.save("app-rev", "t", "chosen", "x", None, [], "base", window, grid)
    assert not again["ok"] and "already exists" in again["message"]
    assert file_digest(Project(root).paths.choice("app-rev")) == before
    w = callbacks.update_window("inputs", None, 3, 5, None, grid)
    assert "untested" in callbacks.save("app-x", "t", "chosen", "x", None, [], None, w,
                                        grid)["message"]
    assert not Project(root).paths.choice("app-x").exists()


def test_app_save_of_a_flagged_fit_needs_acknowledgement_and_qualification(callbacks, reviewed,
                                                                           capsys):
    review = callbacks.review
    grid = review.scan_grid("flag", 0, "forward2")
    grid["for"], grid["selected_window"] = "1:x", [1, 8]
    window = callbacks.update_window(None, None, None, None, None, grid)
    _, state, flags = callbacks.window_view(window, grid, None)
    assert flags == ["central-boundary"] and state["cell"]["flags"] == flags
    refused = callbacks.save("flag-a", "t", "chosen", "r", None, [], None, window, grid)
    assert not refused["ok"] and "acknowledge" in refused["message"]
    blank = callbacks.save("flag-b", "t", "chosen", "r", "  ", flags, None, window, grid)
    assert not blank["ok"] and "qualification" in blank["message"]
    ok = callbacks.save("flag-c", "t", "provisional", "r", "boundary reviewed", flags, None,
                        window, grid)
    assert ok["ok"], ok
    code, shown = cli(reviewed, "choice", "show", "flag-c", capsys=capsys)
    assert code == 0
    (resolved,) = shown["resolved"].values()
    assert resolved["choice"]["acknowledged"] == flags
    assert resolved["choice"]["status"] == "provisional"
    for name in ("flag-a", "flag-b"):
        assert not Project(reviewed).paths.choice(name).exists()


def test_app_records_an_unset_level(callbacks, reviewed, capsys):
    grid = callbacks.review.scan_grid("base-scan", 2, "forward2")
    grid["for"], grid["selected_window"] = "1:x", [1, 8]
    window = callbacks.update_window(None, None, None, None, None, grid)
    out = callbacks.save("app-unset", "t", "unset", "not resolved here", None, [], "base",
                         window, grid)
    assert out["ok"], out
    code, shown = cli(reviewed, "choice", "show", "app-unset", capsys=capsys)
    assert code == 0 and shown["resolved"][out["observable"]] is None


def test_stability_tab_shows_failed_candidates_and_missing_counterparts(callbacks):
    fig, rows, view = callbacks.stability(callbacks.compare_options()[0]["value"])
    assert any("FAILED" in (r.get("note") or "") for r in rows)
    assert {r["level"] for r in rows if r["level"] is not None} == {0, 1}
    assert any("FAILED" in t for t in fig.layout.xaxis.ticktext)
    assert all("overlap_squared" in r for r in rows if r["level"] is not None)


def test_missing_diagonal_leaves_other_panels_usable(callbacks, reviewed, monkeypatch):
    spec = _spectrum(callbacks, reviewed)
    fig = callbacks.spectrum_figure(spec)
    sel = callbacks.select("spectrum", _click(fig, spec["points"][0]["observable"]), None, spec,
                           None, None)

    def broken(*a, **k):
        raise FileNotFoundError("rotated diagonal unavailable")
    monkeypatch.setattr(callbacks.review, "diagonal", broken)
    detail = callbacks.load_detail(sel)
    assert "diagonal_error" in detail and detail["evidence"]["status"] == "complete"
    eff, res, info = callbacks.render_detail(detail, sel)
    assert info["status"] == "complete" and "unavailable" in str(info["effective_energy"])
    assert callbacks.load_grid(detail, sel)["cells"]


def test_serve_refuses_a_public_address(reviewed):
    _need_dash()
    from fvspec.app import serve

    with pytest.raises(FvspecError, match="loopback"):
        serve(Project(reviewed), host="0.0.0.0")


def test_dash_server_serves_layout_and_runs_callbacks_over_http(reviewed):
    """The registered callbacks answer real Dash requests (Flask test client, no browser)."""
    _need_dash()
    from fvspec.app import create_app

    app = create_app(Project(reviewed))
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200 and "spectrum-graph" in layout.get_data(as_text=True)
    deps = client.get("/_dash-dependencies").get_json()
    assert len(deps) == 12
    ensembles = app.fvspec_callbacks.ensemble_options()
    resp = client.post("/_dash-update-component", json={
        "output": "..baseline.options...overlay.options..",
        "outputs": [{"id": "baseline", "property": "options"},
                    {"id": "overlay", "property": "options"}],
        "inputs": [{"id": "ensemble", "property": "value", "value": ensembles[0]["value"]}],
        "changedPropIds": ["ensemble.value"], "state": []})
    assert resp.status_code == 200, resp.get_data(as_text=True)
    options = resp.get_json()["response"]["baseline"]["options"]
    source = next(o["value"] for o in options if o["value"].startswith("export:"))
    resp = client.post("/_dash-update-component", json={
        "output": "..spectrum.data...choices.value..",
        "outputs": [{"id": "spectrum", "property": "data"},
                    {"id": "choices", "property": "value"}],
        "inputs": [{"id": "baseline", "property": "value", "value": source}],
        "changedPropIds": ["baseline.value"], "state": []})
    assert resp.status_code == 200, resp.get_data(as_text=True)
    body = resp.get_json()["response"]
    assert body["choices"]["value"] == "base"
    assert {p["rot_idx"] for p in body["spectrum"]["data"]["points"]} == {0, 1}
