"""The fvspec review app (optional ``app`` extra: Dash and Plotly).

A browser view of published results; it never computes fits. Every callback
is a method of :class:`Callbacks` that takes and returns plain JSON-able
values, so tests call them directly without a browser. All selections live in
per-tab ``dcc.Store(storage_type="memory")`` components; the server keeps only
:class:`fvspec.review.Review`'s bounded cache, keyed by artifact digests.

Stale responses: each selection carries a tab-local token (a sequence number
and the fit ID). Loaded details are tagged with the token they were computed
for, and every consumer drops a detail whose token is not the tab's current
selection, so a late response never replaces a newer one.

Run it with ``fvspec review --serve`` (binds to 127.0.0.1 only).
"""

from __future__ import annotations

import json
from typing import Any

from .errors import FvspecError, SelectionError
from .review import FitKey, Review, category

STATUS_STYLE = {"chosen": ("#1f6feb", "circle"), "provisional": ("#d29922", "circle-open")}
CATEGORY_STYLE = {"complete": ("#1a7f37", "square"), "central-only": ("#9a6700", "diamond"),
                  "failed": ("#cf222e", "x"), "untested": ("#d0d7de", "circle-open")}
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Stale(Exception):
    """A response for a selection the tab has since replaced (maps to PreventUpdate)."""


def _key_json(key: dict[str, Any]) -> str:
    return json.dumps(key, sort_keys=True)


def is_fresh(detail: dict[str, Any] | None, selection: dict[str, Any] | None) -> bool:
    """True when ``detail`` was computed for the tab's current selection."""
    return bool(detail and selection and detail.get("for") == selection.get("token"))


def _require_fresh(detail, selection) -> None:
    if not is_fresh(detail, selection):
        raise Stale(f"detail for {None if not detail else detail.get('for')!r}, selection is "
                    f"{None if not selection else selection.get('token')!r}")


class Callbacks:
    """The app's behavior as plain functions over one :class:`Review`."""

    def __init__(self, review: Review):
        self.review = review

    # -- selectors -------------------------------------------------------------------

    def ensemble_options(self) -> list[dict[str, str]]:
        seen: dict[str, str] = {}
        for s in self.review.sources():
            if s["ensemble"] is None:
                continue
            value = f"{s['ensemble']}|{s['channel']}"
            seen.setdefault(value, f"{s['ensemble']} · {s['channel']}")
        return [{"label": label, "value": value} for value, label in seen.items()]

    def source_options(self, ensemble_channel: str | None) -> list[dict[str, str]]:
        out = []
        for s in self.review.sources():
            if ensemble_channel and f"{s['ensemble']}|{s['channel']}" != ensemble_channel:
                continue
            out.append({"label": f"{s['kind']}: {s['label']}", "value": s["source"]})
        return out

    def load_spectrum(self, source: str | None) -> dict[str, Any] | None:
        return None if not source else self.review.spectrum(source)

    def choices_default(self, spectrum: dict[str, Any] | None) -> str | None:
        """The choices file behind a spectrum (state display and save base)."""
        if not spectrum:
            return None
        src = spectrum["source"]
        return src["name"] if src["kind"] == "choices" else src["choices"]["name"]

    # -- spectrum ------------------------------------------------------------------------

    def spectrum_figure(self, spectrum: dict[str, Any] | None, order: str = "energy",
                        statuses: list[str] | None = None,
                        comparison: dict[str, Any] | None = None):
        """Baseline (and optional comparison) spectrum; customdata carries each point's key."""
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.update_layout(margin=dict(l=50, r=10, t=30, b=40), height=360,
                          yaxis_title="E (lattice units)", clickmode="event")
        if not spectrum:
            return fig
        statuses = list(STATUS_STYLE) if statuses is None else statuses
        rots = (spectrum["display_order"] if order == "energy"
                else sorted(p["rot_idx"] for p in spectrum["points"]))
        rots = [r for r in rots if any(p["rot_idx"] == r and p["status"] in statuses
                                       for p in spectrum["points"])]
        position = {r: i for i, r in enumerate(rots)}
        for name, spec in (("baseline", spectrum), ("comparison", comparison)):
            if not spec:
                continue
            shift = 0.0 if name == "baseline" else 0.25
            for status, (color, symbol) in STATUS_STYLE.items():
                pts = [p for p in spec["points"] if p["status"] == status
                       and p["status"] in statuses and p["rot_idx"] in position]
                if not pts:
                    continue
                fig.add_trace(go.Scatter(
                    x=[position[p["rot_idx"]] + shift for p in pts],
                    y=[p["estimate"]["value"] for p in pts],
                    error_y=dict(array=[p["estimate"]["error"] or 0 for p in pts]),
                    mode="markers", name=f"{name} {status}",
                    marker=dict(color=color if name == "baseline" else "#8250df", symbol=symbol,
                                size=10),
                    customdata=[[_key_json(p["key"])] for p in pts],
                    hovertext=[f"ROT {p['rot_idx']} {p['fit']['fit_id']}<br>{p['status']}"
                               + (f" · {p['qualification']}" if p.get("qualification") else "")
                               for p in pts], hoverinfo="text+y"))
        fig.update_xaxes(tickvals=list(position.values()),
                         ticktext=[f"ROT {r}" for r in position])
        return fig

    def _point(self, spectra: list[dict[str, Any] | None], key: dict[str, Any]):
        for spec in spectra:
            if spec:
                hits = [p for p in spec["points"] if p["key"] == key]
                if hits:
                    return hits[0]
        return None

    def select(self, trigger: str | None, spectrum_click, grid_click, spectrum, comparison,
               selection: dict[str, Any] | None) -> dict[str, Any]:
        """A new tab-local selection from a spectrum click or a tested grid cell."""
        seq = (selection or {}).get("seq", 0) + 1
        if trigger == "grid" and grid_click:
            fit = json.loads(_customdata(grid_click))
            if fit is None:
                raise Stale("untested cell")
            return {"seq": seq, "token": f"{seq}:{fit['fit_id']}", "fit": fit,
                    "point": (selection or {}).get("point"), "origin": "grid"}
        if spectrum_click:
            key = json.loads(_customdata(spectrum_click))
            point = self._point([spectrum, comparison], key)
            if point is None:
                raise Stale(f"clicked point {key} is not in the loaded spectra")
            return {"seq": seq, "token": f"{seq}:{point['fit']['fit_id']}", "fit": point["fit"],
                    "point": point["key"], "origin": "spectrum"}
        raise Stale("no click")

    # -- evidence ------------------------------------------------------------------------

    def load_detail(self, selection: dict[str, Any] | None) -> dict[str, Any]:
        """Evidence for the selected fit, tagged with the selection token."""
        from .review import fit_curve

        if not selection:
            raise Stale("nothing selected")
        out: dict[str, Any] = {"for": selection["token"], "fit": selection["fit"]}
        try:
            evidence = self.review.evidence(selection["fit"])
        except FvspecError as exc:
            out["error"] = str(exc)
            return out
        out["evidence"] = evidence
        try:
            diagonal = self.review.diagonal(evidence["rotation"]["run_id"],
                                            evidence["observable"])
            out["diagonal"] = diagonal
            out["curve"] = fit_curve(evidence, diagonal)
        except Exception as exc:  # noqa: BLE001 - the other panels stay usable
            out["diagonal_error"] = f"{type(exc).__name__}: {exc}"
        return out

    def render_detail(self, detail, selection):
        """(effective-energy figure, residual figure, summary) for the current selection only."""
        _require_fresh(detail, selection)
        return (effective_figure(detail), residual_figure(detail), summary(detail))

    # -- window choice -------------------------------------------------------------------

    def load_grid(self, detail, selection, model: str | None = None) -> dict[str, Any]:
        _require_fresh(detail, selection)
        ev = detail.get("evidence")
        if not ev:
            raise Stale("no evidence")
        grid = self.review.scan_grid(ev["scan"]["run_id"], ev["level"], model or ev["model"])
        grid["for"] = detail["for"]
        grid["selected_window"] = [ev["tmin"], ev["tmax"]]
        return grid

    @staticmethod
    def slider(grid: dict[str, Any] | None):
        """(min, max, marks, value) of the two-handle control, on actual time coordinates."""
        if not grid:
            return 0, 1, {}, [0, 1]
        times = grid["times"]
        return (times[0], times[-1], {t: str(t) for t in times}, list(grid["selected_window"]))

    def update_window(self, trigger: str | None, slider_value, tmin_value, tmax_value,
                      grid_click, grid) -> dict[str, Any]:
        """Snap the candidate window from whichever control moved."""
        from .review import snap_window

        if not grid:
            raise Stale("no grid")
        if trigger == "grid" and grid_click:
            fit = json.loads(_customdata(grid_click))
            cell = (next(c for c in grid["cells"] if c["fit_id"] == fit["fit_id"]) if fit
                    else None)
            point = grid_click["points"][0]
            a, b = (cell["tmin"], cell["tmax"]) if cell else (point["x"], point["y"])
        elif trigger == "inputs" and tmin_value is not None and tmax_value is not None:
            a, b = tmin_value, tmax_value
        elif trigger == "slider" and slider_value:
            a, b = slider_value
        else:
            a, b = grid["selected_window"]
        tmin, tmax = snap_window(grid["times"], float(a), float(b))
        return {"tmin": tmin, "tmax": tmax, "for": grid["for"]}

    def window_view(self, window, grid, choices: str | None):
        """(grid figure, state, flags to acknowledge) of the candidate window."""
        if not grid or not window or window.get("for") != grid.get("for"):
            raise Stale("window is for another selection")
        state = self.review.window_state(grid, window["tmin"], window["tmax"], choices=choices)
        return grid_figure(grid, state), state, (state["cell"] or {}).get("flags", [])

    def save(self, name, reviewer, status, rationale, qualification, acknowledge, base,
             window, grid) -> dict[str, Any]:
        """Save the candidate (or an unset level) as a NEW choices file; report the outcome."""
        if not grid or not window or window.get("for") != grid.get("for"):
            return {"ok": False, "message": "no current window to save"}
        try:
            if status == "unset":
                out = self.review.save_choice(name, reviewer=reviewer, unset_level=grid["level"],
                                              scan_run=grid["scan_run"], rationale=rationale,
                                              base=base or None)
            else:
                state = self.review.window_state(grid, window["tmin"], window["tmax"])
                if not state["tested"]:
                    return {"ok": False, "message": f"window [{state['tmin']},{state['tmax']}] "
                                                    f"is untested: run the fit first"}
                out = self.review.save_choice(name, reviewer=reviewer, fit=state["fit"],
                                              status=status, rationale=rationale,
                                              qualification=qualification,
                                              acknowledge=list(acknowledge or []),
                                              base=base or None)
        except FvspecError as exc:
            return {"ok": False, "message": str(exc)}
        return {"ok": True, "message": f"wrote {out['written']} ({out['count']} choices); "
                                       f"`fvspec choice show {name}` resolves it", **out}

    # -- stability -----------------------------------------------------------------------

    def compare_options(self) -> list[dict[str, str]]:
        return [{"label": r["label"] or r["run_id"], "value": r["run_id"]}
                for r in self.review.compare_runs()]

    def stability(self, compare_run: str | None):
        if not compare_run:
            raise Stale("no comparison")
        view = self.review.stability(compare_run)
        return stability_figure(view), stability_rows(view), view


# -- figures and summaries (pure) ---------------------------------------------------------


def _customdata(click) -> str:
    value = click["points"][0]["customdata"]
    return value[0] if isinstance(value, list) else value


def effective_figure(detail: dict[str, Any]):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(margin=dict(l=50, r=10, t=30, b=40), height=320,
                      xaxis_title="t", yaxis_title="E_eff")
    ev, diag = detail.get("evidence"), detail.get("diagonal")
    if not ev:
        fig.update_layout(title=detail.get("error", "no evidence"))
        return fig
    fig.add_vrect(x0=ev["tmin"], x1=ev["tmax"], fillcolor="#1f6feb", opacity=0.08, line_width=0)
    if diag:
        eff = diag["effective_energy"]
        off = eff["convention"]["plot_offset"]
        ok = [i for i, t in enumerate(eff["times"]) if t not in eff["failed_times"]
              and eff["value"][i] is not None]
        fig.add_trace(go.Scatter(x=[eff["times"][i] + off for i in ok],
                                 y=[eff["value"][i] for i in ok],
                                 error_y=dict(array=[eff["error"][i] or 0 for i in ok]),
                                 mode="markers", name="E_eff (data)",
                                 marker=dict(color="#24292f", size=6)))
        if eff["failed_times"]:
            fig.add_trace(go.Scatter(x=[t + off for t in eff["failed_times"]],
                                     y=[min((eff["value"][i] for i in ok), default=0)]
                                     * len(eff["failed_times"]),
                                     mode="markers", name="masked (sample failures)",
                                     marker=dict(symbol="x", color="#cf222e")))
        curve = detail.get("curve")
        if curve:
            fig.add_trace(go.Scatter(x=[t + off for t in curve["effective_times"]],
                                     y=curve["effective"], mode="lines", name="fit model",
                                     line=dict(color="#1f6feb")))
    est = ev["estimate"]
    if est["value"] is not None:
        err = est["error"] or 0
        fig.add_trace(go.Scatter(x=[ev["tmin"], ev["tmax"], ev["tmax"], ev["tmin"]],
                                 y=[est["value"] - err] * 2 + [est["value"] + err] * 2,
                                 fill="toself", mode="lines", line=dict(width=0),
                                 fillcolor="rgba(31,111,235,0.25)", name="E ± error"))
    fig.update_layout(title=f"{ev['observable']} · {ev['key']['fit_id']}")
    if diag and ev["estimate"]["value"] is not None:
        e = ev["estimate"]["value"]
        fig.update_yaxes(range=[e - 0.4 * abs(e) - 0.05, e + 0.4 * abs(e) + 0.05])
    return fig


def residual_figure(detail: dict[str, Any]):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(margin=dict(l=50, r=10, t=30, b=40), height=220,
                      xaxis_title="t", yaxis_title="(C - model)/σ")
    curve = detail.get("curve")
    if curve:
        fig.add_trace(go.Bar(x=curve["times"], y=curve["residuals"], name="residual",
                             marker_color="#57606a"))
        fig.add_hline(y=0, line_color="#24292f", line_width=1)
    else:
        fig.update_layout(title=detail.get("diagonal_error") or "no fit curve for this row")
    return fig


def summary(detail: dict[str, Any]) -> dict[str, Any]:
    """The evidence fields the panel shows, in a stable order."""
    if "error" in detail:
        return {"error": detail["error"], "fit": detail["fit"]}
    ev = detail["evidence"]
    central = ev.get("central") or {}
    reps = ev.get("replicas") or {}
    return {
        "fit": ev["key"], "observable": ev["observable"], "level (ROT)": ev["level"],
        "model": ev["model"], "window": [ev["tmin"], ev["tmax"]], "times": ev["times"],
        "status": ev["status"], "reason": ev.get("reason"),
        "E": ev["estimate"], "chi2/dof": central.get("chi2_per_dof"), "Q": central.get("Q"),
        "replicas": None if not reps else {"n": reps.get("replicas"),
                                           "failed": reps.get("failed_replicas"),
                                           "error_available": reps.get("error_available")},
        "flags": ev["flags"], "competing_seeds": central.get("competing_seeds"),
        "boundary_hits": central.get("boundary_hits"),
        "reused_from": ev.get("reused_from"), "reuse_check": ev.get("reuse_check"),
        "rotation": {k: ev["rotation"][k] for k in ("run_id", "artifact_sha256", "pivot_id")},
        "settings_fingerprint": ev["settings_fingerprint"],
        "covariance": ev.get("covariance"), "hdf5": ev.get("hdf5"),
        "fit_record": ev.get("fit_record"), "pinned_by": ev["choices"],
        "effective_energy": (detail.get("diagonal") or {}).get("effective_energy", {}).get(
            "convention") or detail.get("diagonal_error"),
    }


def grid_figure(grid: dict[str, Any], state: dict[str, Any] | None = None):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(margin=dict(l=50, r=10, t=30, b=40), height=360, xaxis_title="t_min",
                      yaxis_title="t_max", clickmode="event",
                      title=f"ROT {grid['level']} {grid['model']} windows")
    tested = {(c["tmin"], c["tmax"]): c for c in grid["cells"]}
    if tested:
        lo = min(a for a, _ in tested)
        hi = max(b for _, b in tested)
        untested = [(a, b) for a in grid["times"] for b in grid["times"]
                    if lo <= a < b <= hi and (a, b) not in tested]
        if untested:
            color, symbol = CATEGORY_STYLE["untested"]
            fig.add_trace(go.Scatter(x=[a for a, _ in untested], y=[b for _, b in untested],
                                     mode="markers", name="untested",
                                     marker=dict(color=color, symbol=symbol, size=6),
                                     customdata=[["null"]] * len(untested), hoverinfo="x+y"))
    for cat, (color, symbol) in CATEGORY_STYLE.items():
        cells = [c for c in grid["cells"] if c["category"] == cat]
        if not cells:
            continue
        fig.add_trace(go.Scatter(
            x=[c["tmin"] for c in cells], y=[c["tmax"] for c in cells], mode="markers",
            name=cat, marker=dict(color=color, symbol=symbol, size=11,
                                  line=dict(width=[2 if c["flags"] else 0 for c in cells],
                                            color="#8250df")),
            customdata=[[json.dumps(FitKey(grid["scan_run"], grid["scan_index_sha256"],
                                           c["fit_id"]).to_dict(), sort_keys=True)]
                        for c in cells],
            hovertext=[f"{c['fit_id']} {c['status']}<br>E={c['E']}"
                       + (f" ± {c['E_error']:.3g}" if c["E_error"] else "")
                       + (f"<br>Q={c['Q']:.3g}" if c["Q"] is not None else "")
                       + (f"<br>flags {c['flags']}" if c["flags"] else "")
                       + (" · reused" if c["reused"] else "") for c in cells],
            hoverinfo="text"))
    if state:
        fig.add_trace(go.Scatter(x=[state["tmin"]], y=[state["tmax"]], mode="markers",
                                 name=f"candidate ({state['category']})",
                                 marker=dict(symbol="star", size=18, color="#0969da",
                                             line=dict(width=1, color="#ffffff")),
                                 customdata=[[json.dumps(state["fit"], sort_keys=True)
                                              if state["fit"] else "null"]], hoverinfo="x+y"))
    return fig


def stability_rows(view: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for c in view["candidates"]:
        head = {"candidate": f"({c['td']},{c['t0']},{c['tN']})", "rotation": c["rotation_run"],
                "role": c.get("role"), "rank": c.get("rank"),
                "missing": c.get("missing_matches")}
        if c["status"] == "failed":
            rows.append({**head, "level": None, "note": f"FAILED: alarm {c.get('alarm')}, cut "
                                                         f"unchanged {c.get('cut_unchanged')}"})
            continue
        for f in c["fits"]:
            eb, ec = f["E_baseline"] or {}, f["E_candidate"] or {}
            rows.append({**head, "level": f["level"], "status": f["status"],
                         "candidate_level": f["candidate_level"],
                         "overlap_squared": f["overlap_squared"], "ambiguous": f["ambiguous"],
                         "window": f["window"], "E_baseline": eb.get("value"),
                         "E_candidate": ec.get("value"), "z": f["z"],
                         "flags": ", ".join(f["flags"])})
    return rows


def stability_figure(view: dict[str, Any]):
    """Baseline and each candidate spectrum side by side, matched levels joined."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(margin=dict(l=50, r=10, t=30, b=60), height=420, yaxis_title="E",
                      title=f"stability {view['run_id']}")
    labels = ["baseline"]
    for i, c in enumerate(view["candidates"], start=1):
        labels.append(f"({c['td']},{c['t0']},{c['tN']})" + (" FAILED" if c["status"] == "failed"
                                                           else ""))
        if c["status"] == "failed":
            continue
        for f in c["fits"]:
            eb, ec = f["E_baseline"] or {}, f["E_candidate"] or {}
            if eb.get("value") is None:
                continue
            amb = bool(f["ambiguous"])
            if ec.get("value") is not None:
                fig.add_trace(go.Scatter(
                    x=[0, i], y=[eb["value"], ec["value"]], mode="lines+markers",
                    line=dict(color="#cf222e" if amb else "#8c959f", dash="dash" if amb else "solid",
                              width=1), marker=dict(size=7), showlegend=False,
                    hovertext=f"ROT {f['level']} → {f['candidate_level']} ovl² "
                              f"{f['overlap_squared']} z {f['z']} {f['flags']}",
                    hoverinfo="text"))
            else:
                fig.add_trace(go.Scatter(x=[i], y=[eb["value"]], mode="markers",
                                         marker=dict(symbol="x-open", color="#cf222e", size=9),
                                         showlegend=False,
                                         hovertext=f"ROT {f['level']}: no candidate fit "
                                                   f"(missing counterpart)", hoverinfo="text"))
    fig.update_xaxes(tickvals=list(range(len(labels))), ticktext=labels)
    return fig


# -- Dash wiring ---------------------------------------------------------------------------


def create_app(project, *, review: Review | None = None):
    """The Dash app over ``project`` (a :class:`~fvspec.project.Project`)."""
    import dash
    from dash import Input, Output, State, dcc, html
    from dash.exceptions import PreventUpdate

    review = review or Review(project)
    cb = Callbacks(review)
    app = dash.Dash(__name__, title=f"fvspec review · {project.name}")

    def guarded(fn):
        def wrapper(*args):
            try:
                return fn(*args)
            except Stale:
                raise PreventUpdate from None
        return wrapper

    def store(id_):
        return dcc.Store(id=id_, storage_type="memory")

    label = {"style": {"fontWeight": 600, "marginRight": "6px"}}
    app.layout = html.Div(style={"fontFamily": "system-ui, sans-serif", "margin": "12px"}, children=[
        *(store(i) for i in ("selection", "spectrum", "comparison", "detail", "grid", "window")),
        html.H3(f"fvspec review · {project.name}"),
        html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}, children=[
            html.Div([html.Span("Ensemble / channel", **label),
                      dcc.Dropdown(id="ensemble", options=cb.ensemble_options(),
                                   style={"width": "360px"})]),
            html.Div([html.Span("Baseline", **label),
                      dcc.Dropdown(id="baseline", style={"width": "320px"})]),
            html.Div([html.Span("Compare with", **label),
                      dcc.Dropdown(id="overlay", style={"width": "320px"})]),
            html.Div([html.Span("Order", **label),
                      dcc.RadioItems(id="order", value="energy", inline=True,
                                     options=[{"label": "energy", "value": "energy"},
                                              {"label": "ROT", "value": "rot"}])]),
            html.Div([html.Span("Show", **label),
                      dcc.Checklist(id="statuses", value=list(STATUS_STYLE), inline=True,
                                    options=list(STATUS_STYLE))]),
        ]),
        dcc.Graph(id="spectrum-graph"),
        html.Div(id="unselected", style={"color": "#57606a", "fontSize": "13px"}),
        dcc.Tabs([
            dcc.Tab(label="Fit evidence", children=[
                html.Div(style={"display": "flex", "gap": "8px"}, children=[
                    html.Div([dcc.Graph(id="eff-graph"), dcc.Graph(id="res-graph")],
                             style={"flex": "3"}),
                    html.Pre(id="evidence", style={"flex": "2", "fontSize": "11px",
                                                   "maxHeight": "560px", "overflow": "auto",
                                                   "background": "#f6f8fa", "padding": "6px"}),
                ])]),
            dcc.Tab(label="Choose t_min and t_max", children=[
                html.Div(style={"display": "flex", "gap": "12px", "alignItems": "center"},
                         children=[html.Span("Model", **label),
                                   dcc.Dropdown(id="model", style={"width": "200px"}),
                                   html.Span("t_min", **label),
                                   dcc.Input(id="tmin", type="number", debounce=True,
                                             style={"width": "70px"}),
                                   html.Span("t_max", **label),
                                   dcc.Input(id="tmax", type="number", debounce=True,
                                             style={"width": "70px"}),
                                   html.Span("Choices", **label),
                                   dcc.Dropdown(id="choices", options=review.choice_names(),
                                                style={"width": "220px"})]),
                dcc.RangeSlider(id="window-slider", min=0, max=1, step=None, value=[0, 1],
                                allowCross=False),
                html.Div(style={"display": "flex", "gap": "8px"}, children=[
                    dcc.Graph(id="grid-graph", style={"flex": "3"}),
                    html.Pre(id="window-state", style={"flex": "2", "fontSize": "11px",
                                                       "background": "#f6f8fa"})]),
                html.Div(style={"display": "grid", "gridTemplateColumns": "160px 1fr",
                                "gap": "4px", "maxWidth": "760px"}, children=[
                    html.Span("New choices name"), dcc.Input(id="save-name", type="text"),
                    html.Span("Reviewer"), dcc.Input(id="save-reviewer", type="text"),
                    html.Span("Status"), dcc.RadioItems(id="save-status", value="provisional",
                                                        inline=True,
                                                        options=["chosen", "provisional",
                                                                 "unset"]),
                    html.Span("Rationale"), dcc.Textarea(id="save-rationale"),
                    html.Span("Qualification"), dcc.Input(id="save-qualification", type="text"),
                    html.Span("Acknowledge"), dcc.Checklist(id="save-ack", options=[], value=[]),
                    html.Span(""), html.Button("Save choice (new file)", id="save-button"),
                ]),
                html.Pre(id="save-result", style={"fontSize": "12px"}),
            ]),
            dcc.Tab(label="Vary the GEVP and compare spectra", children=[
                dcc.Dropdown(id="compare-run", options=cb.compare_options(),
                             style={"width": "520px"}),
                dcc.Graph(id="stability-graph"),
                html.Div(id="stability-table", style={"fontSize": "12px"}),
            ]),
        ]),
    ])

    @app.callback(Output("baseline", "options"), Output("overlay", "options"),
                  Input("ensemble", "value"))
    def _sources(ensemble):
        opts = cb.source_options(ensemble)
        return opts, opts

    @app.callback(Output("spectrum", "data"), Output("choices", "value"),
                  Input("baseline", "value"))
    def _spectrum(source):
        spec = cb.load_spectrum(source)
        return spec, cb.choices_default(spec)

    @app.callback(Output("comparison", "data"), Input("overlay", "value"))
    def _comparison(source):
        return cb.load_spectrum(source)

    @app.callback(Output("spectrum-graph", "figure"), Output("unselected", "children"),
                  Input("spectrum", "data"), Input("order", "value"),
                  Input("statuses", "value"), Input("comparison", "data"))
    def _spectrum_fig(spec, order, statuses, comparison):
        text = "" if not spec else "unselected: " + "; ".join(
            f"ROT {u['rot_idx']} ({u.get('rationale') or ''})" for u in spec["unselected"])
        return cb.spectrum_figure(spec, order, statuses, comparison), text

    @app.callback(Output("selection", "data"),
                  Input("spectrum-graph", "clickData"), Input("grid-graph", "clickData"),
                  State("spectrum", "data"), State("comparison", "data"),
                  State("selection", "data"))
    @guarded
    def _select(spectrum_click, grid_click, spec, comparison, selection):
        trigger = "grid" if dash.ctx.triggered_id == "grid-graph" else "spectrum"
        return cb.select(trigger, spectrum_click, grid_click, spec, comparison, selection)

    @app.callback(Output("detail", "data"), Input("selection", "data"))
    @guarded
    def _detail(selection):
        return cb.load_detail(selection)

    @app.callback(Output("eff-graph", "figure"), Output("res-graph", "figure"),
                  Output("evidence", "children"),
                  Input("detail", "data"), State("selection", "data"))
    @guarded
    def _render(detail, selection):
        eff, res, info = cb.render_detail(detail, selection)
        return eff, res, json.dumps(info, indent=1, default=str)

    @app.callback(Output("grid", "data"), Output("model", "options"), Output("model", "value"),
                  Input("detail", "data"), Input("model", "value"), State("selection", "data"))
    @guarded
    def _grid(detail, model, selection):
        if dash.ctx.triggered_id == "detail":
            model = None
        grid = cb.load_grid(detail, selection, model)
        return grid, grid["models"], grid["model"]

    @app.callback(Output("window", "data"), Output("window-slider", "min"),
                  Output("window-slider", "max"), Output("window-slider", "marks"),
                  Output("window-slider", "value"), Output("tmin", "value"),
                  Output("tmax", "value"),
                  Input("grid", "data"), Input("window-slider", "value"), Input("tmin", "value"),
                  Input("tmax", "value"), Input("grid-graph", "clickData"))
    @guarded
    def _window(grid, slider_value, tmin, tmax, grid_click):
        trig = {"window-slider": "slider", "tmin": "inputs", "tmax": "inputs",
                "grid-graph": "grid"}.get(dash.ctx.triggered_id)
        window = cb.update_window(trig, slider_value, tmin, tmax, grid_click, grid)
        lo, hi, marks, _ = cb.slider(grid)
        value = [window["tmin"], window["tmax"]]
        return window, lo, hi, marks, value, value[0], value[1]

    @app.callback(Output("grid-graph", "figure"), Output("window-state", "children"),
                  Output("save-ack", "options"),
                  Input("window", "data"), Input("choices", "value"), State("grid", "data"))
    @guarded
    def _window_view(window, choices, grid):
        fig, state, flags = cb.window_view(window, grid, choices)
        return fig, json.dumps(state, indent=1, default=str), flags

    @app.callback(Output("save-result", "children"), Input("save-button", "n_clicks"),
                  State("save-name", "value"), State("save-reviewer", "value"),
                  State("save-status", "value"), State("save-rationale", "value"),
                  State("save-qualification", "value"), State("save-ack", "value"),
                  State("choices", "value"), State("window", "data"), State("grid", "data"),
                  prevent_initial_call=True)
    def _save(_, name, reviewer, status, rationale, qualification, ack, base, window, grid):
        out = cb.save(name, reviewer, status, rationale, qualification, ack, base, window, grid)
        return json.dumps(out, indent=1, default=str)

    @app.callback(Output("stability-graph", "figure"), Output("stability-table", "children"),
                  Input("compare-run", "value"))
    @guarded
    def _stability(run):
        fig, rows, _ = cb.stability(run)
        cols = ["candidate", "level", "status", "candidate_level", "overlap_squared",
                "ambiguous", "window", "E_baseline", "E_candidate", "z", "flags", "missing",
                "note"]

        def cell(v):
            return f"{v:.5g}" if isinstance(v, float) else ("" if v is None else str(v))
        table = html.Table([html.Tr([html.Th(c) for c in cols])]
                           + [html.Tr([html.Td(cell(r.get(c))) for c in cols]) for r in rows])
        return fig, table

    app.fvspec_callbacks = cb
    return app


def serve(project, *, port: int = 8050, host: str = "127.0.0.1", debug: bool = False) -> None:
    """Run the app on a loopback address only (reach it through an SSH tunnel)."""
    if host not in LOOPBACK:
        raise SelectionError(f"refusing to bind {host!r}: the review app listens on loopback only")
    app = create_app(project)
    print(f"fvspec review app for {project.root} on http://{host}:{port}/ "
          f"(tunnel: ssh -N -L {port}:{host}:{port} <this host>)", flush=True)
    app.run(host=host, port=port, debug=debug)


__all__ = ["Callbacks", "Stale", "create_app", "serve", "is_fresh", "category"]
