"""Numerics of stability comparisons: state matching across pivots, subspaces,
paired differences and review flags.

All functions are pure (NumPy in, plain Python out) so a notebook can call them
on any pair of pivots. They reproduce the archived MDWF definitions
(``fit_scans/scripts/pivots.py`` and ``primary_validate.py``):

- **Common-metric overlap.** With ``M`` the full-sample correlator matrix at
  the metric time of the baseline, ``overlap_squared[r, c] =
  |v_r^H M v_c|^2 / ((v_r^H M v_r)(v_c^H M v_c))`` between baseline column
  ``r`` and candidate column ``c``. It is invariant to each column's phase.
- **Assignment.** One-to-one, maximising the total overlap
  (``scipy.optimize.linear_sum_assignment``). When the candidate keeps fewer
  states, baseline rows are left unassigned: a missing counterpart.
- **Ambiguity.** ``overlap < ambiguous_overlap_below`` or
  ``best - second_best < ambiguous_gap_below`` in the baseline row.
- **Subspaces.** Metric-orthonormalise the baseline cluster and the matched
  candidate columns; the squared singular values of ``A^H M B`` are the
  squared cosines of the principal angles (descending).
- **Paired differences.** Slotwise ``d = b - a`` (slot 0 the full sample),
  ``delta = d[0]`` and the delete-one jackknife error of ``d`` over slots
  ``1..N``. Only for samplings with an identical replica order.

A diagnostic never changes a choice: :func:`review_flags` only names what a
reviewer must look at.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

ALARM = re.compile(r"eigenvalue\s+(-?[0-9.eE+-]+)\s+below alarm\s+(-?[0-9.eE+-]+)")


def overlap_matrix(baseline: np.ndarray, candidate: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """Squared normalised overlaps ``[baseline column, candidate column]`` in metric ``M``."""
    nb = np.real(np.einsum("ir,ij,jr->r", baseline.conj(), metric, baseline))
    nc = np.real(np.einsum("ic,ij,jc->c", candidate.conj(), metric, candidate))
    return np.abs(baseline.conj().T @ metric @ candidate) ** 2 / np.outer(nb, nc)


def match_states(overlaps: np.ndarray, *, ambiguous_overlap_below: float,
                 ambiguous_gap_below: float) -> dict[str, Any]:
    """One-to-one maximum-overlap assignment with the archived ambiguity rule."""
    from scipy.optimize import linear_sum_assignment

    overlaps = np.asarray(overlaps, dtype=float)
    nb, nc = overlaps.shape
    rows, cols = linear_sum_assignment(-overlaps)
    matching = []
    for r, c in zip(rows, cols, strict=True):
        ordered = np.sort(overlaps[r])[::-1]
        second = float(ordered[1]) if ordered.size > 1 else 0.0
        value = float(overlaps[r, c])
        matching.append({
            "baseline": int(r), "candidate": int(c), "overlap_squared": value,
            "second_best": second,
            "ambiguous": bool(value < ambiguous_overlap_below
                              or ordered[0] - second < ambiguous_gap_below),
            "is_row_best": bool(c == int(np.argmax(overlaps[r]))),
        })
    assigned = {m["baseline"] for m in matching}
    missing = [r for r in range(nb) if r not in assigned]
    reasons = {str(r): (f"no counterpart: candidate rank {nc} < baseline rank {nb}, and the "
                        f"one-to-one maximum-overlap assignment leaves this baseline state "
                        f"unassigned (best overlap {float(overlaps[r].max()):.6g} with candidate "
                        f"{int(np.argmax(overlaps[r]))})")
               for r in missing}
    return {"baseline_rank": nb, "candidate_rank": nc, "matching": matching,
            "missing_matches": missing, "missing_reasons": reasons}


def metric_orthonormal(columns: np.ndarray, metric: np.ndarray) -> np.ndarray:
    from scipy.linalg import eigh

    w, v = eigh(columns.conj().T @ metric @ columns)
    if not np.all(w > 0):
        raise ValueError(f"columns are not independent in the metric (eigenvalues {w})")
    return columns @ v @ np.diag(1 / np.sqrt(w))


def principal_cosines_squared(a: np.ndarray, b: np.ndarray, metric: np.ndarray) -> list[float]:
    """Squared cosines of the principal angles between ``span(a)`` and ``span(b)``."""
    qa, qb = metric_orthonormal(a, metric), metric_orthonormal(b, metric)
    return (np.linalg.svd(qa.conj().T @ metric @ qb, compute_uv=False) ** 2).tolist()


def subspace_record(baseline: np.ndarray, candidate: np.ndarray, metric: np.ndarray, *,
                    cluster: list[int], mapping: dict[int, int]) -> dict[str, Any]:
    """Compare a baseline cluster with its matched candidate columns (missing ones dropped)."""
    found = [mapping[i] for i in cluster if i in mapping]
    out = {"baseline_modes": list(cluster), "candidate_modes": found,
           "missing_modes": [i for i in cluster if i not in mapping],
           "same_dimension": len(found) == len(cluster), "cosines_squared": []}
    if found:
        out["cosines_squared"] = principal_cosines_squared(baseline[:, list(cluster)],
                                                           candidate[:, found], metric)
    return out


def jackknife_error(values: np.ndarray) -> float:
    replicas = np.asarray(values[1:], dtype=float)
    n = replicas.size
    return float(np.sqrt((n - 1) / n * np.sum((replicas - replicas.mean()) ** 2)))


ORDER_KEYS = ("sample_ids_sha256", "num_resamplings", "full_sample_slot")


def same_replica_order(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """Whether two samplings share the replica order (by its recorded evidence)."""
    for key in ORDER_KEYS:
        if a.get(key) is None or b.get(key) is None:
            return False, f"replica order not established: {key} not recorded"
        if a[key] != b[key]:
            return False, f"replica order differs: {key} {a[key]!r} != {b[key]!r}"
    return True, "identical replica order"


def paired_difference(a: np.ndarray, b: np.ndarray, order_a: dict[str, Any],
                      order_b: dict[str, Any]) -> dict[str, Any]:
    """``b - a`` slot by slot, after checking the two replica orders are identical."""
    same, reason = same_replica_order(order_a, order_b)
    if not same:
        return {"status": "refused", "reason": reason}
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return {"status": "refused", "reason": f"sampling shapes differ: {a.shape} != {b.shape}"}
    d = b - a
    err = jackknife_error(d)
    return {"status": "paired", "delta": float(d[0]), "paired_error": err,
            "z": float(d[0] / err) if err > 1e-12 else None}


def review_flags(match: dict[str, Any], fit: dict[str, Any] | None,
                 paired: dict[str, Any] | None, *, min_q: float, paired_z: float) -> list[str]:
    """What a reviewer must look at; identity flags do not depend on fit quality."""
    flags = []
    if match.get("ambiguous"):
        flags.append("ambiguous-identity")
    if fit is None or fit.get("status") == "not-fitted":
        flags.append("not-fitted")
    elif fit.get("status") != "complete":
        flags.append(f"fit-{fit.get('status')}")
    elif fit.get("Q") is not None and fit["Q"] < min_q:
        flags.append("low-Q")
    if paired and paired.get("z") is not None and abs(paired["z"]) >= paired_z:
        flags.append("paired-shift")
    return flags


def alarm_eigenvalue(text: str) -> tuple[float, float] | None:
    """``(eigenvalue, alarm)`` from a slat negative-eigenvalue failure message."""
    m = ALARM.search(text or "")
    return None if m is None else (float(m.group(1)), float(m.group(2)))


def bound_hits(arrays: dict[str, np.ndarray], bounds: dict[str, list[float]],
               margin: float) -> dict[str, dict[str, list[int]]]:
    """Replica slots (1..N) within ``margin`` of each parameter's lower or upper bound."""
    out = {}
    for name, (lo, hi) in bounds.items():
        values = np.asarray(arrays[name], dtype=float)[1:]
        out[name] = {"lower": [int(i) + 1 for i in np.flatnonzero(values < lo + margin)],
                     "upper": [int(i) + 1 for i in np.flatnonzero(values > hi - margin)]}
    return out


def central_at_bound(params: dict[str, float], bounds: dict[str, list[float]],
                     margin: float) -> dict[str, str]:
    out = {}
    for name, (lo, hi) in bounds.items():
        if name in params and params[name] < lo + margin:
            out[name] = "lower"
        elif name in params and params[name] > hi - margin:
            out[name] = "upper"
    return out
