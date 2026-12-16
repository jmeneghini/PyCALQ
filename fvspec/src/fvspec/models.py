"""Exponential correlator models with an explicit amplitude reference time.

The arithmetic matches the archived MDWF study's ``model_values`` term by term
(``dt = t - start``; symmetric partners at ``T - t - start``), so fits on the
same data reproduce its floating-point path. Bind with :func:`callable_model`,
which keeps the function picklable.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .specs import MODEL_FORMS


def exponential(t, p, *, form: str, start: int, T: int):
    A, E = p[:2]
    dt = t - start
    v = A * np.exp(-E * dt)
    if form.startswith("symmetric"):
        v += A * np.exp(-E * (T - t - start))
    if form.endswith("2"):
        B, gap = p[2:]
        e = E + gap
        v += B * np.exp(-e * dt)
        if form.startswith("symmetric"):
            v += B * np.exp(-e * (T - t - start))
    return v


def callable_model(form: str, *, start: int, T: int):
    from slat.fitting import CallableXModel

    names, _ = MODEL_FORMS[form]
    return CallableXModel(partial(exponential, form=form, start=start, T=T), names)
