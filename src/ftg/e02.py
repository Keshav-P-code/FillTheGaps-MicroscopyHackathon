"""E02 v2.2 runner shared by the pilot, the full run and the tests.

Two input arms (protocol §11.3):
  'orig'  - original inputs; alignment excludes row 0 / column 0 (§11.1 A2).
  'clean' - row 0 and column 0 of every input are treated as unmeasured (border.clean_*),
            the problem is solved on columns 1..W-1 and the output padded back.
In both arms the alignment uses exactly the same pixels (measured rows except row 0,
columns 1..W-1), so (a, b, R2_obs, gate) are identical between arms.
"""
from __future__ import annotations

import time

import numpy as np

from . import border
from .methods import CLASSICAL
from .methods import temporal as T

TEMPORAL_CLASSICAL = tuple(T.CLASSICAL_TEMPORAL)          # persist, persist_lin, persist_bih
SIREN_METHODS = ("siren_global", "res_siren", "warm_siren")
ALL_METHODS = ("linear", "biharmonic") + TEMPORAL_CLASSICAL + SIREN_METHODS


def arm_inputs(obs_rows, obs_values, P, arm):
    if arm == "orig":
        return np.asarray(obs_rows, dtype=int), np.asarray(obs_values), P
    if arm == "clean":
        r, v = border.clean_obs(obs_rows, obs_values)
        return r, v, border.clean_prior(P)
    raise ValueError(arm)


def align_arm(P, obs_rows, obs_values, arm):
    """Border-excluded alignment for either arm (identical result by construction)."""
    if arm == "orig":
        return T.align(P, obs_rows, obs_values, exclude_border=True)
    r, v, Pc = arm_inputs(obs_rows, obs_values, P, "clean")
    return T.align(Pc, r, v)


def fit_base_arm(P, arm, *, omega0, y_scale, device, steps=T.BASE_STEPS):
    """Warm-start base on P. Clean arm: columns 1.. and rows 1.. only."""
    if arm == "orig":
        return T.fit_base(P, omega0=omega0, y_scale=y_scale, device=device, steps=steps)
    H = P.shape[0]
    return T.fit_base(border.clean_prior(P), omega0=omega0, y_scale=y_scale, device=device, steps=steps,
                      rows=np.arange(1, H))


def run_methods(obs_rows, obs_values, H, P, *, arm, sch, device, base=None, methods=ALL_METHODS,
                spatial_cache=None):
    """Reconstruct one (frame, mask) with every requested method in the given arm.
    Returns (outputs at full H x W, seconds, alignment, effective measured-row count).
    Gated variants (*_g) are added for every temporal method present (protocol §4).
    `base` is the warm-start base (from fit_base_arm in the same arm) or, in S2, the
    previous frame's fine-tuned network (dict with net, mu, sigma)."""
    r, v, Pc = arm_inputs(obs_rows, obs_values, P, arm)
    finish = border.pad if arm == "clean" else (lambda x: x)
    al = None
    if P is not None:
        al = T.align(Pc, r, v) if arm == "clean" else T.align(P, r, v, exclude_border=True)
    out, sec, extra = {}, {}, {}
    for k in ("linear", "biharmonic"):
        if k in methods:
            t0 = time.perf_counter(); out[k] = finish(CLASSICAL[k](r, v, H)); sec[k] = time.perf_counter() - t0
    for k in TEMPORAL_CLASSICAL:
        if k in methods:
            t0 = time.perf_counter(); out[k] = finish(T.CLASSICAL_TEMPORAL[k](r, v, H, Pc, al))
            sec[k] = time.perf_counter() - t0
    if "siren_global" in methods:
        g = T.fit_siren_global(r, v, H, omega0=sch["siren_global"]["omega0"], steps=sch["siren_global"]["steps"],
                               device=device)
        out["siren_global"], sec["siren_global"] = finish(g["recon"]), g["seconds"]
        extra["siren_global_fit"] = g
    if "res_siren" in methods:
        rs = T.fit_res_siren(r, v, H, Pc, al, omega0=sch["res_siren"]["omega0"], steps=sch["res_siren"]["steps"],
                             device=device)
        out["res_siren"], sec["res_siren"] = finish(rs["recon"]), rs["seconds"]
    if "warm_siren" in methods:
        w = T.fit_warm_siren(r, v, H, base, al, steps=sch["warm_siren"]["steps"], device=device)
        out["warm_siren"], sec["warm_siren"] = finish(w["recon"]), w["seconds"]
        extra["warm_siren_fit"] = w
    if al is not None:
        for k in T.SPATIAL_COUNTERPART:
            if k in out and T.SPATIAL_COUNTERPART[k] in out:
                out[k + "_g"] = T.gated(k, out, al)
    return out, sec, al, len(r), extra
