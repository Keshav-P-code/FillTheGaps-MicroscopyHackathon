"""Frame pairs for E02 (protocol v2 §2). Dev split only.

A pair is (P, I), consecutive in acquisition order within one session.
- A1/A3: consecutive by timestamp; curated if dt <= 10 min (nominal 8.3 min).
- C: consecutive in sorted file-number order; curated if the file numbers are
  index-consecutive (interval unverified).
- Scene cut: full-frame NCC on 64x64 thumbnails < 0.6 (evaluation-side curation,
  same for every method).
- Strata (evaluation only): NCC [0.6, 0.9), [0.9, 0.97), >= 0.97; C is its own
  stratum "C_interval_unverified".
- Tune pool: current frame in the first 25 % of the session's frame order.
  Eval pool: current frame >= 3 frames after the end of the tune window.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
from skimage.transform import resize

from . import data

SESSIONS = ("A1", "A3", "C")
MAX_DT_MIN = 10.0
NCC_CUT = 0.6
STRATA = ((0.6, 0.9, "ncc_0.60-0.90"), (0.9, 0.97, "ncc_0.90-0.97"), (0.97, 1.01, "ncc_>=0.97"))
TUNE_FRAC = 0.25
BUFFER = 3
EXPECTED_SKIPPED_A = 65
EXPECTED_C_CURATED_CANDIDATES = 40


def thumb_z(img):
    t = resize(img, (64, 64), anti_aliasing=True)
    return ((t - t.mean()) / (t.std() + 1e-9)).ravel()


def ncc(a, b):
    return float(thumb_z(a) @ thumb_z(b) / 4096)


def tune_window_end(n_frames):
    """Last frame order inside the tune window (current frame in the first 25 %)."""
    return math.ceil(TUNE_FRAC * n_frames) - 1


def stratum(session, nccv):
    if session == "C":
        return "C_interval_unverified"
    for lo, hi, name in STRATA:
        if lo <= nccv < hi:
            return name
    return "scene_cut"


def build_pairs(manifest, load=None):
    """All consecutive dev pairs in A1, A3, C with dt, NCC, curation and pools.
    `load(fname)` must be the split-guarded loader."""
    load = load or (lambda f: data.load_frame(f, manifest))
    rows = []
    cache = {}

    def get(f):
        if f not in cache:
            cache[f] = load(f)
        return cache[f]

    for sess in SESSIONS:
        frames = sorted((r for r in manifest if r["session"] == sess and r["split"] == "dev"),
                        key=lambda r: r["frame_order"])
        n = len(frames)
        t_end = tune_window_end(n)
        for p, c in zip(frames[:-1], frames[1:]):
            if sess.startswith("A"):
                dtm = (dt.datetime.fromisoformat(c["timestamp"]) - dt.datetime.fromisoformat(p["timestamp"])
                       ).total_seconds() / 60
                skipped = dtm > MAX_DT_MIN
            else:
                dtm = float("nan")
                skipped = int(c["file"].split(".")[0]) - int(p["file"].split(".")[0]) != 1
            v = ncc(get(p["file"]), get(c["file"]))
            cut = v < NCC_CUT
            bad_quality = p.get("quality_flag", "ok") != "ok" or c.get("quality_flag", "ok") != "ok"
            reason = ("quality_flag" if bad_quality else "skipped_frame" if skipped
                      else "scene_cut" if cut else "")
            order = c["frame_order"]
            pool = "tune" if order <= t_end else ("eval" if order >= t_end + BUFFER else "buffer")
            rows.append(dict(pair_id=f"{sess}_{order:03d}", session=sess, P=p["file"], I=c["file"],
                             P_order=p["frame_order"], I_order=order, dt_min=round(dtm, 3) if dtm == dtm else "",
                             ncc=round(v, 5), skipped_frame=skipped, scene_cut=cut,
                             category="scene_cut" if cut else ("skipped_frame" if skipped else "curated"),
                             curated=reason == "", exclusion_reason=reason,
                             stratum=stratum(sess, v) if not cut else "scene_cut",
                             pool=pool, tune_window_end=t_end, n_frames_session=n))
    skipped_a = sum(r["skipped_frame"] for r in rows if r["session"] != "C")
    c_cand = sum(not r["skipped_frame"] for r in rows if r["session"] == "C")
    assert skipped_a == EXPECTED_SKIPPED_A, f"skipped-frame A pairs {skipped_a} != {EXPECTED_SKIPPED_A}"
    assert c_cand == EXPECTED_C_CURATED_CANDIDATES, f"C index-consecutive pairs {c_cand} != 40"
    return rows


def select_pairs(pairs, n_tune=4, n_eval=12):
    """Evenly spaced curated tune and eval pairs per session (§2)."""
    out = {}
    for sess in SESSIONS:
        cur = sorted((r for r in pairs if r["session"] == sess and r["curated"]), key=lambda r: r["I_order"])
        out[(sess, "tune")] = data.evenly_spaced([r for r in cur if r["pool"] == "tune"], n_tune)
        out[(sess, "eval")] = data.evenly_spaced([r for r in cur if r["pool"] == "eval"], n_eval)
    return out


def exclusions_table(pairs):
    out = []
    for sess in SESSIONS:
        s = [r for r in pairs if r["session"] == sess]
        row = dict(session=sess, n_consecutive_pairs=len(s),
                   excluded_skipped_frame=sum(r["exclusion_reason"] == "skipped_frame" for r in s),
                   excluded_scene_cut=sum(r["exclusion_reason"] == "scene_cut" for r in s),
                   scene_cut_ncc=";".join(f"{r['pair_id']}:{r['ncc']:.3f}" for r in s
                                          if r["exclusion_reason"] == "scene_cut"),
                   excluded_quality=sum(r["exclusion_reason"] == "quality_flag" for r in s),
                   curated=sum(r["curated"] for r in s))
        for st in sorted({r["stratum"] for r in s if r["curated"]}):
            row[f"curated_{st}"] = sum(r["curated"] and r["stratum"] == st for r in s)
        out.append(row)
    return out
