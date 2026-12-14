"""Compare real-time runs made with different ball detectors, on the development clips.

Each run is a results folder of realtime_pipeline.py (outputs/realtime by default),
e.g. one with the current detector and one with a new one. Only the input<N> clips
are read: the test clips are never evaluated here.

Per run:
  ball      share of the play frames with a real detection (the play: from the first
            to the last shot of any run, + 1 s), split by where the ball is: by a
            player (within NEAR_H box heights of one) or away. Where it is comes from
            any run that saw it, so every run is scored on the same frames.
  labels    against the hand-labelled positions (ground_truth/ball_<clip>_gt.csv):
            recall and precision within --radius px.
  contacts  against ground_truth/contacts_<clip>_gt.csv: the ball seen within one
            frame of the contact; the contacts found (the run's shot of that player
            within 20 frames), how close in time, and the shots with no contact.
  bounces   against ground_truth/bounce_<clip>_gt.csv, within --bounce-tol frames.

Usage (from project root):
    python evaluation/compare_ball_models.py current=outputs/realtime new=outputs/realtime_new
    python evaluation/compare_ball_models.py current=... new=... --clips input1,input2,input11,input23-31
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.evaluate_tracking import (
    ball_metrics,
    bounce_metrics,
    load_ball_gt,
    load_ball_pred,
    load_bounce_pred,
)
from utils.paths import GROUND_TRUTH_DIR

NEAR_H = 0.3          # box heights: the ball is by a player
CONTACT_NEAR = 20     # frames: a shot this close to a marked contact is that contact
CONTACT_SEEN = 1      # frames: the ball seen this close to a contact
CLIP_RE = re.compile(r"input\d+")


def _files(root, clip):
    base = os.path.join(root, clip)
    return {"ball": os.path.join(base, "ball_coordinates", f"ball_{clip}.csv"),
            "players": os.path.join(base, "player_coordinates", f"players_{clip}.csv"),
            "shots": os.path.join(base, "shot_analysis", "shots.csv"),
            "bounces": os.path.join(base, "shot_analysis", "bounces.csv")}


def clips_of(roots):
    """The input<N> clips with a ball CSV in every run, in numeric order."""
    sets = []
    for root in roots:
        found = {os.path.basename(os.path.dirname(os.path.dirname(p)))
                 for p in glob.glob(os.path.join(root, "*", "ball_coordinates", "ball_*.csv"))}
        sets.append({c for c in found if CLIP_RE.fullmatch(c)
                     and os.path.exists(_files(root, c)["ball"])})
    common = set.intersection(*sets) if sets else set()
    return sorted(common, key=lambda c: int(c[5:]))


def _box_distance_h(x, y, box):
    bx, by, w, h = box
    return float(np.hypot(max(bx - x, 0.0, x - (bx + w)), max(by - y, 0.0, y - (by + h)))) / h


def play_span(runs, clip, fps):
    """(first, last) frame of the play: the shots of every run, + 1 s."""
    lo, hi = np.inf, -np.inf
    for root in runs.values():
        path = _files(root, clip)["shots"]
        if os.path.exists(path):
            s = pd.read_csv(path)
            if len(s):
                lo, hi = min(lo, s["frame"].min()), max(hi, s["frame"].max() + fps)
    return (None, None) if not np.isfinite(lo) else (int(lo), int(hi))


def ball_coverage(runs, clip, fps):
    """{run: (seen, frames, seen_near, near, seen_away, away)} over the play."""
    lo, hi = play_span(runs, clip, fps)
    if lo is None:
        return {}
    real, boxes = {}, {}
    for name, root in runs.items():
        f = _files(root, clip)
        b = pd.read_csv(f["ball"])
        b = b[(b["interpolated"] == 0) & b["frame"].between(lo, hi)]
        real[name] = {int(r.frame): (r.cx, r.cy) for r in b.itertuples()}
        if not boxes and os.path.exists(f["players"]):
            p = pd.read_csv(f["players"])
            boxes = {fr: g[["x", "y", "w", "h"]].to_numpy(float) for fr, g in p.groupby("frame")}
    where = {}                                     # frame -> near a player?
    for fr in range(lo, hi + 1):
        pos = next((real[n][fr] for n in runs if fr in real[n]), None)
        if pos is not None:
            bx = boxes.get(fr, ())
            where[fr] = bool(len(bx)) and min(_box_distance_h(*pos, b) for b in bx) <= NEAR_H
    n_frames = hi - lo + 1
    near = [fr for fr, v in where.items() if v]
    away = [fr for fr, v in where.items() if not v]
    return {name: (len(real[name]), n_frames, sum(fr in real[name] for fr in near), len(near),
                   sum(fr in real[name] for fr in away), len(away)) for name in runs}


def contact_scores(root, clip, gt_dir):
    """(seen, contacts, errors, missed, extra) against the marked contacts, or None."""
    path = os.path.join(gt_dir, f"contacts_{clip}_gt.csv")
    if not os.path.exists(path):
        return None
    g = pd.read_csv(path)
    real = g[g["status"].isin(["seen", "hidden", "added"])]
    f = _files(root, clip)
    b = pd.read_csv(f["ball"])
    seen_frames = set(b.loc[b["interpolated"] == 0, "frame"].astype(int))
    seen = sum(any(fr in seen_frames for fr in range(r.frame - CONTACT_SEEN, r.frame + CONTACT_SEEN + 1))
               for r in real.itertuples())
    s = pd.read_csv(f["shots"]) if os.path.exists(f["shots"]) else pd.DataFrame(
        columns=["frame", "player_id"])
    used, errs, missed = set(), [], 0
    for r in real.itertuples():
        c = s[(s["player_id"] == r.player_id) & ((s["frame"] - r.frame).abs() <= CONTACT_NEAR)]
        c = c[~c.index.isin(used)]
        if c.empty:
            missed += 1
            continue
        i = (c["frame"] - r.frame).abs().idxmin()
        used.add(i)
        errs.append(int(s.loc[i, "frame"]) - r.frame)
    return seen, len(real), errs, missed, len(s) - len(used)


def parse_clips(text):
    """'input1,input23-25' -> {'input1', 'input23', 'input24', 'input25'}."""
    out = set()
    for part in text.split(","):
        m = re.fullmatch(r"input(\d+)(?:-(\d+))?", part.strip())
        if not m:
            raise SystemExit(f"Not an input<N> clip or range: {part!r}")
        lo = int(m.group(1))
        out |= {f"input{n}" for n in range(lo, int(m.group(2) or lo) + 1)}
    return out


def compare(runs, gt_dir=GROUND_TRUTH_DIR, radius=10.0, bounce_tol=2.0, fps=30.0,
            per_clip=False, only=None):
    clips = clips_of(runs.values())
    if only is not None:
        clips = [c for c in clips if c in only]
    if not clips:
        raise SystemExit("No input<N> clip in common between the runs")
    acc = {n: {"cov": np.zeros(6), "tp": 0, "fp": 0, "fn": 0, "c_seen": 0, "c_n": 0,
               "errs": [], "missed": 0, "extra": 0, "b_tp": 0, "b_fp": 0, "b_fn": 0}
           for n in runs}
    rows = []
    for clip in clips:
        cov = ball_coverage(runs, clip, fps)
        gt_ball = os.path.join(gt_dir, f"ball_{clip}_gt.csv")
        gt_bounce = os.path.join(gt_dir, f"bounce_{clip}_gt.csv")
        for name, root in runs.items():
            a = acc[name]
            row = {"clip": clip, "run": name}
            if name in cov:
                c = np.array(cov[name], float)
                a["cov"] += c
                row.update(ball=c[0] / c[1], near=c[2] / max(c[3], 1), away=c[4] / max(c[5], 1))
            f = _files(root, clip)
            if os.path.exists(gt_ball):
                m, _ = ball_metrics(load_ball_gt(gt_ball), load_ball_pred(f["ball"]), radius)
                for k in ("tp", "fp", "fn"):
                    a[k] += m[k]
            cs = contact_scores(root, clip, gt_dir)
            if cs is not None:
                seen, n, errs, missed, extra = cs
                a["c_seen"] += seen
                a["c_n"] += n
                a["errs"] += errs
                a["missed"] += missed
                a["extra"] += extra
            if os.path.exists(gt_bounce) and os.path.exists(f["bounces"]):
                m, _ = bounce_metrics(load_ball_gt(gt_bounce), load_bounce_pred(f["bounces"]),
                                      bounce_tol)
                a["b_tp"] += m["tp"]
                a["b_fp"] += m["fp"]
                a["b_fn"] += m["fn"]
            rows.append(row)
    if per_clip:
        t = pd.DataFrame(rows).pivot(index="clip", columns="run")
        print(t.round(2).loc[clips].to_string())
    print(f"\n{len(clips)} clips: {', '.join(clips)}")
    summary = []
    for name, a in acc.items():
        c = a["cov"]
        e = np.abs(np.array(a["errs"])) if a["errs"] else np.array([np.nan])
        summary.append({
            "run": name,
            "ball seen (play)": c[0] / max(c[1], 1),
            "by a player": c[2] / max(c[3], 1),
            "away": c[4] / max(c[5], 1),
            "labels recall": a["tp"] / max(a["tp"] + a["fn"], 1),
            "labels precision": a["tp"] / max(a["tp"] + a["fp"], 1),
            "ball at contacts": a["c_seen"] / max(a["c_n"], 1),
            "contacts found": f"{a['c_n'] - a['missed']}/{a['c_n']}",
            "contact within 1 f": float(np.mean(e <= 1)),
            "within 3 f": float(np.mean(e <= 3)),
            "shots with no contact": a["extra"],
            "bounces P": a["b_tp"] / max(a["b_tp"] + a["b_fp"], 1),
            "bounces R": a["b_tp"] / max(a["b_tp"] + a["b_fn"], 1),
        })
    out = pd.DataFrame(summary).set_index("run").T
    print(out.to_string(float_format=lambda v: f"{v:.3f}"))
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare real-time runs with different ball detectors")
    parser.add_argument("runs", nargs="+", help="name=results folder (realtime_pipeline.py --output)")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_DIR, dest="gt_dir")
    parser.add_argument("--radius", type=float, default=10.0)
    parser.add_argument("--bounce-tol", type=float, default=2.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--per-clip", action="store_true")
    parser.add_argument("--csv", default=None, help="write the summary here")
    parser.add_argument("--clips", default=None,
                        help="comma-separated input<N> clips, or ranges like input23-31: "
                             "only these (e.g. the ones no detector was trained on)")
    args = parser.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    out = compare(runs, args.gt_dir, args.radius, args.bounce_tol, args.fps, args.per_clip,
                  only=parse_clips(args.clips) if args.clips else None)
    if args.csv:
        out.to_csv(args.csv)


if __name__ == "__main__":
    main()
