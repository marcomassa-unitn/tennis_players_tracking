"""Choose the ball's path again from a finished real-time run, without the video.

The real-time pipeline saves every candidate of the ball detector
(ball_candidates_<clip>.csv), the players, the court and, per frame, the stages it
ran (realtime/timings.csv). The choice of the ball among the candidates
(tracking.ball_tracking.OnlinePathDP: still spots, candidates riding a player, the
fixed-lag path search with the physical check, the clean-up and the gap filling)
needs nothing else, so it can be run again here, frame by frame as live: a change
to that choice is measured on every saved run without a GPU.

What cannot be replayed is what reads the video again:
  - the detector itself: the candidates are the ones the tracker produced, around
    the ball it was following, so a change to the path search does not change
    which crops were looked at;
  - the second look at short gaps (refill), which runs the model on kept crops:
    the positions it found in the original run (final positions that are not
    candidates) are reused where the replayed path asks for the same gap, near the
    same expected position. Elsewhere the gap stays a gap;
  - the tracker not following a place on a player's body (BodySpots): in a replay
    the body filter acts on the path search only, on the candidates of a tracker
    that may have followed a head for a while.

The replayed run is a copy of the original folder with ball_<clip>.csv chosen
again; the bounce and shot analysis is then run again on it
(realtime/replay_analysis.py), so compare replayed runs with replayed runs.

Usage (from project root):
    python evaluation/replay_ball_path.py --run outputs/realtime --out outputs/replay/realtime
    python evaluation/replay_ball_path.py --run outputs/realtime --out /tmp/r --clips input15 --check
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from realtime.pipeline import PLAYER_RECENT, REFILL_MAX_GAP
from tracking.ball_online import REFILL_RADIUS_PX
from tracking.ball_reach import BallReach
from tracking.ball_tracking import (
    CANDIDATE_COLUMNS,
    OnlinePathDP,
    hold_on_repeats,
    within_reach,
    write_ball_csv,
)
from utils.court_converter import CourtConverter
from utils.frame_times import FrameTimes, load_frame_times
from utils.paths import clip_paths

CLIP_RE = re.compile(r"input\d+")


def _players(players_csv):
    """{pid: {frame: (x, y, w, h)}}: the detections of the run, without its filled gaps."""
    df = pd.read_csv(players_csv)
    if "interpolated" in df.columns:
        df = df[df["interpolated"] == 0]
    out = {}
    for r in df.itertuples():
        out.setdefault(int(r.player_id), {})[int(r.frame)] = (float(r.x), float(r.y),
                                                              float(r.w), float(r.h))
    return out


def current_players(detections, idx):
    """{pid: box} as RealtimePipeline._current_players: the last box of the last frames."""
    out = {}
    for pid, d in detections.items():
        for f in range(idx, idx - PLAYER_RECENT, -1):
            if f in d:
                out[pid] = d[f]
                break
    return out


def _path_frames(timings_csv):
    """The frames on which the run pushed candidates into the path search."""
    t = pd.read_csv(timings_csv)
    return sorted(int(f) for f in t.loc[t["stage"] == "ball_path", "frame"].unique())


def _frame_height(paths, video_dirs):
    for d in video_dirs:
        v = os.path.join(d, paths["stem"] + ".mp4")
        if os.path.exists(v):
            cap = cv2.VideoCapture(v)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if h:
                return h
    bg = cv2.imread(os.path.join(paths["clip_dir"], "calibration", "background.png"))
    return bg.shape[0] if bg is not None else 1080


def refill_positions(ball_csv):
    """{frame: (x1, y1, x2, y2)}: the run's real final positions, for the second look.

    The refill reads a missed crop again with a lower threshold: where the original
    run had the ball (a refill, or a candidate the model already gave, which the
    second look finds again), that is what the refill of the replay finds too.
    """
    b = pd.read_csv(ball_csv)
    b = b[b["interpolated"] == 0]
    return {int(r.frame): (r.cx - r.w / 2, r.cy - r.h / 2, r.cx + r.w / 2, r.cy + r.h / 2)
            for r in b.itertuples()}


def replay_clip(paths, video_dirs=("data",), body_filter=None):
    """Replay the path search of one clip; returns (rows for write_ball_csv, stats)."""
    with open(os.path.join(paths["clip_dir"], "realtime", "summary.json")) as f:
        summary = json.load(f)
    fps = float(summary.get("video_fps") or 30.0)
    height = _frame_height(paths, video_dirs)
    cands = pd.read_csv(paths["ball_candidates_csv"])
    detections = _players(paths["players_csv"])
    times = (load_frame_times(paths["frames_csv"]) if os.path.exists(paths["frames_csv"])
             else FrameTimes.identity())
    refilled = refill_positions(paths["ball_csv"])

    kwargs = {} if body_filter is None else {"body_filter": body_filter}
    path = OnlinePathDP(fps, height, **kwargs)
    path.set_reach(BallReach(CourtConverter(paths["court_csv"]), fps, height))
    rows_of = {int(f): [tuple(r) for r in g[CANDIDATE_COLUMNS].itertuples(index=False)]
               for f, g in cands.groupby("frame", sort=True)}
    last_final = None
    reused = 0
    radius = REFILL_RADIUS_PX * height / 1080
    for idx in _path_frames(os.path.join(paths["clip_dir"], "realtime", "timings.csv")):
        boxes = current_players(detections, idx)
        finals = path.push(idx, rows_of.get(idx, []), boxes)
        # The refill of RealtimePipeline._refill, with the run's own results.
        for f in sorted(finals):
            prev, last_final = last_final, f
            if prev is None or not 1 <= f - prev - 1 <= REFILL_MAX_GAP:
                continue
            a, b = path.final[prev], path.final[f]
            for g in range(prev + 1, f):
                if times.is_repeated([g])[0]:
                    continue
                t = (g - prev) / (f - prev)
                ex = (a[0] + a[2]) / 2 + t * ((b[0] + b[2]) / 2 - (a[0] + a[2]) / 2)
                ey = (a[1] + a[3]) / 2 + t * ((b[1] + b[3]) / 2 - (a[1] + a[3]) / 2)
                if not within_reach(ex, ey, list(current_players(detections, g).values())):
                    continue
                box = refilled.get(g)
                if box is None:
                    continue
                if np.hypot((box[0] + box[2]) / 2 - ex, (box[1] + box[3]) / 2 - ey) <= radius:
                    path.final[g] = box
                    reused += 1
    path.flush()
    missing = sum(f not in path.final for f in refilled)
    rows = hold_on_repeats(path.rows(), times.repeated)
    stats = {"fps": fps, "final": len(path.final), "refill_reused": reused,
             "original_real_missing": missing,
             "riding": path.n_riding, "still": path.still.n_dropped,
             "body": 0 if path.body is None else path.body.n_dropped}
    return rows, stats


def compare_csv(a_csv, b_csv):
    """(frames differing, frames in either) between two ball CSVs (centre to 0.15 px)."""
    a = pd.read_csv(a_csv).set_index("frame")
    b = pd.read_csv(b_csv).set_index("frame")
    frames = a.index.union(b.index)
    diff = 0
    for f in frames:
        if f not in a.index or f not in b.index:
            diff += 1
            continue
        ra, rb = a.loc[f], b.loc[f]
        if (abs(ra.cx - rb.cx) > 0.15 or abs(ra.cy - rb.cy) > 0.15
                or int(ra.interpolated) != int(rb.interpolated)):
            diff += 1
    return diff, len(frames)


def replay_run(run, out, clips=None, video_dirs=("data",), body_filter=None, analysis=True,
               check=False, quiet=False):
    """Replay every input<N> clip of `run` into `out`; returns a DataFrame of stats."""
    found = sorted((os.path.basename(os.path.dirname(os.path.dirname(p))) for p in
                    glob.glob(os.path.join(run, "*", "ball_coordinates", "ball_candidates_*.csv"))),
                   key=lambda c: int(re.sub(r"\D", "", c) or 0))
    found = [c for c in found if CLIP_RE.fullmatch(c) and (not clips or c in clips)]
    stats = []
    for clip in found:
        src = clip_paths(clip + ".mp4", run)
        dst = clip_paths(clip + ".mp4", out)
        if os.path.abspath(src["clip_dir"]) != os.path.abspath(dst["clip_dir"]):
            if os.path.exists(dst["clip_dir"]):
                shutil.rmtree(dst["clip_dir"])
            shutil.copytree(src["clip_dir"], dst["clip_dir"],
                            ignore=shutil.ignore_patterns("*.mp4", "*.png", "*.jpg"))
        rows, st = replay_clip(src, video_dirs, body_filter)
        write_ball_csv(rows, dst["ball_csv"])
        st["clip"] = clip
        if check:
            st["differ"], st["frames"] = compare_csv(src["ball_csv"], dst["ball_csv"])
        if analysis:
            from realtime.replay_analysis import replay
            _, bounces, shots = replay(dst, clip + ".mp4", float(st.get("fps", 30.0)))
            st["bounces"], st["shots"] = len(bounces), len(shots)
        stats.append(st)
        if not quiet:
            print("  " + ", ".join(f"{k} {v}" for k, v in st.items() if k != "clip"),
                  f"<- {clip}", flush=True)
    return pd.DataFrame(stats)


def main():
    p = argparse.ArgumentParser(description="Choose the ball's path again from a run's candidates")
    p.add_argument("--run", required=True, help="results folder of realtime_pipeline.py")
    p.add_argument("--out", required=True, help="folder of the replayed run")
    p.add_argument("--clips", default=None, help="comma-separated input<N> clips (default: all)")
    p.add_argument("--videos", default="data", help="folder(s) of the clips, for their size")
    p.add_argument("--no-body-filter", action="store_true", dest="no_body",
                   help="without the filter of the ball on a player's body (the path as before)")
    p.add_argument("--no-analysis", action="store_true", dest="no_analysis",
                   help="do not run the bounce and shot analysis again")
    p.add_argument("--check", action="store_true",
                   help="count the frames whose position differs from the original run")
    args = p.parse_args()
    stats = replay_run(args.run, args.out, args.clips.split(",") if args.clips else None,
                       args.videos.split(","), False if args.no_body else None,
                       not args.no_analysis, args.check)
    if args.check and len(stats):
        print(f"{int(stats['differ'].sum())} of {int(stats['frames'].sum())} frames differ "
              f"from the original run in {int((stats['differ'] > 0).sum())} of {len(stats)} clips")


if __name__ == "__main__":
    main()
