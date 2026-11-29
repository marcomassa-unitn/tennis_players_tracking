"""
realtime/replay_analysis.py

The real-time bounce and shot analysis, run again on a finished run's results.

Finding the ball needs the detector and a GPU; the analysis after it does not. It
reads only the final ball positions and the player detections, which the run
saved (ball_<clip>.csv, players_<clip>.csv). This replays the live loop on them:
frame by frame, the ball positions final `lag` frames behind (the run's
ball_lag_frames), OnlineAnalysis on the last 10 s every second, the same commit
lags, the same final run at the end. So a change to the bounce or shot rules
reaches a real-time run without running the pipeline again.

The one difference from the live run: there a window was skipped while the one
before was still being analysed (a worker thread); here every window runs.

Use (from project root):
    python realtime/replay_analysis.py --video data/input2.mp4
"""

import argparse
import json
import os
import sys
import types
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_LAG = 16            # OnlinePathDP(lag=10, clean_lag=6).latency


def final_positions(ball_csv):
    """{frame: (x1, y1, x2, y2)}: the run's final ball positions (its detections).

    The CSV keeps the centre to 0.1 px and the size to 1 px, all the analysis reads.
    """
    df = pd.read_csv(ball_csv)
    if "interpolated" in df.columns:
        df = df[df["interpolated"] == 0]
    return {int(r.frame): (r.cx - r.w / 2, r.cy - r.h / 2, r.cx + r.w / 2, r.cy + r.h / 2)
            for r in df.itertuples()}


def player_detections(players_csv):
    """{pid: {frame: row}}: the run's player detections, without its filled gaps."""
    df = pd.read_csv(players_csv)
    if "interpolated" in df.columns:
        df = df[df["interpolated"] == 0]
    out = {}
    for r in df.itertuples():
        out.setdefault(int(r.player_id), {})[int(r.frame)] = {
            "frame": int(r.frame), "pid": int(r.player_id), "x0": float(r.x),
            "y0": float(r.y), "x1": float(r.x + r.w), "y1": float(r.y + r.h),
            "cx": float(r.cx), "cy": float(r.cy), "area": float(r.area), "interpolated": 0}
    return out


def replay(paths, video, fps=30.0, n_frames=None, lag=None, out_dir=None):
    """Run the live analysis again on a run's folder; returns (events, bounces, shots).

    Written to `out_dir` (default: the run's shot_analysis folder) as events.csv,
    bounces.csv and shots.csv.
    """
    from analysis.online_analysis import OnlineAnalysis
    from tracking.player_tracking import MAX_GAP_S, PlayerTracker
    from utils.court_converter import CourtConverter
    from utils.frame_times import FrameTimes, frame_times_beside
    from utils.paths import clip_hands

    summary_path = os.path.join(paths["clip_dir"], "realtime", "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    lag = lag if lag is not None else summary.get("ball_lag_frames", DEFAULT_LAG)

    final = final_positions(paths["ball_csv"])
    detections = player_detections(paths["players_csv"])
    last = max([*final, *(f for d in detections.values() for f in d), 0])
    n_frames = n_frames or summary.get("frames") or last + 1
    times = frame_times_beside(paths["ball_csv"])
    times = times if times.any_repeated else FrameTimes.identity()

    gaps = types.SimpleNamespace(max_gap=max(1, int(round(MAX_GAP_S * fps))))
    hands = dict(zip((1, 2), clip_hands(video)))
    analysis = OnlineAnalysis(CourtConverter(paths["court_csv"]), fps, hands,
                              lambda d: PlayerTracker._fill_gaps(gaps, d), threaded=False,
                              frame_times=lambda: times)
    for idx in range(n_frames):
        analysis.maybe_run(idx - lag, final, detections)
    analysis.finish(n_frames - 1, final, detections)
    events, bounces, shots = analysis.tables()

    out_dir = out_dir or paths["shots_dir"]
    os.makedirs(out_dir, exist_ok=True)
    events.to_csv(os.path.join(out_dir, "events.csv"), index=False)
    bounces.to_csv(os.path.join(out_dir, "bounces.csv"), index=False)
    shots.to_csv(os.path.join(out_dir, "shots.csv"), index=False)
    return events, bounces, shots


def main() -> None:
    from utils.paths import OUTPUT_ROOT, clip_paths

    parser = argparse.ArgumentParser(
        description="Run the real-time bounce and shot analysis again on a run's results")
    parser.add_argument("--video", required=True, help="the clip (only its name is used)")
    parser.add_argument("--output", default=os.path.join(OUTPUT_ROOT, "realtime"),
                        help="the runs' base folder (default: outputs/realtime)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--quiet", action="store_true", help="print no counts")
    args = parser.parse_args()
    paths = clip_paths(args.video, args.output)
    for key in ("ball_csv", "players_csv", "court_csv"):
        if not os.path.exists(paths[key]):
            raise SystemExit(f"Not found: {paths[key]}")
    _, bounces, shots = replay(paths, args.video, args.fps)
    print(f"Saved: {paths['shots_dir']}"
          + ("" if args.quiet else f"  ({len(bounces)} bounces, {len(shots)} shots)"))


if __name__ == "__main__":
    main()
