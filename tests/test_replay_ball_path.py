"""Choosing the ball's path again from a finished real-time run."""

import json
import os

import pandas as pd

from analysis.shot_analysis import _synthetic_court_csv
from evaluation.replay_ball_path import (
    compare_csv,
    current_players,
    refill_positions,
    replay_clip,
    replay_run,
)
from tracking.ball_tracking import BALL_COLUMNS, CANDIDATE_COLUMNS
from utils.paths import clip_paths


def _run(root, n=60, clip="input7"):
    """A run folder with one clip: a ball flying down the court, a still false ball."""
    p = clip_paths(clip + ".mp4", str(root))
    for key in ("court_csv", "players_csv", "ball_candidates_csv"):
        os.makedirs(os.path.dirname(p[key]), exist_ok=True)
    os.makedirs(os.path.join(p["clip_dir"], "realtime"), exist_ok=True)
    _synthetic_court_csv(p["court_csv"])
    with open(os.path.join(p["clip_dir"], "realtime", "summary.json"), "w") as f:
        json.dump({"video_fps": 30.0}, f)
    pd.DataFrame([(f, stage, 1.0) for f in range(n) for stage in ("ball", "ball_path")],
                 columns=["frame", "stage", "ms"]).to_csv(
        os.path.join(p["clip_dir"], "realtime", "timings.csv"), index=False)
    pd.DataFrame([(f, 1, 900, 680, 60, 170, 0) for f in range(n)],
                 columns=["frame", "player_id", "x", "y", "w", "h", "interpolated"]).to_csv(
        p["players_csv"], index=False)
    rows = []
    for f in range(n):
        x, y = 940 + 0.5 * f, 330 + 6.0 * f
        rows.append((f, x - 5, y - 5, x + 5, y + 5, 0.8, 0.6, "crop"))
        rows.append((f, 1395, 495, 1405, 505, 0.5, 0.0, "search"))     # off the court
    pd.DataFrame(rows, columns=CANDIDATE_COLUMNS).to_csv(p["ball_candidates_csv"], index=False)
    pd.DataFrame([(f, int(940 + 0.5 * f) - 5, int(330 + 6 * f) - 5, 10, 10,
                   940 + 0.5 * f, 330 + 6.0 * f, 100, 0) for f in range(n - 16)],
                 columns=BALL_COLUMNS).to_csv(p["ball_csv"], index=False)
    return p


def test_the_players_are_the_last_boxes_of_the_last_frames():
    det = {1: {10: (1, 2, 3, 4)}, 2: {7: (5, 6, 7, 8)}}
    assert current_players(det, 10) == {1: (1, 2, 3, 4)}
    assert current_players(det, 12) == {1: (1, 2, 3, 4)}
    assert current_players(det, 13) == {}


def test_the_refill_reuses_the_real_positions_of_the_run(tmp_path):
    p = _run(tmp_path)
    boxes = refill_positions(p["ball_csv"])
    assert boxes[0] == (935.0, 325.0, 945.0, 335.0) and len(boxes) == 44


def test_the_replayed_path_follows_the_flying_ball(tmp_path):
    p = _run(tmp_path)
    rows, stats = replay_clip(p, video_dirs=())
    real = {r[0]: r for r in rows if r[5] == 0}
    assert stats["fps"] == 30.0 and len(real) >= 55
    assert all(abs((r[1] + r[3]) / 2 - (940 + 0.5 * f)) < 1 for f, r in real.items())


def test_a_replayed_run_is_written_beside_and_compared(tmp_path):
    _run(tmp_path / "run")
    stats = replay_run(str(tmp_path / "run"), str(tmp_path / "out"), analysis=False,
                       check=True, quiet=True)
    assert list(stats["clip"]) == ["input7"]
    out = clip_paths("input7.mp4", str(tmp_path / "out"))
    assert os.path.exists(out["ball_csv"]) and os.path.exists(out["players_csv"])
    differ, frames = compare_csv(out["ball_csv"], out["ball_csv"])
    assert differ == 0 and frames == len(pd.read_csv(out["ball_csv"]))
