"""
utils/frame_times.py

When each frame of a clip was really taken.

Footage shot at 25 fps and delivered at 30 fps repeats one frame in six. The
frame index is then not the time: across a repeated frame the ball stands still
for one frame and catches up on the next, a sawtooth that no parabola follows
(the bounce detector splits such a track every six frames). The repeated frames
also carry no motion, so a detector reading the difference between frames
never finds the ball there.

A repeated frame differs from the one before only by compression noise, a few
hundredths of the usual difference. It is taken as repeated only when such
frames come in a regular cadence (one every N), so that a quiet moment of the
clip is never mistaken for one.

FrameTimes gives each frame its time in nominal frames: the unique frames are
spread evenly, a repeated frame shares the time of the one it repeats, and the
times stay within a frame of the index, so frame numbers keep their meaning.

Use (from project root):
    python utils/frame_times.py --video data/input15.mp4
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.paths import clip_paths

DIFF_SIZE = (480, 270)        # frames are compared at this size, in grey
REPEAT_RATIO = 0.2            # repeated: difference below this x the clip's median
IN_CADENCE_RATIO = 0.5        # ...or below this, on a frame where the cadence puts one
CADENCE = {
    "periods": range(2, 13),  # a repeated frame every N frames, N in this range
    "min_share": 0.6,         # ...at least this share of that phase repeats
    "min_in_phase": 0.8,      # ...and holds this share of all the repeated frames
    "min_count": 3,
}
TRACK_RATIO = 3.0             # track fallback: one phase misses this x the median


class FrameTimes:
    """Times of the frames of a clip, from which of them repeat the previous one."""

    def __init__(self, repeated):
        rep = np.asarray(repeated, bool).copy()
        if len(rep):
            rep[0] = False
        self.repeated = rep
        n = len(rep)
        unique = int((~rep).sum())
        scale = n / unique if unique else 1.0
        source = np.cumsum(~rep) - 1                     # index of the frame shown
        t = source * scale
        self.times = t + (np.mean(np.arange(n) - t) if n else 0.0)
        self.scale = scale
        self._t_unique = self.times[~rep]
        self._f_unique = np.flatnonzero(~rep).astype(float)

    @classmethod
    def identity(cls, n=0):
        return cls(np.zeros(n, bool))

    @property
    def any_repeated(self):
        return bool(self.repeated.any())

    def is_repeated(self, frames):
        f = np.asarray(frames, int)
        inside = (f >= 0) & (f < len(self.repeated))
        out = np.zeros(f.shape, bool)
        out[inside] = self.repeated[f[inside]]
        return out

    def time(self, frames):
        """Nominal time of each frame (beyond the known frames: one per frame)."""
        f = np.asarray(frames, float)
        n = len(self.times)
        if n == 0:
            return f.copy()
        out = np.interp(f, np.arange(n, dtype=float), self.times)
        out = np.where(f > n - 1, self.times[-1] + (f - (n - 1)), out)
        return np.where(f < 0, self.times[0] + f, out)

    def frame(self, times):
        """Frame index (with decimals) of nominal times: the inverse of time()."""
        t = np.asarray(times, float)
        if len(self._t_unique) < 2:
            return t.copy()
        out = np.interp(t, self._t_unique, self._f_unique)
        last_t, last_f = self._t_unique[-1], self._f_unique[-1]
        out = np.where(t > last_t, last_f + (t - last_t), out)
        first_t, first_f = self._t_unique[0], self._f_unique[0]
        return np.where(t < first_t, first_f + (t - first_t), out)


def find_cadence(candidates, params=None):
    """(period, phase) of the candidate repeats if they come one every N frames, else None."""
    p = params or CADENCE
    cand = np.asarray(candidates, bool)
    total = int(cand.sum())
    if total < p["min_count"]:
        return None
    idx = np.arange(len(cand))
    for period in p["periods"]:
        for phase in range(period):
            in_phase = idx % period == phase
            hit = int((cand & in_phase).sum())
            if (hit >= p["min_count"] and hit >= p["min_share"] * in_phase.sum()
                    and hit >= p["min_in_phase"] * total):
                return period, phase
    return None


def repeats_from_ratios(ratios, params=None):
    """Repeated frames from each frame's difference / the median difference.

    Only with a cadence: then a frame repeats if its difference is noise, or, where
    the cadence expects a repeat, if it is well below the usual one.
    """
    r = np.nan_to_num(np.asarray(ratios, float), nan=np.inf)
    cand = r < REPEAT_RATIO
    cadence = find_cadence(cand, params)
    if cadence is None:
        return np.zeros(len(r), bool)
    period, phase = cadence
    expected = np.arange(len(r)) % period == phase
    return cand | (expected & (r < IN_CADENCE_RATIO))


def difference_ratios(diffs):
    """Each difference over the clip's median difference (diffs[0] is ignored: NaN)."""
    d = np.asarray(diffs, float).copy()
    if len(d):
        d[0] = np.nan
    med = np.nanmedian(d) if np.isfinite(d).any() else np.nan
    return d / med if med and med > 0 else np.full(len(d), np.nan)


def frame_difference(gray, prev_gray):
    """Mean absolute difference of two grey frames already at DIFF_SIZE."""
    return float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean())


def small_gray(frame):
    import cv2
    return cv2.cvtColor(cv2.resize(frame, DIFF_SIZE, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def frame_differences(video_path):
    """Difference of every frame from the previous one (NaN for the first)."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    diffs, prev = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = small_gray(frame)
        diffs.append(np.nan if prev is None else frame_difference(g, prev))
        prev = g
    cap.release()
    return np.array(diffs)


class RepeatWatch:
    """The repeated frames of a clip as it plays, one frame at a time (real time).

    A frame is a candidate when its difference is noise next to the median of the
    recent ones; times() keeps the candidates once they follow a cadence. push()
    answers for the frame just fed: repeated only once the cadence is known.
    """

    def __init__(self, memory=300, check_every=30):
        self.memory = memory
        self.check_every = check_every
        self.ratios = []
        self.cadence = None
        self._diffs = []
        self._prev = None

    def push(self, frame=None, gray=None):
        """Feed the next frame (BGR, any size) or its grey at DIFF_SIZE; True if repeated."""
        g = gray if gray is not None else small_gray(frame)
        ratio = np.nan
        if self._prev is not None:
            d = frame_difference(g, self._prev)
            recent = self._diffs[-self.memory:]
            med = float(np.median(recent)) if len(recent) >= 10 else 0.0
            ratio = d / med if med > 0 else np.nan
            self._diffs.append(d)
        self._prev = g
        self.ratios.append(ratio)
        n = len(self.ratios)
        if self.cadence is None and n % self.check_every == 0:
            self.cadence = find_cadence(np.nan_to_num(np.array(self.ratios), nan=np.inf)
                                        < REPEAT_RATIO)
        return self.was_repeated(n - 1)

    def was_repeated(self, frame):
        """True if `frame` (already fed) repeats the one before, by the cadence known now."""
        if self.cadence is None or not 0 <= frame < len(self.ratios):
            return False
        period, phase = self.cadence
        limit = IN_CADENCE_RATIO if frame % period == phase else REPEAT_RATIO
        return bool(self.ratios[frame] < limit)

    def times(self):
        return FrameTimes(repeats_from_ratios(self.ratios))


def times_from_video(video_path):
    return FrameTimes(repeats_from_ratios(difference_ratios(frame_differences(video_path))))


def times_from_track(ball, n_frames=None, ratio=TRACK_RATIO, period=6):
    """Fallback without the video: a phase where the ball is missed far more often.

    The detector never finds the ball on a repeated frame, so with 25 fps footage
    one frame in six lacks a detection. Weaker than the video: used only when the
    frames CSV and the video are both missing.
    """
    f = np.asarray(ball["frame"], int)
    if len(f) < 10:
        return FrameTimes.identity(0 if n_frames is None else n_frames)
    n = int(n_frames if n_frames is not None else f.max() + 1)
    missing = np.setdiff1d(np.arange(f.min(), f.max() + 1), f)
    hist = np.bincount(missing % period, minlength=period)
    if hist.max() < ratio * max(np.median(hist), 1.0):
        return FrameTimes.identity(n)
    return FrameTimes(np.arange(n) % period == int(hist.argmax()))


def save_frame_times(times, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame({"frame": np.arange(len(times.repeated)),
                  "repeated": times.repeated.astype(int)}).to_csv(path, index=False)


def load_frame_times(path):
    df = pd.read_csv(path).sort_values("frame")
    rep = np.zeros(int(df["frame"].max()) + 1 if len(df) else 0, bool)
    rep[df["frame"].to_numpy(int)] = df["repeated"].to_numpy(bool)
    return FrameTimes(rep)


def frames_csv_beside(ball_csv):
    """The frames CSV in the folder of a ball CSV (ball_<clip>.csv -> frames_<clip>.csv)."""
    folder, name = os.path.split(ball_csv)
    stem = os.path.splitext(name)[0]
    stem = stem[len("ball_"):] if stem.startswith("ball_") else stem
    return os.path.join(folder, f"frames_{stem}.csv")


def frame_times_beside(ball_csv, ball=None):
    """FrameTimes of the clip of a ball CSV: the frames CSV beside it, else the track."""
    csv = frames_csv_beside(ball_csv)
    if os.path.exists(csv):
        return load_frame_times(csv)
    if ball is not None:
        return times_from_track(ball)
    return FrameTimes.identity()


def clip_frame_times(video, ball=None, output=None, compute=True):
    """The clip's FrameTimes: its frames CSV, else the video (cached), else the track."""
    paths = clip_paths(video, output) if output else clip_paths(video)
    csv = paths["frames_csv"]
    if os.path.exists(csv):
        return load_frame_times(csv)
    if compute and os.path.exists(video):
        times = times_from_video(video)
        save_frame_times(times, csv)
        return times
    if ball is not None:
        return times_from_track(ball)
    return FrameTimes.identity()


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the repeated frames of a clip")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default=None,
                        help="frames CSV (default: outputs/<clip>/ball_coordinates/"
                             "frames_<clip>.csv)")
    args = parser.parse_args()
    times = times_from_video(args.video)
    out = args.output or clip_paths(args.video)["frames_csv"]
    save_frame_times(times, out)
    n, r = len(times.repeated), int(times.repeated.sum())
    print(f"Saved: {out}  ({r} of {n} frames repeat the previous one"
          + (f", {n / max(n - r, 1):.3f} nominal frames per real frame)" if r else ")"))


if __name__ == "__main__":
    main()
