"""Build the motion ball detector dataset from public labelled tennis footage.

The crops are cut exactly as in build_ball_dataset.py (same online background, same
three channels, same augmentation), so a model trained on them runs unchanged in the
live pipeline. Only the labels and the clips come from outside the project, and none
of the project's clips is used: they all stay for evaluation.

Sources:
  racketvision  RacketVision (Dong et al., AAAI 2026; MIT licence), from
                `hf download linfeng302/RacketVision --repo-type dataset`:
                tennis/videos/<match>_<rally>.mp4 (1920x1080, 25-60 fps, one rally of
                5-10 s, the main broadcast camera) and
                tennis/all/<match>/csv/<rally>_ball.csv (Frame, Visibility, X, Y): one
                label every ~0.17 s. Splits from tennis/info/{train,val,test}.json.
  tracknet      TrackNet tennis (Huang et al., 2019): <root>/game<k>/Clip<j>/<nnnn>.jpg
                with a Label.csv per clip (file name, visibility, x, y, status),
                1280x720 at 30 fps, every frame labelled. Games 9 and 10 go to val.
                The frames are scaled to 1080 lines, the size of the ball the model sees.

The background of each clip starts from the median of the clip (seed), as a camera
that has been watching the court for a while, then runs as in the live pipeline. At
more than 40 fps the previous frame of the t-1 channel is the one ~1/30 s before, as
in the 30 fps footage the model runs on. Clips with a camera cut are skipped.

Usage (from project root):
    python training/build_external_ball_dataset.py --racketvision /data/RacketVision --inspect
    python training/build_external_ball_dataset.py --racketvision /data/RacketVision \
        --tracknet /data/TrackNet --out datasets/ball_motion_ext --preview
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tracking.ball_online import CropMaker
from tracking.ball_tracking import within_reach
from training.build_ball_dataset import PROC_HEIGHT, ClipWriter, _write_frame, write_yaml
from utils.background import OnlineBackground, camera_shift, median_stack
from utils.video import safe_fps

TARGET_FPS = 30.0          # the footage the model runs on
TARGET_HEIGHT = 1080       # ...and its size: smaller frames are scaled up to it
SEED_FRAMES = 21           # frames of the median that seeds the background
CUT_DIFF = 20.0            # mean grey change (0-255, at 192x108) between two frames: a cut
COPIES = 2                 # positive crops per labelled frame...
NEAR_COPIES = 3            # ...with the ball by a player (where the model fails most)
PERSON_CONF = 0.3          # person detector (players, ball kids, umpire): racket negatives
PERSON_IMGSZ = 1280        # ...and the positives by a player; the far player is small
TRACKNET_VAL_GAMES = (9, 10)


@dataclass
class ExtClip:
    """One labelled clip: frames read in order, labels {frame: (x, y) or None}."""
    name: str
    split: str | None          # "train", "val" or None (not written)
    fps: float
    n_frames: int
    labels: dict = field(default_factory=dict)
    video: str | None = None   # a video file...
    images: list | None = None  # ...or the frames as image files
    scale: float = 1.0         # frames and labels are scaled by this

    def frames(self):
        """(index, BGR frame at the target size) in order."""
        if self.video is not None:
            cap = cv2.VideoCapture(self.video)
            try:
                i = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield i, self._scaled(frame)
                    i += 1
            finally:
                cap.release()
        else:
            for i, path in enumerate(self.images):
                frame = cv2.imread(path)
                if frame is None:
                    break
                yield i, self._scaled(frame)

    def _scaled(self, frame):
        if self.scale == 1.0:
            return frame
        h, w = frame.shape[:2]
        size = (int(round(w * self.scale)), int(round(h * self.scale)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)


def _scale_for(height, target=TARGET_HEIGHT):
    return target / height if height and height < target else 1.0


def prev_step(fps, target=TARGET_FPS):
    """Frames back to the t-1 channel's frame: ~1/target s, at least one."""
    return max(1, int(round(fps / target)))


# ── sources ────────────────────────────────────────────────────────────────────

def read_racketvision_labels(csv_path, scale=1.0):
    """{frame: (x, y) or None} from a RacketVision <rally>_ball.csv."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    out = {}
    for r in df.itertuples():
        out[int(r.frame)] = (float(r.x) * scale, float(r.y) * scale) if int(r.visibility) else None
    return out


def racketvision_clips(root, sport="tennis", splits=("train", "val")):
    """The RacketVision clips of `sport`, with their split (test clips are left out)."""
    clips = []
    for split in splits:
        path = os.path.join(root, sport, "info", f"{split}.json")
        if not os.path.exists(path):
            print(f"  RacketVision: no {path}")
            continue
        with open(path) as f:
            pairs = json.load(f)
        for match, rally in pairs:
            video = os.path.join(root, sport, "videos", f"{match}_{rally}.mp4")
            csv_path = os.path.join(root, sport, "all", match, "csv", f"{rally}_ball.csv")
            if not (os.path.exists(video) and os.path.exists(csv_path)):
                continue
            cap = cv2.VideoCapture(video)
            fps = safe_fps(cap.get(cv2.CAP_PROP_FPS))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            scale = _scale_for(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
            clips.append(ExtClip(f"rv_{match}_{rally}", split, fps, n,
                                 read_racketvision_labels(csv_path, scale), video=video,
                                 scale=scale))
    return clips


def read_tracknet_labels(csv_path, names, scale=1.0):
    """{frame index: (x, y) or None} from a TrackNet Label.csv; `names` are the frame
    files in order (the CSV names them)."""
    df = pd.read_csv(csv_path)
    df.columns = [re.sub(r"[^a-z]", "", c.lower()) for c in df.columns]
    name_col = next(c for c in df.columns if "name" in c or "file" in c)
    vis_col = next(c for c in df.columns if c.startswith("visib"))
    x_col = next(c for c in df.columns if c.startswith("x"))
    y_col = next(c for c in df.columns if c.startswith("y"))
    index = {os.path.basename(n): i for i, n in enumerate(names)}
    out = {}
    for r in df.itertuples(index=False):
        i = index.get(os.path.basename(str(getattr(r, name_col))))
        if i is None:
            continue
        vis = getattr(r, vis_col)
        x, y = getattr(r, x_col), getattr(r, y_col)
        if pd.notna(vis) and int(vis) > 0 and pd.notna(x) and pd.notna(y):
            out[i] = (float(x) * scale, float(y) * scale)
        else:
            out[i] = None
    return out


def tracknet_clips(root, fps=30.0):
    """The TrackNet clips under `root` (any folder holding frames and a Label.csv)."""
    clips = []
    for label in sorted(glob.glob(os.path.join(root, "**", "Label.csv"), recursive=True)):
        folder = os.path.dirname(label)
        images = sorted(glob.glob(os.path.join(folder, "*.jpg")) +
                        glob.glob(os.path.join(folder, "*.png")))
        if not images:
            continue
        first = cv2.imread(images[0])
        if first is None:
            continue
        scale = _scale_for(first.shape[0])
        game = re.search(r"game\s*(\d+)", folder, re.IGNORECASE)
        split = "val" if game and int(game.group(1)) in TRACKNET_VAL_GAMES else "train"
        rel = os.path.relpath(folder, root).replace(os.sep, "_").replace(" ", "")
        clips.append(ExtClip(f"tn_{rel}", split, fps, len(images),
                             read_tracknet_labels(label, images, scale), images=images,
                             scale=scale))
    return clips


# ── one clip ───────────────────────────────────────────────────────────────────

def scan(clip):
    """(seed frames for the median, frames where the camera cuts, frame size)."""
    want = set(np.linspace(0, max(clip.n_frames - 1, 0), SEED_FRAMES).astype(int).tolist())
    seed, cuts, prev, size = [], [], None, None
    for i, frame in clip.frames():
        size = (frame.shape[1], frame.shape[0])
        small = cv2.cvtColor(cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None and float(np.abs(small - prev).mean()) > CUT_DIFF:
            cuts.append(i)
        prev = small
        if i in want:
            seed.append(frame)
    return seed, cuts, size


class PersonBoxes:
    """Person boxes (x, y, w, h) of a frame from a COCO detector, or none at all."""

    def __init__(self, weights):
        self.model = None
        if weights and weights != "none":
            from ultralytics import YOLO
            self.model = YOLO(weights)

    def __call__(self, frame):
        if self.model is None:
            return np.zeros((0, 4))
        res = self.model.predict(frame, imgsz=PERSON_IMGSZ, conf=PERSON_CONF, classes=[0],
                                 verbose=False)[0]
        xyxy = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        return np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]


def build_clip(clip, out_dir, rng, persons, copies=COPIES, near_copies=NEAR_COPIES,
               preview=0):
    """Cut the crops of one clip; returns the writer's counts or None if skipped."""
    seed, cuts, size = scan(clip)
    if size is None or len(seed) < 3:
        print(f"  {clip.name}: skipped, unreadable")
        return None
    if cuts:
        print(f"  {clip.name}: skipped, camera cut at frames {cuts[:5]}")
        return None
    W, H = size
    s = H / 1080
    proc = (int(round(W * PROC_HEIGHT / H)), PROC_HEIGHT)
    bg = OnlineBackground(clip.fps, (W, H), proc, roi=(0, 0, W, H), threaded=False)
    bg.seed(median_stack(seed))
    crops = CropMaker(bg.scale)
    hann = cv2.createHanningWindow(proc, cv2.CV_32F)
    writer = ClipWriter(out_dir, clip.name, rng, preview)
    step = prev_step(clip.fps)
    past = []                              # (frame, shift) of the last `step` frames
    for f, frame in clip.frames():
        small = cv2.resize(frame, proc, interpolation=cv2.INTER_AREA)
        snap = bg.snapshot
        shift = camera_shift(snap.small_gray, small, hann)
        if f in clip.labels and len(past) >= step:
            prev, prev_shift = past[-step]
            value = clip.labels[f]
            players = persons(frame)
            n_pos = None
            if value is not None:
                n_pos = near_copies if within_reach(value[0], value[1], players) else copies
            _write_frame(writer, crops, snap, frame, prev, shift, prev_shift, f, clip.split,
                         "manual", value, players, rng, s, n_pos=n_pos)
        bg.feed(f, frame, small, shift=shift)
        past = (past + [(frame, shift)])[-step:]
    writer.save_preview()
    return writer.count


_PERSONS = None          # one person detector per worker process


def _work(job):
    """Worker: build one clip (k, clip, out_dir, seed, persons weights, copies, near, preview)."""
    global _PERSONS
    k, clip, out_dir, seed, weights, copies, near_copies, preview = job
    if _PERSONS is None:
        cv2.setNumThreads(1)
        _PERSONS = PersonBoxes(weights)
    rng = np.random.default_rng([seed, k])
    try:
        return k, build_clip(clip, out_dir, rng, _PERSONS, copies, near_copies, preview)
    except Exception as exc:                       # one bad clip does not stop the rest
        print(f"  {clip.name}: failed ({exc})")
        return k, None


def limit_clips(clips, n):
    """At most `n` clips, with train and val in their proportion (at least one of each)."""
    if not n or n >= len(clips):
        return clips
    by_split = {}
    for c in clips:
        by_split.setdefault(c.split, []).append(c)
    val = by_split.get("val", [])
    n_val = min(len(val), max(1, round(n * len(val) / len(clips)))) if val else 0
    rest = [c for c in clips if c.split != "val"][:n - n_val]
    return rest + val[:n_val]


def build_all(clips, out_dir, seed=0, persons="yolo11s.pt", copies=COPIES,
              near_copies=NEAR_COPIES, preview=False, workers=1):
    """Build every clip, in `workers` processes; returns (totals, skipped)."""
    jobs = [(k, clip, out_dir, seed, persons, copies, near_copies,
             32 if preview and k % 50 == 0 else 0) for k, clip in enumerate(clips)]
    total = {"train": [0, 0], "val": [0, 0]}
    skipped = 0
    if workers > 1:
        # One thread per process: the parallelism is by clip, and every process asking
        # BLAS and OpenCV for all the cores runs out of memory.
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            results = pool.map(_work, jobs)
            done = 0
            for _k, count in results:
                done += 1
                skipped += _add(total, count)
                if done % 25 == 0:
                    print(f"  {done}/{len(clips)} clips done", flush=True)
    else:
        for job in jobs:
            k, count = _work(job)
            skipped += _add(total, count)
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(clips)} clips done", flush=True)
    return total, skipped


def _add(total, count):
    if count is None:
        return 1
    for split in total:
        total[split][0] += count[split][0]
        total[split][1] += count[split][1]
    return 0


def inspect(clips, out_csv=None):
    """Frame rate, size, label density and cuts of every clip, without writing crops."""
    rows = []
    for clip in clips:
        _, cuts, size = scan(clip)
        visible = sum(v is not None for v in clip.labels.values())
        rows.append({"clip": clip.name, "split": clip.split, "fps": round(clip.fps, 2),
                     "width": size[0] if size else None, "height": size[1] if size else None,
                     "scale": round(clip.scale, 3), "frames": clip.n_frames,
                     "labels": len(clip.labels), "visible": visible, "cuts": len(cuts)})
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    if df.empty:
        print("No clips found.")
        return df
    usable = df[df["cuts"] == 0]
    print(f"{len(df)} clips, {len(usable)} without a camera cut")
    print("frame rates:", df["fps"].value_counts().to_dict())
    print("sizes:", df.groupby(["width", "height"]).size().to_dict())
    print(f"labels: {df['labels'].sum()} ({df['visible'].sum()} with the ball visible), "
          f"{df['labels'].sum() / max(df['frames'].sum(), 1):.0%} of the frames; "
          f"usable clips: {usable['visible'].sum()} visible labels "
          f"(train {usable.loc[usable['split'] == 'train', 'visible'].sum()}, "
          f"val {usable.loc[usable['split'] == 'val', 'visible'].sum()})")
    return df


def main():
    parser = argparse.ArgumentParser(description="Motion ball detector dataset from public footage")
    parser.add_argument("--racketvision", default=None, help="root of the RacketVision download")
    parser.add_argument("--tracknet", default=None, help="root of the TrackNet tennis dataset")
    parser.add_argument("--out", default="datasets/ball_motion_ext")
    parser.add_argument("--persons", default="yolo11s.pt",
                        help="COCO weights for the person boxes, or 'none'")
    parser.add_argument("--copies", type=int, default=COPIES)
    parser.add_argument("--near-copies", type=int, default=NEAR_COPIES)
    parser.add_argument("--max-clips", type=int, default=None, help="per source (a quick test)")
    parser.add_argument("--inspect", action="store_true",
                        help="only print frame rates, sizes, labels and cuts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="clips built in parallel")
    parser.add_argument("--preview", action="store_true", help="contact sheets of a few clips")
    args = parser.parse_args()

    clips = []
    if args.racketvision:
        clips += limit_clips(racketvision_clips(args.racketvision), args.max_clips)
    if args.tracknet:
        clips += limit_clips(tracknet_clips(args.tracknet), args.max_clips)
    if not clips:
        raise SystemExit("No clips: give --racketvision and/or --tracknet")
    print(f"{len(clips)} clips")
    os.makedirs(args.out, exist_ok=True)
    if args.inspect:
        inspect(clips, os.path.join(args.out, "inspect.csv"))
        return

    total, skipped = build_all(clips, args.out, args.seed, args.persons, args.copies,
                               args.near_copies, args.preview, args.workers)
    print(f"Skipped {skipped} clips. Total: "
          + ", ".join(f"{k} {v[0]} positives / {v[1]} negatives" for k, v in total.items()))
    print(f"Dataset config -> {write_yaml(args.out)}")


if __name__ == "__main__":
    main()
