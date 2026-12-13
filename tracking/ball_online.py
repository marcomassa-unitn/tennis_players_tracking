"""Causal ball tracking for the real-time pipeline: a small detector on crops.

The model reads three channels, built the same way for training
(training/build_ball_dataset.py) and here:

    gray t,   difference from the background at t,   the same at t - 1

The difference shows the ball as a small bright dot whatever the colour of the
court; the grey image tells the ball from a racket or a shoe; the previous
difference gives the direction of motion. Crops are CROP x CROP at full
resolution, so the ~15 px ball keeps its size.

OnlineBallTracker is a two-state machine:
  TRACKING  a constant-acceleration Kalman filter predicts the ball, and the model
            runs on one crop centred on the prediction. A detection is accepted
            inside the Mahalanobis gate, or anywhere in the crop if it is very
            confident (a racket hit changes the velocity at once). After
            MAX_COAST frames without the ball it goes to SEARCH.
  SEARCH    the model runs on crops over the court: every tile of the court region
            (GPU), or only the ball-sized blobs of the difference (CPU). Two
            consistent detections within ACQUIRE_FRAMES start a new track.

Every detection is also returned as a candidate row (ball_tracking.CANDIDATE_COLUMNS),
and the fixed-lag path search of ball_tracking.OnlinePathDP picks the ball among
them, as the offline tracker does over the whole clip.
"""

from __future__ import annotations

import cv2
import numpy as np

from tracking.ball_model import CROP, NMS_IOU, _nms
from tracking.ball_tracking import (
    BLOB_MAX_AREA,
    BLOB_MAX_ELONGATION,
    BLOB_MIN_AREA,
    MAX_SPEED_PX,
    MIN_MOTION,
    court_pixels,
    motion_fraction,
    tile_origins,
    within_reach,
)
from utils.background import jitter_diff, subpix_crop

DIFF_GAIN = 2.0            # differences are small: x2 uses more of the 0-255 range
DIFF_THRESH = 30           # (before the gain) foreground for the blob proposals
SEARCH_OVERLAP = 32        # px between court tiles in SEARCH
MAX_BLOB_PROPOSALS = 4     # CPU search: crops around the most contrasted blobs
MAX_COAST = 3              # frames predicted without a detection before SEARCH
GATE_CHI2 = 13.8           # 2 dof, 99.9 %
MIN_GATE_PX = 25           # always accept a detection this close to the prediction
STRONG_CONF = 0.6          # accepted anywhere in the crop: a hit changed the velocity...
STRONG_MIN_MOTION = 0.2    # ...if that much of it moved since the previous frame
ACQUIRE_CONF = 0.3         # SEARCH: detections weaker than this start nothing
ACQUIRE_FRAMES = 3         # ...two of them this close in time start a track
REACH_Q_GAIN = 10.0        # process noise x this near a player (contacts)
ROI_DIFF_MIN_CROPS = 4     # more crops than this: one difference over the ROI, sliced
REFILL_KEEP = 60           # frames a missed crop is kept for a second look (see refill)
REFILL_CONF = 0.05         # ...which accepts weaker detections...
REFILL_RADIUS_PX = 30      # ...but only this close to where the ball must be
COLOUR_MIN_MOTION = 0.3    # a colour detection must have moved this much to steer
ROI_MARGIN = 64            # px around the court region kept at full resolution
HIGH_WAIT_S = 3.0          # a ball lost above the court is looked for where it left
                           # for this long: it went out of the picture and falls back
HIGH_SPREAD = 1            # ...on that many crops each side of where it was lost
OUT_TOP_PX = 20            # lost where the ball was heading this close to (or past) the
                           # top edge, going up: it is out of the picture, and...
OUT_CORRIDOR_PX = 320      # ...comes back down within this many px (1080p) sideways of
OUT_CORRIDOR_GROWTH_PX = 3  # where it left, moved on at its sideways speed, plus this
                           # per frame: a ball in flight never turns back sideways
PLAYER_MARGIN = 0.15       # the colour fallback runs only inside a player's box grown
                           # by this: the ball is part of the player's silhouette


def court_roi(conv, width, height, margin=ROI_MARGIN, min_size=CROP):
    """(x0, y0, x1, y1): where the ball can be, at least one crop wide and high.

    The court and its run-off (ball_tracking.court_pixels) plus `margin`, inside
    the frame. Training crops and live crops both come from this region.
    """
    x0, x1, y0, y1 = court_pixels(conv)
    roi = [int(max(0, x0 - margin)), int(max(0, y0 - margin)),
           int(min(width, x1 + margin)), int(min(height, y1 + margin))]
    for a, b, lim in ((0, 2, width), (1, 3, height)):
        if roi[b] - roi[a] < min_size:
            roi[a] = max(0, min(roi[a], lim - min_size))
            roi[b] = min(lim, roi[a] + min_size)
    return tuple(roi)


def track_region(conv, width, height, margin=ROI_MARGIN, min_size=CROP):
    """(x0, y0, x1, y1): where a ball already followed is still looked for.

    The court region of court_roi, up to the top of the picture: a high ball, a lob
    above all, is projected far above the court it flies over. Only the SEARCH for a
    lost ball keeps to court_roi, where the crowd and the boards cannot fool it.
    """
    x0, _, x1, y1 = court_roi(conv, width, height, margin, min_size)
    return (x0, 0, x1, y1)


def inside_player(x, y, players, margin=PLAYER_MARGIN):
    """True if (x, y) lies in a player's box grown by `margin` of its size."""
    for px, py, w, h in players:
        if (px - margin * w <= x <= px + w + margin * w
                and py - margin * h <= y <= py + h + margin * h):
            return True
    return False


def pack_channels(gray, diff_t, diff_tm1, gain=DIFF_GAIN):
    """Model input as an OpenCV (BGR-order) image: (diff t-1, diff t, gray).

    Ultralytics and OnnxBackend flip it to RGB, so the network sees
    (gray, diff t, diff t-1).
    """
    if gain != 1.0:
        diff_t = cv2.convertScaleAbs(diff_t, alpha=gain)
        diff_tm1 = cv2.convertScaleAbs(diff_tm1, alpha=gain)
    return cv2.merge([diff_tm1, diff_t, gray])


class CropMaker:
    """Builds model crops of a frame against a background snapshot.

    Crops are placed in background coordinates (the snapshot's ROI), so the
    background is sliced exactly; the frame is sampled at the same place moved by
    the camera shift. `scale` converts the shift from processing to full-res px.
    """

    def __init__(self, scale, size=CROP):
        self.scale = scale
        self.size = size

    def clamp(self, snap, x0, y0):
        """Top-left corner of a crop moved inside the snapshot's ROI."""
        rx0, ry0, rx1, ry1 = snap.roi
        x0 = int(round(min(max(x0, rx0), rx1 - self.size)))
        y0 = int(round(min(max(y0, ry0), ry1 - self.size)))
        return max(x0, rx0), max(y0, ry0)

    def frame_crop(self, frame, x0, y0, shift):
        dx, dy = shift[0] / self.scale, shift[1] / self.scale
        return subpix_crop(frame, x0 + dx, y0 + dy, self.size, self.size)

    def diff(self, snap, frame, x0, y0, shift):
        """(difference, BGR crop) at background position (x0, y0)."""
        img = self.frame_crop(frame, x0, y0, shift)
        lo, hi = snap.full_crop(x0, y0, self.size)
        return jitter_diff(img, lo, hi), img

    def channels(self, snap, frame, prev, x0, y0, shift, prev_shift):
        """Model crop at (x0, y0): the current frame and the previous one."""
        d_t, img = self.diff(snap, frame, x0, y0, shift)
        d_tm1 = d_t if prev is None else self.diff(snap, prev, x0, y0, prev_shift)[0]
        return pack_channels(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), d_t, d_tm1)


class Kalman:
    """Constant-acceleration Kalman filter on the image position (px, frames)."""

    F = np.array([[1, 0, 1, 0, 0.5, 0], [0, 1, 0, 1, 0, 0.5], [0, 0, 1, 0, 1, 0],
                  [0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], float)
    Hm = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], float)

    def __init__(self, xy, v=(0.0, 0.0), scale=1.0):
        s = scale
        self.x = np.array([xy[0], xy[1], v[0], v[1], 0.0, 0.0], float)
        self.P = np.diag([4.0, 4.0, 400.0, 400.0, 25.0, 25.0]) * s * s
        self.Q = np.diag([1.0, 1.0, 4.0, 4.0, 1.0, 1.0]) * s * s
        self.R = np.diag([4.0, 4.0]) * s * s

    def predict(self, q_gain=1.0):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q * q_gain
        return self.x[:2].copy()

    def mahalanobis2(self, z):
        S = self.Hm @ self.P @ self.Hm.T + self.R
        y = np.asarray(z, float) - self.x[:2]
        return float(y @ np.linalg.solve(S, y))

    def update(self, z):
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.x[:2])
        self.P = (np.eye(6) - K @ self.Hm) @ self.P


class OnlineBallTracker:
    """See the module docstring. One call of step() per frame.

    backend: a tracking.ball_model backend. scale: processing -> full-res factor of
    the camera shift (OnlineBackground.scale). search: "tiles" (every court tile,
    for a GPU) or "blobs" (crops on the ball-sized blobs only, for a CPU).
    search_every: run SEARCH on one frame in this many. search_roi: the region of the
    blind SEARCH (court_roi; default the background's whole region), while a followed
    ball is tracked over the whole background region (track_region). fps: for the
    time a ball lost high is waited for.
    """

    TRACKING, SEARCH = "tracking", "search"

    def __init__(self, backend, scale, frame_height=1080, search="tiles", search_every=1,
                 crop=CROP, fallback=None, search_roi=None, fps=30.0):
        self.backend = backend
        self.fallback = fallback       # colour detector for the ball by a player (or None)
        self.n_fallback = 0            # crops run through it so far
        self.crops = CropMaker(scale, crop)
        self.size = crop
        self.s = frame_height / 1080
        self.search = search
        self.search_every = max(1, int(search_every))
        self.state = self.SEARCH
        self.kf = None
        self.misses = 0
        self.tentative = []            # SEARCH: [(frame, cx, cy, conf)]
        self.prev = self.prev_gray = None
        self.prev_shift = (0.0, 0.0)
        self.prev_idx = None
        self.last_crops = []           # (x0, y0) of the crops of the last frame (overlay)
        self.n_crops = 0               # crops run through the model so far
        self._roi_cache = None         # ((frame, background version, ROI), ROI difference)
        self._last_batch = []          # model input of the last _detect call
        self.missed = {}               # frame -> crops of a TRACKING frame without the ball
        self.n_refilled = 0
        self.search_roi = search_roi
        self.high_wait = max(1, int(round(HIGH_WAIT_S * fps)))
        self.lost_high = None          # (frame lost, cx, cy): a ball that left at the top
        self.n_high_found = 0
        self.out_top = None            # (frame, cx, vx): ...out of the picture there
        self.n_off_corridor = 0        # SEARCH detections dropped as off its way back
        self.last_seen = None          # (frame, cx, cy) of the last detection followed
        self.last_vel = None           # its velocity (px/frame), from the Kalman filter
        self.last_players = ()         # the player boxes then
        self.reach = None              # ball_reach.BallReach, once the court is known
        self.still = None              # ball_tracking.StillSpots of the path search
        self.body = None               # ...and its BodySpots
        self.players = ()              # player boxes of the current frame
        self.n_refused = 0             # SEARCH detections the ball could not reach

    def set_search_roi(self, roi):
        self.search_roi = roi

    def set_still(self, still):
        """Never follow what the path search found standing still (StillSpots)."""
        self.still = still

    def set_body(self, body):
        """Never follow a place on a player's body the path search found (BodySpots)."""
        self.body = body

    def _moves(self, frame_idx, det):
        """False on a known still spot (a camera lens, a head in the crowd) or on a
        known place of a player's body (their head)."""
        cx, cy = (det[0] + det[2]) / 2, (det[1] + det[3]) / 2
        if self.still is not None and self.still.is_still(frame_idx, cx, cy, self.players):
            return False
        return self.body is None or not self.body.on_spot(cx, cy, self.players)

    def set_reach(self, reach):
        """After a loss, start again only where the ball can be (ball_reach)."""
        self.reach = reach

    def _reachable(self, frame_idx, det):
        """Can the ball lost at last_seen be at detection `det` now?"""
        if self.reach is None or self.last_seen is None:
            return True
        f, cx, cy = self.last_seen
        ok = self.reach.allowed((cx, cy), ((det[0] + det[2]) / 2, (det[1] + det[3]) / 2),
                                frame_idx - f, self.last_vel, self.last_players)
        self.n_refused += not ok
        return ok

    def _on_way_back(self, frame_idx, det):
        """Can a ball that went out at the top be at detection `det` now?

        Above the picture nothing hits it: it comes back down about where it left,
        moved on at the sideways speed it had (perspective and drag aside). Anything
        far to the side is something else (a spectator in the stands).
        """
        if self.out_top is None:
            return True
        f, x, vx = self.out_top
        dt = frame_idx - f
        off = abs((det[0] + det[2]) / 2 - (x + vx * dt))
        return off <= (OUT_CORRIDOR_PX + OUT_CORRIDOR_GROWTH_PX * dt) * self.s

    def _search_region(self, snap):
        """The blind SEARCH region inside the background region (background coords)."""
        if self.search_roi is None:
            return snap.roi
        a, b = snap.roi, self.search_roi
        r = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
        return r if r[2] - r[0] >= self.size and r[3] - r[1] >= self.size else snap.roi

    def _in_search_region(self, snap, y, shift):
        """True if frame row y lies at or below the top of the SEARCH region."""
        return y - shift[1] / self.crops.scale >= self._search_region(snap)[1]

    # ── proposals ────────────────────────────────────────────────────────────

    def _tiles(self, snap):
        rx0, ry0, rx1, ry1 = self._search_region(snap)
        return [(rx0 + x, ry0 + y) for x, y in
                tile_origins(rx1 - rx0, ry1 - ry0, self.size, SEARCH_OVERLAP)]

    def _blob_proposals(self, snap, frame, shift, players, small_diff=None):
        """Crops centred on the most contrasted ball-sized blobs of the ROI.

        small_diff: the difference at processing scale (background coordinates)
        that the player tracker has just computed; without it the difference is
        computed here over the ROI at full resolution (slower).
        """
        rx0, ry0, rx1, ry1 = self._search_region(snap)
        k = self.crops.scale                     # processing px per full-res px
        dx, dy = shift[0] / k, shift[1] / k
        if small_diff is not None:
            x0, y0 = int(rx0 * k), int(ry0 * k)
            diff = small_diff[y0:int(np.ceil(ry1 * k)), x0:int(np.ceil(rx1 * k))]
            to_full, ox, oy = 1.0 / k, x0 / k, y0 / k
            s2 = (self.s * k) ** 2
        else:
            img = subpix_crop(frame, rx0 + dx, ry0 + dy, rx1 - rx0, ry1 - ry0)
            lo, hi = (bg[ry0 - snap.roi[1]:ry1 - snap.roi[1], rx0 - snap.roi[0]:rx1 - snap.roi[0]]
                      for bg in (snap.full_lo, snap.full_hi))
            diff = jitter_diff(img, lo, hi)
            to_full, ox, oy = 1.0, rx0, ry0
            s2 = self.s * self.s
        mask = (diff >= DIFF_THRESH).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for x, y, w, h, area in stats[1:n]:
            if not (max(1.0, BLOB_MIN_AREA * s2) <= area <= BLOB_MAX_AREA * s2):
                continue
            if max(w, h) > BLOB_MAX_ELONGATION * max(1, min(w, h)):
                continue
            cx = ox + (x + w / 2) * to_full + dx
            cy = oy + (y + h / 2) * to_full + dy
            if within_reach(cx, cy, players):
                continue
            found.append((float(diff[y:y + h, x:x + w].max()) * area, cx, cy))
        found.sort(reverse=True)
        origins = []
        for _, cx, cy in found[:MAX_BLOB_PROPOSALS]:
            o = self.crops.clamp(snap, cx - dx - self.size / 2, cy - dy - self.size / 2)
            if o not in origins:
                origins.append(o)
        return origins

    # ── detection ────────────────────────────────────────────────────────────

    def _roi_diff(self, snap, frame, shift):
        """(gray, difference) of the whole ROI of this frame, in background coordinates."""
        rx0, ry0, rx1, ry1 = snap.roi
        dx, dy = shift[0] / self.crops.scale, shift[1] / self.crops.scale
        img = subpix_crop(frame, rx0 + dx, ry0 + dy, rx1 - rx0, ry1 - ry0)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), jitter_diff(img, snap.full_lo, snap.full_hi)

    def _batch(self, snap, frame, origins, shift, frame_idx):
        """The model crops at `origins`.

        A few crops are cut one by one. For many (the court tiles of SEARCH) the
        difference is computed once over the ROI and sliced, and kept: it is the
        t - 1 channel of the next frame.
        """
        if len(origins) <= ROI_DIFF_MIN_CROPS:
            return [self.crops.channels(snap, frame, self.prev, x0, y0, shift, self.prev_shift)
                    for x0, y0 in origins]
        gray, d_t = self._roi_diff(snap, frame, shift)
        key = (frame_idx - 1, snap.version, snap.roi)
        if self._roi_cache is not None and self._roi_cache[0] == key:
            d_tm1 = self._roi_cache[1]
        elif self.prev is not None:
            d_tm1 = self._roi_diff(snap, self.prev, self.prev_shift)[1]
        else:
            d_tm1 = d_t
        self._roi_cache = ((frame_idx, snap.version, snap.roi), d_t)
        rx0, ry0 = snap.roi[0], snap.roi[1]
        n = self.size
        return [pack_channels(gray[y0 - ry0:y0 - ry0 + n, x0 - rx0:x0 - rx0 + n],
                              d_t[y0 - ry0:y0 - ry0 + n, x0 - rx0:x0 - rx0 + n],
                              d_tm1[y0 - ry0:y0 - ry0 + n, x0 - rx0:x0 - rx0 + n])
                for x0, y0 in origins]

    def _detect(self, snap, frame, origins, shift, frame_idx=None):
        """Detections (x1, y1, x2, y2, conf) in frame px over the crops at `origins`."""
        if not origins:
            return []
        batch = self._batch(snap, frame, origins, shift, frame_idx)
        self._last_batch = batch
        self.n_crops += len(batch)
        dx, dy = shift[0] / self.crops.scale, shift[1] / self.crops.scale
        boxes, scores = [], []
        for (x0, y0), dets in zip(origins, self.backend.detect(batch)):
            for x1, y1, x2, y2, conf in dets:
                boxes.append((x1 + x0 + dx, y1 + y0 + dy, x2 + x0 + dx, y2 + y0 + dy))
                scores.append(conf)
        if len(origins) > 1 and boxes:
            return _nms(np.array(boxes), scores, 0.0, NMS_IOU)
        return [(*b, c) for b, c in zip(boxes, scores)]

    def _detect_colour(self, frame, centres):
        """The colour fallback on plain frame crops centred on `centres` (frame px).

        By a player the difference shows the player too, and the motion model
        misses the ball there most; a detector trained on colour images sees a
        yellow ball against a shirt or a racket. It is far bigger, so it only
        runs where the motion model found nothing near a player.
        """
        if self.fallback is None or not centres:
            return []
        h, w = frame.shape[:2]
        origins = []
        for cx, cy in centres:
            o = (int(np.clip(cx - self.size / 2, 0, w - self.size)),
                 int(np.clip(cy - self.size / 2, 0, h - self.size)))
            if o not in origins:
                origins.append(o)
        batch = [frame[y0:y0 + self.size, x0:x0 + self.size] for x0, y0 in origins]
        self.n_fallback += len(batch)
        boxes, scores = [], []
        for (x0, y0), dets in zip(origins, self.fallback.detect(batch)):
            for x1, y1, x2, y2, conf in dets:
                boxes.append((x1 + x0, y1 + y0, x2 + x0, y2 + y0))
                scores.append(conf)
        if not boxes:
            return []
        return _nms(np.array(boxes), scores, 0.0, NMS_IOU)

    # ── state machine ────────────────────────────────────────────────────────

    def _start(self, frame_idx, det, v=None):
        self.kf = Kalman(((det[0] + det[2]) / 2, (det[1] + det[3]) / 2),
                         (0.0, 0.0) if v is None else v, self.s)
        self.state, self.misses, self.tentative = self.TRACKING, 0, []
        self.lost_high = self.out_top = None
        self.last_seen = (frame_idx, (det[0] + det[2]) / 2, (det[1] + det[3]) / 2)
        self.last_vel, self.last_players = v, ()

    def _look_where_lost(self, frame_idx, frame, gray, snap, shift):
        """SEARCH for a ball that left at the top: crops where it was last seen.

        It went up out of the picture (or out of reach of the model, against the
        crowd), and comes down about where it left. One detection there is enough to
        follow it again. Returns (detection or None, candidate rows).
        """
        f_lost, cx, cy = self.lost_high
        if frame_idx - f_lost > self.high_wait:
            self.lost_high = self.out_top = None
            return None, []
        dx, dy = shift[0] / self.crops.scale, shift[1] / self.crops.scale
        step = self.size - SEARCH_OVERLAP
        origins = []
        for k in range(-HIGH_SPREAD, HIGH_SPREAD + 1):
            o = self.crops.clamp(snap, cx - dx + k * step - self.size / 2, cy - dy - self.size / 2)
            if o not in origins:
                origins.append(o)
        self.last_crops = origins
        dets = self._detect(snap, frame, origins, shift, frame_idx)
        rows = self._rows(frame_idx, dets, gray, "high")
        good = [d for d, r in zip(dets, rows) if d[4] >= ACQUIRE_CONF and r[6] >= MIN_MOTION
                and self._moves(frame_idx, d)]
        if not good:
            return None, rows
        best = max(good, key=lambda d: d[4])
        self._start(frame_idx, best)
        self.n_high_found += 1
        return best, rows

    def _acquire(self, frame_idx, dets, rows):
        """SEARCH: start a track on a confident detection or two consistent ones.

        Only on moving ones: a still ball-like thing (a ball kid's cap, a ball in a
        pocket) would hold the track there and keep the search from the real ball.
        """
        good = [d for d, r in zip(dets, rows) if d[4] >= ACQUIRE_CONF and r[6] >= MIN_MOTION
                and self._moves(frame_idx, d)]
        # ...and only where the ball lost a moment ago can be by now (ball_reach): a
        # confident detection on the other player's head is no reason to jump there.
        good = [d for d in good if self._reachable(frame_idx, d)]
        self.tentative = [t for t in self.tentative if frame_idx - t[0] <= ACQUIRE_FRAMES]
        if not good:
            return None
        best = max(good, key=lambda d: d[4])
        cx, cy = (best[0] + best[2]) / 2, (best[1] + best[3]) / 2
        if best[4] >= STRONG_CONF:
            self._start(frame_idx, best)
            return best
        for f, tx, ty, _ in reversed(self.tentative):
            gap = frame_idx - f
            if 0 < gap and np.hypot(cx - tx, cy - ty) <= MAX_SPEED_PX * self.s * gap:
                self._start(frame_idx, best, ((cx - tx) / gap, (cy - ty) / gap))
                return best
        self.tentative.append((frame_idx, cx, cy, best[4]))
        return None

    def step(self, frame_idx, frame, snap, shift=(0.0, 0.0), players=(), small_diff=None):
        """Process one frame. Returns (live, candidates).

        live: {"cx", "cy", "detected", "state"} or None (no track). candidates:
        [(frame, x1, y1, x2, y2, conf, motion, source), ...] of this frame.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        live, rows = None, []
        self.players = tuple(players)
        if snap is not None and snap.full is not None:
            if self.state == self.TRACKING:
                gap = 1 if self.prev_idx is None else max(1, frame_idx - self.prev_idx)
                live, rows = self._track(frame_idx, frame, gray, snap, shift, players, gap)
            if self.state == self.SEARCH and self.lost_high is not None:
                got, high_rows = self._look_where_lost(frame_idx, frame, gray, snap, shift)
                rows += high_rows
                if got is not None:
                    live = {"cx": (got[0] + got[2]) / 2, "cy": (got[1] + got[3]) / 2,
                            "detected": True, "state": self.state}
            if self.state == self.SEARCH and frame_idx % self.search_every == 0:
                if self.search == "tiles":
                    origins = self._tiles(snap)
                else:
                    origins = self._blob_proposals(snap, frame, shift, players, small_diff)
                self.last_crops = self.last_crops + origins if self.lost_high else origins
                dets = self._detect(snap, frame, origins, shift, frame_idx)
                search_rows = self._rows(frame_idx, dets, gray, "search")
                if self.out_top is not None:
                    # Dropped from the candidates too: the path search must not
                    # take them for the ball while it is out of the picture.
                    way = [self._on_way_back(frame_idx, d) for d in dets]
                    self.n_off_corridor += way.count(False)
                    dets = [d for d, w in zip(dets, way) if w]
                    search_rows = [r for r, w in zip(search_rows, way) if w]
                rows += search_rows
                got = self._acquire(frame_idx, dets, search_rows)
                if got is not None:
                    live = {"cx": (got[0] + got[2]) / 2, "cy": (got[1] + got[3]) / 2,
                            "detected": True, "state": self.state}
        self.prev, self.prev_gray, self.prev_shift = frame, gray, shift
        self.prev_idx = frame_idx
        return live, rows

    def _track(self, frame_idx, frame, gray, snap, shift, players, gap=1):
        near = within_reach(*self.kf.x[:2], players)
        for _ in range(gap):                    # frames dropped by a live source
            px, py = self.kf.predict(REACH_Q_GAIN if near else 1.0)
        dx, dy = shift[0] / self.crops.scale, shift[1] / self.crops.scale
        origin = self.crops.clamp(snap, px - dx - self.size / 2, py - dy - self.size / 2)
        self.last_crops = [origin]
        dets = self._detect(snap, frame, [origin], shift)
        rows = self._rows(frame_idx, dets, gray, "crop")

        def in_gate(d):
            z = ((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)
            return (self.kf.mahalanobis2(z) <= GATE_CHI2
                    or np.hypot(z[0] - px, z[1] - py) <= MIN_GATE_PX * self.s)

        # Above the court the crowd and the boards are behind the ball: only what is
        # where the ball is expected counts there, never a confident stranger.
        high = not self._in_search_region(snap, py, shift)
        chosen = None
        # A still detection is not the ball in play (the path search drops it too):
        # following it would hold the crop on a ball kid's cap for the whole clip.
        # Nor anything standing still: let the track go, and the SEARCH find the ball.
        gated = [d for d, r in zip(dets, rows) if in_gate(d) and r[6] >= MIN_MOTION
                 and self._moves(frame_idx, d)]
        # The colour detector only where the ball is surely on a player, part of the
        # silhouette the motion model cannot tell it from.
        if not gated and self.fallback is not None and inside_player(px, py, players):
            colour = self._detect_colour(frame, [(px, py)])
            colour_rows = self._rows(frame_idx, colour, gray, "colour")
            rows += colour_rows
            # It steers the crop only if it moves and is where the ball is expected.
            gated = [d for d, r in zip(colour, colour_rows)
                     if r[6] >= COLOUR_MIN_MOTION and in_gate(d)]
            if gated:
                chosen = max(gated, key=lambda d: d[4])
                self.kf.update(((chosen[0] + chosen[2]) / 2, (chosen[1] + chosen[3]) / 2))
                gated = []
        if gated:
            chosen = max(gated, key=lambda d: d[4])
            self.kf.update(((chosen[0] + chosen[2]) / 2, (chosen[1] + chosen[3]) / 2))
        elif chosen is None and not high:
            # A jump to a confident detection away from the prediction (a racket
            # hit) only to something moving: never a still ball in a pocket.
            strong = [d for d, r in zip(dets, rows) if d[4] >= STRONG_CONF
                      and r[6] >= STRONG_MIN_MOTION and self._moves(frame_idx, d)]
            if strong:
                chosen = max(strong, key=lambda d: d[4])
                cx, cy = (chosen[0] + chosen[2]) / 2, (chosen[1] + chosen[3]) / 2
                last = self.kf.x[:2] - self.kf.x[2:4]       # position one frame ago
                self._start(frame_idx, chosen, (cx - last[0], cy - last[1]))
        if chosen is not None:
            self.misses = 0
            self.last_seen = (frame_idx, (chosen[0] + chosen[2]) / 2, (chosen[1] + chosen[3]) / 2)
            self.last_vel = np.array(self.kf.x[2:4], float)
            self.last_players = tuple(players)
        else:
            self._keep_missed(frame_idx, frame, origin, (dx, dy), (px, py), players)
            self.misses += 1
            if self.misses > MAX_COAST:
                # Lost above the court: it went out at the top, wait for it there.
                if (self.last_seen is not None
                        and not self._in_search_region(snap, self.last_seen[2], shift)):
                    self.lost_high = self.last_seen
                    # Out of the picture only if it was going up and is now predicted
                    # at the top edge: a ball lost by the far player's head (coming
                    # to him, also going up) may come back anywhere after his shot.
                    if (self.last_vel is not None and self.last_vel[1] < 0
                            and self.kf.x[1] <= OUT_TOP_PX * self.s):
                        self.out_top = (self.last_seen[0], self.last_seen[1],
                                        float(self.last_vel[0]))
                self.state, self.kf = self.SEARCH, None
                return None, rows
        cx, cy = self.kf.x[:2]
        return {"cx": float(cx), "cy": float(cy), "detected": chosen is not None,
                "state": self.state}, rows

    def _keep_missed(self, frame_idx, frame, origin, offset, centre, players=()):
        """Keep the crops of a frame where the ball was not found, for refill()."""
        colour = None
        if self.fallback is not None and inside_player(centre[0], centre[1], players):
            h, w = frame.shape[:2]
            o = (int(np.clip(centre[0] - self.size / 2, 0, w - self.size)),
                 int(np.clip(centre[1] - self.size / 2, 0, h - self.size)))
            colour = (o, frame[o[1]:o[1] + self.size, o[0]:o[0] + self.size].copy())
        self.missed[frame_idx] = (origin, offset, self._last_batch[0].copy(), colour)
        for f in [f for f in self.missed if f < frame_idx - REFILL_KEEP]:
            del self.missed[f]

    def refill(self, frame_idx, expected, conf=REFILL_CONF, radius=REFILL_RADIUS_PX):
        """Second look at a missed frame, once the positions around it are known.

        The fixed-lag path search gives the ball before and after a short gap, so
        where it must have been in between is known (`expected`, frame px). The
        crops kept for that frame go through the models again with a lower
        threshold, and the detection nearest to `expected` within `radius` is
        returned as (x1, y1, x2, y2), or None.
        """
        item = self.missed.get(frame_idx)
        if item is None:
            return None
        origin, (dx, dy), packed, colour = item
        found = []
        for backend, crop, (ox, oy) in ((self.backend, packed, (origin[0] + dx, origin[1] + dy)),
                                         (self.fallback, None if colour is None else colour[1],
                                          (0, 0) if colour is None else colour[0])):
            if backend is None or crop is None:
                continue
            old = getattr(backend, "conf", None)
            if old is not None:
                backend.conf = min(old, conf)
            try:
                dets = backend.detect([crop])[0]
            finally:
                if old is not None:
                    backend.conf = old
            found += [(x1 + ox, y1 + oy, x2 + ox, y2 + oy) for x1, y1, x2, y2, _ in dets]
        best, best_d = None, radius * self.s
        for b in found:
            d = np.hypot((b[0] + b[2]) / 2 - expected[0], (b[1] + b[3]) / 2 - expected[1])
            if d <= best_d:
                best, best_d = b, d
        if best is not None:
            self.n_refilled += 1
        return best

    def _rows(self, frame_idx, dets, gray, source):
        return [(frame_idx, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                 round(conf, 4), round(motion_fraction(self.prev_gray, gray, (x1, y1, x2, y2)), 3),
                 source) for x1, y1, x2, y2, conf in dets]
