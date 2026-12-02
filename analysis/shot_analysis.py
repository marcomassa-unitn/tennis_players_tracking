"""
Shot detection + forehand/backhand/type classification from the ball CSV
(tracking/ball_tracking.py: frame,x,y,w,h,cx,cy,area) and the players CSV.

Detection (ball track smoothed with Savitzky-Golay):
  1. candidates = persistent vy sign reversal (image: vy<0 toward the far
     player, vy>0 toward the near; a shot flips it) AND/OR an acceleration-
     magnitude peak (abrupt velocity change);
  2. a candidate is a SHOT only if the ball is near a player box — bounces also
     reverse vy but happen far from the players;
  3. enforce a minimum gap (default 0.5 s), keeping the stronger acceleration.

Forehand / backhand at contact:
  - court side from the feet point in meters: near = seen from behind, his
    right is image-right; far = seen from the front, his right is image-LEFT;
  - forehand if the ball is on the dominant-hand side; inverted for left-handers
    (--p1-hand/--p2-hand left); "unknown" if the ball sits on the body axis.

Shot TYPE (flat/slice/dropshot/lob), orthogonal to fore/back, from the OUTGOING
trajectory shape. The angled camera makes near-player pixel speed ~3x the far
for the same shot, so raw pixel speed is never compared across sides;
perspective is handled by (a) scale-free pace = pixel speed / ball bbox-height,
(b) court-meters speed via the homography (far split only), and (c)
dimensionless shape features (diefrac, reach, bowback). dropshot = far ball dies
fast (low diefrac + low late speed); lob = near ball arcs up and returns;
slice = floated/decelerating ball; else flat.
CAVEAT: the homography is a GROUND plane but the ball is airborne at contact, so
meters speeds are approximate — every meters threshold is a CLI flag (see
--type-self-test) and may need per-camera retuning; the scale-free ones do not.
These rules are the fallback: a shot whose bounce is known gets its type from the
flight to that bounce (classify_flight).

Use (from project root, after the ball CSV exists):
    python analysis/shot_analysis.py --ball outputs/input2/ball_coordinates/ball_input2.csv
    python analysis/shot_analysis.py --ball outputs/input2/ball_coordinates/ball_input2.csv \\
        --p1-hand right --p2-hand left
    python analysis/shot_analysis.py --events outputs/input2/shot_analysis/events.csv
    python analysis/shot_analysis.py --self-test        # synthetic, no YOLO
    python analysis/shot_analysis.py --type-self-test   # vs labelled ground truth
"""

import argparse
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.court_converter import CourtConverter

# Court dimensions shared via utils/court_geometry.
from utils.court_geometry import _FT, NET, L_m, W_m
from utils.paths import clip_hands, clip_paths

# ── loading ────────────────────────────────────────────────────────────────────

def load_ball_track(ball_csv: str) -> pd.DataFrame:
    """
    Realign the ball CSV over every frame and Savitzky-Golay smooth cx/cy.

    Returns a frame-indexed DataFrame with smoothed cx, cy (NaN where the ball
    was never seen) and a boolean `interp` column. `interp` flags interpolated
    straight-line fills (not real detections) so detect_hits can skip the
    frozen-BB seam where a long fill meets real motion (it mimics a contact).
    Sourced from the producer's `interpolated` column; absent on legacy CSVs
    -> all-False (seam guard becomes a no-op; we don't reconstruct it, as that
    is unreliable after the smoothing below).
    """
    return ball_track_from_frame(pd.read_csv(ball_csv), ball_csv)


def ball_track_from_frame(df: pd.DataFrame, source: str = "ball track") -> pd.DataFrame:
    """load_ball_track on rows already in memory (the live pipeline's window)."""
    if df.empty:
        raise ValueError(f"Empty ball CSV: {source}")
    idx = range(int(df["frame"].min()), int(df["frame"].max()) + 1)
    # `h` (ball bbox height) is the SCALE proxy for the shot-type classifier:
    # the ball looks bigger near the camera, so px-speed / local median(h) is a
    # perspective-robust ("scale-free") pace. Interpolated like cx/cy but NOT
    # smoothed (only its local median is used). Legacy CSVs lack it -> all-NaN
    # column; meters/shape features still work, pace/reach become NaN -> unknown.
    cols = ["cx", "cy"] + (["h"] if "h" in df.columns else [])
    full = df.set_index("frame")[cols].reindex(idx)
    full = full.interpolate(limit=8, limit_area="inside")
    if "h" not in full.columns:
        full["h"] = np.nan

    if "interpolated" in df.columns:
        interp = (df.set_index("frame")["interpolated"]
                  .reindex(idx).fillna(0).to_numpy().astype(bool))
    else:
        interp = np.zeros(len(list(idx)), dtype=bool)

    win = 9
    for col in ("cx", "cy"):
        vals = full[col].values.astype(float)
        ok = ~np.isnan(vals)
        if ok.sum() > win:
            sm = vals.copy()
            sm[ok] = savgol_filter(vals[ok], win, 2)
            full[col] = sm
        else:
            print(f"  Warning: skipping Savitzky-Golay smoothing of '{col}' "
                  f"(only {int(ok.sum())} valid points, need > {win}).")
    full["interp"] = interp
    return full


def load_real_detections(ball_csv: str) -> pd.DataFrame:
    """Frames with a real ball detection (frame, cx, cy), without the filled gaps."""
    return real_detections_from_frame(pd.read_csv(ball_csv))


def real_detections_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    """load_real_detections on rows already in memory."""
    if "interpolated" in df.columns:
        df = df[df["interpolated"] == 0]
    df = df.dropna(subset=["cx", "cy"])
    return df[["frame", "cx", "cy"]].sort_values("frame").reset_index(drop=True)


def load_player_boxes(players_csv: str) -> dict:
    """{frame: {pid: (x, y, w, h)}} from the player tracker CSV."""
    df = pd.read_csv(players_csv)
    boxes = defaultdict(dict)
    for r in df.itertuples():
        boxes[int(r.frame)][int(r.player_id)] = (
            float(r.x), float(r.y), float(r.w), float(r.h))
    return boxes


# ── shot detection ─────────────────────────────────────────────────────────────

def _nearest_box(boxes, frame, pid, radius=3):
    """
    Box of player ``pid`` in the nearest frame within ±radius, or None.

    Probes outward (d = 0, 1, 2, …); on a tie in |d| prefers the later frame
    (deterministic, so the result doesn't depend on probe order).
    """
    for d in range(radius + 1):
        for f in (frame + d, frame - d):   # later frame first on ties
            if f in boxes and pid in boxes[f]:
                return boxes[f][pid]
    return None


def _ball_near_player(ball_xy, box, reach_x=0.8, reach_y=0.7):
    """True if the ball is within racket reach of the player's box.

    The reach is a multiple of the box HEIGHT (arm + racket is about 0.8 x a
    person's height): the box width changes a lot with the pose, the height
    much less.
    """
    x, y, w, h = box
    bx, by = ball_xy
    return (x - reach_x * h <= bx <= x + w + reach_x * h
            and y - reach_y * h <= by <= y + h + reach_y * h)


def _gradient_runs(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    np.gradient per contiguous valid run, leaving NaN samples NaN.

    Differentiating across a NaN gap contaminates both neighbours (a 1-frame
    dropout would poison the velocity on each side and could hide an adjacent
    shot); splitting into maximal valid runs keeps gaps isolated.
    """
    out = np.full(len(values), np.nan, dtype=float)
    i = 0
    n = len(valid)
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        # valid run [i, j)
        if j - i >= 2:
            out[i:j] = np.gradient(values[i:j].astype(float))
        else:
            # lone sample has no gradient
            out[i:j] = np.nan
        i = j
    return out


def detect_hits(track: pd.DataFrame, boxes: dict, fps: float,
                min_gap_s: float = 0.5, vy_min: float = 0.5,
                acc_thr: float = 1.5, win: int = 4,
                reversal_look: int = 6,
                reversal_vy_frac: float = 0.5) -> list:
    """
    Detected shots as [(frame, player_id, acc_strength), ...].

    vy_min  : min |mean vy| (px/frame) before/after for a sign flip to count.
    acc_thr : threshold (px/frame^2) on acceleration-magnitude peaks.
    win     : half-window (frames) for the before/after vy means and the local
              acceleration-peak test.
    reversal_look    : half-window (frames) used ONLY to confirm an acc-only
              candidate (acc_peak True, flip False): outgoing vy must hold the
              opposite sign over it. nanmean-tolerant of a short post-contact
              dropout; longer than `win` to check a sustained direction.
    reversal_vy_frac : relaxed outgoing |mean vy| floor for that confirmation
              (= reversal_vy_frac * vy_min). Kept below vy_min so confirmation
              stays genuinely looser than `flip`.
    """
    frames = track.index.values
    cx = track["cx"].values
    cy = track["cy"].values
    valid = ~(np.isnan(cx) | np.isnan(cy))

    # Per-run differentiation so a 1-frame dropout can't hide an adjacent shot.
    vx = _gradient_runs(cx, valid)
    vy = _gradient_runs(cy, valid)
    valid_v = ~(np.isnan(vx) | np.isnan(vy))
    acc = np.hypot(_gradient_runs(vx, valid_v), _gradient_runs(vy, valid_v))

    # Post-contact reversal confirmation, gating acc-only candidates only.
    # Deliberately looser than `flip` (relaxed floor on the outgoing mean,
    # longer look-ahead, dropout-tolerant) — if it equalled `flip`,
    # `flip or (acc_peak and reversal)` would collapse to `flip`.
    rev_floor = reversal_vy_frac * vy_min
    min_valid = 2   # real vy samples required per window

    def _persistent_reversal(i):
        lo = max(0, i - reversal_look)
        hi = min(len(vy), i + 1 + reversal_look)
        if np.count_nonzero(valid_v[lo:i]) < min_valid:
            return False
        if np.count_nonzero(valid_v[i + 1:hi]) < min_valid:
            return False
        b = np.nanmean(vy[lo:i])          # incoming (excludes contact frame i)
        a = np.nanmean(vy[i + 1:hi])      # outgoing (excludes contact frame i)
        if np.isnan(b) or np.isnan(a):
            return False
        # sustained flip; floor on the outgoing side only
        return (b * a < 0) and (abs(a) >= rev_floor)

    candidates = {}   # idx -> strength
    for i in range(win, len(frames) - win):
        if not valid[i - win:i + win + 1].all():
            continue
        before = np.nanmean(vy[i - win:i])
        after = np.nanmean(vy[i + 1:i + 1 + win])
        flip = (before * after < 0
                and min(abs(before), abs(after)) >= vy_min)
        acc_peak = (acc[i] >= acc_thr
                    and acc[i] == np.nanmax(acc[i - win:i + win + 1]))
        # acc-only candidates need the relaxed reversal confirmation; flip ones don't.
        if flip or (acc_peak and _persistent_reversal(i)):
            candidates[i] = max(candidates.get(i, 0.0), float(acc[i]))

    # player proximity filter
    near_player = {}
    for i, strength in candidates.items():
        f = int(frames[i])
        ball_xy = (cx[i], cy[i])
        best = None
        for pid in (1, 2):
            box = _nearest_box(boxes, f, pid)
            if box is not None and _ball_near_player(ball_xy, box):
                bx_c = _box_cx(box)
                by_c = box[1] + box[3] / 2.0
                d = np.hypot(ball_xy[0] - bx_c, ball_xy[1] - by_c)
                if best is None or d < best[1]:
                    best = (pid, d)
        if best is not None:
            near_player[i] = (best[0], strength)

    # Same-player wide-gap clustering: one shot per physical contact.
    # A contact often yields TWO reversals 10-29 frames apart (approach-side +
    # true contact). Distinct same-player rally shots are >= ~64 frames apart, so
    # a wide merge_gap collapses each double without merging genuine shots.
    # Opposite-player candidates are never merged (rally alternates) -> pid in key.
    merge_gap = max(int(min_gap_s * fps), 30)
    interp = (track["interp"].to_numpy().astype(bool)
              if "interp" in track.columns else np.zeros(len(frames), bool))

    def _fill_run(i, step):
        # Length of the interpolated-fill run adjacent to index i in direction step.
        c, k = 0, i + step
        while 0 <= k < len(interp) and interp[k]:
            c += 1
            k += step
        return c

    # Cluster same-player candidates (frame order); the strongest member of each
    # cluster (peak acceleration) is the real contact.
    clusters = []   # each: list of array-indices i
    for i in sorted(near_player):
        pid = near_player[i][0]
        f = int(frames[i])
        if (clusters
                and near_player[clusters[-1][-1]][0] == pid
                and f - int(frames[clusters[-1][-1]]) <= merge_gap):
            clusters[-1].append(i)
        else:
            clusters.append([i])

    hits = []
    for cl in clusters:
        best = max(cl, key=lambda j: near_player[j][1])   # strongest member
        # Frozen-BB seam guard: a candidate at the end of a long fill (incoming
        # >= 10 frames) with no real ball after it (outgoing == 0) is the
        # interpolation kink, not a contact. No-op on legacy all-False `interp`.
        if _fill_run(best, -1) >= 10 and _fill_run(best, +1) == 0:
            continue
        f = int(frames[best])
        pid, strength = near_player[best]
        hits.append((f, pid, strength))
    return hits


# ── contacts from the ball's turn (the real-time detector) ─────────────────────
#
# A hit turns the ball and changes its speed, near the striker. None of the signs
# is needed: a vertical reversal in the picture is common (94 % of 33 labelled
# shots) but bounces show it too (90 % by the far player), and a lob by the far
# player may keep going up the picture; a horizontal reversal is a strong sign
# (53-75 % of shots, 12-30 % of bounces, never in free flight) but often absent. So
# the evidence adds up, on the ball as detected (no filled gaps, no smoothing:
# they round off the very corner to measure). Velocities are fitted on the
# detections before and after each one; the jump between them is in box heights
# per frame, so it means the same near and far. Shots turn 134-152 degrees in the
# median with a jump of 0.22-0.27, free flight 19 degrees and 0.06; bounces lie
# between and are told apart later (the rally order, what the ball does next).

CONTACT_EVIDENCE = {
    "window_frames": 6,      # velocities fitted on the detections this many frames
    "min_points": 3,         # ...before and after, at least this many each side
    "min_turn_deg": 60.0,    # a contact turns the ball this much...
    "min_jump_h": 0.06,      # ...with a velocity jump of this many box heights/frame,
    "flip_min_h": 0.01,      # ...or reverses it sideways (each side moving this much)
    "cluster_s": 0.3,        # consecutive candidates of one player this close: one contact
    "max_ball_ms": 50.0,     # the ball crosses from one player to the other at most this
    "min_reply_s": 0.2,      # ...fast, and in this long at least
    "leave_s": 0.4,          # of two such contacts, the striker is the player the ball
                             # came to and then went away from, seen this long before
                             # and after both...
    "leave_min_ms": 2.0,     # ...at this speed at least (m/s, along the court)
}


def _fit_velocity(frames, xy):
    """Least-squares (vx, vy) in px/frame of positions over frames."""
    f = frames - frames.mean()
    den = float((f * f).sum())
    if den <= 0:
        return None
    return (float((f * (xy[:, 0] - xy[:, 0].mean())).sum() / den),
            float((f * (xy[:, 1] - xy[:, 1].mean())).sum() / den))


def contact_evidence(frames, xy, i, h, params=None):
    """The turn of the ball at detection i: {"turn", "jump", "hflip", "vflip",
    "score"} (jump in box heights `h` per frame), or None without enough detections
    on either side."""
    p = params or CONTACT_EVIDENCE
    f = frames[i]
    w = p["window_frames"]
    before = (frames >= f - w) & (frames < f)
    after = (frames > f) & (frames <= f + w)
    if before.sum() < p["min_points"] or after.sum() < p["min_points"]:
        return None
    vb, va = _fit_velocity(frames[before], xy[before]), _fit_velocity(frames[after], xy[after])
    if vb is None or va is None:
        return None
    nb, na = np.hypot(*vb), np.hypot(*va)
    cos = (vb[0] * va[0] + vb[1] * va[1]) / max(nb * na, 1e-9)
    turn = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    jump = float(np.hypot(va[0] - vb[0], va[1] - vb[1]) / h)
    side = p["flip_min_h"] * h
    hflip = bool(vb[0] * va[0] < 0 and min(abs(vb[0]), abs(va[0])) >= side)
    vflip = bool(vb[1] * va[1] < 0 and min(abs(vb[1]), abs(va[1])) >= side)
    score = jump * (1.0 + turn / 180.0) + (0.1 if hflip else 0.0)
    return {"turn": turn, "jump": jump, "hflip": hflip, "vflip": vflip, "score": score}


def is_contact(ev, params=None):
    """The evidence of contact_evidence is enough for a contact."""
    p = params or CONTACT_EVIDENCE
    return ev is not None and ev["jump"] >= p["min_jump_h"] and (
        ev["turn"] >= p["min_turn_deg"] or ev["hflip"])


def detect_contacts(real_ball, boxes, fps, params=None):
    """Contacts as [(frame, player_id, score), ...] from the ball's turns.

    Every detection within reach of a player (_ball_near_player) is weighed with
    contact_evidence; those is_contact accepts are candidates. A chain of candidates
    of one player, each within cluster_s of the one before, is one contact, at its
    highest score.
    """
    p = params or CONTACT_EVIDENCE
    if real_ball is None or len(real_ball) < 2 * p["min_points"] + 1:
        return []
    rb = real_ball.sort_values("frame")
    frames = rb["frame"].to_numpy(float)
    xy = rb[["cx", "cy"]].to_numpy(float)
    candidates = []
    for i, f in enumerate(frames):
        best = None
        for pid in (1, 2):
            box = _nearest_box(boxes, int(f), pid)
            if box is None or not _ball_near_player(xy[i], box):
                continue
            d = np.hypot(xy[i][0] - _box_cx(box), xy[i][1] - (box[1] + box[3] / 2.0))
            if best is None or d < best[1]:
                best = (pid, d, box)
        if best is None:
            continue
        ev = contact_evidence(frames, xy, i, best[2][3], p)
        if is_contact(ev, p):
            candidates.append((int(f), best[0], ev["score"]))
    gap = p["cluster_s"] * fps
    chains = []
    for c in candidates:
        if chains and chains[-1][-1][1] == c[1] and c[0] - chains[-1][-1][0] <= gap:
            chains[-1].append(c)
        else:
            chains.append([c])
    return [max(chain, key=lambda c: c[2]) for chain in chains]


def _travel_frames(f0, pid0, f1, pid1, boxes, conv, fps, params=None):
    """Frames the ball needs from player pid0 at f0 to player pid1 at f1: their
    distance at max_ball_ms, min_reply_s at least."""
    p = params or CONTACT_EVIDENCE
    b0 = _nearest_box(boxes, f0, pid0, radius=15)
    b1 = _nearest_box(boxes, f1, pid1, radius=15)
    dist = 0.0
    if b0 is not None and b1 is not None:
        m0, m1 = conv.to_meters(*_box_feet(b0)), conv.to_meters(*_box_feet(b1))
        dist = float(np.hypot(m1[0] - m0[0], m1[1] - m0[1]))
    return max(p["min_reply_s"], dist / p["max_ball_ms"]) * fps


def _striker_from_the_ball(real_ball, conv, fps, before, first, last, until, params=None):
    """The player (1 or 2) the ball came to before frame `first` and went away from
    after frame `last`: seen from `before` to `first` and from `last` to `until`, at
    leave_min_ms along the court at least. None when it does not turn so."""
    p = params or CONTACT_EVIDENCE
    if real_ball is None or conv is None:
        return None
    v0 = _speed_to_opponent(real_ball, before, first, 1, conv, fps)   # towards the far side
    v1 = _speed_to_opponent(real_ball, last, until, 1, conv, fps)
    if not (np.isfinite(v0) and np.isfinite(v1)):
        return None
    if v0 <= -p["leave_min_ms"] and v1 >= p["leave_min_ms"]:
        return 1
    if v0 >= p["leave_min_ms"] and v1 <= -p["leave_min_ms"]:
        return 2
    return None


def ball_cannot_get_there(hits, boxes, conv, fps, keep=(), params=None, real_ball=None):
    """Of two contacts of the two players too close in time for the ball to cross
    between them (their distance at max_ball_ms, min_reply_s at least), keep one:
    a serve or smash in `keep`; else, with `real_ball`, the player the ball goes
    away from after both (at the net the ball is within reach of both, and the
    stronger turn may be the other's); else the one with the stronger evidence."""
    p = params or CONTACT_EVIDENCE
    hits = sorted(hits)
    out = []
    for k, hit in enumerate(hits):
        if out and out[-1][1] != hit[1]:
            prev = out[-1]
            if hit[0] - prev[0] < _travel_frames(prev[0], prev[1], hit[0], hit[1],
                                                 boxes, conv, fps, p):
                striker = None
                if real_ball is not None:
                    before = prev[0] - p["leave_s"] * fps
                    if len(out) > 1:
                        before = max(before, out[-2][0] + 1)
                    nxt = hits[k + 1][0] if k + 1 < len(hits) else np.inf
                    until = min(hit[0] + p["leave_s"] * fps, nxt - 1)
                    striker = _striker_from_the_ball(real_ball, conv, fps, before, prev[0] - 2,
                                                     hit[0] + 2, until, p)
                if hit[0] in keep or prev[0] in keep:
                    take = hit[0] in keep
                elif striker is not None:
                    take = striker == hit[1]
                else:
                    take = hit[2] > prev[2]
                if take:
                    out[-1] = hit
                continue
        out.append(hit)
    return out


def find_contacts(track, boxes, fps, real_ball=None):
    """The contacts of a clip: from the ball's turns (detect_contacts) when its
    detections are given, else the older reversal detector on the smoothed track."""
    if real_ball is not None and len(real_ball):
        return detect_contacts(real_ball, boxes, fps)
    return detect_hits(track, boxes, fps)


# ── forehand / backhand classification ─────────────────────────────────────────

def classify_stroke(ball_cx, player_box, player_side, hand,
                    deadband_frac=0.10):
    """
    "forehand" / "backhand" / "unknown" (ball on the body axis).

    player_side : "near" | "far" relative to the camera.
    hand        : "right" | "left".
    The body-axis dead band is a fraction of the box height, which depends on
    the pose much less than the width does.
    """
    x, y, w, h = player_box
    player_cx = x + w / 2.0
    db = ball_cx - player_cx
    if abs(db) < deadband_frac * h:
        return "unknown"
    # dominant hand points image-right iff (near and right) or (far and left)
    dominant_is_image_right = (player_side == "near") == (hand == "right")
    return "forehand" if (db > 0) == dominant_is_image_right else "backhand"


# ── shot-type (flat / slice / dropshot / lob) classification ────────────────────
#
# Orthogonal to fore/back: HOW the ball was struck, from its OUTGOING trajectory
# shape. The angled camera makes near-player px speed ~3x the far for the same
# shot, so px speed is never compared across sides; perspective is handled by:
#   * scale-free `pace`   = 100 * mean(px step speed) / median(ball bbox h);
#                           apparent size and speed shrink with distance alike.
#   * meters `peak_m`/`tail_m` via the homography (× fps), FAR flat/slice split
#     only. CAVEAT: ground homography, airborne ball -> m/s approximate, so every
#     meters threshold is a CLI flag for per-camera re-derivation.
#   * dimensionless SHAPE: `diefrac` (2nd-/1st-half outgoing path length = how
#     fast the ball stops), `reach` (path length / h), `bb` (bowback: vertical-
#     range fraction travelled back after an interior extreme; ~0 flat, high arc).
#
# Thresholds fit against a 23-shot ground truth, on wide plateaus, before the
# contacts that were really bounces were corrected (see --type-self-test).

# Default thresholds (also the CLI-flag defaults in main()). Plateau centers.
SHOT_TYPE_PARAMS = {
    "k": 26,                 # outgoing kinematics window (frames after contact)
    "w30": 30,               # outgoing window for the path-length ratios
    "drop_diefrac": 0.50,    # FAR dropshot: 2nd/1st half path-length ratio below this
    "drop_tail_m": 10.0,     # FAR dropshot: late-window speed (m/s) below this
    "lob_diefrac": 0.25,     # NEAR lob: ball arcs up then returns -> tiny diefrac
    "lob_pace": 95.0,        # NEAR lob: scale-free pace below this
    "lob_reach": 25.0,       # NEAR lob: short scale-free penetration
    "nslice_bb": 0.40,       # NEAR slice: bowback at/above this (floated, not driven)
    "nslice_diefrac": 0.70,  # NEAR slice: ball loses pace (separates slice from flat)
    "nslice_peak_m": 39.0,   # NEAR slice: peak speed (m/s) below this (corroborator)
    "far_peak_m": 37.0,      # FAR flat if peak speed (m/s) at/above this, else slice
}


def _pathlen(cx: np.ndarray, cy: np.ndarray) -> float:
    """Total polyline length of an (cx, cy) trajectory, ignoring NaN steps."""
    return float(np.nansum(np.hypot(np.diff(cx), np.diff(cy))))


def _bowback(cy: np.ndarray) -> float:
    """
    Scale-free bowback: fraction of the vertical range the ball travels back
    after its first interior vertical extreme. ~0 for a monotone drive, -> 1 for
    a lofted/floated arc (rises to an apex then returns, or vice-versa).
    """
    n = len(cy)
    if n < 6 or np.count_nonzero(np.isfinite(cy)) < 2:
        return 0.0        # too short, or the ball unseen after the contact
    rng = float(np.nanmax(cy) - np.nanmin(cy))
    if rng < 20:          # essentially flat in y
        return 0.0
    imin = int(np.nanargmin(cy))
    imax = int(np.nanargmax(cy))
    # interior extreme only (1 <= idx <= n-3): an edge extreme is the window
    # boundary, not a real turn-around.
    up_down = (np.nanmax(cy[imin:]) - cy[imin]) / rng if 1 <= imin <= n - 3 else 0.0
    down_up = (cy[imax] - np.nanmin(cy[imax:])) / rng if 1 <= imax <= n - 3 else 0.0
    return float(max(up_down, down_up))


def _shot_type_features(track, conv, i: int, fps: float,
                        k: int, w30: int) -> dict:
    """
    Outgoing-trajectory features for the contact at array-index ``i``.

    Returns pace, peak_m, tail_m, apex, rise, bb, diefrac, reach (any may be NaN
    on a missing window).
    """
    cx = track["cx"].values
    cy = track["cy"].values
    h = track["h"].values if "h" in track.columns else np.full(len(cx), np.nan)

    def _mean(a):
        a = a[~np.isnan(a)]
        return float(np.mean(a)) if len(a) else np.nan

    cyo = cy[i:i + k + 1]
    cxo = cx[i:i + k + 1]
    near = h[max(0, i - 3):i + 4]
    hc = np.nanmedian(near) if np.isfinite(near).any() else np.nan   # local scale proxy

    # scale-free pixel pace
    spx = np.hypot(np.diff(cxo), np.diff(cyo))
    pace = 100.0 * _mean(spx) / hc if hc and not np.isnan(hc) else np.nan

    # speed in m/s via the ground homography (airborne ball -> approximate)
    pm = conv.to_meters_batch(np.column_stack([cxo, cyo]))
    dm = np.diff(pm, axis=0)
    spm = np.hypot(dm[:, 0], dm[:, 1]) * fps
    peak_m = float(np.nanmax(spm)) if np.any(~np.isnan(spm)) else np.nan
    tail_m = _mean(spm[18:26])                   # late-window speed

    apex = float(cyo[0] - np.nanmin(cyo)) if np.any(~np.isnan(cyo)) else np.nan
    rise = _mean(np.diff(cyo[:6]))               # initial vertical step (sign = direction)
    bb = _bowback(cyo)

    # half-vs-half path-length ratio over the longer W30 window
    cyo30 = cy[i:i + w30 + 1]
    cxo30 = cx[i:i + w30 + 1]
    half = w30 // 2
    p1 = _pathlen(cxo30[:half + 1], cyo30[:half + 1])
    p2 = _pathlen(cxo30[half:], cyo30[half:])
    diefrac = p2 / p1 if p1 > 1e-6 else np.nan
    reach = _pathlen(cxo30, cyo30) / hc if hc and not np.isnan(hc) else np.nan

    return dict(pace=pace, peak_m=peak_m, tail_m=tail_m, apex=apex, rise=rise,
                bb=bb, diefrac=diefrac, reach=reach)


def classify_shot_type(feats: dict, side: str, params: dict = None, with_rule=False):
    """
    flat | slice | dropshot | lob | unknown, from the outgoing features and the
    striker's court side. First matching rule wins; "unknown" when the
    discriminating features are missing, so a bad shot never poses as a type.
    with_rule=True returns (type, rule id), the rule ids being shape:R1_far_dropshot,
    shape:R2a_near_lob, shape:R2b_near_slice, shape:R2c_near_flat, shape:R3_far and
    shape:unknown.
    """
    p = params or SHOT_TYPE_PARAMS

    def out(kind, rule):
        return (kind, f"shape:{rule}") if with_rule else kind

    df = feats.get("diefrac")
    peak_m = feats.get("peak_m")

    # diefrac (and peak_m for the far split) are load-bearing; NaN -> can't classify.
    if df is None or np.isnan(df):
        return out("unknown", "unknown")

    # R1 DROPSHOT (far): path collapses in the 2nd half AND late speed is low.
    # diefrac is scale-free; the tail_m AND-gate protects a fast far-flat with a
    # middling diefrac.
    tail_m = feats.get("tail_m")
    if (side == "far" and df < p["drop_diefrac"]
            and tail_m is not None and not np.isnan(tail_m)
            and tail_m < p["drop_tail_m"]):
        return out("dropshot", "R1_far_dropshot")

    if side == "near":
        # R2a LOB: arcs up then returns -> tiny diefrac; triple-gated (slow pace,
        # short reach) since lobs are rare and false positives costly.
        pace = feats.get("pace")
        reach = feats.get("reach")
        if (df < p["lob_diefrac"]
                and pace is not None and not np.isnan(pace) and pace < p["lob_pace"]
                and reach is not None and not np.isnan(reach)
                and reach < p["lob_reach"]):
            return out("lob", "R2a_near_lob")
        # R2b NEAR SLICE: bows back, loses pace, and is not a fast drive.
        bb = feats.get("bb", 0.0)
        if (bb >= p["nslice_bb"] and df < p["nslice_diefrac"]
                and peak_m is not None and not np.isnan(peak_m)
                and peak_m < p["nslice_peak_m"]):
            return out("slice", "R2b_near_slice")
        # R2c default
        return out("flat", "R2c_near_flat")

    # R3 FAR: fast drive -> flat, floated -> slice.
    if peak_m is None or np.isnan(peak_m):
        return out("unknown", "unknown")
    return out("flat" if peak_m >= p["far_peak_m"] else "slice", "R3_far")


# ── overhead (smash) detection ─────────────────────────────────────────────────
#
# ADDITIVE to shot_type: the `overhead` column holds "serve" (the opening shot of a
# point, see detect_serves) or "smash" (from the ball, here), and never
# overwrites shot_type. Deliberately CONSERVATIVE: zero false positives on
# groundstrokes and lobs is the priority, so anything uncertain returns "".
#
# Geometry (image y grows DOWN; meters via the ground homography):
#   * overhead gate: ball clearly ABOVE the head (ball_cy < box_top - margin*h)
#     and roughly over the body. Rare for groundstrokes (ball ~ waist, off to the
#     side), which is what protects the existing shot types.
#   * SMASH: off an opponent ball that arrives DESCENDING, then DRIVEN downward
#     with a low apex (vs a lob, which arcs up).

OVERHEAD_PARAMS = {
    # Common overhead gate
    "above_head_frac": 0.25,   # ball must be above box_top by this fraction of box h
    "x_align_frac": 0.60,      # |ball_cx - player_cx| must be below this fraction of box w
    # Smash gate
    "smash_incoming_down_px": 5.0,   # incoming ball must be DESCENDING: median per-step
                                     # dcy (px/frame) at/above this (image y grows down)
    "smash_down_rise": 0.5,    # outgoing must descend: mean initial vertical step (px/frame) >= this
                               # (image y grows down, so a positive `rise` means the ball goes DOWN)
    "smash_min_apex": 6.0,     # outgoing apex (px the ball rises above contact) must be SMALL
                               # (a driven smash barely rises; a lob's apex is large) — upper bound
}


def _box_cx(box):
    """Horizontal centre (pixels) of a player box (x, y, w, h)."""
    return box[0] + box[2] / 2.0


def _box_feet(box):
    """Feet (mid-bottom) pixel point of a player box (x, y, w, h)."""
    x, y, w, h = box
    return (_box_cx(box), y + h)


def _incoming_ball_features(track, conv, i, fps, win=10):
    """
    Incoming-ball features over [i-win:i] — the mirror of _shot_type_features,
    used to tell a serve (slow, local toss) from a smash (fast, across-net).

    Returns:
      in_speed_m : incoming speed (m/s, median of per-step homography speeds),
                   NaN if the pre-contact track is too short/holey.
      in_y_m, in_x_m : ball court position (meters) ~win frames pre-contact,
                   placing the ball's origin (own side vs across net). NaN if
                   unavailable.
    """
    out = dict(in_speed_m=np.nan, in_y_m=np.nan, in_x_m=np.nan, in_vy_px=np.nan)
    lo = max(0, i - win)
    if i - lo < 3:
        return out
    cx = track["cx"].values[lo:i + 1]
    cy = track["cy"].values[lo:i + 1]
    pm = conv.to_meters_batch(np.column_stack([cx, cy]))
    dm = np.diff(pm, axis=0)
    spm = np.hypot(dm[:, 0], dm[:, 1]) * fps
    spm = spm[~np.isnan(spm)]
    if len(spm):
        out["in_speed_m"] = float(np.nanmedian(spm))
    # Incoming vertical direction in PIXELS (robust to homography distortion of
    # the airborne ball near the baseline). y grows down, so median dcy < 0 =
    # RISING (serve toss), > 0 = DESCENDING (ball falling for a smash).
    dcy = np.diff(cy)
    dcy = dcy[~np.isnan(dcy)]
    if len(dcy):
        out["in_vy_px"] = float(np.median(dcy))
    # earliest valid pre-contact court position (the incoming ball's origin)
    for k in range(len(pm)):
        if np.all(np.isfinite(pm[k])):
            out["in_x_m"] = float(pm[k, 0])
            out["in_y_m"] = float(pm[k, 1])
            break
    return out


def classify_overhead(box, ball_cx, ball_cy, in_feats, out_feats, params=None):
    """
    "smash" | "" (none). CONSERVATIVE: returns "" the moment any required signal
    is missing or out of range. Serves are found separately (detect_serves).

    box                : player bbox (x, y, w, h) px at contact.
    ball_cx, ball_cy   : ball px at contact (image y grows downward).
    in_feats           : from _incoming_ball_features.
    out_feats          : from _shot_type_features (outgoing shape).
    """
    p = params or OVERHEAD_PARAMS
    if box is None or np.isnan(ball_cx) or np.isnan(ball_cy):
        return ""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return ""

    # ── Overhead gate: ball clearly above head AND x-aligned over the body ──
    # (y grows down, so "above" = smaller y than the box top).
    if not (ball_cy < y - p["above_head_frac"] * h):
        return ""
    if not (abs(ball_cx - (x + w / 2.0)) < p["x_align_frac"] * w):
        return ""

    # ── SMASH: the ball arrives descending and is driven DOWNWARD on the way out ──
    rise = out_feats.get("rise") if out_feats else None     # +ve = ball goes DOWN
    apex = out_feats.get("apex") if out_feats else None      # px the ball rose above contact
    in_vy = in_feats.get("in_vy_px") if in_feats else None
    descending_in = (in_vy is not None and not np.isnan(in_vy)
                     and in_vy >= p["smash_incoming_down_px"])
    downward = (rise is not None and not np.isnan(rise)
                and rise >= p["smash_down_rise"])
    low_apex = (apex is not None and not np.isnan(apex)
                and apex <= p["smash_min_apex"])
    if descending_in and downward and low_apex:
        return "smash"
    return ""


# ── serve detection ────────────────────────────────────────────────────────────
#
# A serve is what opens a point: the first shot after a quiet spell, by a player
# standing still on their baseline. That holds for any player, whatever their motion,
# and at the far end, where the ball is often not seen at all. The box height only
# pins down the frame of the contact: the toss release also looks like a hit.

SERVE_PARAMS = {
    # A serve is the first shot of a point, played standing on the baseline.
    "quiet_s": 2.5,          # no shot by anyone in this time before the serve
    "behind_max_m": 1.0,     # feet at most this far behind the baseline...
    "inside_max_m": 0.5,     # ...and this far inside it: a returner stands further back
    "still_m": 0.5,          # feet displacement before the jump
    "stance_s": 0.5,         # the stance is taken this long before the contact...
    "settle_s": 0.17,        # ...and must hold up to this long before it
    # The exact contact, from the arm and racket raising the box.
    "raised_min": 1.15,      # box height over the player's usual one, to count as raised
    "contact_peak": 1.20,    # a raised phase must reach at least this...
    "contact_min_s": 0.05,   # ...and last at least this long
    "max_dip_s": 0.2,        # shorter dips inside the phase are bridged (racket drop)
    "peak_tol": 0.03,        # contact = last local max within this fraction of the max
    "before_hit_s": 0.17,    # the contact is searched from this long before the first hit...
    "after_hit_s": 1.5,      # ...to this long after it, which may be the toss
    "toss_s": 1.2,           # the server's "hits" this long before the contact are the toss
    "min_tail_s": 0.3,       # the clip must go on this long after the contact
    # A serve and what it is not.
    "same_serve_s": 0.3,     # two serves this close are one: the one the ball confirms
                             # (a hit of that player this close to it), else the first;
                             # further apart (within quiet_s) the later one is the return
    "ball_contact_s": 1.0,   # the server's own hit this long after an arm-up contact is
                             # the serve (the arm went up for the toss)
    "in_play_s": 2.5,        # no serve with the ball in play: seen in this time before
                             # (the quiet spell before a serve; a lob comes down near
                             # the player at the end of it, but flew away before)
    "in_play_until_s": 0.2,  # ...the contact (up to this long before it)...
    "in_play_far_h": 1.5,    # ...this many box heights away from the server...
    "in_play_min": 3,        # ...this many times at least
}


def _px_per_metre(conv, x_m, y_m):
    """Image scale at a ground point; it also holds for heights above that point."""
    m_to_px = np.linalg.inv(conv._H)
    ends = np.array([[[x_m - 0.5, y_m]], [[x_m + 0.5, y_m]]], dtype=np.float64)
    a, b = cv2.perspectiveTransform(ends, m_to_px)[:, 0]
    return float(np.hypot(*(b - a)))


def _metric_heights(boxes, conv, pid):
    """Box height of player `pid` in metres-equivalent (px / local px-per-metre).

    Dividing by the image scale at the feet removes perspective, so heights at
    the near and far baselines are comparable. Returns (frames, heights, feet_m).
    """
    frames = sorted(f for f in boxes if pid in boxes[f])
    if not frames:
        return np.array([], int), np.array([]), np.empty((0, 2))
    b = np.array([boxes[f][pid] for f in frames], float)        # x, y, w, h
    feet_px = np.c_[b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3]]
    feet_m = conv.to_meters_batch(feet_px)
    m_to_px = np.linalg.inv(conv._H)
    left = cv2.perspectiveTransform((feet_m - [0.5, 0]).reshape(-1, 1, 2), m_to_px)[:, 0]
    right = cv2.perspectiveTransform((feet_m + [0.5, 0]).reshape(-1, 1, 2), m_to_px)[:, 0]
    ppm = np.hypot(*(right - left).T)
    return np.array(frames), b[:, 3] / np.maximum(ppm, 1e-6), feet_m


def _raised_phases(frames, rel, fps, peak, min_raised_s, params=None):
    """Phases with the box raised by the arm and racket, as (start, end, contact) indices.

    `rel` is the box height over the player's usual height. Dips up to max_dip_s are
    bridged; a phase must last min_raised_s and reach `peak`. The contact is its last
    peak, when the racket is at full stretch.
    """
    p = params or SERVE_PARAMS
    min_len = max(2, int(round(min_raised_s * fps)))
    max_dip = max(1, int(round(p["max_dip_s"] * fps)))
    phases, start, last = [], None, None
    for k, (f, up) in enumerate(zip(frames, rel >= p["raised_min"])):
        if not up:
            continue
        if start is not None and f - frames[last] <= max_dip + 1:
            last = k
            continue
        if start is not None:
            phases.append((start, last))
        start = last = k
    if start is not None:
        phases.append((start, last))

    found = []
    for a, b in phases:
        if frames[b] - frames[a] + 1 < min_len or rel[a:b + 1].max() < peak:
            continue
        seg = rel[a:b + 1]
        top = seg.max() * (1 - p["peak_tol"])
        peaks = [k for k in range(len(seg))
                 if seg[k] >= top
                 and (k == 0 or seg[k] >= seg[k - 1])
                 and (k == len(seg) - 1 or seg[k] >= seg[k + 1])]
        found.append((a, b, a + peaks[-1]))
    return found


def _ball_in_play(real_ball, boxes, contact, pid, fps, params):
    """True if the ball was seen away from the server just before the contact.

    Before a serve the ball is in the server's hand or tossed above them; seen
    in_play_min times in_play_far_h box heights away from them in the in_play_s
    before, it is a rally ball (a hit missed for quiet_s, as on a lob lost from
    sight, looks like the start of a point).
    """
    p = params
    if real_ball is None or real_ball.empty:
        return False
    seen = real_ball[real_ball["frame"].between(contact - p["in_play_s"] * fps,
                                                contact - p["in_play_until_s"] * fps)]
    far = 0
    for r in seen.itertuples():
        box = _nearest_box(boxes, int(r.frame), pid)
        if box is not None and _box_distance((r.cx, r.cy), box) > p["in_play_far_h"] * box[3]:
            far += 1
    return far >= p["in_play_min"]


def detect_serves(boxes, conv, fps, hits, params=None, real_ball=None):
    """Serves as [(contact_frame, pid, stance_frame), ...].

    A serve opens a point: a shot after a quiet spell, by a player standing still on
    their baseline. Nothing depends on how the player moves, which changes from one
    to another, nor on the ball, often not seen at the far end. The raised box only
    pins down the contact; where it says nothing, the hit itself is the contact, and
    a hit of the server within ball_contact_s after a raised box is the contact (the
    box went up for the toss). With the ball (`real_ball`): no serve while the ball
    is in play (_ball_in_play), and of two serves within same_serve_s the one the
    ball confirms. Of two serves further apart within quiet_s, the later is the
    return.
    """
    p = params or SERVE_PARAMS
    if not boxes:
        return []
    quiet = p["quiet_s"] * fps
    hits = sorted(hits)

    # Openings: a hit after a quiet spell...
    openings, last = [], -np.inf
    for f, pid, _ in hits:
        if f - last > quiet:
            openings.append((f, pid))
        last = f
    # ...or a raised box with no hit before it: the serve itself may not show as a hit.
    peaks = _swing_frames(boxes, conv, fps, p)
    for pid in (1, 2):
        openings += [(c, pid) for c in peaks[pid]
                     if not any(c - quiet <= h[0] < c - p["before_hit_s"] * fps for h in hits)]

    candidates = []
    last_frame = max(boxes)
    for f, pid in sorted(openings):
        near = [c for c in peaks[pid]
                if f - p["before_hit_s"] * fps <= c <= f + p["after_hit_s"] * fps]
        contact = near[0] if near else f
        # The server's own hit soon after a raised box, with no opponent hit between:
        # the box went up for the toss, the hit is the serve.
        late = [h[0] for h in hits if h[1] == pid
                and contact + p["same_serve_s"] * fps < h[0] <= contact + p["ball_contact_s"] * fps]
        if late and not any(h[1] != pid and contact < h[0] < late[0] for h in hits):
            close = [c for c in peaks[pid] if abs(c - late[0]) <= p["before_hit_s"] * fps]
            contact = close[0] if close else late[0]
        if last_frame - contact < p["min_tail_s"] * fps:      # no real peak: the clip just ended
            continue
        if _ball_in_play(real_ball, boxes, contact, pid, fps, p):
            continue
        stance = max(contact - int(p["stance_s"] * fps), 0)
        start = _nearest_box(boxes, stance, pid)
        settled = _nearest_box(boxes, max(contact - int(p["settle_s"] * fps), 0), pid)
        if start is None or settled is None:
            continue
        x0, y0 = conv.to_meters(*_box_feet(start))
        x1, y1 = conv.to_meters(*_box_feet(settled))
        inside = L_m - y0 if y0 > NET else y0                 # negative: behind the baseline
        if (-p["behind_max_m"] <= inside <= p["inside_max_m"]
                and np.hypot(x1 - x0, y1 - y0) <= p["still_m"]):
            confirmed = any(h[1] == pid and abs(h[0] - contact) <= p["same_serve_s"] * fps
                            for h in hits)
            candidates.append((contact, pid, stance, confirmed))

    # One serve per opening: of two at once the one the ball confirms (else the
    # first); a later one within quiet_s is the return.
    serves = []
    for contact, pid, stance, confirmed in sorted(set(candidates)):
        clash = [s for s in serves if abs(contact - s[0]) < quiet]
        if not clash:
            serves.append((contact, pid, stance, confirmed))
            continue
        s = clash[0]
        if (abs(contact - s[0]) <= p["same_serve_s"] * fps and confirmed and not s[3]
                and s[1] != pid):
            serves[serves.index(s)] = (contact, pid, stance, confirmed)
    return [s[:3] for s in serves]


def _swing_frames(boxes, conv, fps, params=None):
    """{pid: frames where the arm and racket raise the player's box to a peak}."""
    p = params or SERVE_PARAMS
    swings = {}
    for pid in (1, 2):
        frames, hm, _ = _metric_heights(boxes, conv, pid)
        swings[pid] = []
        if len(frames):
            rel = hm / np.nanmedian(hm)
            swings[pid] = [int(frames[k]) for _, _, k in _raised_phases(
                frames, rel, fps, p["contact_peak"], p["contact_min_s"], p)]
    return swings


def clip_serves(ball_csv, boxes, conv, fps, params=None):
    """detect_serves on a clip, from the hits on its ball track."""
    real = load_real_detections(ball_csv)
    return detect_serves(boxes, conv, fps, find_contacts(load_ball_track(ball_csv), boxes, fps,
                                                         real), params, real_ball=real)


# ── smashes from the striker's motion ──────────────────────────────────────────
#
# A smash is often hit out of sight: the ball of a high lob leaves the picture, so
# no reversal is seen. The striker shows it, though, with the arm-up motion of a
# serve played from inside the court. An arm raised at the net is not enough (a
# player reacts to a passing ball too), so the ball must then leave from the
# striker's side and cross the net. Before the contact the ball comes down from
# above: seen higher than the striker's head at least once in the last second (a
# ball at the striker's knees is a groundstroke, whatever the box does). The box
# height is a 3-frame median: a ball just hit, still touching the legs, grows the
# box for one frame, and that is no arm going up.

SMASH_PARAMS = {
    "raised_peak": 1.5,      # the arm-up motion of a serve reaches this; groundstrokes do not
    "min_raised_s": 0.3,     # raised this long up to the contact: tracking the ball with the arm
    "max_net_m": 9.0,        # played inside the court
    "ball_back_s": 0.4,      # the ball is seen again within this time, on the striker's side...
    "cross_s": 1.0,          # ...and has crossed the net this long after the contact
    "incoming_s": 1.0,       # the ball is seen above the striker within this time before
    "above_frac": 0.2,       # ...higher than this fraction of the box from its top (the head)
    "same_hit_s": 0.6,       # a hit the ball shows this close is the same stroke: it stands
}


def _median3(a):
    """3-sample running median (the ends unchanged): drops one-frame spikes."""
    a = np.asarray(a, float)
    if len(a) < 3:
        return a
    out = a.copy()
    out[1:-1] = np.median(np.stack([a[:-2], a[1:-1], a[2:]]), axis=0)
    return out


def _ball_comes_from_above(contact, pid, boxes, real_ball, fps, params=None):
    """True if the ball is seen above the striker's head in the second before `contact`."""
    p = params or SMASH_PARAMS
    seen = real_ball[real_ball["frame"].between(contact - p["incoming_s"] * fps, contact - 1)]
    at_contact = boxes.get(contact, {}).get(pid)
    for f, cy in zip(seen["frame"], seen["cy"]):
        box = boxes.get(int(f), {}).get(pid) or at_contact
        if box is not None and cy < box[1] + p["above_frac"] * box[3]:
            return True
    return False


def _ball_leaves_striker(contact, pid, real_ball, conv, fps, params=None):
    """True if the ball shows up on the striker's side after `contact` and crosses the net."""
    p = params or SMASH_PARAMS
    seen = real_ball[real_ball["frame"].between(contact, contact + p["cross_s"] * fps)]
    if seen.empty or seen["frame"].iloc[0] > contact + p["ball_back_s"] * fps:
        return False
    y_m = conv.to_meters_batch(seen[["cx", "cy"]].to_numpy(float))[:, 1]
    on_own_side = y_m > NET if pid == 1 else y_m < NET
    return bool(on_own_side[0] and not on_own_side.all())


def detect_smashes(boxes, conv, fps, real_ball, serves=(), params=None):
    """Smashes as [(contact_frame, pid), ...], from the striker's motion and the ball."""
    p = params or SMASH_PARAMS
    smashes = []
    for pid in (1, 2):
        frames, hm, feet_m = _metric_heights(boxes, conv, pid)
        if not len(frames):
            continue
        rel = _median3(hm) / np.nanmedian(hm)
        for _, _, k in _raised_phases(frames, rel, fps, p["raised_peak"], p["min_raised_s"]):
            contact = int(frames[k])
            if (abs(feet_m[k, 1] - NET) <= p["max_net_m"]
                    and not any(c == contact for c, _, _ in serves)
                    and _ball_comes_from_above(contact, pid, boxes, real_ball, fps, p)
                    and _ball_leaves_striker(contact, pid, real_ball, conv, fps, p)):
                smashes.append((contact, pid))
    return sorted(smashes)


# ── contacts that are really bounces ───────────────────────────────────────────
#
# detect_hits keeps the reversals close to a player, and a bounce in front of the
# receiver is one of them, as is the ball rising after it or dropping just before.
# The events read from the track (bounce_detection.py) tell these from a hit, so
# such a contact moves to the hit that follows the bounce.

HIT_NEAR, BOUNCE_FAR, HIT_FAR, BOUNCE_NEAR = "hit_near", "bounce_far", "hit_far", "bounce_near"
HIT_OF_PLAYER = {1: HIT_NEAR, 2: HIT_FAR}
BOUNCE_OF_PLAYER = {1: BOUNCE_NEAR, 2: BOUNCE_FAR}

CONTACT_PARAMS = {
    "before_bounce_s": 0.4,  # a contact this long before a bounce on its own side, or...
    "after_bounce_s": 0.25,  # ...this long after it, is that bounce
    "next_hit_s": 0.6,       # the hit comes at most this long after the bounce
    "leaving_s": 0.8,        # time after a contact to see where the ball is going
    "fill_margin_s": 0.3,    # a missing shot is at least this far from the shots around it
    "max_fill_s": 4.0,       # further apart, two shots of one player are two points
    "duplicate_s": 0.6,      # closer, two shots of one player are one contact: the ball
                             # cannot reach the opponent and come back in less (volleys
                             # at the net included)
    "reply_from_s": 0.1,     # a bounce is answered by its player's hit this long after
                             # it at least (the reply_s below at most), if the ball
    "over_s": 2.0,           # ...then reaches the other side within this long
    "on_bounce_s": 0.07,     # a contact this close to a bounce (2 frames) is not a shot:
                             # the corner was read as the bounce, after checking what
                             # the ball did next (bounce_detection.label_events)
    "reply_s": 1.0,          # ...the shot is the player's next contact up to this long
                             # after the bounce, if there is one, else where the ball
                             # turns back towards the opponent in that time...
    "turn_back_px": 5.0,     # ...going back by this much (px, 1080p) after the turn
    "contact_max_h": 0.8,    # around a contact the ball comes this close to the
                             # player's box, in box heights (arm and racket; 96 % of 98
                             # labelled shots)...
    "contact_near_frames": 3,  # ...within this many frames of it (the ball is fast)...
    "contact_search_s": 0.3, # ...else the contact is where it does, this long around
    "inferred_margin_s": 0.2,  # an inferred shot is where the ball came closest to the
                             # player, this long after the shot before and before the next
}


def move_contacts_off_bounces(hits, events, fps, min_gap_s=0.5, params=None):
    """Move each hit around a bounce of its own player to the hit after it.

    Without a following hit in `events` the contact stays where it is. Returns the
    hits and {moved frame: (cx, cy)}, the ball at those contacts: the track used
    for the shots is often a straight fill there, cutting the corner of the hit.
    """
    p = params or CONTACT_PARAMS
    moved, ball_at = [], {}
    for f, pid, strength in hits:
        bounces = events[(events["event"] == BOUNCE_OF_PLAYER[pid])
                         & (events["frame"] - f <= p["before_bounce_s"] * fps)
                         & (f - events["frame"] <= p["after_bounce_s"] * fps)]
        if not bounces.empty:
            t = bounces["frame"].iloc[0]
            after = events[(events["event"] == HIT_OF_PLAYER[pid]) & (events["frame"] > t)
                           & (events["frame"] <= t + p["next_hit_s"] * fps)]
            if not after.empty:
                hit = after.loc[np.hypot(after["jump_up_ms"], after["jump_side_ms"]).idxmax()]
                f = int(round(hit["frame"]))
                ball_at[f] = (float(hit["cx"]), float(hit["cy"]))
        moved.append((f, pid, strength))

    kept = []
    for hit in sorted(moved):
        if not any(k[1] == hit[1] and hit[0] - k[0] < min_gap_s * fps for k in kept):
            kept.append(hit)
    return kept, ball_at


def _turn_back(real_ball, pid, lo, hi, params=None):
    """Where the ball turns back towards the opponent between frames lo and hi: the
    striker's hit after a bounce on their side. None if it does not.

    The far player sends it down the picture, the near one up: the turn is the
    ball's highest point (far) or lowest (near) in that time, with positions seen
    before it and the ball going back by turn_back_px after it.
    """
    p = params or CONTACT_PARAMS
    if real_ball is None:
        return None
    seen = real_ball[(real_ball["frame"] > lo) & (real_ball["frame"] <= hi)]
    if len(seen) < 3:
        return None
    turn = seen.loc[seen["cy"].idxmin() if pid == 2 else seen["cy"].idxmax()]
    before = seen[seen["frame"] < turn["frame"]]
    after = seen[seen["frame"] > turn["frame"]]
    if before.empty or len(after) < 2:
        return None                                   # the edge of the time: no turn
    back = (after["cy"].max() - turn["cy"]) if pid == 2 else (turn["cy"] - after["cy"].min())
    return turn if back >= p["turn_back_px"] else None


def no_shot_on_a_bounce(hits, events, fps, keep=(), params=None, real_ball=None):
    """No shot within on_bounce_s of a bounce: (hits, {moved frame: (cx, cy)}).

    The events already decided that corner was a bounce, from what the ball did next
    (a bounce must be answered by the player on its side before the ball crosses
    over). A contact there is the bounce read again: on the striker's own side it
    moves to the striker's hit after the bounce, within reply_s: their next contact
    if they have one (it is the shot, this one goes), else their hit event, else
    where the ball turns back towards the opponent (_turn_back, from `real_ball`:
    a hit seen neither as a contact nor as a corner). Without any, it goes: a bounce
    nobody hit. On the other side it goes. A serve or smash (`keep`) stays.
    """
    p = params or CONTACT_PARAMS
    tol, reply = p["on_bounce_s"] * fps, p["reply_s"] * fps
    bounces = events[events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR))]
    out, ball_at = [], {}
    for f, pid, strength in hits:
        near = bounces[(bounces["frame"] - f).abs() <= tol]
        if near.empty or f in keep:
            out.append((f, pid, strength))
            continue
        own = near[near["event"] == BOUNCE_OF_PLAYER[pid]]
        if own.empty:
            continue                                   # the ball is on the other side
        t = float(own["frame"].iloc[0])
        # Not a later contact that is a bounce read again itself.
        later = [h for h in hits if h[1] == pid and t + tol < h[0] <= t + reply
                 and not ((bounces["frame"] - h[0]).abs() <= tol).any()]
        if later:
            continue                                   # that contact is the shot
        after = events[(events["event"] == HIT_OF_PLAYER[pid])
                       & (events["frame"] > t + tol) & (events["frame"] <= t + reply)]
        hit = after.iloc[0] if not after.empty else _turn_back(real_ball, pid, t + tol,
                                                              t + reply, p)
        if hit is None:
            continue                                   # a bounce nobody hit
        g = int(round(hit["frame"]))
        out.append((g, pid, strength))
        ball_at[g] = (float(hit["cx"]), float(hit["cy"]))
    return sorted(out), ball_at


def answer_the_bounces(hits, events, fps, params=None):
    """A bounce is answered by the player on its side: (hits, {added frame: (cx, cy)}).

    The rally order (bounce_detection.label_events) read a hit of that player in
    the ball's path after the bounce, between reply_from_s and reply_s. Without a
    contact of theirs there (the far player behind the baseline: a small ball, often
    lost at the contact; or a high ball read as going back and dropped), the shot is
    added at that hit, if the ball then goes to the other side (_goes_over): else
    that "hit" is the ball against the back fence once the point is over.
    """
    p = params or CONTACT_PARAMS
    lo_s, reply = p["reply_from_s"] * fps, p["reply_s"] * fps
    out, ball_at = list(hits), {}
    for b in events[events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR))].itertuples():
        pid = 1 if b.event == BOUNCE_NEAR else 2
        t = b.frame
        if any(h[1] == pid and t < h[0] <= t + reply for h in out):
            continue
        after = events[(events["event"] == HIT_OF_PLAYER[pid])
                       & (events["frame"] > t + lo_s) & (events["frame"] <= t + reply)]
        if after.empty:
            continue
        hit = after.iloc[0]
        if not _goes_over(hit["frame"], pid, events, out, fps, p):
            continue
        f = int(round(hit["frame"]))
        out.append((f, pid, 0.0))
        ball_at[f] = (float(hit["cx"]), float(hit["cy"]))
    return sorted(out), ball_at


def _goes_over(f, pid, events, hits, fps, params=None):
    """After a hit of `pid` at f, the ball reaches the other side within over_s: an
    event (a bounce, a hit) or a contact of that side. A few detections over there
    are no proof: after a point the players keep handling balls."""
    p = params or CONTACT_PARAMS
    end = f + p["over_s"] * fps
    other = 3 - pid
    later = events[(events["frame"] > f + 2) & (events["frame"] <= end)]
    if later["event"].isin((HIT_OF_PLAYER[other], BOUNCE_OF_PLAYER[other])).any():
        return True
    return any(h[1] == other and f + 2 < h[0] <= end for h in hits)


def no_bounce_on_own_side(hits, events, fps, keep=(), params=None):
    """A shot sends the ball to the other side: a contact followed by a bounce on the
    striker's own side (within reply_s, before the opponent's next contact) is the
    ball going past that player to land, not a hit. A serve or smash stays."""
    p = params or CONTACT_PARAMS
    tol, reply = p["on_bounce_s"] * fps, p["reply_s"] * fps
    bounces = events[events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR))].sort_values("frame")
    hits = sorted(hits)
    out = []
    for f, pid, strength in hits:
        if f not in keep:
            reply_at = next((h[0] for h in hits if h[1] != pid and h[0] > f), np.inf)
            after = bounces[(bounces["frame"] > f + tol)
                            & (bounces["frame"] <= min(f + reply, reply_at))]
            if not after.empty and after["event"].iloc[0] == BOUNCE_OF_PLAYER[pid]:
                continue
        out.append((f, pid, strength))
    return out


def drop_unanswered_bounces(hits, real_ball, conv, fps, keep=(), params=None):
    """Drop a last shot of a rally that does not send the ball to the opponent.

    It is the ball bouncing once the point is over. A reply proves a contact, however
    the ball looked at first: a soft high ball seems to go backwards in the image.
    NaN (ball unseen) is no reason to drop either; `keep` holds frames never dropped.
    """
    p = params or CONTACT_PARAMS
    kept = []
    for k, (f, pid, strength) in enumerate(hits):
        answered = k + 1 < len(hits) and hits[k + 1][0] - f <= p["max_fill_s"] * fps
        speed = _speed_to_opponent(real_ball, f + 2, f + p["leaving_s"] * fps, pid, conv, fps)
        if answered or f in keep or not speed < 0:
            kept.append((f, pid, strength))
    return kept


def keep_last_contact_on_one_side(hits, real_ball, boxes, conv, fps, keep=(), params=None):
    """Of two shots of one player, keep only the later if the ball never left them.

    The opponent can only have played a ball that went to them: seen on their side
    of the net or within their reach (a volley at the net: the ball in the air there
    is seen over the far court), or unseen long enough to go there and back
    (duplicate_s). If none of these,
    the ball stayed with this player all along, and the earlier "shot" was the ball
    arriving (a bounce out of sight, a lob the player runs after, a hand taken for
    the ball): the later one sends it over. Without this, fill_missing_hits gives
    the opponent a shot at a ball that never reached them. A serve or smash in
    `keep` is never dropped.
    """
    p = params or CONTACT_PARAMS
    if real_ball is None or real_ball.empty:
        return list(hits)
    frames = real_ball["frame"].to_numpy(float)
    xy = real_ball[["cx", "cy"]].to_numpy(float)
    y_m = conv.to_meters_batch(xy)[:, 1]

    def stayed(f0, f1, pid):
        inside = (frames > f0) & (frames < f1)
        on_own_side = y_m[inside] < NET if pid == 2 else y_m[inside] > NET
        if not on_own_side.all():
            return False
        for f, ball in zip(frames[inside], xy[inside]):
            box = _nearest_box(boxes, int(f), 3 - pid)
            if box is not None and _ball_near_player(ball, box):
                return False
        seen = np.r_[f0, frames[inside], f1]
        return np.diff(seen).max() < p["duplicate_s"] * fps

    out = []
    for hit in sorted(hits):
        if (out and out[-1][1] == hit[1] and out[-1][0] not in keep
                and hit[0] - out[-1][0] <= p["max_fill_s"] * fps
                and stayed(out[-1][0], hit[0], hit[1])):
            out[-1] = hit
            continue
        out.append(hit)
    return out


def fill_missing_hits(hits, events, real_ball, fps, params=None):
    """Add the shot that must exist between two shots of one player.

    The opponent played where the ball turned back at their end of the court, or at
    a hit event of theirs close to that. With the ball unseen, at their strongest hit
    event. Returns the hits and {added frame: (cx, cy)}, the ball at those contacts.
    """
    p = params or CONTACT_PARAMS
    margin = p["fill_margin_s"] * fps
    filled, ball_at = list(hits), {}
    for (f0, pid, _), (f1, next_pid, _) in zip(hits[:-1], hits[1:]):
        if pid != next_pid or f1 - f0 > p["max_fill_s"] * fps:
            continue
        opponent = 3 - pid
        found = events[(events["event"] == HIT_OF_PLAYER[opponent])
                       & events["frame"].between(f0 + margin, f1 - margin)]
        seen = real_ball[real_ball["frame"].between(f0 + margin, f1 - margin)]
        turn = None
        if not seen.empty:
            turn = seen.loc[seen["cy"].idxmin() if opponent == 2 else seen["cy"].idxmax()]
            found = found[(found["frame"] - turn["frame"]).abs() <= margin]
        if not found.empty:
            turn = found.loc[np.hypot(found["jump_up_ms"], found["jump_side_ms"]).idxmax()]
        if turn is None:
            continue
        f = int(round(turn["frame"]))
        filled.append((f, opponent, 0.0))
        ball_at[f] = (float(turn["cx"]), float(turn["cy"]))
    return sorted(filled), ball_at


def _box_distance(ball_xy, box):
    """Pixels from the ball to a player's box (0 inside it)."""
    x, y, w, h = box
    bx, by = ball_xy
    return float(np.hypot(max(x - bx, 0.0, bx - (x + w)), max(y - by, 0.0, by - (y + h))))


def contacts_near_the_ball(hits, inferred, keep, real_ball, boxes, events, fps,
                           ball_at=None, params=None):
    """At a contact the ball is within reach of the striker, whatever found it.

    Within contact_near_frames of a contact (or at the position it was placed at)
    the ball comes at most contact_max_h box heights from the striker's box.
    Otherwise the contact moves to the frame, within
    contact_search_s and between the shots around it, where the ball came closest
    to the striker within that reach, away from any bounce; without one it becomes
    inferred (place_inferred_on_the_ball looks further). Serves and smashes (`keep`,
    found from the striker's motion) and a contact with the ball unseen stay.
    Returns (hits, inferred, {moved frame: (cx, cy)}).
    """
    p = params or CONTACT_PARAMS
    if real_ball is None or real_ball.empty:
        return hits, inferred, {}
    ball_at = ball_at or {}
    tol, search = p["on_bounce_s"] * fps, p["contact_search_s"] * fps
    bounce_frames = (np.array([]) if events is None else events.loc[
        events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR)), "frame"].to_numpy(float))
    frames = real_ball["frame"].to_numpy(float)
    xy = real_ball[["cx", "cy"]].to_numpy(float)
    order = sorted(hits)
    out, still, moved = [], set(inferred), {}
    for k, (f, pid, strength) in enumerate(order):
        box = _nearest_box(boxes, f, pid)
        if f in keep or f in inferred or box is None:
            out.append((f, pid, strength))
            continue
        if f in ball_at:
            near = [ball_at[f]]
        else:
            near = xy[np.abs(frames - f) <= p["contact_near_frames"]]
            if not len(near):
                out.append((f, pid, strength))        # the ball unseen: nothing to judge
                continue
        if min(_box_distance(b, box) for b in near) <= p["contact_max_h"] * box[3]:
            out.append((f, pid, strength))
            continue
        lo = max(f - search, order[k - 1][0] + tol if k else -np.inf)
        hi = min(f + search, order[k + 1][0] - tol if k + 1 < len(order) else np.inf)
        best = None
        for i in np.flatnonzero((frames >= lo) & (frames <= hi)):
            g = frames[i]
            b = _nearest_box(boxes, int(g), pid)
            if b is None or (len(bounce_frames) and np.abs(bounce_frames - g).min() <= tol):
                continue
            d = _box_distance(xy[i], b)
            if d <= p["contact_max_h"] * b[3] and (best is None or (d, abs(g - f)) < best[0]):
                best = ((d, abs(g - f)), int(g), (float(xy[i][0]), float(xy[i][1])))
        if best is not None:
            out.append((best[1], pid, strength))
            moved[best[1]] = best[2]
        else:
            out.append((f, pid, strength))
            still.add(f)
    return sorted(out), still, moved


def place_inferred_on_the_ball(hits, inferred, real_ball, boxes, events, fps, params=None):
    """Put each inferred shot where the ball was seen closest to its player.

    alternate_players adds a missing shot halfway between its neighbours. Where the
    ball was seen within reach of that player (at most contact_max_h box heights
    from the box), away from any bounce, the shot is at the closest of those frames
    instead: a contact the detector
    missed, now with a frame, so its side and type can be read. Otherwise it stays
    inferred, but never where the ball is seen away from the player: then it goes to
    the middle of the longest stretch without the ball (the hit may be hidden there).
    Returns (hits, inferred, {placed frame: (cx, cy)}).
    """
    p = params or CONTACT_PARAMS
    if real_ball is None or real_ball.empty or not inferred:
        return hits, inferred, {}
    tol, margin = p["on_bounce_s"] * fps, p["inferred_margin_s"] * fps
    bounce_frames = (np.array([]) if events is None else events.loc[
        events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR)), "frame"].to_numpy(float))
    frames = real_ball["frame"].to_numpy(float)
    xy = real_ball[["cx", "cy"]].to_numpy(float)
    order = sorted(hits)
    out, still, placed = [], set(), {}
    for k, (f, pid, strength) in enumerate(order):
        if f not in inferred:
            out.append((f, pid, strength))
            continue
        lo = order[k - 1][0] + margin if k else f - 2 * margin
        hi = order[k + 1][0] - margin if k + 1 < len(order) else f + 2 * margin
        inside = (frames > lo) & (frames < hi)
        best, far_at_f = None, False
        for g, ball in zip(frames[inside], xy[inside]):
            box = _nearest_box(boxes, int(g), pid)
            if box is None:
                continue
            d, reach = _box_distance(ball, box), p["contact_max_h"] * box[3]
            if abs(g - f) <= 1 and d > reach:
                far_at_f = True
            if len(bounce_frames) and np.abs(bounce_frames - g).min() <= tol:
                continue
            if d <= reach and (best is None or (d, abs(g - f)) < best[0]):
                best = ((d, abs(g - f)), int(g), (float(ball[0]), float(ball[1])))
        if best is not None:
            out.append((best[1], pid, strength))
            placed[best[1]] = best[2]
            continue
        if far_at_f:
            seen = np.r_[lo, frames[inside], hi]
            gap = int(np.argmax(np.diff(seen)))
            if seen[gap + 1] - seen[gap] > 2:
                f = int(round((seen[gap] + seen[gap + 1]) / 2))
        out.append((f, pid, strength))
        still.add(f)
    return sorted(out), still, placed


def _inferred_off_bounces(hits, inferred, events, fps, params=None):
    """An inferred shot (its frame a guess) lands just after a bounce it would share."""
    p = params or CONTACT_PARAMS
    tol = p["on_bounce_s"] * fps
    bounce_frames = events.loc[events["event"].isin((BOUNCE_NEAR, BOUNCE_FAR)), "frame"]
    out, moved = [], set()
    for f, pid, strength in hits:
        close = bounce_frames[(bounce_frames - f).abs() <= tol]
        if f in inferred and not close.empty:
            f = int(np.floor(close.max() + tol)) + 1
            moved.add(f)
        elif f in inferred:
            moved.add(f)
        out.append((f, pid, strength))
    return sorted(out), moved


def alternate_players(hits, fps, keep=(), params=None):
    """Make the players alternate within a point: (hits, frames of inferred shots).

    Two shots in a row by one player, within max_fill_s, cannot both be right:
      - closer than duplicate_s they are one contact counted twice, and one is kept:
        a serve or smash (in `keep`) first, else the stronger;
      - further apart the opponent's shot was missed, and if fill_missing_hits could
        not place it from the ball, it is added halfway, flagged as inferred: the
        player is known, the contact frame and the shot itself are not.
    Further apart than max_fill_s they belong to two points, and both stay.
    """
    p = params or CONTACT_PARAMS
    out, inferred = [], set()
    for hit in sorted(hits):
        if out and out[-1][1] == hit[1] and hit[0] - out[-1][0] <= p["max_fill_s"] * fps:
            last = out[-1]
            if hit[0] - last[0] < p["duplicate_s"] * fps:
                if (hit[0] in keep, hit[2]) > (last[0] in keep, last[2]):
                    out[-1] = hit
                continue
            f = int(round((last[0] + hit[0]) / 2))
            out.append((f, 3 - hit[1], 0.0))
            inferred.add(f)
        out.append(hit)
    return out, inferred


# ── impact point from the ball's flight ────────────────────────────────────────
#
# Seen from above a bounce does not turn the ball: the previous impact, the bounce
# and the next impact lie on one line. The player's feet do not, being an arm and a
# racket away from it (0.85 m in the median), so the impact is the point of that line
# closest to the feet. It also tells which side of the player the ball was on, on the
# court, whatever the image shows at a contact frame a little off.

IMPACT_PARAMS = {
    "max_reach_m": 1.7,          # arm and racket: further from the line, something is off
    "stroke_deadband_m": 0.15,   # an impact this close to the feet tells no side
}


def impact_point(feet_m, previous_impact, bounce_m, params=None):
    """Where the ball was struck, on the line of its flight, or None if it does not fit.

    None when the player is out of reach of the line, or still before the bounce on
    it: then the bounce is wrong, or an event is missing.
    """
    p = params or IMPACT_PARAMS
    feet, start, bounce = (np.asarray(v, float) for v in (feet_m, previous_impact, bounce_m))
    flight = bounce - start
    length = np.hypot(*flight)
    if not length > 0:
        return None
    direction = flight / length
    along = (feet - bounce) @ direction
    impact = bounce + along * direction
    if along <= 0 or np.hypot(*(feet - impact)) > p["max_reach_m"]:
        return None
    return float(impact[0]), float(impact[1])


def stroke_from_impact(impact_x, feet_x, side, hand, params=None):
    """forehand / backhand from the impact's side of the feet, None if too close to tell.

    Court x grows to the image right, so this is classify_stroke on the ground.
    """
    p = params or IMPACT_PARAMS
    offset = impact_x - feet_x
    if abs(offset) < p["stroke_deadband_m"]:
        return None
    dominant_is_right = (side == "near") == (hand == "right")
    return "forehand" if (offset > 0) == dominant_is_right else "backhand"


# ── shot type from the flight ──────────────────────────────────────────────────
#
# Once a shot's bounce is known its type comes from the flight itself, which is
# physics rather than image shape. Only a dropshot lands this close to the net,
# and it is slow: its mean speed over the ground (impact to bounce) is low,
# however short the flight (a dropshot played from near the net lands soon). A
# ball that short and fast hit the net, or is a wrong bounce. Of the other balls a
# slow one is never a drive: a lob if it flies high, else a slice; the fast ones
# are drives.
# A volley is told by what came before: the ball never touched the ground. A
# dropshot or a lob stays one even when played in the air.
#
# Heights come from one camera: the point below the ball is placed on the ground
# line, and the ball slows down in the air, so that point does not move at a
# constant speed: it covers more ground early on (drag_per_s). Moving it evenly
# put the near player's balls ~0.7 m too high and the far player's too low.
# The thresholds fit 49 hand-labelled shots with a bounce (4 clips; held out one
# clip at a time, 43/49 right against 37/49 for the earlier flight-time rules).

FLIGHT_PARAMS = {
    "slow_flight_s": 1.05,   # a ball taken in the air after a longer flight is no rally ball
    "drag_per_s": 1.0,       # horizontal speed ~ exp(-drag * t): equal heights both sides
    "drop_depth_m": 4.5,     # a dropshot lands this close to the net (service line 6.4,
                             # sharp angles land at 4.2-4.3 m too: dropshots or near it)...
    "drop_max_speed_ms": 20.0,  # ...at this mean ground speed at most (impact to bounce):
                             # dropshots fly at 4-18 m/s, balls into the net and serves
                             # landing there at 23-67 m/s
    "slow_max_speed_ms": 21.0,  # a ball this slow at most is never a flat drive:
                             # a slice, or a lob if it flies high...
    "lob_apex_m": 2.5,       # ...a lob flies at/above this, a slice lower
    "late_bounce_s": 0.1,    # a bounce may follow the next contact by this much
    "volley_net_m": 9.0,     # a volley is played at most this far from the net, about
                             # halfway between the service line and the baseline
    "reversal_s": 0.4,       # time around a volley to see the ball come and go
    # A shot the opponent takes in the air (volley, smash) has no bounce: its flight
    # is measured up to that contact. A missed bounce looks the same, and a rally
    # ball whose bounce went unseen flies about as long, so only a much higher arc
    # than any rally ball makes it a lob there.
    "air_lob_apex_m": 3.0,
    "air_lob_rise_m": 1.0,   # ...and a lob goes UP after the contact: from the first
                             # position seen to the apex (a ball hit down from high, as a
                             # serve or a smash, starts at its highest)
    "air_min_points": 5,     # ball positions needed in the flight to trust its apex
    # A lob often flies out of the picture, or against the crowd: its flight is not
    # seen. It is told by how it left: going up, already high (over the head of a
    # far striker, or above the far baseline for a near one: no rally ball gets
    # there), then lost for a while, with the next shot long after.
    "lost_from_s": -0.1,     # ball positions from this long before the contact (its
                             # frame may be a few late)...
    "lost_to_s": 0.33,       # ...to this long after it
    "lost_rise_px": 2.0,     # going up the picture by this many px per frame (1080p)
    "lost_min_s": 0.4,       # then unseen for this long at least
}


def _flight_heights(seen, contact, end_frame, start, end, conv, fps, drag=None):
    """Height (m) of each seen ball position above the ground line `start` -> `end`.

    The point below the ball moves along the straight line from `start` (at
    `contact`) to `end` (at `end_frame`), slowing down as the ball does (speed ~
    exp(-drag * t)); the height is the image distance from that point up to the
    ball, at the image scale there.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    m_to_px = np.linalg.inv(conv._H)
    k = FLIGHT_PARAMS["drag_per_s"] if drag is None else drag
    span = (end_frame - contact) / fps
    heights = []
    for frame, cy in zip(seen["frame"], seen["cy"]):
        t = (frame - contact) / fps
        frac = t / span if k == 0 else (1 - np.exp(-k * t)) / (1 - np.exp(-k * span))
        below = start + frac * (end - start)
        _, v, w = m_to_px @ np.array([below[0], below[1], 1.0])
        heights.append((v / w - cy) / _px_per_metre(conv, *below))
    return heights


def shot_flight(contact, pid, feet_m, next_contact, events, real_ball, conv, fps,
                params=None):
    """Flight of a shot to its bounce, or None if no bounce was found.

    {"time_s", "depth_m" (landing point to net), "apex_m", "speed_ms", and the
    bounce: "bounce_frame", "bounce_x_m", "bounce_y_m"}. The height
    of the ball is its distance in the image from the point below it, taken on the
    straight path from `feet_m` (the impact, when known) to the landing point;
    speed_ms is the length of that path over the flight time.
    """
    p = params or FLIGHT_PARAMS
    bounces = events[(events["event"] == BOUNCE_OF_PLAYER[3 - pid])
                     & (events["frame"] > contact)
                     & (events["frame"] < next_contact + p["late_bounce_s"] * fps)]
    if bounces.empty:
        return None
    bounce = bounces.iloc[0]
    seen = real_ball[real_ball["frame"].between(contact, bounce["frame"])]
    if seen.empty:
        return None
    heights = _flight_heights(seen, contact, bounce["frame"], feet_m,
                              (bounce["x_m"], bounce["y_m"]), conv, fps, p["drag_per_s"])
    time_s = (bounce["frame"] - contact) / fps
    ground_m = float(np.hypot(bounce["x_m"] - feet_m[0], bounce["y_m"] - feet_m[1]))
    return {"time_s": time_s,
            "depth_m": abs(bounce["y_m"] - NET),
            "apex_m": max(heights),
            "speed_ms": ground_m / time_s,
            "bounce_frame": float(bounce["frame"]),
            "bounce_x_m": float(bounce["x_m"]), "bounce_y_m": float(bounce["y_m"])}


def air_flight(contact, feet_m, next_contact, next_feet_m, real_ball, fps, conv,
               params=None):
    """Flight of a shot the opponent took in the air: up to their contact, or None.

    {"time_s", "depth_m" (NaN: it never landed), "apex_m", "rise_m", "in_air": True}.
    The ground line ends at the feet of the player who took it (`next_feet_m`);
    rise_m is how much the ball climbed from its first seen position to the apex.
    """
    p = params or FLIGHT_PARAMS
    if next_feet_m is None or not np.isfinite(next_contact) or next_contact <= contact:
        return None
    seen = real_ball[real_ball["frame"].between(contact + 1, next_contact - 1)]
    if len(seen) < p["air_min_points"]:
        return None
    heights = _flight_heights(seen, contact, next_contact, feet_m, next_feet_m, conv, fps,
                              p["drag_per_s"])
    return {"time_s": (next_contact - contact) / fps, "depth_m": np.nan,
            "apex_m": max(heights), "rise_m": max(heights) - heights[0], "in_air": True}


def lost_going_up(contact, side, box, next_contact, real_ball, conv, fps, params=None):
    """True if the ball left this shot going up, high, and was then lost: a lob.

    The last positions seen around the contact rise in the picture, the last one
    above the striker's head (far striker) or above the far baseline (near
    striker), and nothing is seen for lost_min_s after it; the next shot comes
    after slow_flight_s, if at all.
    """
    return lost_going_up_values(contact, side, box, next_contact, real_ball, conv, fps,
                                params)["lob"]


def lost_going_up_values(contact, side, box, next_contact, real_ball, conv, fps,
                         params=None):
    """lost_going_up with the values it read: {"lob", "why", "rise_px", "high",
    "unseen_s"} (None where the test stopped before measuring them).

    why: next_shot_soon, few_points, not_rising, not_high, seen_again or lob.
    """
    p = params or FLIGHT_PARAMS
    out = {"lob": False, "why": "", "rise_px": None, "high": None, "unseen_s": None}
    if np.isfinite(next_contact) and next_contact - contact < p["slow_flight_s"] * fps:
        return {**out, "why": "next_shot_soon"}
    seen = real_ball[real_ball["frame"].between(contact + p["lost_from_s"] * fps,
                                                contact + p["lost_to_s"] * fps)]
    if len(seen) < 2:
        return {**out, "why": "few_points"}
    last = seen.iloc[-1]
    tail = seen.tail(3)
    rise = -(tail["cy"].iloc[-1] - tail["cy"].iloc[0]) / (tail["frame"].iloc[-1] - tail["frame"].iloc[0])
    out["rise_px"] = float(rise)
    if rise < p["lost_rise_px"]:
        return {**out, "why": "not_rising"}
    if side == "far":
        high = box is not None and last["cy"] < box[1]
    else:
        _, v, w = np.linalg.inv(conv._H) @ np.array([W_m / 2, 0.0, 1.0])
        high = last["cy"] < v / w
    out["high"] = bool(high)
    if not high:
        return {**out, "why": "not_high"}
    later = real_ball[real_ball["frame"] > last["frame"]]["frame"]
    back = later.iloc[0] if len(later) else next_contact
    unseen = (back - last["frame"]) / fps if np.isfinite(back) else np.inf
    out["unseen_s"] = float(unseen)
    if unseen >= p["lost_min_s"]:
        return {**out, "lob": True, "why": "lob"}
    return {**out, "why": "seen_again"}


def classify_flight(flight, params=None, serve=False, with_rule=False):
    """flat / dropshot / lob / slice from shot_flight; lob or None from air_flight.

    A serve is never a dropshot: it lands in the service box by the rules.
    with_rule=True returns (type, rule id): flight:dropshot, flight:slow_lob,
    flight:slow_slice, flight:flat, air:lob or air:none.
    """
    p = params or FLIGHT_PARAMS

    def out(kind, rule):
        return (kind, rule) if with_rule else kind

    if flight.get("in_air"):
        # No landing point: only a lob is told, the rest is left to the shape.
        if (flight["time_s"] >= p["slow_flight_s"] and flight["apex_m"] >= p["air_lob_apex_m"]
                and flight["rise_m"] >= p["air_lob_rise_m"]):
            return out("lob", "air:lob")
        return out(None, "air:none")
    if (not serve and flight["depth_m"] <= p["drop_depth_m"]
            and flight["speed_ms"] <= p["drop_max_speed_ms"]):
        return out("dropshot", "flight:dropshot")
    if flight["speed_ms"] <= p["slow_max_speed_ms"]:
        if flight["apex_m"] >= p["lob_apex_m"]:
            return out("lob", "flight:slow_lob")
        return out("slice", "flight:slow_slice")
    return out("flat", "flight:flat")


def _speed_to_opponent(real_ball, first, last, pid, conv, fps):
    """Ball speed (m/s) towards the opponent's side between two frames, NaN if unseen."""
    seen = real_ball[real_ball["frame"].between(first, last)]
    if len(seen) < 2:
        return np.nan
    y_m = conv.to_meters_batch(seen[["cx", "cy"]].to_numpy(float))[:, 1]
    speed = (y_m[-1] - y_m[0]) * fps / (seen["frame"].iloc[-1] - seen["frame"].iloc[0])
    return -speed if pid == 1 else speed


def is_volley(contact, pid, y_m, previous, events, real_ball, conv, fps, params=None):
    """True for a shot played inside the court, before the ball bounced.

    `previous` is the shot before, (frame, player, ...) or None. The position
    matters: a bounce hidden behind a player at the baseline also leaves no bounce
    in `events`, and nobody volleys from there. The ball must also come towards the
    striker and go back, or there was no contact: a ball passing by leaves no bounce
    either.
    """
    return is_volley_values(contact, pid, y_m, previous, events, real_ball, conv, fps,
                            params)["volley"]


def is_volley_values(contact, pid, y_m, previous, events, real_ball, conv, fps,
                     params=None):
    """is_volley with the values it read: {"volley", "why", "net_m", "bounced",
    "in_ms", "out_ms"} (speeds towards the opponent, m/s; None where not measured).

    why: no_previous_shot, same_player, far_from_net, bounced, no_reversal or volley.
    """
    p = params or FLIGHT_PARAMS
    out = {"volley": False, "why": "", "net_m": float(abs(y_m - NET)), "bounced": None,
           "in_ms": None, "out_ms": None}
    if previous is None:
        return {**out, "why": "no_previous_shot"}
    if previous[1] == pid:
        return {**out, "why": "same_player"}
    if out["net_m"] > p["volley_net_m"]:
        return {**out, "why": "far_from_net"}
    landed = events[(events["event"] == BOUNCE_OF_PLAYER[pid])
                    & (events["frame"] > previous[0])
                    & (events["frame"] <= contact + p["late_bounce_s"] * fps)]
    reach = p["reversal_s"] * fps
    before = _speed_to_opponent(real_ball, contact - reach, contact - 2, pid, conv, fps)
    after = _speed_to_opponent(real_ball, contact + 2, contact + reach, pid, conv, fps)
    out.update(bounced=not landed.empty, in_ms=float(before), out_ms=float(after))
    if not landed.empty:
        return {**out, "why": "bounced"}
    if not before < 0 < after:
        return {**out, "why": "no_reversal"}
    return {**out, "volley": True, "why": "volley"}


def _num(value, digits=2):
    """A finite number rounded for the CSV, else None."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if np.isfinite(v) else None


def _shape_columns(shape_type, feats, in_feats):
    """The outgoing-shape verdict and its features (classify_shot_type, overhead)."""
    return {"shape_type": shape_type,
            "shape_diefrac": _num(feats.get("diefrac")),
            "shape_pace": _num(feats.get("pace"), 1),
            "shape_reach": _num(feats.get("reach"), 1), "shape_bb": _num(feats.get("bb")),
            "shape_peak_m": _num(feats.get("peak_m"), 1),
            "shape_tail_m": _num(feats.get("tail_m"), 1),
            "shape_rise": _num(feats.get("rise"), 1),
            "shape_apex_px": _num(feats.get("apex"), 1),
            "in_vy_px": _num((in_feats or {}).get("in_vy_px"), 1)}


def _flight_columns(flight):
    """Which flight was measured (to a bounce or to an opponent in the air) and where."""
    if flight is None:
        return {"flight_kind": "", "bounce_frame": None, "bounce_x_m": None,
                "bounce_y_m": None, "air_rise_m": None}
    return {"flight_kind": "air" if flight.get("in_air") else "bounce",
            "bounce_frame": _num(flight.get("bounce_frame"), 1),
            "bounce_x_m": _num(flight.get("bounce_x_m")),
            "bounce_y_m": _num(flight.get("bounce_y_m")),
            "air_rise_m": _num(flight.get("rise_m"), 1)}


def _lost_columns(lost):
    """lost_going_up_values, flattened for the CSV."""
    lost = lost or {}
    high = lost.get("high")
    return {"lost_why": lost.get("why", ""), "lost_rise_px": _num(lost.get("rise_px"), 1),
            "lost_high": None if high is None else int(high),
            "lost_unseen_s": _num(lost.get("unseen_s"))}


def _volley_columns(volley):
    """is_volley_values, flattened for the CSV."""
    volley = volley or {}
    bounced = volley.get("bounced")
    return {"volley_why": volley.get("why", ""), "volley_net_m": _num(volley.get("net_m"), 1),
            "volley_bounced": None if bounced is None else int(bounced),
            "volley_in_ms": _num(volley.get("in_ms"), 1),
            "volley_out_ms": _num(volley.get("out_ms"), 1)}


def analyze_shots(track, boxes, conv, fps, hands, min_gap_s=0.5,
                  vy_min=0.5, acc_thr=1.5, win=4,
                  reversal_look=6, reversal_vy_frac=0.5,
                  type_params=None, events=None, real_ball=None, serves=None):
    """Detect and classify every shot; return a DataFrame.

    events    : hits and bounces from bounce_detection.py, to correct the contacts
                that are really bounces. Without them the contacts stay as detected.
    real_ball : real detections of the ball (load_real_detections). With `events`,
                the type of a shot with a known bounce comes from its flight, a
                contact must send the ball towards the opponent, and a shot missing
                between two of the same player is added.
    serves    : from clip_serves; found from the hits on `track` when not given.
    """
    tp = type_params or SHOT_TYPE_PARAMS
    # Warn on a ball/player frame-range mismatch: non-overlapping ranges mean
    # _nearest_box never matches and the user would just see "No shots detected".
    if len(track.index) and boxes:
        b0, b1 = int(track.index.min()), int(track.index.max())
        p0, p1 = min(boxes), max(boxes)
        if b1 < p0 or p1 < b0:
            print(f"  Warning: ball frames [{b0},{b1}] don't overlap player "
                  f"frames [{p0},{p1}] - frame numbering mismatch between the "
                  f"ball CSV and the players CSV; no shots can be detected.")

    hits = detect_contacts(real_ball, boxes, fps) if real_ball is not None else detect_hits(
        track, boxes, fps, min_gap_s=min_gap_s,
                       vy_min=vy_min, acc_thr=acc_thr, win=win,
                       reversal_look=reversal_look,
                       reversal_vy_frac=reversal_vy_frac)

    # Serves come from the server's motion (detect_serves). The server's own
    # "shots" during the toss are the toss release, not contacts: replace them
    # with the serve contact.
    if serves is None:
        serves = detect_serves(boxes, conv, fps, hits, real_ball=real_ball)
    serve_starts = {c: start for c, _, start in serves}
    for contact, pid, _ in serves:
        lo, hi = contact - SERVE_PARAMS["toss_s"] * fps, contact + 0.3 * fps
        hits = [h for h in hits if not (h[1] == pid and lo <= h[0] <= hi)]
        hits.append((contact, pid, 0.0))
    smash_frames = set()
    if real_ball is not None:
        for contact, pid in detect_smashes(boxes, conv, fps, real_ball, serves):
            # The striker's motion only fills in a smash the ball did not show: when
            # the ball shows that player's hit close by, that hit is the stroke, with
            # its own contact and type (a smash from the ball is typed as one).
            near = SMASH_PARAMS["same_hit_s"] * fps
            if any(h[1] == pid and abs(h[0] - contact) <= near for h in hits):
                continue
            hits.append((contact, pid, 0.0))
            smash_frames.add(contact)
    hits.sort()
    keep = {*serve_starts, *smash_frames}
    if real_ball is not None:
        hits = ball_cannot_get_there(hits, boxes, conv, fps, keep, real_ball=real_ball)
    ball_at = {}
    if events is not None:
        hits, ball_at = move_contacts_off_bounces(hits, events, fps, min_gap_s)
    moved = set(ball_at)

    flight_known = events is not None and real_ball is not None
    if flight_known:
        hits = drop_unanswered_bounces(hits, real_ball, conv, fps,
                                       {*serve_starts, *smash_frames})
        hits = keep_last_contact_on_one_side(hits, real_ball, boxes, conv, fps,
                                             {*serve_starts, *smash_frames})
        # A contact on a bounce goes before a shot is filled in for the opponent:
        # read as a shot, it would ask for one between it and the true hit.
        hits, off_bounce = no_shot_on_a_bounce(hits, events, fps, keep, real_ball=real_ball)
        ball_at.update(off_bounce)
        moved |= set(off_bounce)
        hits, replies = answer_the_bounces(hits, events, fps)
        ball_at.update(replies)
        hits = no_bounce_on_own_side(hits, events, fps, keep)
        hits, added_hits = fill_missing_hits(hits, events, real_ball, fps)
        ball_at.update(added_hits)
    else:
        added_hits, replies = {}, {}
    # Within a point the players alternate: drop doubles, infer what is still missing.
    hits, inferred = alternate_players(hits, fps, keep)
    # The ball is within reach of the striker at every contact (serves and smashes
    # aside); an inferred shot goes where it came closest to them.
    hits, inferred, near_ball = contacts_near_the_ball(
        hits, inferred, {*serve_starts, *smash_frames}, real_ball, boxes, events, fps, ball_at)
    hits, inferred, placed = place_inferred_on_the_ball(hits, inferred, real_ball, boxes,
                                                        events, fps)
    near_ball.update(placed)
    ball_at.update(near_ball)
    if events is not None and inferred:
        hits, inferred = _inferred_off_bounces(hits, inferred, events, fps)

    previous = None         # the last shot kept: (frame, player, impact)
    n_dropped = 0
    rows = []
    for k, (f, pid, _strength) in enumerate(hits):
        is_inferred = f in inferred
        # A contact added from the flight, or inferred, was not seen: the player may
        # be out of the picture right then (a near player off the bottom edge).
        added = is_inferred or f in ball_at
        box = _nearest_box(boxes, f, pid, radius=15 if added else 3)
        if box is None:
            continue
        is_serve = f in serve_starts
        is_smash = f in smash_frames
        # ±2-frame median ball position (denoise)
        sel = track.loc[max(track.index.min(), f - 2): f + 2]
        # An all-NaN window (ball never seen here) would give nanmedian = NaN and
        # poison classify_stroke / to_meters; skip and count instead. A serve or a
        # smash is kept anyway: it is found from the striker's motion, and the ball
        # is often not detected there.
        cx_win = sel["cx"].values
        cy_win = sel["cy"].values
        if np.all(np.isnan(cx_win)) or np.all(np.isnan(cy_win)):
            if not (is_serve or is_smash or added):
                n_dropped += 1
                continue
            ball_cx = ball_cy = np.nan
        else:
            ball_cx = float(np.nanmedian(cx_win))
            ball_cy = float(np.nanmedian(cy_win))
        ball_cx, ball_cy = ball_at.get(f, (ball_cx, ball_cy))

        # A server is in the air at contact, and feet off the ground project to the
        # wrong place on the court: take the stance, before the jump.
        stance = _nearest_box(boxes, serve_starts[f], pid) if is_serve else None
        feet = _box_feet(stance or box)
        # Player feet in meters — the hitmap marks where the PLAYER struck, not the ball.
        player_x_m, player_y_m = conv.to_meters(*feet)
        side = "near" if player_y_m > NET else "far"
        stroke = ("unknown" if np.isnan(ball_cx) or is_smash
                  else classify_stroke(ball_cx, box, side, hands[pid]))
        stroke_source = "" if stroke == "unknown" else "ball_side"

        # Impact on the line of the flight, after a bounce on this side.
        impact = None
        if events is not None and previous is not None and previous[1] != pid and not is_serve:
            late = FLIGHT_PARAMS["late_bounce_s"] * fps
            bounces = events[(events["event"] == BOUNCE_OF_PLAYER[pid])
                             & (events["frame"] > previous[0])
                             & (events["frame"] < f + late)]
            if not bounces.empty:
                landed = bounces.iloc[0]
                impact = impact_point((player_x_m, player_y_m), previous[2],
                                      (landed["x_m"], landed["y_m"]))
        if impact is not None and not is_smash:
            from_impact = stroke_from_impact(impact[0], player_x_m, side, hands[pid])
            if from_impact:
                stroke, stroke_source = from_impact, "impact_line"
        impact = impact or (player_x_m, player_y_m)
        previous = (f, pid, impact)

        # Shot type from outgoing shape; contact frame `f` -> array-index `i`
        # (the frame index is contiguous).
        i = int(f - track.index.min())
        feats = _shot_type_features(track, conv, i, fps, tp["k"], tp["w30"])
        shape_type, type_rule = classify_shot_type(feats, side, tp, with_rule=True)
        shot_type = shape_type
        flight, flight_rule, lost, volley = None, "", None, None
        next_contact = hits[k + 1][0] if k + 1 < len(hits) else np.inf
        if flight_known:
            flight = shot_flight(f, pid, impact, next_contact, events, real_ball, conv, fps)
            if (flight is None and not is_serve and k + 1 < len(hits)
                    and hits[k + 1][1] != pid):
                # No bounce before the reply: the opponent took it in the air (a
                # serve that is not returned in the air is never a lob).
                next_f, next_pid = hits[k + 1][0], hits[k + 1][1]
                next_box = _nearest_box(boxes, next_f, next_pid, radius=15)
                next_feet = conv.to_meters(*_box_feet(next_box)) if next_box else None
                flight = air_flight(f, impact, next_f, next_feet, real_ball, fps, conv)
        if flight is not None:
            from_flight, flight_rule = classify_flight(flight, serve=is_serve, with_rule=True)
            if from_flight:
                shot_type, type_rule = from_flight, flight_rule
        if flight_known and not (is_serve or is_smash) and shot_type != "lob":
            lost = lost_going_up_values(f, side, box, next_contact, real_ball, conv, fps)
            if lost["lob"]:
                shot_type, type_rule = "lob", "lost_going_up"
        # Taken in the air wins over where the ball went: a drop volley or a lob
        # volley is a volley (as the shots are labelled).
        if flight_known and not (is_serve or is_smash):
            volley = is_volley_values(f, pid, player_y_m, hits[k - 1] if k else None,
                                      events, real_ball, conv, fps)
            if volley["volley"]:
                shot_type, type_rule = "volley", "volley"

        # Overhead (serve/smash): separate column; wrapped so short/missing data
        # yields "" rather than raising. Serves are already known; the ball-based
        # classifier is only asked about smashes.
        in_feats = {}
        if is_serve or is_smash:
            overhead = "serve" if is_serve else "smash"
        else:
            try:
                in_feats = _incoming_ball_features(track, conv, i, fps)
                overhead = classify_overhead(box, ball_cx, ball_cy, in_feats, feats)
            except Exception:
                overhead = ""

        guess_type = guess_rule = None
        if is_inferred:          # the contact frame is a guess: so would be the rest
            guess_type, guess_rule = shot_type, type_rule     # kept to be explained
            stroke, shot_type, overhead = "unknown", "unknown", ""
            type_rule, stroke_source = "inferred", ""
        contact_source = ("serve" if is_serve else "smash" if is_smash
                          else "inferred" if is_inferred else "from_flight" if f in added_hits
                          else "bounce_reply" if f in replies
                          else "nearest_ball" if f in near_ball
                          else "moved_off_bounce" if f in moved else "ball")

        # CAVEAT: to_meters uses the ground homography but the ball is airborne at
        # contact, so ball_x_m/ball_y_m are indicative, not exact.
        bx_m, by_m = conv.to_meters(ball_cx, ball_cy)
        rows.append({
            "frame": f, "time_s": round(f / fps, 2), "player_id": pid,
            "side": side, "hand": hands[pid], "stroke": stroke,
            "shot_type": shot_type,
            "overhead": overhead,
            "flight_s": round(flight["time_s"], 2) if flight else None,
            "landing_depth_m": (round(flight["depth_m"], 1)
                                if flight and np.isfinite(flight["depth_m"]) else None),
            "apex_m": round(flight["apex_m"], 1) if flight else None,
            "flight_speed_ms": (round(flight["speed_ms"], 1)
                                if flight and "speed_ms" in flight else None),
            "ball_pace": (round(feats["pace"], 1)
                          if feats["pace"] is not None
                          and not np.isnan(feats["pace"]) else None),
            "ball_cx": round(ball_cx, 1), "ball_cy": round(ball_cy, 1),
            "player_cx": round(_box_cx(box), 1),
            "player_x_m": round(player_x_m, 2),
            "player_y_m": round(player_y_m, 2),
            "impact_x_m": round(impact[0], 2),
            "impact_y_m": round(impact[1], 2),
            "ball_x_m": round(bx_m, 2), "ball_y_m": round(by_m, 2),
            "inferred": int(is_inferred),
            # Why: the rule that decided the type, where the contact and the stroke
            # side come from, and every value the rules read (shot_explain.py).
            "type_rule": type_rule, "flight_rule": flight_rule,
            "guess_type": guess_type, "guess_rule": guess_rule,
            "contact_source": contact_source, "stroke_source": stroke_source,
            "next_contact": _num(next_contact, 0),
            **_shape_columns(shape_type, feats, in_feats),
            **_flight_columns(flight),
            **_lost_columns(lost), **_volley_columns(volley),
        })
    if n_dropped:
        print(f"  Note: skipped {n_dropped} candidate shot(s) with an all-NaN "
              f"ball window (ball not seen around the contact frame).")
    return pd.DataFrame(rows)


# ── output ─────────────────────────────────────────────────────────────────────

def save_shot_frames(shots: pd.DataFrame, video_path: str, boxes: dict,
                     out_dir: Path) -> None:
    """Verification PNGs: shot frame with player box and ball highlighted."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  (video not available, skipping PNGs: {video_path})")
        return
    for r in shots.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, r.frame)
        ok, fr = cap.read()
        if not ok:
            continue
        box = _nearest_box(boxes, r.frame, r.player_id)
        if box:
            x, y, w, h = (int(v) for v in box)
            cv2.rectangle(fr, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(fr, (int(r.ball_cx), int(r.ball_cy)), 9, (0, 255, 255), 2)
        # shot_type absent on a legacy DataFrame
        shot_type = getattr(r, "shot_type", "")
        label = (f"P{r.player_id} {r.stroke} {shot_type} (frame {r.frame})"
                 if shot_type else f"P{r.player_id} {r.stroke} (frame {r.frame})")
        cv2.putText(fr, label, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 255, 255), 3)
        type_tag = f"_{shot_type}" if shot_type else ""
        path = (out_dir /
                f"shot_f{r.frame:05d}_P{r.player_id}_{r.stroke}{type_tag}.png")
        cv2.imwrite(str(path), fr)
    cap.release()
    print(f"  Shot PNGs saved in {out_dir}")


def print_summary(shots: pd.DataFrame, hands: dict) -> None:
    print("\n" + "=" * 56)
    print("  SHOT ANALYSIS  -  SUMMARY")
    print("=" * 56)
    if shots.empty:
        print("  No shots detected.")
        return
    has_type = "shot_type" in shots.columns
    for r in shots.itertuples():
        type_str = f"  [{r.shot_type}]" if has_type else ""
        print(f"  frame {r.frame:5d} ({r.time_s:6.2f}s)  "
              f"P{r.player_id} ({r.side:4s}, {r.hand:5s})  ->  {r.stroke}{type_str}")
    print()
    for pid, sub in shots.groupby("player_id"):
        n_fh = (sub["stroke"] == "forehand").sum()
        n_bh = (sub["stroke"] == "backhand").sum()
        n_uk = (sub["stroke"] == "unknown").sum()
        print(f"  P{pid} ({hands[pid]:5s}): {len(sub)} shots  "
              f"-  forehands {n_fh}, backhands {n_bh}, unknown {n_uk}")
    if has_type:
        print()
        for t in ("flat", "slice", "dropshot", "lob", "volley", "unknown"):
            n = (shots["shot_type"] == t).sum()
            if n:
                print(f"  shot type {t:9s}: {n}")
    if "overhead" in shots.columns:
        print()
        for t in ("serve", "smash"):
            n = (shots["overhead"] == t).sum()
            if n:
                print(f"  overhead  {t:9s}: {n}")
    print()


# ── shot hitmap (player positions on the minimap, coloured by shot type) ────────
#
# Combined category = one colour per shot: a special shot_type
# (slice/dropshot/lob/serve) wins, else the forehand/backhand stroke. Marker
# SHAPE encodes the player (P1 = circle, P2 = triangle).
SHOT_CATEGORY_COLORS = {
    "groundstroke": "#2ca02c",   # green
    "slice":    "#9467bd",   # purple
    "dropshot": "#d62728",   # red
    "lob":      "#8c564b",   # brown
    "volley":   "#e377c2",   # pink
    "serve":    "#17becf",   # cyan
    "smash":    "#d4af37",   # gold
    "unknown":  "#7f7f7f",   # grey
}
_CATEGORY_FALLBACK_COLOR = "#111111"
_SPECIAL_SHOT_TYPES = ("slice", "dropshot", "lob", "volley", "serve")
_PLAYER_MARKERS = {1: "o", 2: "^"}
_PLAYER_MARKER_FALLBACK = "s"


def shot_category(shot_type, overhead=""):
    """Colour category for a shot: overhead (serve/smash) wins, else a special
    shot_type (slice/dropshot/lob/volley/serve), else a plain groundstroke."""
    ov = (str(overhead) if overhead is not None else "").strip().lower()
    if ov in ("serve", "smash"):
        return ov
    st = (str(shot_type) if shot_type is not None else "").strip().lower()
    if st in _SPECIAL_SHOT_TYPES:
        return st
    return "groundstroke" if st == "flat" else "unknown"


def shot_side(stroke, overhead=""):
    """Letter drawn in a shot's marker: F forehand, B backhand, ? not known.

    Any shot can be played on either side, except a serve or a smash: those get none.
    """
    ov = (str(overhead) if overhead is not None else "").strip().lower()
    if ov in ("serve", "smash"):
        return ""
    return {"forehand": "F", "backhand": "B"}.get(str(stroke).strip().lower(), "?")


def save_marker_json(fig, ax, markers, png_path, dpi, extra_artists=()):
    """Where each marker landed in a PNG saved with bbox_inches="tight".

    markers: [{"x_m", "y_m", ...}]; writes <png>.json with the size of the image and,
    per marker, its other keys plus "px", "py" (pixels of the saved PNG), so a
    viewer can tell which marker was clicked. Call it with the figure as saved.
    """
    import json

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = matplotlib_pad_inches()
    box = fig.get_tightbbox(renderer, bbox_extra_artists=list(extra_artists)).padded(pad)
    out = []
    for m in markers:
        dx, dy = ax.transData.transform((m["x_m"], m["y_m"]))
        px = (dx / fig.dpi - box.x0) * dpi
        py = (box.y1 - dy / fig.dpi) * dpi
        out.append({**{k: v for k, v in m.items() if k not in ("x_m", "y_m")},
                    "px": round(float(px), 1), "py": round(float(py), 1)})
    size = [int(round(box.width * dpi)), int(round(box.height * dpi))]
    with open(Path(png_path).with_suffix(".json"), "w") as f:
        json.dump({"image": size, "markers": out}, f)


def matplotlib_pad_inches():
    import matplotlib
    pad = matplotlib.rcParams.get("savefig.pad_inches", 0.1)
    return 0.1 if pad in (None, "layout") else float(pad)


def save_shot_hitmap(shots: pd.DataFrame, out_dir,
                     title: str = "Shot hitmap (player position)") -> None:
    """Plot each shot at the PLAYER's feet (meters) on the minimap: colour for the
    type of shot, letter for its side, marker shape per player. Reuses
    player_analysis's court drawing."""
    out_dir = Path(out_dir)
    if shots is None or shots.empty:
        print("  Hitmap skipped: no shots.")
        return
    if "player_x_m" not in shots.columns or "player_y_m" not in shots.columns:
        print("  Hitmap skipped: shots.csv has no player_x_m/player_y_m columns "
              "(regenerate it with the current shot_analysis).")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from analysis.player_analysis import _draw_court

    fig, ax = plt.subplots(figsize=(5.2, 9.0))
    # Dark background to match heatmap_combined.png. _draw_court() turns the axis
    # OFF (hiding the patch -> white lines invisible on white), so re-enable a
    # dark patch below.
    fig.patch.set_facecolor("#1a1a2e")
    _draw_court(ax)
    ax.set_facecolor("#1a1a2e")
    ax.patch.set_visible(True)

    present_cats, present_players, markers = [], [], []
    for r in shots.itertuples():
        xm = getattr(r, "player_x_m", float("nan"))
        ym = getattr(r, "player_y_m", float("nan"))
        if xm is None or ym is None or np.isnan(xm) or np.isnan(ym):
            continue
        overhead = getattr(r, "overhead", "")
        cat = shot_category(getattr(r, "shot_type", None), overhead)
        color = SHOT_CATEGORY_COLORS.get(cat, _CATEGORY_FALLBACK_COLOR)
        pid = int(getattr(r, "player_id", 0))
        marker = _PLAYER_MARKERS.get(pid, _PLAYER_MARKER_FALLBACK)
        ax.scatter(xm, ym, c=color, marker=marker, s=210,
                   edgecolors="white", linewidths=0.9, zorder=5, alpha=0.95)
        ax.text(xm, ym, shot_side(getattr(r, "stroke", None), overhead), color="white",
                fontsize=7, fontweight="bold", ha="center", va="center", zorder=6)
        markers.append({"x_m": float(xm), "y_m": float(ym), "frame": int(r.frame),
                        "player_id": pid})
        if cat not in present_cats:
            present_cats.append(cat)
        if pid not in present_players:
            present_players.append(pid)

    if not present_cats:
        print("  Hitmap skipped: no shot has a valid player position.")
        plt.close(fig)
        return

    # Legend 1: shot category -> colour
    cat_handles = [Line2D([0], [0], marker="o", linestyle="",
                          markerfacecolor=SHOT_CATEGORY_COLORS.get(
                              c, _CATEGORY_FALLBACK_COLOR),
                          markeredgecolor="black", markersize=10, label=c)
                   for c in present_cats]
    # Legend 2: player -> marker shape
    plr_handles = [Line2D([0], [0],
                          marker=_PLAYER_MARKERS.get(p, _PLAYER_MARKER_FALLBACK),
                          linestyle="", markerfacecolor="white",
                          markeredgecolor="black", markersize=10, label=f"P{p}")
                   for p in sorted(present_players)]
    plr_handles += [Line2D([0], [0], marker=f"${letter}$", linestyle="",
                           markerfacecolor="white", markeredgecolor="white",
                           markersize=7, label=label)
                    for letter, label in (("F", "forehand"), ("B", "backhand"))]

    leg1 = ax.legend(handles=cat_handles, title="Shot type",
                     loc="upper left", bbox_to_anchor=(1.02, 1.0),
                     fontsize=8, framealpha=0.6, facecolor="#333",
                     edgecolor="none", labelcolor="white")
    leg1.get_title().set_color("white")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=plr_handles, title="Player",
                     loc="lower left", bbox_to_anchor=(1.02, 0.0),
                     fontsize=8, framealpha=0.6, facecolor="#333",
                     edgecolor="none", labelcolor="white")
    leg2.get_title().set_color("white")

    ax.set_title(title, color="white")
    path = out_dir / "shot_hitmap.png"
    # bbox_extra_artists ensures the out-of-axes legends are not clipped by
    # bbox_inches="tight"; facecolor keeps the dark background in the saved PNG.
    fig.savefig(path, dpi=140, bbox_inches="tight",
                bbox_extra_artists=(leg1, leg2),
                facecolor=fig.get_facecolor())
    save_marker_json(fig, ax, markers, path, 140, (leg1, leg2))   # clickable in live_view
    plt.close(fig)
    print(f"  Saved: {path}")


# ── self-test with synthetic trajectory ────────────────────────────────────────

def _synthetic_court_csv(path: str) -> None:
    """Write a synthetic court CSV: homography from 4 px corners + ITF proportions."""
    corners_m = np.array([[0, 0], [W_m, 0], [0, L_m], [W_m, L_m]],
                         dtype=np.float32)                 # TL TR BL BR
    corners_px = np.array([[700, 300], [1200, 300], [400, 860], [1500, 860]],
                          dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners_m, corners_px)

    def proj(xm, ym):
        p = H @ np.array([xm, ym, 1.0])
        return p[0] / p[2], p[1] / p[2]

    svc_t, svc_b = 18.0 * _FT, L_m - 18.0 * _FT
    pts = {"TL": (0, 0), "TR": (W_m, 0), "BL": (0, L_m), "BR": (W_m, L_m),
           "STL": (0, svc_t), "STR": (W_m, svc_t),
           "SBL": (0, svc_b), "SBR": (W_m, svc_b)}
    with open(path, "w", newline="") as f:
        f.write("label,x,y\n")
        for lab, (xm, ym) in pts.items():
            x, y = proj(xm, ym)
            f.write(f"{lab},{x:.1f},{y:.1f}\n")


def self_test() -> None:
    """
    Synthetic 4-shot rally with mid-court bounces that must NOT be detected.
    Checks frame, player and stroke, including the left-handed case.
    """
    rng = np.random.default_rng(3)
    p1 = (900, 700, 100, 190)     # near, feet y=890, cx=950
    p2 = (920, 200, 60, 120)      # far,  feet y=320, cx=950

    # (shot_frame, player, ball offset from center, expected stroke for a right-hander)
    plan = [(20, 1, +70, "forehand"),
            (60, 2, -45, "forehand"),
            (100, 1, -70, "backhand"),
            (140, 2, +45, "backhand")]

    contact = {}
    for f, pid, dx, _ in plan:
        box = p1 if pid == 1 else p2
        cx_c = box[0] + box[2] / 2.0 + dx
        cy_c = box[1] + box[3] * (0.45 if pid == 1 else 0.5)
        contact[f] = (cx_c, cy_c)

    # linear segments between contacts, with a bounce cusp at mid-court
    frames = np.arange(0, 171)
    cx = np.full(len(frames), np.nan)
    cy = np.full(len(frames), np.nan)
    keys = sorted(contact)
    segs = [(0, (950.0, 520.0), keys[0], contact[keys[0]])]
    segs += [(keys[i], contact[keys[i]], keys[i + 1], contact[keys[i + 1]])
             for i in range(len(keys) - 1)]
    segs += [(keys[-1], contact[keys[-1]], 170, (950.0, 520.0))]
    for f0, (x0, y0), f1, (x1, y1) in segs:
        for f in range(f0, f1 + 1):
            s = (f - f0) / max(1, f1 - f0)
            # bounce cusp at s=0.65 (dips toward image bottom)
            bounce = 35.0 * max(0.0, 1.0 - abs(s - 0.65) / 0.18)
            cx[f] = x0 + s * (x1 - x0)
            cy[f] = y0 + s * (y1 - y0) + bounce
    cx += rng.normal(0, 0.8, len(frames))
    cy += rng.normal(0, 0.8, len(frames))

    with tempfile.TemporaryDirectory() as tmp:
        ball_csv = os.path.join(tmp, "ball.csv")
        pd.DataFrame({"frame": frames,
                      "x": cx - 5, "y": cy - 5, "w": 10, "h": 10,
                      "cx": cx, "cy": cy, "area": 100}).to_csv(
            ball_csv, index=False)
        players_csv = os.path.join(tmp, "players.csv")
        rows = []
        for f in frames:
            for pid, box in ((1, p1), (2, p2)):
                x, y, w, h = box
                rows.append([f, pid, x, y, w, h, x + w / 2, y + h / 2, w * h])
        pd.DataFrame(rows, columns=["frame", "player_id", "x", "y", "w", "h",
                                    "cx", "cy", "area"]).to_csv(
            players_csv, index=False)
        court_csv = os.path.join(tmp, "court.csv")
        _synthetic_court_csv(court_csv)

        track = load_ball_track(ball_csv)
        boxes = load_player_boxes(players_csv)
        conv = CourtConverter(court_csv)

        failures = []
        for hands, expect_fn in (
            ({1: "right", 2: "right"}, lambda _, exp: exp),
            ({1: "right", 2: "left"},
             lambda pid, exp: exp if pid == 1 else
             ("backhand" if exp == "forehand" else "forehand")),
        ):
            shots = analyze_shots(track, boxes, conv, fps=30.0, hands=hands)
            tag = f"hands={hands}"
            if len(shots) != len(plan):
                failures.append(f"{tag}: expected {len(plan)} shots, "
                                f"detected {len(shots)}")
                continue
            for (f_exp, pid_exp, _, stroke_exp), r in zip(
                    plan, shots.itertuples()):
                stroke_exp = expect_fn(pid_exp, stroke_exp)
                if abs(r.frame - f_exp) > 4:
                    failures.append(f"{tag}: shot at frame {r.frame}, "
                                    f"expected ~{f_exp}")
                if r.player_id != pid_exp:
                    failures.append(f"{tag}: frame {r.frame} assigned to "
                                    f"P{r.player_id}, expected P{pid_exp}")
                if r.stroke != stroke_exp:
                    failures.append(f"{tag}: frame {r.frame} P{pid_exp} "
                                    f"{r.stroke}, expected {stroke_exp}")

    print("SELF-TEST shot_analysis")
    print(f"  planned shots : {[(f, p, s) for f, p, _, s in plan]}")
    if failures:
        print("  FAIL:")
        for msg in failures:
            print("   -", msg)
        raise SystemExit(1)
    print("  PASS: 4/4 shots detected and classified correctly "
          "(including the left-handed case); mid-court bounces ignored.")


# ── labelled shot-type validation (real input2 ground truth) ──────────────

# User-provided ground truth for the 23 detected shots of input2. A
# "dropshot/slice" label is ambiguous and counts correct for EITHER.
_TYPE_GROUND_TRUTH = {
    84: "flat", 115: "flat", 152: "flat", 188: "flat", 225: "flat",
    262: "dropshot", 322: "flat", 349: "slice", 389: "lob", 432: "flat",
    469: "flat", 503: "slice", 554: "flat", 594: "flat", 629: "flat",
    660: "flat", 696: "flat", 740: "dropshot/slice", 785: "flat", 828: "flat",
    861: "dropshot/slice", 912: "slice", 950: "flat",
}
_TYPE_TARGET_ACC = 0.90


def type_self_test(ball_csv: str = None, players_csv: str = None,
                   court_csv: str = None, fps: float = 30.0) -> None:
    """
    Validate the shot-TYPE classifier against the input2 ground truth,
    end-to-end through the real analyze_shots pipeline.

    Each GT frame is matched to the nearest detection within ±3 frames; extra
    detections are ignored. Exits non-zero if accuracy < 90 %.
    """
    paths = clip_paths("input2",
                       str(Path(__file__).resolve().parent.parent / "outputs"))
    ball_csv = ball_csv or paths["ball_csv"]
    players_csv = players_csv or paths["players_csv"]
    court_csv = court_csv or paths["court_csv"]

    for label, path in (("ball", ball_csv), ("players", players_csv),
                        ("court", court_csv)):
        if not os.path.exists(path):
            raise SystemExit(
                f"TYPE-SELF-TEST: missing {label} CSV: {path}\n"
                "  This test needs the real input2 outputs "
                "(run the tracking pipeline first).")

    track = load_ball_track(ball_csv)
    boxes = load_player_boxes(players_csv)
    conv = CourtConverter(court_csv)
    from analysis.bounce_detection import clip_events
    events = clip_events(ball_csv, boxes, conv, fps)
    # GT was labelled on the default right/right run
    shots = analyze_shots(track, boxes, conv, fps, {1: "right", 2: "right"}, events=events,
                          real_ball=load_real_detections(ball_csv),
                          serves=clip_serves(ball_csv, boxes, conv, fps))

    if shots.empty or "shot_type" not in shots.columns:
        raise SystemExit("TYPE-SELF-TEST: no shots / no shot_type column produced.")

    det = {int(r.frame): r.shot_type for r in shots.itertuples()}
    det_frames = sorted(det)

    def _nearest(g):
        best = None
        for d in det_frames:
            if abs(d - g) <= 3 and (best is None or abs(d - g) < abs(best - g)):
                best = d
        return best

    print("TYPE-SELF-TEST shot_analysis")
    print(f"  {'frame':>5} {'GT':>14} {'PRED':>9}  ok")
    correct = 0
    missing = 0
    rows = []
    for g in sorted(_TYPE_GROUND_TRUTH):
        gt = _TYPE_GROUND_TRUTH[g]
        d = _nearest(g)
        if d is None:
            pred = "(not detected)"
            ok = False
            missing += 1
        else:
            pred = det[d]
            ok = (pred in ("dropshot", "slice") if gt == "dropshot/slice"
                  else pred == gt)
        correct += ok
        rows.append((g, gt, pred, ok))
        print(f"  {g:>5} {gt:>14} {pred:>9}  {'Y' if ok else 'N'}")

    n = len(_TYPE_GROUND_TRUTH)
    acc = correct / n
    print(f"\n  ACCURACY: {correct}/{n} = {acc:.3f}  (target >= {_TYPE_TARGET_ACC:.2f})")
    if missing:
        print(f"  Note: {missing} ground-truth shot(s) had no detection within "
              f"+/-3 frames (detection drift, counted as wrong).")
    wrong = [(g, gt, pred) for g, gt, pred, ok in rows if not ok]
    if acc < _TYPE_TARGET_ACC:
        print("  FAIL: below target. Misclassified:")
        for g, gt, pred in wrong:
            print(f"   - frame {g}: expected {gt}, got {pred}")
        raise SystemExit(1)
    print("  PASS:", "all correct." if not wrong else
          f"{len(wrong)} miss(es) but above the {_TYPE_TARGET_ACC:.0%} target: "
          f"{[(g, gt, pred) for g, gt, pred in wrong]}")


# ── overhead (serve / smash) self-test (synthetic) ──────────────────────────────

def overhead_self_test() -> None:
    """
    Validate serve and smash detection on synthetic scenarios (same court as
    self_test):
      (a) SERVE — first shot of a point, near player still on their baseline, arm and
          racket raising the box up to the contact -> one serve at the last peak.
      (b) NO SERVE — the same motion right after an opponent shot (a rally).
      (c) SMASH — mid-court, fast descending ball, low-apex downward -> "smash".
      (d) GROUNDSTROKE — ball at waist beside the body -> "".
      (e) LOB — struck low and lofted up -> "".
    Drives the real helpers end-to-end.
    """
    # Same homography as _synthetic_court_csv: meters -> pixels.
    corners_m = np.array([[0, 0], [W_m, 0], [0, L_m], [W_m, L_m]],
                         dtype=np.float32)
    corners_px = np.array([[700, 300], [1200, 300], [400, 860], [1500, 860]],
                          dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners_m, corners_px)

    def m2px(xm, ym):
        p = H @ np.array([xm, ym, 1.0])
        return p[0] / p[2], p[1] / p[2]

    def build_track(seg, frames=80, hpx=12.0):
        """Linearly interpolate seg [(frame, cx, cy), ...] into a track DataFrame."""
        idx = np.arange(frames)
        cx = np.full(frames, np.nan)
        cy = np.full(frames, np.nan)
        for (f0, x0, y0), (f1, x1, y1) in zip(seg[:-1], seg[1:]):
            for f in range(f0, f1 + 1):
                s = (f - f0) / max(1, f1 - f0)
                cx[f] = x0 + s * (x1 - x0)
                cy[f] = y0 + s * (y1 - y0)
        return pd.DataFrame({"cx": cx, "cy": cy, "h": hpx}, index=idx)

    with tempfile.TemporaryDirectory() as tmp:
        court_csv = os.path.join(tmp, "court.csv")
        _synthetic_court_csv(court_csv)
        conv = CourtConverter(court_csv)
        fps = 30.0
        failures = []
        bw, bh = 90.0, 200.0

        # ── (a) SERVE from the server's motion ─────────────────────────────────
        # Near player just behind their baseline; far player standing still.
        feet = m2px(W_m / 2.0, L_m + 0.3)
        far_feet = m2px(W_m / 2.0, -0.5)
        heights = {f: bh for f in range(150)}
        heights.update({f: 1.4 * bh for f in range(40, 62)})      # toss: arm up
        heights.update({f: 1.05 * bh for f in range(62, 66)})     # racket drop
        heights.update({66: 1.6 * bh, 67: 1.7 * bh, 68: 1.3 * bh})  # contact at 67
        boxes = {f: {1: (feet[0] - bw / 2, feet[1] - h, bw, h),
                     2: (far_feet[0] - 20, far_feet[1] - 90, 40, 90)}
                 for f, h in heights.items()}
        toss_release = [(41, 1, 2.0)]          # the ball leaving the hand looks like a hit
        serves = detect_serves(boxes, conv, fps, toss_release + [(100, 2, 3.0)])
        if [(c, pid) for c, pid, _ in serves] != [(67, 1)]:
            failures.append(f"(a) SERVE: got {serves}, expected one serve by P1 at frame 67")

        # ── (b) NO SERVE in a rally ────────────────────────────────────────────
        serves = detect_serves(boxes, conv, fps, [(25, 2, 3.0)])     # opponent just hit
        if any(pid == 1 for _, pid, _ in serves):
            failures.append(f"(b) RALLY: got {serves}, expected no serve by P1")

        # ── (c) SMASH ──────────────────────────────────────────────────────────
        # Near player mid-court; ball arrives DESCENDING and is driven steeply DOWN.
        feet_px = m2px(W_m / 2.0, NET + 2.0)
        box = (feet_px[0] - bw / 2.0, feet_px[1] - bh, bw, bh)
        ball_cx = box[0] + bw / 2.0
        ball_cy = box[1] - 0.5 * bh             # above the head at contact
        i = 30
        seg = [(i - 12, ball_cx - 30, ball_cy - 140),
               (i, ball_cx, ball_cy),
               (i + 26, ball_cx + 40, ball_cy + 260)]
        track = build_track(seg, frames=80)
        in_feats = _incoming_ball_features(track, conv, i, fps)
        out_feats = _shot_type_features(track, conv, i, fps,
                                        SHOT_TYPE_PARAMS["k"], SHOT_TYPE_PARAMS["w30"])
        ov = classify_overhead(box, ball_cx, ball_cy, in_feats, out_feats)
        if ov != "smash":
            failures.append(
                f"(c) SMASH: got {ov!r}, expected 'smash' "
                f"(rise={out_feats['rise']:.2f}, apex={out_feats['apex']:.2f})")

        # ── (d) GROUNDSTROKE ────────────────────────────────────────────────────
        # Ball at waist, off to the side -> overhead gate fails -> "".
        feet_px = m2px(W_m / 2.0, NET + 4.0)
        box = (feet_px[0] - bw / 2.0, feet_px[1] - bh, bw, bh)
        ball_cx = box[0] + bw + 30              # off to the side
        ball_cy = box[1] + 0.6 * bh             # waist height (inside the box)
        seg = [(i - 12, ball_cx - 120, ball_cy + 10),
               (i, ball_cx, ball_cy),
               (i + 26, ball_cx + 220, ball_cy - 20)]
        track = build_track(seg, frames=80)
        in_feats = _incoming_ball_features(track, conv, i, fps)
        out_feats = _shot_type_features(track, conv, i, fps,
                                        SHOT_TYPE_PARAMS["k"], SHOT_TYPE_PARAMS["w30"])
        ov = classify_overhead(box, ball_cx, ball_cy, in_feats, out_feats)
        if ov != "":
            failures.append(f"(d) GROUNDSTROKE: got {ov!r}, expected '' (no overhead)")

        # ── (e) LOB ─────────────────────────────────────────────────────────────
        # Struck low and lofted UP -> gate fails on height -> "".
        ball_cx = box[0] + bw / 2.0
        ball_cy = box[1] + 0.5 * bh             # waist height, NOT above head
        seg = [(i - 12, ball_cx - 60, ball_cy + 30),
               (i, ball_cx, ball_cy),
               (i + 13, ball_cx + 120, ball_cy - 220),
               (i + 26, ball_cx + 240, ball_cy - 40)]
        track = build_track(seg, frames=80)
        in_feats = _incoming_ball_features(track, conv, i, fps)
        out_feats = _shot_type_features(track, conv, i, fps,
                                        SHOT_TYPE_PARAMS["k"], SHOT_TYPE_PARAMS["w30"])
        ov = classify_overhead(box, ball_cx, ball_cy, in_feats, out_feats)
        if ov != "":
            failures.append(f"(e) LOB: got {ov!r}, expected '' (no overhead)")

    print("OVERHEAD-SELF-TEST shot_analysis")
    if failures:
        print("  FAIL:")
        for msg in failures:
            print("   -", msg)
        raise SystemExit(1)
    print("  PASS: 5/5 - serve found as the opening shot from the baseline (none in a rally), smash "
          "detected; groundstroke and lob produce no overhead (zero false positives).")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shot detection and forehand/backhand classification "
                    "from the ball tracking")
    parser.add_argument("--ball", default=None,
                        help="ball CSV generated by ball_tracking.py (defaults to "
                             "outputs/<video name>/ball_coordinates/ball_<video name>.csv)")
    parser.add_argument("--players", default=None,
                        help="player tracking CSV (defaults to "
                             "outputs/<video name>/player_coordinates/players_<video name>.csv)")
    parser.add_argument("--court", default=None,
                        help="court keypoints CSV (defaults to "
                             "outputs/<video name>/court_coordinates/<video name>_court.csv)")
    parser.add_argument("--video", default="data/input2.mp4",
                        help="source video for the verification PNGs")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--p1-hand", choices=["right", "left"],
                        default=None, dest="p1_hand",
                        help="dominant hand of player 1 (default from "
                             "ground_truth/hands.csv, else right)")
    parser.add_argument("--p2-hand", choices=["right", "left"],
                        default=None, dest="p2_hand",
                        help="dominant hand of player 2 (default as for player 1)")
    parser.add_argument("--events", default=None,
                        help="events CSV from analysis/bounce_detection.py, to correct "
                             "the contacts that are really bounces")
    parser.add_argument("--min-gap", type=float, default=0.5, dest="min_gap",
                        help="minimum distance in seconds between two shots")
    # Detection thresholds (px/frame units, tuned on the demo clip).
    parser.add_argument("--vy-min", type=float, default=0.5, dest="vy_min",
                        help="min |mean vy| (px/frame) before/after for a "
                             "vy sign reversal to count as a candidate "
                             "(default 0.5)")
    parser.add_argument("--acc-thr", type=float, default=1.5, dest="acc_thr",
                        help="threshold (px/frame^2) on acceleration-magnitude "
                             "peaks (default 1.5)")
    parser.add_argument("--win", type=int, default=4, dest="win",
                        help="half-window (frames) for the before/after vy "
                             "means and the local acceleration-peak test "
                             "(default 4)")
    parser.add_argument("--reversal-look", type=int, default=6,
                        dest="reversal_look",
                        help="forward/backward half-window (frames) used to "
                             "confirm an acceleration-only candidate's vertical "
                             "reversal (default 6); not applied to candidates "
                             "that already pass the vy sign-reversal test")
    parser.add_argument("--reversal-vy-frac", type=float, default=0.5,
                        dest="reversal_vy_frac",
                        help="relaxed outgoing |mean vy| floor for that "
                             "confirmation, as a fraction of --vy-min "
                             "(default 0.5); pass 0 to require only a sign "
                             "change (closest to the pre-gate behaviour)")
    # Shot-TYPE thresholds (defaults = SHOT_TYPE_PARAMS). The meters-based cuts
    # (--drop-tail-m, --*-peak-m) assume the video fps and an accurate homography
    # and may need per-camera retuning; the scale-free cuts do not.
    parser.add_argument("--k-window", type=int, default=SHOT_TYPE_PARAMS["k"],
                        dest="k", help="outgoing kinematics window in frames "
                        "(default %(default)s)")
    parser.add_argument("--w30-window", type=int, default=SHOT_TYPE_PARAMS["w30"],
                        dest="w30", help="outgoing window for path-length ratios "
                        "(default %(default)s)")
    parser.add_argument("--drop-diefrac", type=float,
                        default=SHOT_TYPE_PARAMS["drop_diefrac"], dest="drop_diefrac",
                        help="FAR dropshot: 2nd/1st-half path-length ratio below "
                        "this (default %(default)s)")
    parser.add_argument("--drop-tail-m", type=float,
                        default=SHOT_TYPE_PARAMS["drop_tail_m"], dest="drop_tail_m",
                        help="FAR dropshot: late-window speed (m/s) below this "
                        "(default %(default)s)")
    parser.add_argument("--lob-diefrac", type=float,
                        default=SHOT_TYPE_PARAMS["lob_diefrac"], dest="lob_diefrac",
                        help="NEAR lob: path-length ratio below this "
                        "(default %(default)s)")
    parser.add_argument("--lob-pace", type=float,
                        default=SHOT_TYPE_PARAMS["lob_pace"], dest="lob_pace",
                        help="NEAR lob: scale-free pace below this "
                        "(default %(default)s)")
    parser.add_argument("--lob-reach", type=float,
                        default=SHOT_TYPE_PARAMS["lob_reach"], dest="lob_reach",
                        help="NEAR lob: scale-free reach below this "
                        "(default %(default)s)")
    parser.add_argument("--nslice-bb", type=float,
                        default=SHOT_TYPE_PARAMS["nslice_bb"], dest="nslice_bb",
                        help="NEAR slice: bowback at/above this "
                        "(default %(default)s)")
    parser.add_argument("--nslice-diefrac", type=float,
                        default=SHOT_TYPE_PARAMS["nslice_diefrac"],
                        dest="nslice_diefrac",
                        help="NEAR slice: path-length ratio below this "
                        "(default %(default)s)")
    parser.add_argument("--nslice-peak-m", type=float,
                        default=SHOT_TYPE_PARAMS["nslice_peak_m"], dest="nslice_peak_m",
                        help="NEAR slice: peak speed (m/s) below this "
                        "(default %(default)s)")
    parser.add_argument("--far-peak-m", type=float,
                        default=SHOT_TYPE_PARAMS["far_peak_m"], dest="far_peak_m",
                        help="FAR flat if peak speed (m/s) at/above this, else "
                        "slice (default %(default)s)")
    parser.add_argument("--output", default=None,
                        help="output directory (default: outputs/<video name>/shot_analysis)")
    parser.add_argument("--no-frames", action="store_true",
                        help="do not save the shot PNGs")
    parser.add_argument("--no-hitmap", action="store_true", dest="no_hitmap",
                        help="do not save the shot hitmap (player positions on "
                             "the minimap, coloured by shot type)")
    parser.add_argument("--self-test", action="store_true", dest="self_test",
                        help="validate the logic on a synthetic trajectory")
    parser.add_argument("--type-self-test", action="store_true",
                        dest="type_self_test",
                        help="validate shot-type classification against the "
                        "embedded 23-shot ground truth for input2")
    parser.add_argument("--overhead-self-test", action="store_true",
                        dest="overhead_self_test",
                        help="validate serve/smash (overhead) detection on "
                        "synthetic serve/smash/groundstroke/lob scenarios")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.type_self_test:
        type_self_test()
        return
    if args.overhead_self_test:
        overhead_self_test()
        return

    type_params = {
        "k": args.k, "w30": args.w30,
        "drop_diefrac": args.drop_diefrac, "drop_tail_m": args.drop_tail_m,
        "lob_diefrac": args.lob_diefrac, "lob_pace": args.lob_pace,
        "lob_reach": args.lob_reach, "nslice_bb": args.nslice_bb,
        "nslice_diefrac": args.nslice_diefrac, "nslice_peak_m": args.nslice_peak_m,
        "far_peak_m": args.far_peak_m,
    }

    # Missing paths come from the clip's folder. Its bounces go with its own ball
    # track, so they are only picked up when --ball is not overridden.
    paths = clip_paths(args.video)
    if args.ball is None:
        args.ball = paths["ball_csv"]
        if args.events is None and os.path.exists(paths["events_csv"]):
            args.events = paths["events_csv"]
    args.players = args.players or paths["players_csv"]
    args.court = args.court or paths["court_csv"]
    args.output = args.output or paths["shots_dir"]

    if not os.path.exists(args.ball):
        raise SystemExit(
            f"Ball CSV not found: {args.ball}\n"
            "Generate it first with the ball tracker (needs the YOLO model):\n"
            "    python tracking/ball_tracking.py")

    hands = dict(zip((1, 2), clip_hands(args.video, args.p1_hand, args.p2_hand)))
    track = load_ball_track(args.ball)
    boxes = load_player_boxes(args.players)
    conv = CourtConverter(args.court)

    shots = analyze_shots(track, boxes, conv, args.fps, hands,
                          min_gap_s=args.min_gap, vy_min=args.vy_min,
                          acc_thr=args.acc_thr, win=args.win,
                          reversal_look=args.reversal_look,
                          reversal_vy_frac=args.reversal_vy_frac,
                          type_params=type_params,
                          events=pd.read_csv(args.events) if args.events else None,
                          real_ball=load_real_detections(args.ball) if args.events else None,
                          serves=clip_serves(args.ball, boxes, conv, args.fps))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "shots.csv"
    shots.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}  ({len(shots)} shots)")

    if not args.no_frames and not shots.empty:
        save_shot_frames(shots, args.video, boxes, out_dir)

    if not args.no_hitmap:
        save_shot_hitmap(shots, out_dir)

    print_summary(shots, hands)


if __name__ == "__main__":
    main()
