"""
analysis/bounce_detection.py

Finds when and where the ball touches the ground.

Between two events the ball flies freely, so in the image it follows (almost) a
parabola, and an event is a corner where two parabolas meet:
  1. the real detections (never the filled gaps, which round the corners off) are
     split into the best sequence of parabolas by dynamic programming;
  2. each junction gives the meeting time, between two frames if needed (the ball
     covers 0.5-1 m per frame at 30 fps), the meeting point and the velocity jump.
     Where noise splits one corner into junctions a few frames apart (a short
     parabola over the corner shares the jump out between them), the points
     around it are fitted again with a single corner, continuous in position;
  3. physics decides what a junction can be. The ground only pushes the ball UP
     the image, and a bounce lies on the court: the homography is exact there,
     while an airborne ball projects elsewhere. A hit needs a player within reach;
  4. the rally order (hit, bounce on the other side, hit, ...) picks the labels,
     which is what tells a near bounce from the near hit that follows it. What the
     ball does next settles the rest: after a bounce on one side the player there
     must hit it before the ball can reach the other side, so a "bounce" followed
     by the opponent's events, with no other corner by that player in between, was
     that player's hit.

Velocity jumps are in m/s (px/frame x fps / local px-per-metre), so the thresholds
do not depend on resolution or framing. The fit tolerances are in pixels, for
1080p footage. The parabolas are fitted against the real time of each frame:
footage at 25 fps delivered at 30 repeats one frame in six (utils/frame_times.py).

Use (from project root, after the ball and player CSVs exist):
    python analysis/bounce_detection.py --video data/input2.mp4
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.shot_analysis import (
    BOUNCE_FAR,
    BOUNCE_NEAR,
    HIT_FAR,
    HIT_NEAR,
    HIT_OF_PLAYER,
    _ball_near_player,
    _nearest_box,
    _px_per_metre,
    detect_serves,
    find_contacts,
    load_ball_track,
    load_player_boxes,
    load_real_detections,
    save_marker_json,
)
from utils.court_converter import CourtConverter
from utils.court_geometry import NET, L_m, W_m
from utils.frame_times import (
    frame_times_beside,
    frames_csv_beside,
    save_frame_times,
    times_from_video,
)
from utils.paths import clip_paths, clip_stem

BOUNCE_PARAMS = {
    # Segmentation (pixels, for 1080p footage)
    "piece_penalty": 120.0,   # cost (px^2) of one more parabola
    "residual_cap_px": 15.0,  # a wrong point costs at most this much squared
    "min_piece": 5,           # detections in a parabola
    "max_piece": 75,
    "max_piece_s": 3.0,
    # Junctions
    "max_hidden_s": 0.3,      # longest detection gap across a junction
    "max_fit_gap_px": 15.0,   # the two parabolas must really meet
    "reliable_gap_px": 4.0,   # ...and meet this closely for a reliable landing point
    # One corner split into several junctions
    "corner_merge_s": 0.14,   # junctions this close are one corner, fitted again...
    "corner_half_s": 0.4,     # ...on the points this close to it (not past a neighbour)
    "corner_search_s": 0.1,   # ...placed this far around the junctions at most
    "corner_min_side": 3,     # ...with this many detections on either side
    "huber_px": 3.0,          # ...a point farther than this from the fit weighs less
    # Labels (m/s)
    "min_jump_ms": 1.0,       # below this a junction is a perspective artefact
    "min_bounce_up_ms": 5.0,  # upward velocity jump of a bounce
    "max_side_ratio": 0.5,    # sideways jump / upward jump of a bounce
    "court_margin_m": 1.0,    # a bounce lies on the court, give or take this
    # Rally order
    "reward": 1.0,            # gain of labelling one more junction
    "missed_one": 0.4,        # order cost: one event skipped (a volley, a missed hit)
    "missed_two": 0.8,        # order cost: two events skipped: below the reward, as a
                              # hit is often no junction (a gap, a soft contact)
    "repeated": 0.9,          # order cost: same event twice (a second bounce)
    "new_point_s": 2.0,       # after this long the order starts over
    "reply_from_s": 0.1,      # after a bounce, the hit is a corner or a contact near
    "reply_s": 1.0,           # ...that player from this long after it up to this long
                              # (0.47 s in the median, 1.23 s at most in 45 labelled ones)...
    "reply_unseen": 0.5,      # ...unless the ball is seen on less than this share of it,
    "reply_gap_s": 0.13,      # ...or is lost this long in it: the hit may be hidden there
    "min_bounce_gap_s": 0.4,  # two bounces in a row are never closer: the ball has to
                              # rise and fall again, or be hit and cross the net
                              # (0.93 s at least in the 88 labelled bounces)
    "serve_tol_s": 0.2,       # a junction this close to a serve contact is the serve
}

# The rally cycle: each event is followed by the next one, wrapping around.
RALLY_CYCLE = (HIT_NEAR, BOUNCE_FAR, HIT_FAR, BOUNCE_NEAR)
BOUNCES = (BOUNCE_FAR, BOUNCE_NEAR)


# ── parabola segmentation ──────────────────────────────────────────────────────

def _fit_parabola(t, pts):
    """Quadratic fit of pts(t): (centre time, 3x2 coefficients)."""
    t0 = t.mean()
    d = t - t0
    return t0, np.linalg.lstsq(np.c_[np.ones_like(d), d, d * d], pts, rcond=None)[0]


def _position(fit, t):
    t0, c = fit
    d = t - t0
    return c[0] + np.outer(d, c[1]) + np.outer(d * d, c[2])


def _velocity(fit, t):
    t0, c = fit
    return c[1] + 2.0 * c[2] * (t - t0)


def segment_trajectory(t, pts, fps, params=None):
    """Best split of the track into parabolas, as [(start, end), ...] index ranges.

    Optimal partitioning: minimises the capped squared residuals plus a penalty
    per parabola. Points that fit no parabola are left out at the cap's cost.
    For each end j, every start i is fitted at once: the normal equations of all
    the windows ending at j are running sums over the same points.
    """
    p = params or BOUNCE_PARAMS
    t = np.asarray(t, float)
    pts = np.asarray(pts, float)
    n = len(t)
    cap = p["residual_cap_px"]
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    prev = np.zeros(n + 1, int)
    is_piece = np.zeros(n + 1, bool)
    max_span = p["max_piece_s"] * fps
    for j in range(1, n + 1):
        best[j] = best[j - 1] + cap * cap
        prev[j] = j - 1
        lo, hi = max(0, j - p["max_piece"]), j - p["min_piece"]
        if hi < lo:
            continue
        starts = np.arange(lo, hi + 1)
        starts = starts[t[j - 1] - t[starts] <= max_span]
        if not len(starts):
            continue
        d = t[lo:j] - t[j - 1]                       # times of the window, <= 0
        x = pts[lo:j]
        V = np.c_[np.ones_like(d), d, d * d]         # (L, 3)
        A = np.cumsum((V[:, :, None] * V[:, None, :])[::-1], axis=0)[::-1]   # (L, 3, 3)
        B = np.cumsum((V[:, :, None] * x[:, None, :])[::-1], axis=0)[::-1]   # (L, 3, 2)
        m = starts - lo
        C = np.linalg.solve(A[m], B[m])              # (S, 3, 2) coefficients per start
        pred = np.einsum("lk,skc->slc", V, C)        # (S, L, 2)
        err = np.linalg.norm(pred - x[None], axis=2)
        inside = np.arange(j - lo)[None, :] >= m[:, None]
        cost = (best[starts] + np.where(inside, np.minimum(err, cap) ** 2, 0.0).sum(axis=1)
                + p["piece_penalty"])
        k = int(np.argmin(cost))
        if cost[k] < best[j]:
            best[j], prev[j], is_piece[j] = cost[k], starts[k], True
    pieces = []
    j = n
    while j > 0:
        if is_piece[j]:
            pieces.append((prev[j], j))
        j = prev[j]
    return pieces[::-1]


def find_junctions(t, pts, pieces, conv, fps, params=None):
    """Where consecutive parabolas meet: one row per junction.

    jump_up_ms is the change of vertical speed (positive = pushed up the image),
    jump_side_ms the change of horizontal image speed.
    """
    p = params or BOUNCE_PARAMS
    fits = [_fit_parabola(t[i:j], pts[i:j]) for i, j in pieces]
    rows = []
    for k in range(len(pieces) - 1):
        last, first = t[pieces[k][1] - 1], t[pieces[k + 1][0]]
        if first - last > p["max_hidden_s"] * fps:
            continue
        ts = np.arange(last - 3.0, first + 3.05, 0.1)
        before, after = _position(fits[k], ts), _position(fits[k + 1], ts)
        gaps = np.linalg.norm(before - after, axis=1)
        m = int(np.argmin(gaps))
        if gaps[m] > p["max_fit_gap_px"]:
            continue
        cx, cy = (before[m] + after[m]) / 2.0
        x_m, y_m = conv.to_meters(cx, cy)
        jump = _velocity(fits[k + 1], ts[m]) - _velocity(fits[k], ts[m])
        to_ms = fps / max(_px_per_metre(conv, x_m, y_m), 1e-6)
        rows.append({"frame": float(ts[m]), "cx": cx, "cy": cy, "x_m": x_m, "y_m": y_m,
                     "jump_up_ms": -jump[1] * to_ms, "jump_side_ms": jump[0] * to_ms,
                     "fit_gap_px": float(gaps[m])})
    return pd.DataFrame(rows, columns=["frame", "cx", "cy", "x_m", "y_m", "jump_up_ms",
                                       "jump_side_ms", "fit_gap_px"])


def _corner_fit(t, pts, tb, params):
    """Two parabolas meeting at time tb: p = a + b tau + c tau^2 + [tau > 0](d tau + e tau^2).

    Robust least squares (Huber weights). Returns (capped cost, coefficients, RMS of
    the points within the cap); d is the velocity jump at tb.
    """
    tau = t - tb
    after = np.maximum(tau, 0.0)
    X = np.stack([np.ones_like(tau), tau, tau * tau, after, after * after], axis=1)
    cap, huber = params["residual_cap_px"], params["huber_px"]
    w = np.ones(len(t))
    for _ in range(3):
        sw = np.sqrt(w)[:, None]
        coef = np.linalg.lstsq(X * sw, pts * sw, rcond=None)[0]
        r = np.linalg.norm(X @ coef - pts, axis=1)
        w = np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9))
    inside = r < cap
    rms = float(np.sqrt(np.mean(r[inside] ** 2))) if inside.any() else np.inf
    return float((np.minimum(r, cap) ** 2).sum()), coef, rms


def _reads_as_bounce(junction, params):
    """The physics of a bounce (see _allowed_labels), without the rally order."""
    p = params
    up, side = junction["jump_up_ms"], junction["jump_side_ms"]
    margin = p["court_margin_m"]
    return bool(-margin <= junction["x_m"] <= W_m + margin
                and -margin <= junction["y_m"] <= L_m + margin
                and up >= p["min_bounce_up_ms"] and abs(side) <= p["max_side_ratio"] * up)


def merge_split_corners(t, pts, junctions, conv, fps, params=None):
    """Junctions a few frames apart become one corner, fitted again on their points.

    Only when none of them reads as a bounce on its own: a bounce and the hit right
    after it (a half-volley) are two corners a few frames apart too.

    The corner time is searched every 0.1 frame around them; the fit takes the
    points within corner_half_s, but not those past the neighbouring junctions:
    between two corners the ball is on one parabola, while past them it is not (a
    bounce is often followed by a hit 0.3 s later). fit_gap_px is then the RMS
    residual.
    """
    p = params or BOUNCE_PARAMS
    if len(junctions) < 2:
        return junctions
    j = junctions.sort_values("frame").reset_index(drop=True)
    f = j["frame"].to_numpy(float)
    groups = [[0]]
    for k in range(1, len(f)):
        if f[k] - f[groups[-1][-1]] <= p["corner_merge_s"] * fps:
            groups[-1].append(k)
        else:
            groups.append([k])
    if all(len(g) == 1 for g in groups):
        return j
    centres = [f[g].mean() for g in groups]
    half, search = p["corner_half_s"] * fps, p["corner_search_s"] * fps
    rows = []
    for k, g in enumerate(groups):
        if len(g) == 1 or any(_reads_as_bounce(j.iloc[i], p) for i in g):
            rows += [j.iloc[i].to_dict() for i in g]
            continue
        lo = max(centres[k] - half, centres[k - 1] + 1.0 if k else -np.inf)
        hi = min(centres[k] + half, centres[k + 1] - 1.0 if k + 1 < len(groups) else np.inf)
        sel = (t >= lo) & (t <= hi)
        tt, pp = t[sel], pts[sel]
        best = None
        for tb in np.arange(f[g].min() - search, f[g].max() + search + 1e-9, 0.1):
            if min((tt < tb).sum(), (tt > tb).sum()) < p["corner_min_side"]:
                continue
            cost, coef, rms = _corner_fit(tt, pp, tb, p)
            if best is None or cost < best[0]:
                best = (cost, tb, coef, rms)
        if best is None:                 # too few points: keep the junctions as found
            rows += [j.iloc[i].to_dict() for i in g]
            continue
        _, tb, coef, rms = best
        cx, cy = coef[0]
        x_m, y_m = conv.to_meters(cx, cy)
        to_ms = fps / max(_px_per_metre(conv, x_m, y_m), 1e-6)
        jump = coef[3]
        rows.append({"frame": float(tb), "cx": cx, "cy": cy, "x_m": x_m, "y_m": y_m,
                     "jump_up_ms": -jump[1] * to_ms, "jump_side_ms": jump[0] * to_ms,
                     "fit_gap_px": rms})
    return pd.DataFrame(rows, columns=j.columns)


# ── labelling ──────────────────────────────────────────────────────────────────

def _allowed_labels(junction, boxes, params):
    """The events a junction can physically be."""
    p = params
    up, side = junction.jump_up_ms, junction.jump_side_ms
    if np.hypot(up, side) < p["min_jump_ms"]:
        return []
    labels = []
    margin = p["court_margin_m"]
    on_court = (-margin <= junction.x_m <= W_m + margin
                and -margin <= junction.y_m <= L_m + margin)
    if on_court and up >= p["min_bounce_up_ms"] and abs(side) <= p["max_side_ratio"] * up:
        labels.append(BOUNCE_FAR if junction.y_m < NET else BOUNCE_NEAR)
    f = int(round(junction.frame))
    for pid, hit in HIT_OF_PLAYER.items():
        box = _nearest_box(boxes, f, pid)
        if box is not None and _ball_near_player((junction.cx, junction.cy), box):
            labels.append(hit)
    return labels


def _order_cost(prev, cur, dt_s, params):
    """Cost of `cur` following `prev`, given how far they are along the rally cycle."""
    p = params
    if dt_s > p["new_point_s"]:
        return 0.0
    step = (RALLY_CYCLE.index(cur) - RALLY_CYCLE.index(prev)) % len(RALLY_CYCLE)
    return (p["repeated"], 0.0, p["missed_one"], p["missed_two"])[step]


PLAYER_OF_BOUNCE = {BOUNCE_NEAR: 1, BOUNCE_FAR: 2}
SAME_SIDE = {BOUNCE_NEAR: (HIT_NEAR, BOUNCE_NEAR), BOUNCE_FAR: (HIT_FAR, BOUNCE_FAR)}


def _reply_seen(junction, junctions, boxes, fps, seen, params, contacts=()):
    """True if the player on a bounce's side can have hit the ball after it.

    That hit is another corner of the path near that player, or a contact of theirs
    (shot_analysis.detect_hits: the ball turning back by them; a hit is not always a
    sharp corner), between reply_from_s and reply_s after the bounce. With the ball
    seen on less than reply_unseen of that time, or lost reply_gap_s at once, nothing
    tells: the hit may be hidden, and the bounce stands.
    """
    p = params
    pid = PLAYER_OF_BOUNCE[junction["label"]]
    lo, hi = junction["frame"] + p["reply_from_s"] * fps, junction["frame"] + p["reply_s"] * fps
    if any(c_pid == pid and lo < f <= hi for f, c_pid, *_ in contacts):
        return True
    if seen is not None:
        inside = seen[(seen > lo) & (seen <= hi)]
        if len(inside) < p["reply_unseen"] * (hi - lo):
            return True
        if np.diff(np.r_[lo, inside, hi]).max() - 1 >= p["reply_gap_s"] * fps:
            return True
    for r in junctions.itertuples():
        if lo < r.frame <= hi:
            box = _nearest_box(boxes, int(round(r.frame)), pid)
            if box is not None and _ball_near_player((r.cx, r.cy), box):
                return True
    return False


def label_events(junctions, boxes, fps, serves=(), params=None, seen=None, contacts=()):
    """Label the junctions with the best rally order; returns the events found.

    A serve contact forces a hit by the server. If the track shows no junction
    there, an event is added at the contact, to anchor the order that follows.
    Two bounces in a row less than min_bounce_gap_s apart are never chained. After
    a bounce the ball can reach the other side only if the player there hit it: a
    bounce is followed by an event of the other side only when the path shows a
    corner or a contact (`contacts`, (frame, player, ...)) by that player after it
    (_reply_seen; `seen`, the frames with the ball, tells where it could not be seen).
    """
    p = params or BOUNCE_PARAMS
    tol = p["serve_tol_s"] * fps
    nodes = []                      # (row or None, frame, allowed labels)
    served = set()
    for row in junctions.itertuples():
        labels = _allowed_labels(row, boxes, p)
        for contact, pid, _ in serves:
            if abs(row.frame - contact) <= tol:
                labels = [HIT_OF_PLAYER[pid]]
                served.add(contact)
        if labels:
            nodes.append((row, row.frame, labels))
    for contact, pid, _ in serves:
        if contact not in served:
            nodes.append((None, float(contact), [HIT_OF_PLAYER[pid]]))
    nodes.sort(key=lambda node: node[1])
    # Whether the player can have hit the ball after each node read as a bounce.
    replied = {}
    for k, (row, frame, labels) in enumerate(nodes):
        for label in labels:
            if label in SAME_SIDE and row is not None:
                replied[k, label] = _reply_seen({"frame": frame, "label": label},
                                                junctions, boxes, fps, seen, p, contacts)

    # Best chain of labelled junctions: a junction may be left out for free.
    score = [{} for _ in nodes]     # label -> (score, previous node, previous label)
    for k, (_, frame, labels) in enumerate(nodes):
        for label in labels:
            top, link = 0.0, None
            for q in range(k):
                dt_s = (frame - nodes[q][1]) / fps
                for prev_label, (s, _, _) in score[q].items():
                    if (label in BOUNCES and prev_label in BOUNCES
                            and dt_s < p["min_bounce_gap_s"]):
                        continue
                    if (prev_label in SAME_SIDE and label not in SAME_SIDE[prev_label]
                            and dt_s <= p["new_point_s"]
                            and not replied.get((q, prev_label), True)):
                        continue        # the ball crossed over unhit: no bounce there
                    value = s - _order_cost(prev_label, label, dt_s, p)
                    if value > top:
                        top, link = value, (q, prev_label)
            score[k][label] = (top + p["reward"],) + (link or (None, None))

    ends = [(s[0], k, label) for k, labels in enumerate(score) for label, s in labels.items()]
    events = []
    if ends:
        _, k, label = max(ends, key=lambda e: e[0])
        while k is not None:
            events.append((nodes[k], label))
            _, k, label = score[k][label]
    rows = [{**row._asdict(), "event": label}
            for (row, _, _), label in reversed(events) if row is not None]
    return pd.DataFrame(rows, columns=[*junctions.columns, "event"])


# ── bounces ────────────────────────────────────────────────────────────────────

def detect_events(ball, boxes, conv, fps, serves=(), params=None, times=None, contacts=()):
    """Hits and bounces read from the track, as a DataFrame sorted by time.

    times (utils.frame_times.FrameTimes) gives the real time of each frame: the
    parabolas are fitted against it, without the repeated frames, and the events
    are given back as frame numbers. contacts: the ball turning back by a player
    (shot_analysis.detect_hits), evidence of a hit after a bounce (label_events).
    """
    p = params or BOUNCE_PARAMS
    t = ball["frame"].to_numpy(float)
    pts = ball[["cx", "cy"]].to_numpy(float)
    if times is not None and times.any_repeated:
        keep = ~times.is_repeated(t)
        t, pts = times.time(t[keep]), pts[keep]
    pieces = segment_trajectory(t, pts, fps, p)
    junctions = merge_split_corners(t, pts, find_junctions(t, pts, pieces, conv, fps, p),
                                    conv, fps, p)
    if times is not None and times.any_repeated and len(junctions):
        junctions["frame"] = times.frame(junctions["frame"].to_numpy(float))
    return label_events(junctions, boxes, fps, serves, p, seen=ball["frame"].to_numpy(float),
                        contacts=contacts)


def clip_events(ball_csv, boxes, conv, fps, params=None, times=None):
    """detect_events on a clip's ball CSV, finding its serves first.

    Without `times`, the repeated frames come from the frames CSV beside the ball
    CSV, else from the track (utils.frame_times).
    """
    real = load_real_detections(ball_csv)
    contacts = find_contacts(load_ball_track(ball_csv), boxes, fps, real)
    serves = detect_serves(boxes, conv, fps, contacts, real_ball=real)
    if times is None:
        times = frame_times_beside(ball_csv, real)
    return detect_events(real, boxes, conv, fps, serves, params, times, contacts)


def bounces_from_events(events, params=None):
    """One row per bounce: frame (with decimals), pixel and court position."""
    p = params or BOUNCE_PARAMS
    b = events[events["event"].isin((BOUNCE_FAR, BOUNCE_NEAR))].copy()
    b["side"] = np.where(b["event"] == BOUNCE_FAR, "far", "near")
    b["in_court"] = b["x_m"].between(0, W_m) & b["y_m"].between(0, L_m)
    b["reliable"] = b["fit_gap_px"] <= p["reliable_gap_px"]
    b = b.drop(columns="event").reset_index(drop=True)
    return b.round({"frame": 1, "cx": 1, "cy": 1, "x_m": 2, "y_m": 2,
                    "jump_up_ms": 1, "jump_side_ms": 1, "fit_gap_px": 1})


def detect_bounces(ball, boxes, conv, fps, serves=(), params=None, times=None):
    """The bounces of a track, see bounces_from_events."""
    return bounces_from_events(detect_events(ball, boxes, conv, fps, serves, params, times),
                               params)


def save_bounce_map(bounces: pd.DataFrame, out_dir) -> None:
    """Plot the landing points on the court, numbered in rally order.

    Reuses player_analysis's court drawing.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.player_analysis import _draw_court

    fig, ax = plt.subplots(figsize=(5.2, 9.0))
    fig.patch.set_facecolor("#1a1a2e")
    _draw_court(ax)
    ax.set_facecolor("#1a1a2e")
    ax.patch.set_visible(True)
    ax.scatter(bounces["x_m"], bounces["y_m"], s=190, zorder=5, edgecolors="white",
               c=np.where(bounces["reliable"], "#f6c945", "#888888"))
    for order, r in enumerate(bounces.itertuples(), start=1):
        ax.text(r.x_m, r.y_m, str(order), color="#1a1a2e", fontsize=8, fontweight="bold",
                ha="center", va="center", zorder=6)
    ax.set_title("Bounces (grey: uncertain landing point)", color="white")
    path = Path(out_dir) / "bounce_map.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    save_marker_json(fig, ax, [{"x_m": float(r.x_m), "y_m": float(r.y_m),
                                "frame": float(r.frame), "order": k}
                               for k, r in enumerate(bounces.itertuples(), start=1)],
                     path, 140)                                 # clickable in live_view
    plt.close(fig)
    print(f"  Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find when and where the ball touches the ground")
    parser.add_argument("--video", default="data/input2.mp4",
                        help="source video: its name gives the default CSVs, and its frames "
                             "the repeated ones (once, kept as frames_<clip>.csv)")
    parser.add_argument("--ball", default=None,
                        help="ball CSV (defaults to outputs/<video name>/ball_coordinates/ball_<video name>.csv)")
    parser.add_argument("--players", default=None,
                        help="player tracking CSV (defaults to "
                             "outputs/<video name>/player_coordinates/players_<video name>.csv)")
    parser.add_argument("--court", default=None,
                        help="court keypoints CSV (defaults to "
                             "outputs/<video name>/court_coordinates/<video name>_court.csv)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output", default=None,
                        help="output directory (default: outputs/<video name>/shot_analysis)")
    parser.add_argument("--no-map", action="store_true", dest="no_map",
                        help="do not save the bounce map")
    args = parser.parse_args()

    paths = clip_paths(args.video)
    ball_csv = args.ball or paths["ball_csv"]
    players_csv = args.players or paths["players_csv"]
    court_csv = args.court or paths["court_csv"]
    if not os.path.exists(ball_csv):
        raise SystemExit(f"Ball CSV not found: {ball_csv}")

    boxes = load_player_boxes(players_csv)
    conv = CourtConverter(court_csv)
    frames_csv = frames_csv_beside(ball_csv)
    same_clip = frames_csv.endswith(f"frames_{clip_stem(args.video)}.csv")
    if os.path.exists(frames_csv) or not (same_clip and os.path.exists(args.video)):
        times = frame_times_beside(ball_csv, load_real_detections(ball_csv))
    else:                           # learnt once from the video, then kept beside the track
        times = times_from_video(args.video)
        save_frame_times(times, frames_csv)
    if times.any_repeated:
        print(f"  {int(times.repeated.sum())} repeated frames: parabolas fitted on the real "
              f"times ({times.scale:.3f} frames per real frame)")
    events = clip_events(ball_csv, boxes, conv, args.fps, times=times)
    bounces = bounces_from_events(events)

    out_dir = Path(args.output or paths["shots_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(out_dir / "events.csv", index=False)
    path = out_dir / "bounces.csv"
    bounces.to_csv(path, index=False)
    print(f"Saved: {path}  ({len(bounces)} bounces, "
          f"{int(bounces['reliable'].sum())} with a reliable landing point)")
    if not args.no_map:
        save_bounce_map(bounces, out_dir)


if __name__ == "__main__":
    main()
