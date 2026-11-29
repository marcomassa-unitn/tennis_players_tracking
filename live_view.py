#!/usr/bin/env python3
"""Display-only live viewer: original clip + boxes + synced top-down minimap.

Draws player/ball boxes on the ORIGINAL clip with a top-down minimap docked
right (moving in lockstep) and a stats panel below it. Between them, when the
clip's bounces are known, a tall court follows the ball. Nothing is saved.

Reads only what the pipeline already produced for this clip, in its folder under
outputs/ — never re-runs a tracker or YOLO — so it is fast and every overlay stays
frame-synced. Summary figures that are missing are built from the CSVs:

    player boxes  <- outputs/<video name>/player_coordinates/players_<stem>.csv  (player_tracking)
    ball box      <- outputs/<video name>/ball_coordinates/ball_<stem>.csv        (ball_tracking; OPTIONAL)
    minimap       <- players CSV projected to metres through the court CSV
    court CSV     <- outputs/<video name>/court_coordinates/<stem>_court.csv

The ball box is redrawn on the source frame from the ball CSV, so the pre-burned
annotated video is never needed.

Usage (from the project root):
    python live_view.py --video data/input2.mp4

CSV paths default to <stem>-based names under ``--output``; each is overridable.
Keys: ``space`` / ``p`` pause and resume, ``n`` steps one frame while paused,
``q`` closes the window. When the clip ends, a click on a shot or a bounce of the
summary's maps opens an inspector on it: the frames around it, replayed, beside why
it was found (analysis/shot_explain.py).
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# Project root on sys.path so utils.*/tracking.* import regardless of cwd.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# player_analysis is reused only for its px->metre conversion (_load_and_convert)
# and the ITF court constants; the minimap is drawn natively with OpenCV.
# Side effect: importing it pins matplotlib to the headless "Agg" backend (no-op
# here — no figures are created).
from analysis import player_analysis
from analysis.shot_analysis import (
    SHOT_CATEGORY_COLORS,  # hex per category — identical palette to shot_hitmap.png
    load_player_boxes,
    shot_category,  # (shot_type, overhead) -> colour category
    shot_side,  # (stroke, overhead) -> letter in the marker
)
from utils.paths import OUTPUT_ROOT, clip_paths

# ── layout constants ────────────────────────────────────────────────────────────
# RENDER and WINDOW size are decoupled: the canvas is composed at RENDER_WIDTH so
# all text rasterises large and crisp, then area-downscaled ONCE to the window
# size for display. A smaller window thus costs no text quality (it shrinks
# already-crisp pixels).
RENDER_WIDTH = 1600      # px width the canvas is COMPOSED at (quality; not the window)
SCREEN_FRACTION = 0.40   # share of the screen AREA each window covers by default
MAX_RENDER_WIDTH = 1600  # beyond this, compositing gets too slow (14 fps at 1920
                         # px on a laptop); the window stretches the canvas instead
PANEL_W   = 380          # width (px) of the right column (minimap + stats)
BALL_W    = 260          # width (px) of the ball column, tall enough for the whole court
BALL_TRAIL_S = 0.5       # length of the ball's trail
BALL_MAX_GAP_S = 2.5     # events further apart than this are not one flight
BALL_RECENT = 10         # bounces and shots kept in the column; numbers overlap beyond
                         # that, and the closing summary has them all
MINI_FRAC = 0.50         # minimap's share of the right-column height (stats gets
                         # the rest: 8 category rows + totals + footer need the room)
FONT      = cv2.FONT_HERSHEY_SIMPLEX
# Heavier font for on-VIDEO labels — they sit small over a busy court where SIMPLEX
# reads thin. Panel/minimap keep SIMPLEX (denser text on a controlled dark bg).
FONT_VIDEO = cv2.FONT_HERSHEY_DUPLEX

# Supersample factor for the side panels: rendered at SS× then INTER_AREA-shrunk
# in compose(), so thin Hershey strokes come out anti-aliased. The extra pixel
# work on a ~380-px column is sub-millisecond.
SS = 2

# On-video label style. Drawn at DISPLAY resolution (after the resize) so strokes
# stay crisp; a dark semi-transparent plate keeps the coloured text legible.
_LBL_SCALE_PLAYER = 0.6   # font scale for the "P1"/"P2" tags
_LBL_TH           = 2     # stroke thickness (true 2 px at display resolution)
_LBL_PAD          = 4     # padding (px) inside the plate around the glyphs
_LBL_BG           = (0, 0, 0)   # plate colour (BGR)
_LBL_BG_ALPHA     = 0.55  # plate opacity (0=invisible, 1=solid)

# Brighter tints for panel/legend TEXT (the pure box colours are too dark on the
# warm panel bg); on-video boxes keep the pure _BOX_COLORS.
_TINT = {1: (90, 255, 90), 2: (90, 90, 255)}   # P1 light-green, P2 light-red (BGR)
_PANEL_BG   = (40, 30, 25)     # stats panel background (BGR)
_RULE_BGR   = (70, 60, 55)     # subtle separator-line colour (BGR)
_PANEL_FG   = (230, 230, 230)  # default near-white panel text

# Shot-type legend, drawn INSIDE the minimap in the free green run-off strip left
# of the court (left sideline ~x=142 px in a 380-px panel, so x<~135 is clear).
# One row per entry: symbol + shot-type label.
_LEG_FS    = 0.38            # legend font scale
_LEG_ROW_H = 16              # row pitch (px)
_LEG_X     = 6               # left inset of the legend column (px)
_LEG_TOP   = 14              # baseline y of the first row (px)
_LEG_GAP   = 6              # gap between a symbol and its label (px)
# Stable category order so legend/stats rows never reshuffle as shots accumulate.
_LEG_ORDER = ["groundstroke", "slice", "dropshot",
              "lob", "volley", "serve", "smash", "unknown"]

# On-VIDEO player box colours, matching player_tracking._draw_players (P1 green,
# P2 red). Minimap dots reuse these via _DOT_BGR; the "P1"/"P2" labels carry id.
_BOX_COLORS = {1: (0, 255, 0), 2: (0, 0, 255)}


# ── path helpers ────────────────────────────────────────────────────────────────

def _resolve(path: str) -> str:
    """Return ``path`` if it exists, else a case-insensitive sibling match.

    Bridges a file name on disk that differs only in case from the stem-derived
    one (``input2_court.csv`` vs ``Input2_court.csv``) on case-sensitive
    filesystems. Falls back
    to the original ``path`` so the caller's "not found" message still makes sense.
    """
    if os.path.exists(path):
        return path
    folder, name = os.path.split(path)
    if folder and os.path.isdir(folder):
        for entry in os.listdir(folder):
            if entry.lower() == name.lower():
                return os.path.join(folder, entry)
    return path


# ── data loading ────────────────────────────────────────────────────────────────

def load_ball_boxes(ball_csv: str) -> dict:
    """{frame: (x, y, w, h)} from the ball CSV (frame,x,y,w,h,cx,cy,area)."""
    import pandas as pd
    df = pd.read_csv(ball_csv)
    return {int(r.frame): (int(r.x), int(r.y), int(r.w), int(r.h))
            for r in df.itertuples()}


def load_shot_markers(shots_csv: str, minimap: "Minimap",
                      bounds: tuple) -> list:
    """Pre-resolve shots.csv into render-ready markers, sorted by frame.

    Returns ``[(frame, pid, category, (px, py)), ...]`` with (px, py) in panel
    pixels via ``minimap._to_px`` (same transform as the live dots, so they share
    one coordinate system). Placed at the player's FEET (``player_x_m/y_m``) to
    match shot_hitmap.png. ``bounds`` = (x_lo, x_hi, y_lo, y_hi) walkable-area
    limits in metres. NaN positions and out-of-bounds shots are skipped; multiple
    shots per frame are all kept.
    """
    import pandas as pd
    x_lo, x_hi, y_lo, y_hi = bounds
    df = pd.read_csv(shots_csv)
    out = []
    for r in df.itertuples():
        xm = getattr(r, "player_x_m", float("nan"))
        ym = getattr(r, "player_y_m", float("nan"))
        if (xm is None or ym is None
                or (isinstance(xm, float) and np.isnan(xm))
                or (isinstance(ym, float) and np.isnan(ym))):
            continue
        xm, ym = float(xm), float(ym)
        if not (x_lo <= xm <= x_hi and y_lo <= ym <= y_hi):
            continue
        overhead = getattr(r, "overhead", "")
        cat = shot_category(getattr(r, "shot_type", None), overhead)
        side = shot_side(getattr(r, "stroke", None), overhead)
        pid = int(getattr(r, "player_id", 0))
        out.append((int(r.frame), pid, cat, side, minimap._to_px(xm, ym)))
    out.sort(key=lambda t: t[0])
    return out


def ball_ground_path(shots, bounces, fps, max_gap_s=BALL_MAX_GAP_S) -> dict:
    """{frame: (x_m, y_m)}: where the ball is above the court, on every frame.

    Projecting an airborne ball through the homography would throw it off the
    court. On the ground plane, though, a flight is a straight line at constant
    speed, so the ball simply goes from each impact to each bounce. Events too far
    apart belong to different points, and no path is drawn between them.
    """
    x, y = (("impact_x_m", "impact_y_m") if "impact_x_m" in shots.columns
            else ("player_x_m", "player_y_m"))
    anchors = {(float(r[0]), float(r[1]), float(r[2]))
               for r in shots.dropna(subset=[x, y])[["frame", x, y]].itertuples(index=False)}
    anchors |= {(float(r.frame), float(r.x_m), float(r.y_m)) for r in bounces.itertuples()}
    anchors = sorted(anchors)
    path = {}
    for (f0, x0, y0), (f1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        if f1 == f0 or f1 - f0 > max_gap_s * fps:
            continue
        for f in range(int(np.ceil(f0)), int(np.floor(f1)) + 1):
            t = (f - f0) / (f1 - f0)
            path[f] = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    return path


def load_bounce_markers(bounces, minimap: "Minimap", bounds) -> list:
    """[(frame, rally order, (px, py), reliable), ...], skipping off-limits points."""
    x_lo, x_hi, y_lo, y_hi = bounds
    return [(r.frame, order, minimap._to_px(r.x_m, r.y_m), bool(r.reliable))
            for order, r in enumerate(bounces.itertuples(), start=1)
            if x_lo <= r.x_m <= x_hi and y_lo <= r.y_m <= y_hi]


# ── minimap ─────────────────────────────────────────────────────────────────────

# Dot colours (BGR), matching _BOX_COLORS (P1 green, P2 red) so the minimap reads
# coherently with the on-video boxes.
_DOT_BGR = {1: (0, 255, 0), 2: (0, 0, 255)}


# ── shot markers (live, accumulating; colours match shot_hitmap.png) ─────────────

def _hex_to_bgr(hexstr: str) -> tuple[int, int, int]:
    """'#rrggbb' -> (B, G, R) for OpenCV; grey on a malformed value."""
    s = str(hexstr).lstrip("#")
    if len(s) != 6:
        return (127, 127, 127)
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


# Category -> BGR, converted ONCE from the shared hex palette so live markers
# match shot_hitmap.png exactly (single source of colour truth).
_CAT_BGR = {cat: _hex_to_bgr(hx) for cat, hx in SHOT_CATEGORY_COLORS.items()}
_CAT_FALLBACK_BGR = (127, 127, 127)   # grey, mirrors shot_analysis' fallback

# Shot marker geometry: hollow and ~1 px larger than the 6-px FILLED player dot,
# so it frames the spot without dwarfing it.
_SHOT_MARKER_R = 9    # hollow shot-marker "radius" (px), room for the side letter
_SHOT_MARKER_TH = 2   # hollow stroke thickness (px)
# sqrt(3)/2 — half-base offset of an equilateral up-triangle of circumradius r.
_TRI_H = 0.866


def _draw_shot_marker(img, center, pid, color_bgr, r: int = _SHOT_MARKER_R,
                      th: int = _SHOT_MARKER_TH, side: str = "") -> None:
    """Hollow, category-coloured marker; SHAPE encodes the player (P1 circle,
    P2 up-triangle, as in shot_hitmap.png) and the letter ``side`` the stroke side.

    A near-black ring 1 px wider is stroked under it so it stays legible on the
    green court and over the white lines.
    """
    px, py = int(round(center[0])), int(round(center[1]))
    outline = (20, 20, 20)
    if pid == 2:
        pts = np.array([[px,             py - r],
                        [px - _TRI_H * r, py + 0.5 * r],
                        [px + _TRI_H * r, py + 0.5 * r]], dtype=np.int32)
        cv2.polylines(img, [pts], True, outline, th + 1, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, color_bgr, th, cv2.LINE_AA)
    else:   # P1 and any unknown id -> hollow circle
        cv2.circle(img, (px, py), r + 1, outline, th, cv2.LINE_AA)
        cv2.circle(img, (px, py), r, color_bgr, th, cv2.LINE_AA)
    if side:
        fs = r / 22.0
        (tw, tx), _ = cv2.getTextSize(side, FONT, fs, th)
        cv2.putText(img, side, (px - tw // 2, py + tx // 2), FONT, fs, (255, 255, 255), th,
                    cv2.LINE_AA)


class Minimap:
    """Fast top-down court minimap drawn natively with OpenCV.

    The court (ITF singles dimensions + walkable run-off, constants from
    player_analysis) is rasterised ONCE into a base image; each frame copies that
    base and stamps the dots. Sub-millisecond and O(1) memory per frame, so it
    scales to long clips (unlike pre-rendering every frame with matplotlib).
    """

    _MARGIN = 10   # px padding around the court inside the panel

    def __init__(self, size: tuple[int, int]):
        self.w, self.h = size
        # Supersample scale (panel built at SS× on-screen width): marker/dot radii
        # and the legend scale by this to hold their on-screen size after the
        # INTER_AREA downscale in compose().
        self._s = self.w / PANEL_W
        pa = player_analysis
        # Walkable-area bounds in metres (court + run-off behind/beside).
        self._x0, self._x1 = -pa._SIDE, pa.W_m + pa._SIDE
        self._y0, self._y1 = -pa._BEHIND, pa.L_m + pa._BEHIND
        world_w = self._x1 - self._x0
        world_h = self._y1 - self._y0
        # Aspect-correct fit, then centre the court in the panel.
        usable_w, usable_h = self.w - 2 * self._MARGIN, self.h - 2 * self._MARGIN
        self._scale = min(usable_w / world_w, usable_h / world_h)
        self._ox = (self.w - world_w * self._scale) / 2.0
        self._oy = (self.h - world_h * self._scale) / 2.0
        self._base = self._draw_base()

    def _to_px(self, xm: float, ym: float) -> tuple[int, int]:
        """Metres -> panel pixels. y=0 (far baseline) maps near the top as seen
        from the camera; y grows downward toward the near baseline."""
        px = self._ox + (xm - self._x0) * self._scale
        py = self._oy + (ym - self._y0) * self._scale
        return int(round(px)), int(round(py))

    def _line_m(self, img, p0, p1, color, thickness=1):
        cv2.line(img, self._to_px(*p0), self._to_px(*p1), color, thickness,
                 cv2.LINE_AA)

    def _draw_base(self) -> np.ndarray:
        pa = player_analysis
        img = np.full((self.h, self.w, 3), (78, 106, 45), np.uint8)  # court green (BGR)
        white = (255, 255, 255)
        # singles-court perimeter
        self._line_m(img, (0, 0),      (pa.W_m, 0),      white)
        self._line_m(img, (0, pa.L_m), (pa.W_m, pa.L_m), white)
        self._line_m(img, (0, 0),      (0, pa.L_m),      white)
        self._line_m(img, (pa.W_m, 0), (pa.W_m, pa.L_m), white)
        # service lines + centre service line
        self._line_m(img, (0, pa.SVC_T),    (pa.W_m, pa.SVC_T), white)
        self._line_m(img, (0, pa.SVC_B),    (pa.W_m, pa.SVC_B), white)
        self._line_m(img, (pa.CL_X, pa.SVC_T), (pa.CL_X, pa.SVC_B), white)
        # net (yellow, thicker)
        self._line_m(img, (0, pa.NET), (pa.W_m, pa.NET), (60, 200, 240), 2)
        # (Legend is stamped per-frame in render(), not baked into the base.)
        return img

    def _draw_legend(self, img, present_cats) -> None:
        """Stamp the shot legend in the free green strip left of the court.

        One row per category in ``present_cats`` (swatch + near-WHITE label so
        dark hues stay legible), in stable _LEG_ORDER, then a P1=circle/P2=triangle
        shape key, over a darkened backdrop. Geometry/fonts scale by ``s`` for the
        SS× canvas, smoothing after the INTER_AREA downscale in compose().
        """
        s = self.w / PANEL_W
        def S(v): return int(round(v * s))
        leg_fs = _LEG_FS * 1.2 * s
        row_h = S(_LEG_ROW_H + 3)
        leg_x, leg_top, leg_gap = S(_LEG_X), S(_LEG_TOP), S(_LEG_GAP)
        th = max(2, S(1.5))               # heavier strokes (thickness-1 looked thin)

        rows = [c for c in _LEG_ORDER if c in present_cats]
        n = len(rows) + 3 + 1   # categories + 3 key rows + 1 header
        # Backdrop sized to the column; clamped to the panel just in case.
        x0, y0 = leg_x - S(3), leg_top - S(12)
        x1 = x0 + S(132)
        y1 = y0 + n * row_h + S(4)
        x1, y1 = min(x1, self.w - 1), min(y1, self.h - 1)
        ov = img[y0:y1, x0:x1].copy()
        img[y0:y1, x0:x1] = cv2.addWeighted(
            ov, 0.35, np.zeros_like(ov), 0.0, 0.0)   # darken 65% for contrast

        sym_r = S(6)   # swatch radius
        lbl_x = leg_x + 2 * sym_r + leg_gap
        y = leg_top
        cv2.putText(img, "Shots", (leg_x, y), FONT, leg_fs,
                    _PANEL_FG, th, cv2.LINE_AA)
        y += row_h
        for cat in rows:
            color = _CAT_BGR.get(cat, _CAT_FALLBACK_BGR)
            cv2.circle(img, (leg_x + sym_r, y - S(4)), sym_r, color, th, cv2.LINE_AA)
            cv2.putText(img, cat, (lbl_x, y), FONT, leg_fs, _PANEL_FG, th,
                        cv2.LINE_AA)
            y += row_h
        # player shape key (neutral white so only the SHAPE carries identity)
        for pid, lbl in ((1, "P1"), (2, "P2")):
            _draw_shot_marker(img, (leg_x + sym_r, y - S(4)), pid,
                              _PANEL_FG, r=sym_r, th=max(1, S(1)))
            cv2.putText(img, lbl, (lbl_x, y), FONT, leg_fs, _PANEL_FG, th,
                        cv2.LINE_AA)
            y += row_h
        cv2.putText(img, "F fore  B back", (leg_x, y), FONT, leg_fs, _PANEL_FG, th,
                    cv2.LINE_AA)

    def render(self, positions: dict, shot_markers=None,
               present_cats=None) -> np.ndarray:
        """Compose one BGR minimap frame.

        ``positions`` = {pid: (xm, ym)} live dots; ``shot_markers`` =
        [(pid, category, side, (px, py)), ...] accumulated so far; ``present_cats``
        drives the in-minimap legend. Markers are stamped FIRST (history layer)
        and live dots LAST (present layer), so a dot is never hidden; markers are
        hollow so an overlapping dot still shows its ring. Legend stamped last to
        stay readable over everything.
        """
        img = self._base.copy()
        # Scale marker/dot geometry to the SS× canvas (constant on-screen size
        # after compose()'s downscale).
        s = self._s
        mk_r, mk_th = int(round(_SHOT_MARKER_R * s)), max(1, int(round(_SHOT_MARKER_TH * s)))
        dot_r = int(round(6 * s))
        if shot_markers:
            for pid, cat, side, center in shot_markers:
                _draw_shot_marker(img, center, pid,
                                  _CAT_BGR.get(cat, _CAT_FALLBACK_BGR),
                                  r=mk_r, th=mk_th, side=side)
        for pid, (xm, ym) in positions.items():
            cv2.circle(img, self._to_px(xm, ym), dot_r,
                       _DOT_BGR.get(pid, (255, 255, 255)), -1, cv2.LINE_AA)
        if present_cats:
            self._draw_legend(img, present_cats)
        return img


class BallMap(Minimap):
    """Tall court following the ball: its path, its bounces in order and the shots."""

    def __init__(self, size: tuple[int, int]):
        super().__init__(size)
        self._s = SS          # this column is narrower than the one Minimap scales by

    def render(self, ball_xy, trail, bounces, shot_markers) -> np.ndarray:
        """Compose one frame; history first, the ball last so it is never hidden.

        ``ball_xy`` = (xm, ym) or None, ``trail`` = recent (xm, ym), oldest first,
        ``bounces`` = [(order, (px, py), reliable), ...] and ``shot_markers`` =
        [(pid, category, side, (px, py)), ...], both accumulated so far.
        """
        img = self._base.copy()
        s = self._s
        for pid, cat, side, center in shot_markers:
            _draw_shot_marker(img, center, pid, _CAT_BGR.get(cat, _CAT_FALLBACK_BGR),
                              r=int(round(8 * s)), th=max(1, int(round(s))), side=side)
        for order, center, reliable in bounces:
            cv2.circle(img, center, int(round(9 * s)),
                       (69, 201, 246) if reliable else (136, 136, 136), -1, cv2.LINE_AA)
            cv2.circle(img, center, int(round(9 * s)), (255, 255, 255),
                       max(1, int(round(s))), cv2.LINE_AA)
            text = str(order)
            fs = 0.42 * s
            th = max(1, int(round(1.2 * s)))
            (tw, tx), _ = cv2.getTextSize(text, FONT, fs, th)
            cv2.putText(img, text, (center[0] - tw // 2, center[1] + tx // 2), FONT, fs,
                        (30, 26, 26), th, cv2.LINE_AA)
        if len(trail) > 1:
            pts = np.array([self._to_px(*p) for p in trail], np.int32)
            cv2.polylines(img, [pts], False, (0, 255, 255), max(1, int(round(2 * s))),
                          cv2.LINE_AA)
        if ball_xy is not None:
            center = self._to_px(*ball_xy)
            cv2.circle(img, center, int(round(6 * s)), (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, center, int(round(5 * s)), (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "Ball", (int(round(8 * s)), int(round(20 * s))), FONT, 0.55 * s,
                    _PANEL_FG, max(1, int(round(1.5 * s))), cv2.LINE_AA)
        return img


# ── stats placeholder ───────────────────────────────────────────────────────────

def render_stats_panel(size: tuple[int, int], counts: dict,
                       cats: list, ended: bool = False, sides=None) -> np.ndarray:
    """Live per-player shot tally, two columns (P1 | P2).

    ``counts`` = {pid: {category: n}}; ``cats`` is the fixed ordered category list
    so rows never reshuffle; ``sides`` = {pid: {"F": n, "B": n}}. Each column lists
    one counter per category, the forehands and backhands, then the per-player
    total; the footer shows rally length = total shots by both players.
    ``ended`` switches the title to FINAL and adds the "press q" footer.
    """
    w, h = size
    # Rendered at SS× then area-downscaled in compose, so derive ``s`` from the
    # incoming width and express all sizes as NATIVE units * s (resolution-
    # agnostic). Labels are near-white with the colour carried ONLY in the swatch,
    # so every row clears a contrast floor regardless of hue.
    panel = np.full((h, w, 3), _PANEL_BG, np.uint8)
    s = w / PANEL_W                                   # native -> render scale
    def S(v): return int(round(v * s))                # scale a length
    def fs(v): return v * s                           # scale a font size
    th_body = max(1, S(1))                            # ~2 px at SS=2
    th_bold = max(2, S(1.5))

    # Title band + separator rule.
    title = "FINAL STATS" if ended else "SHOT STATS"
    cv2.putText(panel, title, (S(16), S(28)), FONT, fs(0.7), _PANEL_FG,
                th_bold, cv2.LINE_AA)
    cv2.line(panel, (S(12), S(40)), (w - S(12), S(40)), _RULE_BGR, max(1, S(1)),
             cv2.LINE_AA)

    # Two equal columns headed by each player in their brightened tint.
    col_x = {1: S(16), 2: w // 2 + S(10)}
    head_y = S(62)
    for pid in (1, 2):
        cv2.putText(panel, f"P{pid}", (col_x[pid], head_y), FONT, fs(0.66),
                    _TINT.get(pid, _PANEL_FG), th_bold, cv2.LINE_AA)

    # Row pitch is FIT-DRIVEN: divide header->footer space by the row count
    # (categories + total) so everything stays above the footer, clamped to a
    # readable range. Font tracks the pitch with a legible floor, so a short panel
    # shrinks text rather than colliding.
    top = S(86)                                  # first counter baseline
    foot = S(48)                                 # footer band reserved at bottom
    n_rows = len(cats) + 2                        # categories + sides + the "total" row
    avail = (h - foot) - top
    pitch = int(np.clip(avail / max(1, n_rows), S(13), S(24)))
    row_fs = float(np.clip(pitch / s / 24.0 * 0.5, 0.40, 0.52))  # native font, tracks pitch
    cv2.line(panel, (w // 2, S(70)), (w // 2, h - foot), _RULE_BGR,
             max(1, S(1)), cv2.LINE_AA)

    y = top
    for cat in cats:
        color = _CAT_BGR.get(cat, _CAT_FALLBACK_BGR)
        for pid in (1, 2):
            n = counts.get(pid, {}).get(cat, 0)
            cv2.circle(panel, (col_x[pid] + S(6), y - S(5)), max(2, S(5)), color,
                       th_body, cv2.LINE_AA)
            cv2.putText(panel, f"{cat}: {n}", (col_x[pid] + S(18), y), FONT,
                        fs(row_fs), _PANEL_FG, th_body, cv2.LINE_AA)
        y += pitch
    for pid in (1, 2):
        side = (sides or {}).get(pid, {})
        cv2.putText(panel, f"F: {side.get('F', 0)}   B: {side.get('B', 0)}",
                    (col_x[pid] + S(18), y), FONT, fs(row_fs), _PANEL_FG, th_body, cv2.LINE_AA)
    y += pitch

    # per-player total flows after the last category (n_rows reserved its slot),
    # then a thin rule separates it from the footer band.
    cv2.line(panel, (S(12), y - pitch + S(4)), (w - S(12), y - pitch + S(4)),
             _RULE_BGR, max(1, S(1)), cv2.LINE_AA)
    for pid in (1, 2):
        total = sum(counts.get(pid, {}).values())
        cv2.putText(panel, f"total: {total}", (col_x[pid], y), FONT,
                    fs(row_fs + 0.02), _TINT.get(pid, _PANEL_FG), th_bold,
                    cv2.LINE_AA)

    # footer: rally length = total shots played by BOTH players
    cv2.line(panel, (S(12), h - foot + S(4)), (w - S(12), h - foot + S(4)),
             _RULE_BGR, max(1, S(1)), cv2.LINE_AA)
    rally_total = sum(sum(counts.get(pid, {}).values()) for pid in (1, 2))
    cv2.putText(panel, f"Rally length: {rally_total} shots",
                (S(16), h - S(22)), FONT, fs(0.52), (200, 220, 255), th_body,
                cv2.LINE_AA)
    if ended:
        cv2.putText(panel, "clip ended - press q to quit",
                    (S(16), h - S(6)), FONT, fs(0.46), (160, 200, 160),
                    th_body, cv2.LINE_AA)
    return panel




# ── compositing ─────────────────────────────────────────────────────────────────

def draw_label(img: np.ndarray, text: str, anchor: tuple[int, int],
               color: tuple, scale: float = _LBL_SCALE_PLAYER,
               thickness: int = _LBL_TH, pad: int = _LBL_PAD,
               above: bool = True) -> None:
    """Draw ``text`` over a dark semi-transparent plate, in place.

    Call on the ALREADY-RESIZED display image so glyphs rasterise once at final
    size (no softening downscale). ``anchor`` is a bbox-edge point; ``above=True``
    puts the plate just above it (framing a box top-left). The plate is clamped to
    the image so an edge label never indexes out of range.
    """
    (tw, th), base = cv2.getTextSize(text, FONT_VIDEO, scale, thickness)
    pw, ph = tw + 2 * pad, th + base + 2 * pad
    ax, ay = anchor
    x0 = int(np.clip(ax, 0, max(0, img.shape[1] - pw)))
    if above:
        y0 = int(np.clip(ay - ph - 2, 0, max(0, img.shape[0] - ph)))
    else:
        y0 = int(np.clip(ay, 0, max(0, img.shape[0] - ph)))
    x1, y1 = x0 + pw, y0 + ph
    roi = img[y0:y1, x0:x1]
    if roi.size:   # blend a dark plate behind the glyphs
        plate = np.full_like(roi, _LBL_BG)
        img[y0:y1, x0:x1] = cv2.addWeighted(
            roi, 1.0 - _LBL_BG_ALPHA, plate, _LBL_BG_ALPHA, 0.0)
    cv2.putText(img, text, (x0 + pad, y1 - pad - base), FONT_VIDEO, scale,
                color, thickness, cv2.LINE_AA)


def compose(frame: np.ndarray, minimap: np.ndarray, stats: np.ndarray,
            disp_h: int, panel_w: int, mini_h: int,
            player_overlays=(), ball_overlay=None, ball_panel=None,
            ball_w: int = 0) -> np.ndarray:
    """Assemble [ video | ball | (minimap / stats) ] into one canvas of height disp_h.

    Overlays are drawn HERE on the resized video (not the source frame) so label
    strokes stay crisp instead of softening under the source->display downscale.
    ``player_overlays`` = [(pid, x, y, w, h, color), ...] (box + "P#" label),
    ``ball_overlay`` = (x, y, w, h) (box, no label), both in SOURCE-pixel coords,
    scaled by the frame's resize factor. The side panels arrive at SS× and are
    area-downscaled here for smooth text. With ``ball_panel`` None there is no ball
    column.
    """
    h0, w0 = frame.shape[:2]
    vw = int(round(w0 * (disp_h / h0)))
    # INTER_AREA is the alias-free filter for this ~0.5× downscale; INTER_LINEAR
    # softened court and box edges.
    video = cv2.resize(frame, (vw, disp_h), interpolation=cv2.INTER_AREA)

    # Scale source-pixel coords to the resized video, then draw boxes + labels.
    sx, sy = vw / w0, disp_h / h0
    for pid, x, y, w, h, color in player_overlays:
        X, Y, W, H = (int(round(x * sx)), int(round(y * sy)),
                      int(round(w * sx)), int(round(h * sy)))
        cv2.rectangle(video, (X, Y), (X + W, Y + H), color, 2, cv2.LINE_AA)
        draw_label(video, f"P{pid}", (X, Y), color, _LBL_SCALE_PLAYER)
    if ball_overlay is not None:
        x, y, w, h = ball_overlay
        X, Y, W, H = (int(round(x * sx)), int(round(y * sy)),
                      int(round(w * sx)), int(round(h * sy)))
        cv2.rectangle(video, (X, Y), (X + W, Y + H), (0, 255, 255), 2, cv2.LINE_AA)

    canvas = np.zeros((disp_h, vw + ball_w + panel_w, 3), np.uint8)
    canvas[:, :vw] = video
    # Area-downscale the SS× panels to fit their exact sub-regions (also avoids
    # any assembly shape mismatch).
    if ball_panel is not None:
        canvas[:, vw:vw + ball_w] = cv2.resize(
            ball_panel, (ball_w, disp_h), interpolation=cv2.INTER_AREA)
    px = vw + ball_w
    canvas[0:mini_h, px:px + panel_w]      = cv2.resize(
        minimap, (panel_w, mini_h), interpolation=cv2.INTER_AREA)
    canvas[mini_h:disp_h, px:px + panel_w] = cv2.resize(
        stats, (panel_w, disp_h - mini_h), interpolation=cv2.INTER_AREA)
    return canvas


def _fit_to_screen(canvas: np.ndarray, window_width: int) -> np.ndarray:
    """Downscale the whole canvas (aspect-preserved) to ``window_width``.

    The ONE place render resolution becomes window size: a single INTER_AREA step
    shrinking RENDER_WIDTH-composed, already-crisp pixels, so a smaller window
    costs no text quality. No-op when the canvas already fits; ``window_width<=0``
    disables scaling (show at full render resolution).
    """
    if window_width and window_width > 0 and canvas.shape[1] > window_width:
        scale = window_width / canvas.shape[1]
        new_h = int(round(canvas.shape[0] * scale))
        return cv2.resize(canvas, (window_width, new_h),
                          interpolation=cv2.INTER_AREA)
    return canvas


def _enable_dpi_awareness() -> None:
    """Make Windows report and use real pixels for this process.

    Must run BEFORE the first OpenCV window is created: switching DPI awareness
    after a window exists (on a screen scaled to 125-150 %) leaves its client
    area and the drawn image out of sync -- the image sits in the top-left
    corner of a mostly white window until the window is resized. No-op
    elsewhere.
    """
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor aware
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _screen_size(default=(1920, 1080)) -> tuple[int, int]:
    """(width, height) of the primary screen in px; ``default`` if unknown (Windows-only API)."""
    try:
        import ctypes
        u = ctypes.windll.user32
        w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return int(w), int(h)
    except Exception:
        pass
    return default


def _window_size(aspect: float, screen_fraction: float = SCREEN_FRACTION,
                 width: int | None = None) -> tuple[int, int]:
    """(w, h) of a window with the given width/height ``aspect``.

    With ``width`` it is used as is; otherwise the window covers
    ``screen_fraction`` of the screen area, capped to fit on the screen.
    """
    sw, sh = _screen_size()
    if not width or width <= 0:
        width = (screen_fraction * sw * sh * aspect) ** 0.5
        width = min(width, 0.95 * sw, 0.90 * sh * aspect)
    width = int(round(width))
    return width, int(round(width / aspect))


PAUSE_KEYS = (ord(" "), ord("p"))
STEP_KEY = ord("n")


def _draw_frame_number(img: np.ndarray, idx: int) -> None:
    """Frame number in the bottom-left corner of the video, on a dark box (in place).

    Bottom, not top: the PAUSED banner covers the top of the window.
    """
    h = img.shape[0]
    scale = max(0.5, h / 1100)
    thick = max(1, int(round(scale * 2)))
    text = f"frame {idx}"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(round(6 * scale))
    x0, y1 = pad, h - pad
    cv2.rectangle(img, (x0, y1 - th - base - 2 * pad), (x0 + tw + 2 * pad, y1),
                  (0, 0, 0), -1)
    cv2.putText(img, text, (x0 + pad, y1 - base - pad), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thick, cv2.LINE_AA)


def _wait_while_paused(win_name: str, shown: np.ndarray) -> str:
    """Hold the current frame until a key: "resume", "step" (one frame) or "quit"."""
    img = shown.copy()
    bar_h = max(28, img.shape[0] // 22)
    cv2.rectangle(img, (0, 0), (img.shape[1], bar_h), (0, 0, 0), -1)
    cv2.putText(img, "PAUSED  -  space: resume   n: next frame   q: quit",
                (10, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                bar_h / 42, (255, 255, 255), max(1, bar_h // 20), cv2.LINE_AA)
    cv2.imshow(win_name, img)
    # Ignore the pause key for a moment: keyboard auto-repeat of the press that
    # paused the clip must not resume it straight away.
    t_paused = time.perf_counter()
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in PAUSE_KEYS and time.perf_counter() - t_paused > 0.3:
            return "resume"
        if key == STEP_KEY:
            return "step"
        if key == ord("q"):
            return "quit"
        # Closing the window with the mouse also quits.
        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"


def _place_window(win_name: str, w: int, h: int) -> None:
    """Resize an OpenCV window to w x h and centre it on the primary screen.

    Called right after the window's first imshow(): sizing a WINDOW_NORMAL
    window before it has an image is unreliable on Windows.
    """
    cv2.resizeWindow(win_name, w, h)
    _center_window(win_name, w, h)
    # Take the keyboard focus, so key presses reach the window rather than the
    # terminal it was started from (Windows; elsewhere the window manager does it).
    try:
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW(None, win_name)
        if hwnd:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
    except Exception:
        pass
    cv2.waitKey(1)


def _center_window(win_name: str, w: int, h: int) -> None:
    """Centre an OpenCV window's w×h box on the primary screen."""
    sw, sh = _screen_size()
    x = max(0, (sw - w) // 2)
    y = max(0, (sh - h) // 2)
    cv2.moveWindow(win_name, x, y)


# ── on-launch analysis generation ────────────────────────────────────────────────

def _analysis_ready(clip_dir, shots_csv, players_csv=None) -> bool:
    """True if the clip's folder holds the shots and summary figures drawn from them.

    A figure older than the CSV it shows is stale (new results unzipped over old
    figures, a pipeline run again): the summary would not match the clip.
    """
    if not (shots_csv and os.path.exists(shots_csv)):
        return False
    sources = {
        os.path.join("player_analysis", "heatmap_combined.png"): players_csv,
        os.path.join("player_analysis", "zones.png"): players_csv,
        os.path.join("shot_analysis", "shot_hitmap.png"): shots_csv,
        os.path.join("shot_analysis", "bounce_map.png"):
            os.path.join(clip_dir, "shot_analysis", "bounces.csv"),
    }
    for _, rel in _SUMMARY_FIGS:
        fig = os.path.join(clip_dir, rel)
        if not os.path.exists(fig):
            return False
        src = sources.get(rel)
        if src and os.path.exists(src) and os.path.getmtime(src) > os.path.getmtime(fig):
            return False
        # The maps that can be clicked need where their markers are (shot_analysis.
        # save_marker_json); figures drawn before that are drawn again.
        if rel in _CLICKABLE_FIGS and not os.path.exists(os.path.splitext(fig)[0] + ".json"):
            return False
    return True


def _generate_analysis_figures(players_csv, court_csv, ball_csv, output_dir,
                               fps, min_area, anchor, shots_csv=None):
    """Draw the summary figures in-process, headless.

    heatmap_combined.png + zones.png (player_analysis), shot_hitmap.png
    (shot_analysis) and bounce_map.png (bounce_detection) only — the slow
    minimap.gif and per-shot PNGs are skipped. The bounces and shots are those of
    the clip's folder (the run being shown, offline or real time); only when they
    are missing are they computed from the ball track, and saved.
    Agg backend, so nothing pops up. Raises on any failure so the caller aborts
    (the figures are required for the end-of-clip summary).
    """
    from pathlib import Path

    import pandas as pd

    from analysis import player_analysis as pa
    from analysis import shot_analysis as sa
    from analysis.bounce_detection import bounces_from_events, clip_events, save_bounce_map
    from utils.court_converter import CourtConverter

    fps = fps or 30.0
    hand_map = {1: "right", 2: "right"}

    # --- player analysis: combined heatmap + court zones (no gif) ---
    pa_dir = Path(output_dir) / "player_analysis"
    pa_dir.mkdir(parents=True, exist_ok=True)
    player_data = pa._load_and_convert(players_csv, court_csv, min_area, anchor)
    if not player_data:
        raise RuntimeError("player analysis produced no player tracks.")
    pa._save_heatmaps(player_data, pa_dir)                 # -> heatmap_combined.png
    zone_df = pa._compute_zone_stats(player_data, fps)
    pa._save_zone_outputs(player_data, zone_df, pa_dir)    # -> zones.png

    # --- bounces and shots: those of the run, else computed from the ball track ---
    sa_dir = Path(output_dir) / "shot_analysis"
    sa_dir.mkdir(parents=True, exist_ok=True)
    shots_csv = shots_csv or str(sa_dir / "shots.csv")
    bounces_csv = sa_dir / "bounces.csv"
    if os.path.exists(shots_csv) and bounces_csv.exists():
        save_bounce_map(pd.read_csv(bounces_csv), sa_dir)  # -> bounce_map.png
        sa.save_shot_hitmap(pd.read_csv(shots_csv), sa_dir)  # -> shot_hitmap.png
        return
    if not (ball_csv and os.path.exists(ball_csv)):
        raise RuntimeError(
            f"ball CSV not found ({ball_csv}); the shot hitmap can't be built.\n"
            "Run 'python tracking/ball_tracking.py' first, or launch without the "
            "summary by removing this requirement.")
    track = sa.load_ball_track(ball_csv)
    boxes = sa.load_player_boxes(players_csv)
    conv = CourtConverter(court_csv)
    # Same shots as the pipeline: contacts and types rely on the bounces.
    events = clip_events(ball_csv, boxes, conv, fps)
    events.to_csv(sa_dir / "events.csv", index=False)
    bounces = bounces_from_events(events)
    bounces.to_csv(bounces_csv, index=False)
    save_bounce_map(bounces, sa_dir)                       # -> bounce_map.png
    shots = sa.analyze_shots(track, boxes, conv, fps, hand_map, events=events,
                             real_ball=sa.load_real_detections(ball_csv),
                             serves=sa.clip_serves(ball_csv, boxes, conv, fps))
    shots.to_csv(shots_csv, index=False)
    sa.save_shot_hitmap(shots, sa_dir)                     # -> shot_hitmap.png


# ── end-of-clip summary window ───────────────────────────────────────────────────

# The three figures tiled when the clip ends, with their fixed paths relative to
# the clip's folder (see player_analysis.py / shot_analysis.py).
_SUMMARY_FIGS = [
    ("Combined heatmap", os.path.join("player_analysis", "heatmap_combined.png")),
    ("Court zones",      os.path.join("player_analysis", "zones.png")),
    ("Shot hitmap",      os.path.join("shot_analysis",   "shot_hitmap.png")),
    ("Bounces",          os.path.join("shot_analysis",   "bounce_map.png")),
]
_SUMMARY_BG = (26, 26, 46)   # dark indigo, matches the analysis figures' bg (BGR)
# The maps whose markers open the inspector when clicked: what each marker is.
_CLICKABLE_FIGS = {_SUMMARY_FIGS[2][1]: "shot", _SUMMARY_FIGS[3][1]: "bounce"}
_SUMMARY_BAR_H = 34


def _summary_panel(title: str, img, panel_h: int, bar_h: int = _SUMMARY_BAR_H) -> np.ndarray:
    """One labelled summary column: title bar over the figure (or a 'not found'
    placeholder), scaled to ``panel_h`` total height."""
    fig_h = panel_h - bar_h
    if img is None:                      # missing/unreadable -> placeholder
        w = int(round(fig_h * 0.45))
        col = np.full((panel_h, w, 3), _SUMMARY_BG, np.uint8)
        cv2.putText(col, "not found", (10, panel_h // 2), FONT, 0.6,
                    (120, 120, 160), 1, cv2.LINE_AA)
    else:
        h0, w0 = img.shape[:2]
        w = max(1, int(round(w0 * fig_h / h0)))
        fig = cv2.resize(img, (w, fig_h), interpolation=cv2.INTER_AREA)
        col = np.full((panel_h, w, 3), _SUMMARY_BG, np.uint8)
        col[bar_h:bar_h + fig_h, :] = fig
    # title bar
    cv2.putText(col, title, (10, 23), FONT, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
    return col


def _show_summary_window(output_dir: str, window_name: str,
                         screen_fraction: float = SCREEN_FRACTION,
                         panel_h: int = 660):
    """Open a separate, centred window tiling heatmap | zones | hitmap | bounces.

    Returns (found, image shown, layout): found is True if at least one figure was
    found; layout maps each figure's pixels to the window's, {rel: (x0, y0, scale)}
    with shown = (x0 + px * scale, y0 + py * scale). Missing figures become a
    labelled placeholder rather than an error, so a partial pipeline still works.
    """
    cols, found, sizes = [], False, {}
    for title, rel in _SUMMARY_FIGS:
        path = os.path.join(output_dir, rel)
        img = cv2.imread(path) if os.path.exists(path) else None
        if img is not None:
            found = True
            sizes[rel] = img.shape[:2]
        else:
            print(f"  Summary: '{title}' not found at {path} (skipped).")
        cols.append(_summary_panel(title, img, panel_h))

    gap = 12
    total_w = sum(c.shape[1] for c in cols) + gap * (len(cols) + 1)
    board = np.full((panel_h + 2 * gap, total_w, 3), _SUMMARY_BG, np.uint8)
    x = gap
    offsets = {}
    for (_, rel), c in zip(_SUMMARY_FIGS, cols):
        board[gap:gap + panel_h, x:x + c.shape[1]] = c
        offsets[rel] = x
        x += c.shape[1] + gap

    # Same share of the screen as the main window, whatever the screen size.
    w, h = _window_size(board.shape[1] / board.shape[0], screen_fraction)
    k = w / board.shape[1]
    interp = cv2.INTER_AREA if w < board.shape[1] else cv2.INTER_CUBIC
    board = cv2.resize(board, (w, h), interpolation=interp)
    fig_h = panel_h - _SUMMARY_BAR_H
    layout = {rel: (offsets[rel] * k, (gap + _SUMMARY_BAR_H) * k, fig_h / ph * k)
              for rel, (ph, _pw) in sizes.items()}

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, board)
    _place_window(window_name, w, h)
    return found, board, layout


# ── clicking a shot or a bounce in the summary ─────────────────────────────────

def load_map_markers(output_dir) -> dict:
    """{rel: [(px, py, marker), ...]}: the markers of the clickable maps, in pixels of
    their PNG (shot_analysis.save_marker_json), scaled to the PNG actually saved."""
    import json
    out = {}
    for rel in _CLICKABLE_FIGS:
        png = os.path.join(output_dir, rel)
        meta = os.path.splitext(png)[0] + ".json"
        if not (os.path.exists(png) and os.path.exists(meta)):
            continue
        with open(meta) as f:
            data = json.load(f)
        img = cv2.imread(png)
        if img is None:
            continue
        jw, jh = data.get("image") or (img.shape[1], img.shape[0])
        sx, sy = img.shape[1] / max(jw, 1), img.shape[0] / max(jh, 1)
        out[rel] = [(m["px"] * sx, m["py"] * sy, m) for m in data.get("markers", [])]
    return out


def _hit_marker(layout, markers, x, y, radius=14.0):
    """(kind, marker) of the marker nearest the click (x, y) in the summary window,
    within `radius` window pixels; None if the click is on none."""
    best = None
    for rel, items in markers.items():
        if rel not in layout:
            continue
        x0, y0, scale = layout[rel]
        for px, py, marker in items:
            d = float(np.hypot(x0 + px * scale - x, y0 + py * scale - y))
            if d <= radius and (best is None or d < best[0]):
                best = (d, _CLICKABLE_FIGS[rel], marker)
    return None if best is None else best[1:]


def load_ball_rows(ball_csv: str) -> dict:
    """{frame: (x, y, w, h, filled)} from the ball CSV; filled: not a detection."""
    import pandas as pd
    df = pd.read_csv(ball_csv)
    filled = df["interpolated"] if "interpolated" in df.columns else np.zeros(len(df))
    return {int(r.frame): (int(r.x), int(r.y), int(r.w), int(r.h), bool(f))
            for r, f in zip(df.itertuples(), filled)}


INSPECT_WIDTH = 960       # px of the video in the inspector
INSPECT_TEXT_W = 760      # px of the text column
INSPECT_SPANS = (15, 30)  # frames shown before and after the event (w switches)
INSPECT_SPEEDS = (0.5, 0.25, 1.0)   # playback speed (s cycles)
_INSPECT_FS = 0.47
_INSPECT_ROW = 19
_INSPECT_KEYS = "space play/pause   a/d frame   w +-15/30   s speed   g save GIF   q close"


def _wrap(lines, width=92):
    """Wrap the explanation lines, keeping their indent (">>" lines included)."""
    import textwrap
    out = []
    for line in lines:
        if len(line) <= width:
            out.append(line)
            continue
        indent = " " * (len(line) - len(line.lstrip(" >")) + 2)
        out += textwrap.wrap(line, width, subsequent_indent=indent) or [""]
    return out


def _text_panel(lines, w, h):
    """The explanation, the deciding steps (">>") in yellow."""
    panel = np.full((h, w, 3), _PANEL_BG, np.uint8)
    y = 26
    for line in _wrap(lines):
        color = (80, 220, 255) if line.startswith(">>") else _PANEL_FG
        if line.startswith(("Shot at", "Bounce at")):
            color = (255, 255, 255)
        cv2.putText(panel, line, (12, y), FONT, _INSPECT_FS, color, 1, cv2.LINE_AA)
        y += _INSPECT_ROW
    return panel


def _dashed_rect(img, p0, p1, color, dash=4):
    (x0, y0), (x1, y1) = p0, p1
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                 ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1.0, (i + 1) / n)
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * t0), int(a[1] + (b[1] - a[1]) * t0)),
                     (int(a[0] + (b[0] - a[0]) * t1), int(a[1] + (b[1] - a[1]) * t1)),
                     color, 1, cv2.LINE_AA)


def _read_frames(video, first, last, width):
    """{frame: image resized to `width`} for first..last, and the resize factor."""
    cap = cv2.VideoCapture(video)
    first = max(0, first)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, scale = {}, 1.0
    for f in range(first, last + 1):
        ok, img = cap.read()
        if not ok:
            break
        scale = width / img.shape[1]
        frames[f] = cv2.resize(img, (width, int(round(img.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
    cap.release()
    return frames, scale


def _inspect_view(img, f, scale, center, marks, boxes, ball_rows, kind):
    """One frame of the inspector: players, ball (dashed: not a detection), its trail,
    the offset from the event and the event's own frames named."""
    out = img.copy()
    for pid, (x, y, w, h) in boxes.get(f, {}).items():
        cv2.rectangle(out, (int(x * scale), int(y * scale)),
                      (int((x + w) * scale), int((y + h) * scale)),
                      _BOX_COLORS.get(pid, (0, 255, 0)), 2, cv2.LINE_AA)
    trail = [ball_rows[g] for g in range(f - 8, f + 1) if g in ball_rows]
    pts = [(int((b[0] + b[2] / 2) * scale), int((b[1] + b[3] / 2) * scale)) for b in trail]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(out, a, b, (0, 200, 255), 1, cv2.LINE_AA)
    ball = ball_rows.get(f)
    if ball is not None:
        x, y, w, h, filled = ball
        p0 = (int(x * scale) - 6, int(y * scale) - 6)
        p1 = (int((x + w) * scale) + 6, int((y + h) * scale) + 6)
        if filled:
            _dashed_rect(out, p0, p1, (0, 255, 255))
        else:
            cv2.rectangle(out, p0, p1, (0, 255, 255), 2, cv2.LINE_AA)
    label = f"frame {f}   {kind} {f - center:+d}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, label, (10, 21), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if f in marks:
        text = marks[f]
        (tw, _), _ = cv2.getTextSize(text, FONT_VIDEO, 0.9, 2)
        cv2.putText(out, text, (out.shape[1] - tw - 12, 23), FONT_VIDEO, 0.9,
                    (80, 220, 255), 2, cv2.LINE_AA)
    return out


def _save_gif(images, path, fps, speed):
    """The images as a looping GIF at `speed` x real time (Pillow)."""
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = [Image.fromarray(cv2.cvtColor(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2),
                                                      interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_BGR2RGB)) for im in images]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(round(1000 / (fps * speed))))


def inspect_event(kind, row, video, boxes, ball_rows, fps, out_dir,
                  screen_fraction=SCREEN_FRACTION):
    """Window on one shot or bounce: the frames around it, replayed, beside why it
    was found. Blocks until closed (q / Esc / the window's close button)."""
    from analysis.shot_explain import explain_bounce, explain_shot

    lines = explain_shot(row, fps) if kind == "shot" else explain_bounce(row, fps)
    center = int(round(float(row["frame"])))
    marks = {center: "CONTACT" if kind == "shot" else "BOUNCE"}
    if kind == "shot":
        for key, text in (("bounce_frame", "BOUNCE"), ("next_contact", "NEXT SHOT")):
            v = row.get(key)
            if v is not None and isinstance(v, (int, float)) and np.isfinite(v):
                marks.setdefault(int(round(v)), text)
    span_max = max(INSPECT_SPANS)
    frames, scale = _read_frames(video, center - span_max, center + span_max, INSPECT_WIDTH)
    if not frames:
        print(f"  Inspector: no frames around {center} in {video}")
        return
    vid_h = next(iter(frames.values())).shape[0]
    text_h = max(vid_h + 34, 26 + _INSPECT_ROW * (len(_wrap(lines)) + 1))
    panel = _text_panel(lines, INSPECT_TEXT_W, text_h)
    name = f"{kind}_{center}"
    win = f"Inspect {kind} at frame {center}  (q: close)"

    def canvas(f, span, note=""):
        view = _inspect_view(frames[f], f, scale, center, marks, boxes, ball_rows, kind)
        left = np.full((text_h, INSPECT_WIDTH, 3), _PANEL_BG, np.uint8)
        left[:vid_h] = view
        bar = f"+-{span} frames   speed x{speed}   {note or _INSPECT_KEYS}"
        cv2.putText(left, bar, (10, vid_h + 22), FONT, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
        return np.hstack([left, panel])

    span_i, speed_i = 0, 0
    span, speed = INSPECT_SPANS[span_i], INSPECT_SPEEDS[speed_i]
    f, playing, note = center, False, ""
    first = canvas(f, span)
    w, h = _window_size(first.shape[1] / first.shape[0], max(screen_fraction, 0.5))
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, first)
    _place_window(win, w, h)
    while True:
        lo, hi = max(center - span, min(frames)), min(center + span, max(frames))
        f = min(max(f, lo), hi)
        cv2.imshow(win, canvas(f, span, note))
        key = cv2.waitKey(max(1, int(1000 / (fps * speed))) if playing else 50) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("q"), 27):
            break
        if key != 255:
            note = ""
        if key == ord(" "):
            playing = not playing
        elif key == ord("a"):
            playing, f = False, f - 1
        elif key == ord("d"):
            playing, f = False, f + 1
        elif key == ord("w"):
            span_i = (span_i + 1) % len(INSPECT_SPANS)
            span = INSPECT_SPANS[span_i]
        elif key == ord("s"):
            speed_i = (speed_i + 1) % len(INSPECT_SPEEDS)
            speed = INSPECT_SPEEDS[speed_i]
        elif key == ord("g"):
            path = os.path.join(out_dir, "shot_analysis", "inspect", f"{name}.gif")
            _save_gif([canvas(g, span, " ") for g in range(lo, hi + 1)], path, fps, speed)
            note = f"saved {path}"
            print(f"  Inspector: {note}")
        elif playing:
            f = lo if f >= hi else f + 1
    cv2.destroyWindow(win)


def _event_row(kind, marker, shots, bounces):
    """The shots.csv / bounces.csv row of a clicked marker, as a dict (None if gone)."""
    table = shots if kind == "shot" else bounces
    if table is None or table.empty:
        return None
    if kind == "shot":
        match = table[(table["frame"] == marker["frame"])
                      & (table["player_id"] == marker["player_id"])]
        if match.empty:
            return None
        return match.iloc[0].to_dict()
    i = (table["frame"] - float(marker["frame"])).abs().idxmin()
    return table.loc[i].to_dict()


# ── playback ────────────────────────────────────────────────────────────────────

def run(video, players_csv, court_csv, ball_csv, min_area, anchor,
        disp_h, fps_override, shots_csv=None, max_shot_markers=0,
        render_width=RENDER_WIDTH, window_width=None,
        output_dir=None, screen_fraction=SCREEN_FRACTION) -> None:
    # Solve the RENDER height so the canvas width (video + side columns) == render_width
    # while the video keeps its aspect ratio. The shown window is a separate,
    # smaller size (canvas area-downscaled once at display time):
    #   vw + side_w = render_width, vw = src_w*disp_h/src_h
    #   => disp_h = (render_width - side_w) * src_h / src_w.
    _enable_dpi_awareness()   # before any window exists (see its docstring)
    # --- the summary figures and shots come from the clip's folder; only what is
    # missing is built, from the CSVs. Abort on failure — the summary needs them. ---
    if _analysis_ready(output_dir, shots_csv, players_csv):
        print(f"  Analysis figures: reusing those in {output_dir}")
    else:
        print("  Drawing the analysis figures (heatmap, zones, shot hitmap, bounces)...")
        try:
            _generate_analysis_figures(players_csv, court_csv, ball_csv, output_dir,
                                       fps_override or 30.0, min_area, anchor, shots_csv)
        except Exception as e:
            raise SystemExit(
                f"Analysis generation failed: {e}\n"
                "Fix the inputs above and relaunch (the end-of-clip summary needs "
                "the combined heatmap, zones and shot hitmap).") from e
        print("  Analysis figures ready.")

    # The ball column needs the bounces, and the layout needs to know about it.
    bounces_csv = os.path.join(output_dir, "shot_analysis", "bounces.csv")
    has_ball_map = (os.path.exists(bounces_csv) and bool(shots_csv)
                    and os.path.exists(shots_csv))
    ball_w = BALL_W if has_ball_map else 0
    side_w = PANEL_W + ball_w

    probe = cv2.VideoCapture(video)
    src_w = probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920.0
    src_h = probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080.0
    probe.release()
    # Window size from the canvas aspect ratio (video + side columns), which
    # itself depends on the render width: render as wide as the window (up to
    # MAX_RENDER_WIDTH) so text is not upscaled, and iterate to a fixed point.
    def canvas_aspect(width):
        return width / ((width - side_w) * src_h / src_w)

    requested_width, base_render = window_width, render_width
    for _ in range(3):
        window_width, win_h = _window_size(canvas_aspect(render_width),
                                           screen_fraction, requested_width)
        render_width = max(base_render, min(window_width, MAX_RENDER_WIDTH))
    if render_width and render_width > side_w + 80 and src_w > 0:
        disp_h = int(round((render_width - side_w) * src_h / src_w))

    # --- per-frame overlays, indexed by absolute frame number ---
    boxes = load_player_boxes(players_csv)
    print(f"  Player boxes: {len(boxes)} frames from {players_csv}")

    if ball_csv and os.path.exists(ball_csv):
        ball_boxes = load_ball_boxes(ball_csv)
        print(f"  Ball boxes  : {len(ball_boxes)} frames from {ball_csv}")
    else:
        ball_boxes = {}
        print(f"  Ball boxes  : none (no ball CSV at {ball_csv}); ball overlay "
              "disabled.\n               Run 'python tracking/ball_tracking.py' "
              "to enable it.")

    # --- minimap: project players to metres, indexed by frame for O(1) lookup ---
    player_data = player_analysis._load_and_convert(
        players_csv, court_csv, min_area, anchor)
    indexed = {pid: sub.set_index("frame") for pid, sub in player_data.items()}
    # Walkable-area bounds (1 m of slack), same guard as player_analysis._save_minimap.
    x_lo, x_hi = -player_analysis._SIDE - 1, player_analysis.W_m + player_analysis._SIDE + 1
    y_lo, y_hi = -player_analysis._BEHIND - 1, player_analysis.L_m + player_analysis._BEHIND + 1
    mini_h = int(round(disp_h * MINI_FRAC))
    # Built at SS× so court lines + legend smooth after compose()'s downscale.
    # _to_px (and the markers pre-resolved through it) inherit the SS× scale, so
    # everything stays self-consistent.
    minimap = Minimap((PANEL_W * SS, mini_h * SS))

    # --- shots: pre-resolve to render-ready markers (optional overlay) ---
    shot_markers = []
    if shots_csv and os.path.exists(shots_csv):
        try:
            shot_markers = load_shot_markers(
                shots_csv, minimap, (x_lo, x_hi, y_lo, y_hi))
            print(f"  Shot markers: {len(shot_markers)} shots from {shots_csv}")
        except Exception as e:   # a bad CSV must never break playback
            print(f"  Shot markers: failed to load ({e}); continuing without them.")
            shot_markers = []
    else:
        print(f"  Shot markers: none (no shots CSV at {shots_csv}); shot overlay "
              "disabled.\n               Run 'python analysis/shot_analysis.py' to "
              "enable it.")

    # --- ball column: path on the court, bounces and shots, in its own coordinates ---
    ball_map, ball_path, ball_bounces, ball_shots = None, {}, [], []
    if has_ball_map:
        import pandas as pd
        try:
            bounces = pd.read_csv(bounces_csv)
            ball_map = BallMap((ball_w * SS, disp_h * SS))
            ball_path = ball_ground_path(pd.read_csv(shots_csv), bounces,
                                         fps_override or 30.0)
            ball_bounces = load_bounce_markers(bounces, ball_map, (x_lo, x_hi, y_lo, y_hi))
            ball_shots = load_shot_markers(shots_csv, ball_map, (x_lo, x_hi, y_lo, y_hi))
            print(f"  Ball column : {len(ball_bounces)} bounces from {bounces_csv}")
        except Exception as e:   # a bad CSV must never break playback
            print(f"  Ball column : failed to load ({e}); left empty.")
            ball_map = BallMap((ball_w * SS, disp_h * SS))

    def ball_panel(frame_idx: int):
        """The ball column at frame_idx, None when the clip has no bounces."""
        if ball_map is None:
            return None
        n = int(BALL_TRAIL_S * (fps_override or 30.0))
        trail = [ball_path[g] for g in range(frame_idx - n, frame_idx + 1) if g in ball_path]
        return ball_map.render(ball_path.get(frame_idx), trail,
                               [b[1:] for b in ball_bounces if b[0] <= frame_idx][-BALL_RECENT:],
                               [m[1:] for m in ball_shots if m[0] <= frame_idx][-BALL_RECENT:])

    # FIXED legend: all categories in shots.csv, computed once so the full key
    # shows from frame 0 (it does NOT build up). None when there are no shots.
    legend_cats = {m[2] for m in shot_markers} or None
    # Ordered category list for the stats columns (only types that occur).
    stat_cats = [c for c in _LEG_ORDER if legend_cats and c in legend_cats]

    def minimap_positions(frame_idx: int) -> dict:
        """{pid: (xm, ym)} for players present and in range at frame_idx."""
        out = {}
        for pid, idf in indexed.items():
            if frame_idx in idf.index:
                row = idf.loc[frame_idx]
                xm, ym = float(row["x_m"]), float(row["y_m"])
                if x_lo <= xm <= x_hi and y_lo <= ym <= y_hi:
                    out[pid] = (xm, ym)
        return out

    # --- video playback ---
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")

    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    # A CSV that stops well before the end of the video comes from an
    # interrupted tracking run; say so instead of silently drawing nothing.
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for label, per_frame in (("Player", boxes), ("Ball", ball_boxes)):
        if per_frame and total_frames and max(per_frame) < total_frames - fps:
            print(f"  WARNING: {label} CSV ends at frame {max(per_frame)} of "
                  f"{total_frames}; the tracking run was probably interrupted. "
                  "Re-run it to get overlays for the whole clip.")

    win = "Tennis Live View  (space: pause, q: quit)"
    # Frames are pre-downscaled to window_width, so the shown image is 1:1 crisp.
    # The window is sized and centred after its first frame (see _place_window).
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    window_placed = False
    print(f"  Render @ {render_width}px wide -> window {window_width}x{win_h}px "
          f"({screen_fraction:.0%} of the screen unless --window-width is given).")
    print(f"  Playing at {fps:.0f} fps - in the window: space/p pause, "
          "n next frame (while paused), q quit.")
    idx = 0
    paused = False          # True after a single-frame step: pause again
    # Playback clock: frame i is due at clock_start + i / fps. When drawing a
    # frame takes longer than 1 / fps, late frames are skipped (decoded, not
    # drawn), so the clip always plays at real speed, as video players do.
    clock_start = None
    # shot_markers is frame-sorted, so one advancing pointer (next_shot) reveals
    # each marker as its frame is reached and keeps it shown to clip end
    # (O(total shots), not per frame).
    active_markers = []     # [(pid, cat, side, center), ...] — frames already crossed
    next_shot = 0
    # Per-player tally, bumped exactly when a shot is revealed so the panel
    # counters stay in step with the markers.
    counts = {1: {}, 2: {}}
    sides = {1: {}, 2: {}}
    last_canvas = None      # final composite to freeze on after the clip
    try:
        while True:
            if clock_start is not None and not paused:
                late = int((time.perf_counter() - clock_start) * fps) - idx
                for _ in range(max(0, late)):
                    if not cap.grab():
                        break
                    idx += 1
            ret, frame = cap.read()
            if not ret:
                break

            # Collect overlays in SOURCE-pixel coords; compose() draws them on the
            # resized video so the text stays crisp.
            player_overlays = []
            for pid, box in boxes.get(idx, {}).items():
                x, y, w, h = (int(v) for v in box)
                color = _BOX_COLORS.get(pid, (0, 255, 0))
                player_overlays.append((pid, x, y, w, h, color))

            # Ball box (yellow), drawn without a label.
            ball = ball_boxes.get(idx)
            ball_overlay = ball[:4] if ball is not None else None

            # Reveal every shot whose frame has been reached (it then persists),
            # bumping that player's per-category counter as its marker appears.
            while next_shot < len(shot_markers) and shot_markers[next_shot][0] <= idx:
                _f, _pid, _cat, _side, _center = shot_markers[next_shot]
                active_markers.append((_pid, _cat, _side, _center))
                pc = counts.setdefault(_pid, {})
                pc[_cat] = pc.get(_cat, 0) + 1
                ps = sides.setdefault(_pid, {})
                ps[_side] = ps.get(_side, 0) + 1
                next_shot += 1
            # Optional clutter cap: keep only the most recent N markers (0 = all).
            shown = (active_markers[-max_shot_markers:]
                     if max_shot_markers else active_markers)

            # legend_cats is FIXED (full key from frame 0). Panels render at SS×
            # and area-downscale in compose() for smooth text.
            mini = minimap.render(minimap_positions(idx), shown, legend_cats)
            stats = render_stats_panel((PANEL_W * SS, (disp_h - mini_h) * SS),
                                       counts, stat_cats, sides=sides)
            last_canvas = compose(frame, mini, stats, disp_h, PANEL_W, mini_h,
                                  player_overlays, ball_overlay, ball_panel(idx), ball_w)
            # Downscale the high-res canvas to the window size ONCE here.
            shown_img = _fit_to_screen(last_canvas, window_width)
            if shown_img is last_canvas:            # keep the end-of-clip canvas clean
                shown_img = shown_img.copy()
            _draw_frame_number(shown_img, idx)
            cv2.imshow(win, shown_img)
            if not window_placed:
                _place_window(win, window_width, win_h)
                window_placed = True
            if clock_start is None:
                clock_start = time.perf_counter() - idx / fps

            # Wait until the next frame is due (at least 1 ms, to pump events).
            wait_s = clock_start + (idx + 1) / fps - time.perf_counter()
            key = cv2.waitKey(max(1, int(wait_s * 1000))) & 0xFF
            if key in PAUSE_KEYS or paused:
                action = _wait_while_paused(win, shown_img)
                paused = action == "step"
                if action == "quit":
                    key = ord("q")
                else:
                    cv2.imshow(win, shown_img)      # drop the PAUSED banner
                    # Restart the clock from here: no catching up after a pause.
                    clock_start = time.perf_counter() - (idx + 1) / fps
            if key == ord("q"):
                cv2.destroyAllWindows()
                return
            idx += 1

        # --- clip finished: FREEZE on the last frame, recomposed with the final
        # tally, and block until 'q'. ---
        if last_canvas is not None:
            mini = minimap.render(minimap_positions(max(idx - 1, 0)),
                                  (active_markers[-max_shot_markers:]
                                   if max_shot_markers else active_markers),
                                  legend_cats)
            stats = render_stats_panel((PANEL_W * SS, (disp_h - mini_h) * SS),
                                       counts, stat_cats, ended=True, sides=sides)
            # Reuse the last video frame in last_canvas's left part; only the
            # panels are re-stamped (area-downscaled, same as compose).
            final = last_canvas.copy()
            final[0:mini_h, -PANEL_W:] = cv2.resize(
                mini, (PANEL_W, mini_h), interpolation=cv2.INTER_AREA)
            final[mini_h:disp_h, -PANEL_W:] = cv2.resize(
                stats, (PANEL_W, disp_h - mini_h), interpolation=cv2.INTER_AREA)
            cv2.imshow(win, _fit_to_screen(final, window_width))
            # Separate window tiling the whole-clip analysis figures; a click on a
            # shot or a bounce of the maps opens the inspector on it.
            summary_win = ("Clip summary  (heatmap | zones | shot hitmap | bounces)"
                           "  - click a shot or a bounce")
            found, board, layout = _show_summary_window(output_dir, summary_win,
                                                        screen_fraction)
            if found:
                print(f"  Summary window: heatmap + zones + shot hitmap + bounces "
                      f"(from {output_dir}).")
            markers = load_map_markers(output_dir)
            clicks = []
            cv2.setMouseCallback(summary_win, lambda event, x, y, *_: clicks.append((x, y))
                                 if event == cv2.EVENT_LBUTTONDOWN else None)
            import pandas as pd
            shots_df = (pd.read_csv(shots_csv) if shots_csv and os.path.exists(shots_csv)
                        else None)
            bounces_df = pd.read_csv(bounces_csv) if os.path.exists(bounces_csv) else None
            ball_rows = load_ball_rows(ball_csv) if ball_csv and os.path.exists(ball_csv) else {}
            print("  Clip finished - frozen on last frame; click a shot or a bounce in the "
                  "summary to inspect it, 'q' to quit.")
            while True:
                if cv2.waitKey(50) & 0xFF == ord("q"):
                    break
                if not clicks:
                    continue
                x, y = clicks[-1]
                clicks.clear()
                hit = _hit_marker(layout, markers, x, y)
                row = _event_row(*hit, shots_df, bounces_df) if hit else None
                if row is not None:
                    inspect_event(hit[0], row, video, boxes, ball_rows, fps, output_dir,
                                  screen_fraction)
                    clicks.clear()              # clicks made while it was open
                    cv2.imshow(summary_win, board)
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ── CLI ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live viewer: video + player/ball boxes + synced minimap "
                    "(+ reserved stats panel).")
    parser.add_argument("--video", default="data/input2.mp4",
                        help="input video (default: data/input2.mp4)")
    parser.add_argument("--output", default=OUTPUT_ROOT,
                        help="base output dir, holding one folder per video")
    parser.add_argument("--players", default=None,
                        help="player tracking CSV "
                             "(default: outputs/<video name>/player_coordinates/players_<stem>.csv)")
    parser.add_argument("--ball", default=None,
                        help="ball CSV "
                             "(default: outputs/<video name>/ball_coordinates/ball_<stem>.csv; optional)")
    parser.add_argument("--court", default=None,
                        help="court keypoints CSV "
                             "(default: outputs/<video name>/court_coordinates/<stem>_court.csv)")
    parser.add_argument("--realtime", action="store_true",
                        help="show the results of realtime_pipeline.py "
                             "(same as --output outputs/realtime)")
    parser.add_argument("--shots", default=None,
                        help="shot analysis CSV (default: outputs/<video name>/shot_analysis/"
                             "shots.csv; optional - when present, shots accumulate on the minimap)")
    parser.add_argument("--max-shot-markers", type=int, default=0,
                        dest="max_shot_markers",
                        help="cap simultaneously shown shot markers "
                             "(0 = unlimited, the default accumulate behaviour)")
    parser.add_argument("--min-area", type=int, default=500, dest="min_area",
                        help="drop player detections below this area for the "
                             "minimap (default: 500)")
    parser.add_argument("--anchor", choices=["feet", "centroid"], default="feet",
                        help="point projected to the court for the minimap "
                             "(default: feet)")
    parser.add_argument("--height", type=int, default=720,
                        help="display height in px of the composited window "
                             "(default: 720)")
    parser.add_argument("--screen-fraction", type=float, default=SCREEN_FRACTION,
                        dest="screen_fraction",
                        help="share of the screen area each window covers, so it "
                             "looks the same on any monitor "
                             f"(default: {SCREEN_FRACTION})")
    parser.add_argument("--window-width", type=int, default=None,
                        dest="window_width",
                        help="fixed on-screen WIDTH (px) of the window, overriding "
                             "--screen-fraction. Text stays sharp because it is "
                             "rendered at --render-width and downscaled once")
    parser.add_argument("--render-width", "--max-width", type=int,
                        default=RENDER_WIDTH, dest="render_width",
                        help="internal RENDER width (px) the canvas is composed at "
                             "- the text-quality knob; higher = crisper text, more "
                             "CPU. Independent of the window size "
                             f"(default: {RENDER_WIDTH}). --max-width is a legacy alias.")
    parser.add_argument("--fps", type=float, default=None,
                        help="playback fps (default: read from the video)")
    args = parser.parse_args()

    if args.realtime:
        args.output = os.path.join(OUTPUT_ROOT, "realtime")
    defaults = clip_paths(args.video, args.output)
    players_csv = _resolve(args.players or defaults["players_csv"])
    court_csv   = _resolve(args.court   or defaults["court_csv"])
    ball_csv    = _resolve(args.ball    or defaults["ball_csv"])
    shots_csv   = _resolve(args.shots   or defaults["shots_csv"])

    # Players + court are required; ball and shots CSVs are optional (see run()).
    if not os.path.exists(args.video):
        raise SystemExit(f"Video not found: {args.video}")
    if not os.path.exists(players_csv):
        raise SystemExit(
            f"Players CSV not found: {players_csv}\n"
            "Run: python tracking/player_tracking.py --video "
            f"{args.video} --csv {players_csv} --no-display")
    if not os.path.exists(court_csv):
        raise SystemExit(
            f"Court CSV not found: {court_csv}\n"
            "Run: python tracking/court_tracking.py --video "
            f"{args.video} --no-display")

    print("Tennis live view")
    print(f"  video  : {args.video}")
    print(f"  players: {players_csv}")
    print(f"  court  : {court_csv}")
    run(args.video, players_csv, court_csv, ball_csv,
        args.min_area, args.anchor, args.height, args.fps,
        shots_csv, args.max_shot_markers, args.render_width, args.window_width,
        defaults["clip_dir"], args.screen_fraction)


if __name__ == "__main__":
    main()
