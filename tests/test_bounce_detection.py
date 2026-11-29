import numpy as np
import pandas as pd
import pytest

from analysis.bounce_detection import (
    BOUNCE_FAR,
    BOUNCE_NEAR,
    BOUNCE_PARAMS,
    HIT_FAR,
    HIT_NEAR,
    _px_per_metre,
    detect_bounces,
    detect_events,
    label_events,
    load_real_detections,
    merge_split_corners,
    save_bounce_map,
)
from analysis.shot_analysis import FLIGHT_PARAMS, _synthetic_court_csv, shot_flight
from utils.court_converter import CourtConverter
from utils.frame_times import FrameTimes

FPS = 30.0
G = 9.81

# (frame, x, y, z) in metres: the ball flies freely between consecutive points.
RALLY = [
    (10.0, 4.0, 23.0, 1.0),     # near hit
    (40.4, 5.5, 6.0, 0.0),      # far bounce
    (52.0, 6.0, 0.5, 1.0),      # far hit
    (82.6, 2.5, 19.0, 0.0),     # near bounce
    (94.0, 2.0, 23.5, 1.0),     # near hit
    (124.3, 6.0, 4.0, 0.0),     # far bounce
    (136.0, 6.5, -0.5, 1.0),    # far hit
    (160.0, 4.0, 11.0, 1.5),
]
BOUNCES = [RALLY[1], RALLY[3], RALLY[5]]


@pytest.fixture(scope="module")
def conv(tmp_path_factory):
    path = tmp_path_factory.mktemp("court") / "court.csv"
    _synthetic_court_csv(str(path))
    return CourtConverter(str(path))


def _project(conv, x, y, z):
    """Image position of a ball at height z: the ground point, moved up the image."""
    m_to_px = np.linalg.inv(conv._H)
    u, v, w = m_to_px @ np.array([x, y, 1.0])
    return u / w, v / w - z * _px_per_metre(conv, x, y)


def _ball(conv, points, seed=0, noise=1.0):
    """Detections of a ball following `points`, one per frame, with pixel noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for (f0, x0, y0, z0), (f1, x1, y1, z1) in zip(points[:-1], points[1:]):
        span = (f1 - f0) / FPS
        v0 = (z1 - z0 + 0.5 * G * span ** 2) / span
        for f in range(int(np.ceil(f0)), int(np.ceil(f1))):
            s = (f - f0) / FPS
            r = s / span
            z = z0 + v0 * s - 0.5 * G * s ** 2
            u, v = _project(conv, x0 + r * (x1 - x0), y0 + r * (y1 - y0), z)
            rows.append((f, u + rng.normal(0, noise), v + rng.normal(0, noise)))
    return pd.DataFrame(rows, columns=["frame", "cx", "cy"])


def _boxes(conv, points, near_at, far_at):
    """Both players standing where they strike, on every frame of the clip."""
    def box(x, y, w, h):
        u, v = _project(conv, x, y, 0.0)
        return (u - w / 2, v - h, w, h)

    last = int(points[-1][0])
    out = {}
    for f in range(last + 1):
        near = next((p for p in near_at if p[0] >= f), near_at[-1])
        far = next((p for p in far_at if p[0] >= f), far_at[-1])
        out[f] = {1: box(near[1], near[2], 90, 200), 2: box(far[1], far[2], 40, 90)}
    return out


def _rally_boxes(conv):
    return _boxes(conv, RALLY, [RALLY[0], RALLY[4]], [RALLY[2], RALLY[6]])


def _assert_found(bounces, conv):
    assert len(bounces) == len(BOUNCES)
    for row, (frame, x, y, _) in zip(bounces.itertuples(), BOUNCES):
        assert abs(row.frame - frame) <= 1.0
        assert np.hypot(row.x_m - x, row.y_m - y) <= 0.5


def test_finds_every_bounce_of_a_rally(conv):
    bounces = detect_bounces(_ball(conv, RALLY), _rally_boxes(conv), conv, FPS)
    _assert_found(bounces, conv)
    assert list(bounces["side"]) == ["far", "near", "far"]
    assert bounces["in_court"].all()


def test_rally_order_separates_hits_from_bounces(conv):
    events = detect_events(_ball(conv, RALLY), _rally_boxes(conv), conv, FPS)
    assert BOUNCE_NEAR in set(events["event"])
    labels = list(events["event"])
    assert labels == [BOUNCE_FAR, HIT_FAR, BOUNCE_NEAR, HIT_NEAR, BOUNCE_FAR, HIT_FAR]


def test_survives_missing_frames_and_a_wrong_detection(conv):
    ball = _ball(conv, RALLY, seed=1)
    rng = np.random.default_rng(2)
    ball = ball[rng.random(len(ball)) > 0.15].reset_index(drop=True)
    ball.loc[len(ball) // 3, ["cx", "cy"]] += [220.0, -160.0]
    _assert_found(detect_bounces(ball, _rally_boxes(conv), conv, FPS), conv)


def test_a_volley_has_no_bounce(conv):
    volley = [(10.0, 4.0, 23.0, 1.0), (32.0, 5.0, 8.0, 1.2), (60.0, 2.5, 19.0, 0.0),
              (72.0, 2.0, 23.5, 1.0), (90.0, 3.0, 14.0, 1.5)]
    boxes = _boxes(conv, volley, [volley[0], volley[3]], [volley[1]])
    bounces = detect_bounces(_ball(conv, volley), boxes, conv, FPS)
    assert list(bounces["side"]) == ["near"]
    assert abs(bounces["frame"].iloc[0] - 60.0) <= 1.0


def test_a_free_flight_has_no_event(conv):
    flight = [(0.0, 4.0, 23.0, 1.0), (30.0, 5.0, 3.0, 0.8)]
    boxes = _boxes(conv, flight, [flight[0]], [flight[1]])
    assert detect_bounces(_ball(conv, flight), boxes, conv, FPS).empty


def test_a_serve_anchors_the_order_without_a_junction(conv):
    points = RALLY[1:]              # the track starts after the serve
    ball = _ball(conv, points)
    boxes = _boxes(conv, RALLY, [RALLY[0], RALLY[4]], [RALLY[2], RALLY[6]])
    bounces = detect_bounces(ball, boxes, conv, FPS, serves=[(10, 1, 0)])
    assert list(bounces["side"]) == ["near", "far"]


def test_flight_measures_time_depth_and_apex(conv):
    lob = [(10.0, 4.0, 23.0, 1.0), (55.0, 5.0, 2.0, 0.0), (70.0, 5.2, -1.0, 1.0)]
    span = 1.5
    v0 = (0.0 - 1.0 + 0.5 * G * span ** 2) / span
    events = pd.DataFrame({"frame": [55.0], "x_m": [5.0], "y_m": [2.0],
                           "event": [BOUNCE_FAR]})
    no_drag = {**FLIGHT_PARAMS, "drag_per_s": 0.0}     # the synthetic ball keeps its speed
    flight = shot_flight(10, 1, (4.0, 23.0), 70, events, _ball(conv, lob), conv, FPS, no_drag)
    assert flight["time_s"] == pytest.approx(span)
    assert flight["depth_m"] == pytest.approx(11.8872 - 2.0)
    assert flight["apex_m"] == pytest.approx(1.0 + v0 ** 2 / (2 * G), abs=0.3)


def test_a_shot_without_a_bounce_has_no_flight(conv):
    events = pd.DataFrame({"frame": [90.0], "x_m": [5.0], "y_m": [2.0],
                           "event": [BOUNCE_FAR]})
    ball = _ball(conv, RALLY)
    assert shot_flight(10, 1, (4.0, 23.0), 60, events, ball, conv, FPS) is None
    assert shot_flight(10, 2, (4.0, 1.0), 200, events, ball, conv, FPS) is None


def test_load_real_detections_drops_the_filled_gaps(tmp_path):
    path = tmp_path / "ball.csv"
    pd.DataFrame({"frame": [1, 2, 3], "cx": [10.0, 20.0, 30.0], "cy": [5.0, 6.0, 7.0],
                  "interpolated": [0, 1, 0]}).to_csv(path, index=False)
    assert list(load_real_detections(str(path))["frame"]) == [1, 3]


@pytest.mark.parametrize("rows", [0, 3])
def test_the_bounce_map_is_saved_even_with_no_bounces(tmp_path, rows):
    bounces = pd.DataFrame({"x_m": [4.0] * rows, "y_m": [6.0] * rows, "frame": [1.0] * rows,
                            "reliable": [True] * rows})
    save_bounce_map(bounces, tmp_path)
    assert (tmp_path / "bounce_map.png").exists()


def _ball_at(conv, points, frames, times, seed=0, noise=1.0):
    """Detections on the given frames, of the ball at the given (nominal) times."""
    rng = np.random.default_rng(seed)
    rows = []
    for f, s_f in zip(frames, times):
        k = next((i for i in range(len(points) - 1) if points[i][0] <= s_f < points[i + 1][0]),
                 None)
        if k is None:
            continue
        (f0, x0, y0, z0), (f1, x1, y1, z1) = points[k], points[k + 1]
        span = (f1 - f0) / FPS
        v0 = (z1 - z0 + 0.5 * G * span ** 2) / span
        s = (s_f - f0) / FPS
        r = s / span
        u, v = _project(conv, x0 + r * (x1 - x0), y0 + r * (y1 - y0),
                        z0 + v0 * s - 0.5 * G * s ** 2)
        rows.append((f, u + rng.normal(0, noise), v + rng.normal(0, noise)))
    return pd.DataFrame(rows, columns=["frame", "cx", "cy"])


def test_footage_at_25_fps_shown_at_30_is_fitted_on_its_real_times(conv):
    # One frame in six repeats the one before: the ball is not detected there, and
    # the others show the ball at their real time, not at their index.
    rep = np.arange(200) % 6 == 4
    times = FrameTimes(rep)
    frames = np.flatnonzero(~rep)
    ball = _ball_at(conv, RALLY, frames, times.time(frames))
    bounces = detect_bounces(ball, _rally_boxes(conv), conv, FPS, times=times)
    assert len(bounces) == len(BOUNCES)
    for row, (frame, x, y, _) in zip(bounces.itertuples(), BOUNCES):
        assert abs(times.time([row.frame])[0] - frame) <= 1.0
        assert np.hypot(row.x_m - x, row.y_m - y) <= 0.5
    assert bounces["reliable"].all()


def _split_corner(conv, up_ms):
    """The rally's first far bounce as two junctions 3 frames apart, sharing the jump."""
    ball = _ball(conv, RALLY, seed=3)
    t, pts = ball["frame"].to_numpy(float), ball[["cx", "cy"]].to_numpy(float)
    frame, x, y, _ = BOUNCES[0]
    cx, cy = _project(conv, x, y, 0.0)
    rows = [{"frame": frame + d, "cx": cx, "cy": cy, "x_m": x, "y_m": y,
             "jump_up_ms": up_ms, "jump_side_ms": 0.0, "fit_gap_px": 5.0}
            for d in (-1.5, 1.5)]
    return t, pts, pd.DataFrame(rows)


def test_a_corner_split_in_two_is_fitted_again_as_one(conv):
    t, pts, junctions = _split_corner(conv, up_ms=2.0)
    merged = merge_split_corners(t, pts, junctions, conv, FPS)
    frame, x, y, _ = BOUNCES[0]
    assert len(merged) == 1
    row = merged.iloc[0]
    assert abs(row["frame"] - frame) <= 1.0
    assert np.hypot(row["x_m"] - x, row["y_m"] - y) <= 0.5
    assert row["jump_up_ms"] >= BOUNCE_PARAMS["min_bounce_up_ms"]
    assert row["fit_gap_px"] <= BOUNCE_PARAMS["reliable_gap_px"]


def test_a_junction_that_reads_as_a_bounce_is_not_merged(conv):
    t, pts, junctions = _split_corner(conv, up_ms=12.0)     # a bounce and a half-volley
    assert len(merge_split_corners(t, pts, junctions, conv, FPS)) == 2


def test_two_bounces_in_a_row_are_never_a_few_frames_apart():
    rows = [{"frame": f, "cx": 900.0, "cy": 300.0, "x_m": 5.0, "y_m": 6.0,
             "jump_up_ms": up, "jump_side_ms": 0.0, "fit_gap_px": 1.0}
            for f, up in ((40.0, 12.0), (48.0, 9.0))]
    events = label_events(pd.DataFrame(rows), {}, FPS)
    assert list(events["event"]) == [BOUNCE_FAR]
    far_apart = pd.DataFrame([{**rows[0]}, {**rows[1], "frame": 75.0}])
    assert list(label_events(far_apart, {}, FPS)["event"]) == [BOUNCE_FAR, BOUNCE_FAR]


def _corner(frame, cx, cy, up=12.0):
    return {"frame": frame, "cx": cx, "cy": cy, "x_m": 5.0, "y_m": 6.0, "jump_up_ms": up,
            "jump_side_ms": 0.0, "fit_gap_px": 1.0}


def _box_around(cx, cy, w=60, h=150):
    return (cx - w / 2, cy - h / 2, w, h)


def test_a_bounce_the_opponent_plays_next_was_the_players_hit():
    # A corner on the far side, by the far player, then the near player's hit: the
    # far player must have hit the ball first, so with no contact of theirs after
    # the corner it was their hit.
    corners = pd.DataFrame([_corner(40.0, 900.0, 300.0), _corner(75.0, 600.0, 700.0)])
    boxes = {f: {2: _box_around(900.0, 300.0), 1: _box_around(600.0, 700.0)}
             for f in range(30, 90)}
    seen = np.arange(30.0, 90.0)
    assert list(label_events(corners, boxes, FPS, seen=seen)["event"]) == [HIT_FAR, HIT_NEAR]


def _bounce_then_near_hit(seen, contacts=()):
    """A corner only a bounce can be (the far player stands away), then a near hit."""
    corners = pd.DataFrame([_corner(40.0, 900.0, 300.0), _corner(75.0, 600.0, 700.0)])
    boxes = {f: {2: _box_around(300.0, 250.0), 1: _box_around(600.0, 700.0)}
             for f in range(30, 90)}
    return list(label_events(corners, boxes, FPS, seen=seen, contacts=contacts)["event"])


def test_a_bounce_crossed_over_needs_the_players_hit_after_it():
    seen = np.arange(30.0, 90.0)
    assert _bounce_then_near_hit(seen) != [BOUNCE_FAR, HIT_NEAR]
    assert _bounce_then_near_hit(seen, [(52, 2, 1.0)]) == [BOUNCE_FAR, HIT_NEAR]


def test_a_hit_hidden_in_a_gap_keeps_the_bounce():
    seen = np.r_[np.arange(30.0, 46.0), np.arange(52.0, 90.0)]       # lost 46-51
    assert _bounce_then_near_hit(seen) == [BOUNCE_FAR, HIT_NEAR]
