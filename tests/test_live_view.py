import numpy as np
import pandas as pd
import pytest

from analysis.impact_comparison import _trail
from live_view import (
    PANEL_W,
    BallMap,
    ball_ground_path,
    compose,
    load_bounce_markers,
    load_shot_markers,
    render_stats_panel,
)

FPS = 30.0


def _shots(*rows):
    return pd.DataFrame(rows, columns=["frame", "player_x_m", "player_y_m"])


def _bounces(*rows):
    return pd.DataFrame(rows, columns=["frame", "x_m", "y_m", "reliable"])


def test_the_ball_flies_straight_from_a_contact_to_its_bounce():
    path = ball_ground_path(_shots((10, 4.0, 24.0)), _bounces((40, 6.0, 4.0, True)), FPS)
    assert path[10] == pytest.approx((4.0, 24.0))
    assert path[25] == pytest.approx((5.0, 14.0))
    assert path[40] == pytest.approx((6.0, 4.0))
    assert 9 not in path and 41 not in path


def test_the_path_goes_through_the_impact_rather_than_the_feet():
    shots = pd.DataFrame({"frame": [10, 70], "player_x_m": [4.0, 9.0], "player_y_m": [24.0, 0.0],
                          "impact_x_m": [4.0, 7.0], "impact_y_m": [24.0, 0.0]})
    path = ball_ground_path(shots, _bounces((40, 5.5, 12.0, True)), FPS)
    assert path[70] == pytest.approx((7.0, 0.0))


def test_the_bounce_frame_can_fall_between_two_frames():
    path = ball_ground_path(_shots((10, 0.0, 0.0)), _bounces((20.5, 10.5, 0.0, True)), FPS)
    assert path[20] == pytest.approx((10.0, 0.0))
    assert 21 not in path


def test_no_path_between_two_points():
    path = ball_ground_path(_shots((10, 4.0, 24.0), (300, 4.0, 24.0)),
                            _bounces((40, 6.0, 4.0, True)), FPS)
    assert 41 not in path and 299 not in path


def test_a_shot_with_no_position_is_ignored():
    path = ball_ground_path(_shots((10, np.nan, np.nan), (20, 1.0, 1.0)),
                            _bounces((30, 1.0, 11.0, True)), FPS)
    assert 15 not in path and 25 in path


def test_bounces_keep_their_rally_order_when_one_is_off_limits():
    ball_map = BallMap((260, 540))
    bounces = _bounces((10, 99.0, 4.0, True), (20, 4.0, 6.0, False))
    markers = load_bounce_markers(bounces, ball_map, (-5, 15, -8, 32))
    assert [(m[0], m[1], m[3]) for m in markers] == [(20, 2, False)]


def test_the_ball_column_sits_between_the_video_and_the_panels():
    ball_map = BallMap((520, 1080))
    panel = ball_map.render((4.0, 6.0), [(4.0, 10.0), (4.0, 6.0)], [(1, (100, 200), True)],
                            [(1, "groundstroke", "F", (120, 700))])
    assert panel.shape == (1080, 520, 3)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    side = np.zeros((540, 760, 3), np.uint8)
    canvas = compose(frame, side, side, 540, PANEL_W, 270, ball_panel=panel, ball_w=260)
    assert canvas.shape == (540, 960 + 260 + PANEL_W, 3)
    assert canvas[:, 960:960 + 260].any()
    without = compose(frame, side, side, 540, PANEL_W, 270)
    assert without.shape == (540, 960 + PANEL_W, 3)


def test_the_trail_stops_where_the_path_is_interrupted():
    path = {f: (float(f), 0.0) for f in (1, 2, 5, 6, 7)}
    assert _trail(path, 7, 10) == [(5.0, 0.0), (6.0, 0.0), (7.0, 0.0)]
    assert _trail(path, 7, 2) == [(6.0, 0.0), (7.0, 0.0)]
    assert _trail(path, 4, 10) == []


def test_a_shot_marker_keeps_its_type_and_side(tmp_path):
    path = tmp_path / "shots.csv"
    pd.DataFrame({"frame": [10, 20], "player_id": [1, 2], "stroke": ["backhand", "unknown"],
                  "shot_type": ["dropshot", "slice"], "overhead": [None, "smash"],
                  "player_x_m": [4.0, 4.0], "player_y_m": [20.0, 5.0]}).to_csv(path, index=False)
    markers = load_shot_markers(str(path), BallMap((260, 540)), (-5, 15, -8, 32))
    assert [m[:4] for m in markers] == [(10, 1, "dropshot", "B"), (20, 2, "smash", "")]


def test_the_stats_panel_counts_sides_apart_from_the_total():
    counts = {1: {"groundstroke": 2}, 2: {}}
    panel = render_stats_panel((760, 540), counts, ["groundstroke"], sides={1: {"F": 1, "B": 1}})
    assert panel.shape == (540, 760, 3)


def _clip_dir(tmp_path):
    from live_view import _SUMMARY_FIGS
    for _, rel in _SUMMARY_FIGS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    return _SUMMARY_FIGS


def _touch(path, mtime):
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    os.utime(path, (mtime, mtime))


def test_summary_figures_older_than_their_csv_are_stale(tmp_path):
    from live_view import _analysis_ready
    figs = _clip_dir(tmp_path)
    shots, players = tmp_path / "shot_analysis" / "shots.csv", tmp_path / "players.csv"
    _touch(tmp_path / "shot_analysis" / "bounces.csv", 1000)
    _touch(shots, 1000)
    _touch(players, 1000)
    for _, rel in figs:
        _touch(tmp_path / rel, 2000)
    assert not _analysis_ready(str(tmp_path), str(shots), str(players))   # no marker JSON
    for _, rel in figs[2:]:
        _touch((tmp_path / rel).with_suffix(".json"), 2000)
    assert _analysis_ready(str(tmp_path), str(shots), str(players))
    _touch(tmp_path / "shot_analysis" / "bounces.csv", 3000)      # new results unzipped
    assert not _analysis_ready(str(tmp_path), str(shots), str(players))


def test_summary_figures_are_drawn_from_the_runs_own_csvs(tmp_path, monkeypatch):
    import analysis.bounce_detection as bd
    import analysis.player_analysis as pa
    import analysis.shot_analysis as sa
    from live_view import _generate_analysis_figures
    monkeypatch.setattr(pa, "_load_and_convert", lambda *a: {1: "track"})
    for name in ("_save_heatmaps", "_compute_zone_stats", "_save_zone_outputs"):
        monkeypatch.setattr(pa, name, lambda *a: None)
    drawn = {}
    monkeypatch.setattr(bd, "save_bounce_map", lambda b, d: drawn.setdefault("bounces", len(b)))
    monkeypatch.setattr(sa, "save_shot_hitmap", lambda s, d: drawn.setdefault("shots", len(s)))

    def no_recompute(*a, **k):
        raise AssertionError("the run's bounces must not be recomputed")
    monkeypatch.setattr(bd, "clip_events", no_recompute)
    sa_dir = tmp_path / "shot_analysis"
    sa_dir.mkdir()
    _bounces((40, 6.0, 4.0, True), (80, 2.0, 20.0, True)).to_csv(sa_dir / "bounces.csv",
                                                                   index=False)
    _shots((10, 4.0, 24.0)).to_csv(sa_dir / "shots.csv", index=False)
    before = (sa_dir / "shots.csv").read_text()
    _generate_analysis_figures("p.csv", "c.csv", "b.csv", str(tmp_path), FPS, 0, "feet")
    assert drawn == {"bounces": 2, "shots": 1}
    assert (sa_dir / "shots.csv").read_text() == before


def test_a_click_finds_the_marker_under_it():
    from live_view import _CLICKABLE_FIGS, _hit_marker
    rel_shot, rel_bounce = list(_CLICKABLE_FIGS)
    layout = {rel_shot: (100.0, 20.0, 0.5), rel_bounce: (400.0, 20.0, 0.5)}
    markers = {rel_shot: [(200.0, 300.0, {"frame": 50, "player_id": 1}),
                          (220.0, 300.0, {"frame": 80, "player_id": 2})],
               rel_bounce: [(200.0, 300.0, {"frame": 65.5})]}
    assert _hit_marker(layout, markers, 100 + 220 * 0.5, 20 + 150) == ("shot", {"frame": 80,
                                                                               "player_id": 2})
    assert _hit_marker(layout, markers, 400 + 100, 20 + 150) == ("bounce", {"frame": 65.5})
    assert _hit_marker(layout, markers, 10, 10) is None


def test_the_inspector_draws_without_a_window(tmp_path):
    from live_view import _event_row, _inspect_view, _save_gif, _text_panel
    img = np.zeros((270, 480, 3), np.uint8)
    boxes = {10: {1: (100.0, 100.0, 50.0, 100.0)}}
    ball_rows = {9: (200, 50, 10, 10, False), 10: (210, 60, 10, 10, True)}
    view = _inspect_view(img, 10, 0.5, 10, {10: "CONTACT"}, boxes, ball_rows, "shot")
    assert view.shape == img.shape and view.any()
    panel = _text_panel([">> decides", "x" * 200], 400, 200)
    assert panel.shape == (200, 400, 3)
    _save_gif([view, view], str(tmp_path / "a.gif"), 30.0, 0.5)
    assert (tmp_path / "a.gif").exists()
    shots = pd.DataFrame({"frame": [50, 80], "player_id": [1, 2], "shot_type": ["flat", "lob"]})
    assert _event_row("shot", {"frame": 80, "player_id": 2}, shots, None)["shot_type"] == "lob"
    bounces = pd.DataFrame({"frame": [65.5, 99.0], "x_m": [1.0, 2.0]})
    assert _event_row("bounce", {"frame": 65.5}, None, bounces)["x_m"] == 1.0
