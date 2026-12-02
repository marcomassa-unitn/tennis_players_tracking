"""Run the synthetic self-tests shipped with the shot classifier.

Each one raises SystemExit on failure, so a clean return means it passed.
"""

import numpy as np
import pandas as pd
import pytest

from analysis import shot_analysis
from analysis.shot_analysis import (
    BOUNCE_FAR,
    BOUNCE_NEAR,
    HIT_FAR,
    _px_per_metre,
    _synthetic_court_csv,
    air_flight,
    analyze_shots,
    classify_flight,
    detect_serves,
    detect_smashes,
    drop_unanswered_bounces,
    fill_missing_hits,
    impact_point,
    is_volley,
    keep_last_contact_on_one_side,
    lost_going_up,
    move_contacts_off_bounces,
    shot_category,
    shot_side,
    stroke_from_impact,
)
from utils.court_converter import CourtConverter
from utils.court_geometry import NET, L_m, W_m


def test_stroke_self_test():
    shot_analysis.self_test()


def test_overhead_self_test():
    shot_analysis.overhead_self_test()


def _events(*rows):
    return pd.DataFrame(rows, columns=["frame", "cx", "cy", "jump_up_ms", "jump_side_ms", "event"])


def test_contact_on_a_bounce_moves_to_the_strongest_hit_after_it():
    events = _events((100.2, 500, 300, 10.0, 0.5, BOUNCE_FAR),
                     (104.0, 510, 290, 2.0, 1.0, HIT_FAR),
                     (112.4, 530, 280, 3.0, 9.0, HIT_FAR))
    hits, ball_at = move_contacts_off_bounces([(50, 1, 1.0), (101, 2, 1.0)], events, 30.0)
    assert hits == [(50, 1, 1.0), (112, 2, 1.0)]
    assert ball_at == {112: (530.0, 280.0)}


def test_contact_stays_without_a_following_hit_or_on_the_other_side():
    events = _events((100.0, 500, 300, 10.0, 0.5, BOUNCE_FAR))
    hits = [(100, 2, 1.0), (101, 1, 1.0)]
    assert move_contacts_off_bounces(hits, events, 30.0) == (hits, {})


def test_flight_gives_the_shot_type():
    def flight(time_s, depth_m, apex_m, ground_m=20.0):
        return {"time_s": time_s, "depth_m": depth_m, "apex_m": apex_m,
                "speed_ms": ground_m / time_s}

    assert classify_flight(flight(0.8, 9.0, 1.4)) == "flat"
    assert classify_flight(flight(1.3, 3.0, 2.3, 15.0)) == "dropshot"
    assert classify_flight(flight(0.9, 3.0, 3.0, 15.0)) == "dropshot"  # short: whatever the flight
    assert classify_flight(flight(0.6, 2.0, 1.0, 6.0)) == "dropshot"   # from near the net: brief, slow
    assert classify_flight(flight(0.4, 1.0, 1.0, 12.0)) == "flat"      # into the net: fast
    assert classify_flight(flight(1.3, 4.8, 1.3, 15.0)) == "slice"     # not short enough
    assert classify_flight(flight(0.9, 3.0, 2.0, 15.0), serve=True) == "slice"  # never a dropshot
    assert classify_flight(flight(1.4, 10.0, 3.5)) == "lob"
    assert classify_flight(flight(1.3, 9.0, 1.3)) == "slice"
    # A slow ball (<= 21 m/s) is never flat: a lob from 2.5 m up, a slice below.
    assert classify_flight(flight(1.0, 9.0, 2.0)) == "slice"       # 20 m/s, 2.0 m high
    assert classify_flight(flight(1.0, 9.0, 2.6)) == "lob"         # 20 m/s, 2.6 m high
    assert classify_flight(flight(0.6, 9.0, 2.6)) == "flat"        # 33 m/s: a drive, however high


def test_a_ball_taken_in_the_air_is_a_lob_only_if_slow_high_and_rising():
    def air(time_s, apex_m, rise_m):
        return {"time_s": time_s, "depth_m": np.nan, "apex_m": apex_m, "rise_m": rise_m,
                "in_air": True}

    assert classify_flight(air(1.6, 4.5, 3.0)) == "lob"
    assert classify_flight(air(0.8, 4.5, 3.0)) is None        # a fast ball: no lob
    assert classify_flight(air(1.6, 2.5, 1.5)) is None        # not high enough
    assert classify_flight(air(1.6, 4.0, 0.2)) is None        # hit down from its highest


def _arc(conv, frames, y_from, y_to, apex_m, drag=1.0, fps=30.0):
    """A ball flying straight down the middle from `y_from` to `y_to` (metres) on a
    parabola `apex_m` high, slowing down over the ground as exp(-drag * t)."""
    m_to_px = np.linalg.inv(conv._H)
    span = (len(frames) - 1) / fps
    rows = []
    for i, f in enumerate(frames):
        t = i / (len(frames) - 1)
        ground = (1 - np.exp(-drag * t * span)) / (1 - np.exp(-drag * span))
        y = y_from + (y_to - y_from) * ground
        u, v, w = m_to_px @ np.array([W_m / 2, y, 1.0])
        h = 4 * apex_m * t * (1 - t)
        rows.append((f, u / w, v / w - h * _px_per_metre(conv, W_m / 2, y)))
    return pd.DataFrame(rows, columns=["frame", "cx", "cy"])


def test_the_flight_to_a_contact_in_the_air_measures_the_lob(conv):
    ball = _arc(conv, range(100, 161), L_m - 1.0, 3.0, 6.0)   # a lob over a player at the net
    flight = air_flight(100, (W_m / 2, L_m - 1.0), 160, (W_m / 2, 3.0), ball, 30.0, conv)
    assert flight["time_s"] == pytest.approx(2.0)
    assert flight["apex_m"] == pytest.approx(6.0, abs=0.2)
    assert classify_flight(flight) == "lob"
    assert air_flight(100, (W_m / 2, L_m - 1.0), 160, None, ball, 30.0, conv) is None


def test_the_ground_point_slows_down_with_the_ball(conv):
    """A drive away from the camera: placing the point below it evenly puts it too high."""
    ball = _arc(conv, range(100, 131), L_m - 1.0, 3.0, 2.0)
    even = {**shot_analysis.FLIGHT_PARAMS, "drag_per_s": 0.0}
    feet, other = (W_m / 2, L_m - 1.0), (W_m / 2, 3.0)
    slowed = air_flight(100, feet, 130, other, ball, 30.0, conv)["apex_m"]
    assert slowed == pytest.approx(2.0, abs=0.15)
    assert air_flight(100, feet, 130, other, ball, 30.0, conv, even)["apex_m"] > slowed + 0.2


def _bounce_at(frame, event):
    return pd.DataFrame({"frame": [float(frame)], "event": [event]})


@pytest.fixture
def conv(tmp_path):
    path = tmp_path / "court.csv"
    _synthetic_court_csv(str(path))
    return CourtConverter(str(path))


def _server_boxes(conv, pid, first, last, contact, y_m=None):
    """One player at their baseline or `y_m`, box raised up to a peak at `contact`."""
    m_to_px = np.linalg.inv(conv._H)
    y_m = (L_m + 0.3 if pid == 1 else -0.3) if y_m is None else y_m
    u, v, w = m_to_px @ np.array([W_m / 2, y_m, 1.0])
    feet = (u / w, v / w)
    heights = {f: 200.0 for f in range(first, last + 1)}
    heights.update({f: 280.0 for f in range(contact - 20, contact)})
    if contact <= last:
        heights[contact] = 340.0
    return {f: {pid: (feet[0] - 45, feet[1] - h, 90.0, h)} for f, h in heights.items()}


def test_a_peak_cut_by_the_end_of_the_clip_is_not_a_serve(conv):
    assert [s[0] for s in detect_serves(_server_boxes(conv, 1, 0, 150, 67), conv, 30.0, [])] == [67]
    assert detect_serves(_server_boxes(conv, 1, 0, 150, 148), conv, 30.0, []) == []


def test_a_swing_just_after_a_serve_is_the_return(conv):
    boxes = _server_boxes(conv, 1, 0, 150, 40)
    for f, players in _server_boxes(conv, 2, 0, 150, 90).items():
        boxes[f].update(players)
    assert [s[:2] for s in detect_serves(boxes, conv, 30.0, [])] == [(40, 1)]


def test_a_serve_is_placed_where_the_server_stood_before_the_jump(conv):
    boxes = _server_boxes(conv, 1, 0, 150, 67)
    x, y, w, h = boxes[67][1]
    boxes[67][1] = (x, y - 60.0, w, h)                # feet off the ground at contact
    track = pd.DataFrame({"cx": 900.0, "cy": 400.0, "h": 12.0, "interp": False},
                         index=pd.RangeIndex(150, name="frame"))
    shots = analyze_shots(track, boxes, conv, 30.0, {1: "right", 2: "right"})
    serve = shots[shots["overhead"] == "serve"].iloc[0]
    assert serve["frame"] == 67
    assert serve["player_y_m"] == pytest.approx(L_m + 0.3, abs=0.05)


def _ball_from(conv, frames, y_from, y_to):
    """Detections of a ball going straight from `y_from` to `y_to` (metres)."""
    m_to_px = np.linalg.inv(conv._H)
    rows = []
    for i, f in enumerate(frames):
        y = y_from + (y_to - y_from) * i / (len(frames) - 1)
        u, v, w = m_to_px @ np.array([W_m / 2, y, 1.0])
        rows.append((f, u / w, v / w))
    return pd.DataFrame(rows, columns=["frame", "cx", "cy"])


def test_the_opponent_cannot_play_a_ball_that_never_came_to_him(conv):
    """A lob runs on to the far player, out of sight for a moment: one shot, the last."""
    boxes = _server_boxes(conv, 2, 0, 200, 1000)
    hits = [(100, 2, 1.0), (160, 2, 1.0)]
    stays = pd.concat([_ball_from(conv, range(101, 120), 5.0, -2.0),
                       _ball_from(conv, range(131, 160), -3.0, -4.0)])
    assert keep_last_contact_on_one_side(hits, stays, boxes, conv, 30.0) == [(160, 2, 1.0)]
    assert keep_last_contact_on_one_side(hits, stays, boxes, conv, 30.0, keep={100}) == hits
    went = pd.concat([_ball_from(conv, range(101, 130), 0.0, 20.0),
                      _ball_from(conv, range(131, 160), 20.0, 0.0)])
    assert keep_last_contact_on_one_side(hits, went, boxes, conv, 30.0) == hits
    unseen = _ball_from(conv, range(101, 110), 0.0, -2.0)     # then 50 frames out of sight
    assert keep_last_contact_on_one_side(hits, unseen, boxes, conv, 30.0) == hits


def test_a_ball_that_goes_up_high_and_is_lost_is_a_lob(conv):
    """The far player's lob, out of the picture at the top: only its start is seen."""
    box = (900.0, 250.0, 50.0, 100.0)                         # head at y = 250
    lob = pd.DataFrame({"frame": [100, 101, 102, 103], "cx": 930.0,
                        "cy": [260.0, 235.0, 210.0, 185.0]})  # rising over the head
    assert lost_going_up(100, "far", box, 160, lob, conv, 30.0)
    assert not lost_going_up(100, "far", box, 125, lob, conv, 30.0)      # replied at once
    seen_on = pd.concat([lob, pd.DataFrame({"frame": [106], "cx": 930.0, "cy": [170.0]})])
    assert lost_going_up(100, "far", box, 160, seen_on, conv, 30.0)      # last seen 106
    back = pd.concat([lob, pd.DataFrame({"frame": [111], "cx": 930.0, "cy": [190.0]})])
    assert not lost_going_up(100, "far", box, 160, back, conv, 30.0)     # found again
    low = lob.assign(cy=lob["cy"] + 100.0)                    # a ball rising to the head
    assert not lost_going_up(100, "far", box, 160, low, conv, 30.0)


def _smash_boxes(conv, contact, y_m=None):
    """A player raising the arm up to `contact`, the racket high for 3 frames."""
    boxes = _server_boxes(conv, 2, 0, 150, contact, y_m=y_m)
    for f in (contact - 2, contact - 1):
        x, y, w, h = boxes[f][2]
        boxes[f][2] = (x, y + h - 340.0, w, 340.0)
    return boxes


def _falling_on(boxes, contact, pid=2):
    """A lob seen coming down above the striker's head before `contact`."""
    x, y, w, h = boxes[contact][pid]
    return pd.DataFrame({"frame": range(contact - 12, contact - 4),
                         "cx": x + w / 2, "cy": np.linspace(y - 120, y - 30, 8)})


def test_a_smash_hit_out_of_sight_is_found_from_the_motion_and_the_ball(conv):
    boxes = _smash_boxes(conv, 80, y_m=6.0)
    ball = pd.concat([_falling_on(boxes, 80), _ball_from(conv, range(84, 100), 7.0, 20.0)])
    assert detect_smashes(boxes, conv, 30.0, ball) == [(80, 2)]


def test_no_smash_without_a_ball_coming_down_from_above(conv):
    boxes = _smash_boxes(conv, 80, y_m=6.0)
    x, y, w, h = boxes[80][2]
    low = pd.DataFrame({"frame": range(68, 76), "cx": x + w / 2, "cy": y + 0.8 * h})  # at the knees
    for before in (None, low):
        ball = pd.concat([before, _ball_from(conv, range(84, 100), 7.0, 20.0)])
        assert detect_smashes(boxes, conv, 30.0, ball) == []


def test_a_box_grown_for_one_frame_is_no_raised_arm(conv):
    boxes = _server_boxes(conv, 2, 0, 150, 80, y_m=6.0)    # the peak lasts one frame only
    ball = pd.concat([_falling_on(boxes, 80), _ball_from(conv, range(84, 100), 7.0, 20.0)])
    assert detect_smashes(boxes, conv, 30.0, ball) == []


def test_an_arm_raised_while_the_ball_is_elsewhere_is_no_smash(conv):
    boxes = _smash_boxes(conv, 80, y_m=11.0)
    ball = pd.concat([_falling_on(boxes, 80),
                      _ball_from(conv, range(84, 100), 20.0, 15.0)])   # already past, other side
    assert detect_smashes(boxes, conv, 30.0, ball) == []


def test_the_same_motion_from_the_baseline_is_no_smash(conv):
    boxes = _smash_boxes(conv, 80)
    ball = pd.concat([_falling_on(boxes, 80), _ball_from(conv, range(84, 100), 1.0, 20.0)])
    assert detect_smashes(boxes, conv, 30.0, ball) == []


def _comes_and_goes(conv, contact):
    """A ball reaching a near player at `contact`, then going back over the net."""
    return pd.concat([_ball_from(conv, range(contact - 20, contact), 6.0, 15.0),
                      _ball_from(conv, range(contact, contact + 20), 15.0, 6.0)])


def test_a_ball_taken_in_the_air_inside_the_court_is_a_volley(conv):
    no_bounce = _bounce_at(90, BOUNCE_FAR)            # on the other side
    ball = _comes_and_goes(conv, 120)
    assert is_volley(120, 1, NET + 3.0, (90, 2), no_bounce, ball, conv, 30.0)


def test_not_a_volley_after_a_bounce_or_from_the_back(conv):
    ball = _comes_and_goes(conv, 120)
    bounced = _bounce_at(110, BOUNCE_NEAR)
    assert not is_volley(120, 1, NET + 3.0, (90, 2), bounced, ball, conv, 30.0)
    empty = _bounce_at(10, BOUNCE_NEAR)
    assert not is_volley(120, 1, L_m, (90, 2), empty, ball, conv, 30.0)        # hidden bounce
    assert not is_volley(120, 1, NET + 3.0, (90, 1), empty, ball, conv, 30.0)  # own shot before
    assert not is_volley(120, 1, NET + 3.0, None, empty, ball, conv, 30.0)


def test_a_ball_passing_by_is_no_volley(conv):
    ball = _ball_from(conv, range(100, 140), 6.0, 22.0)
    empty = _bounce_at(10, BOUNCE_NEAR)
    assert not is_volley(120, 1, NET + 3.0, (90, 2), empty, ball, conv, 30.0)


def test_the_impact_lies_on_the_line_of_the_flight():
    # Straight down the middle from (4, 24) through the bounce at (4, 6).
    assert impact_point((5.0, 2.0), (4.0, 24.0), (4.0, 6.0)) == pytest.approx((4.0, 2.0))


def test_the_impact_is_the_point_of_the_line_closest_to_the_feet():
    x, y = impact_point((5.0, 2.0), (0.0, 24.0), (4.0, 8.0))
    assert (x - 0.0) / (y - 24.0) == pytest.approx(4.0 / -16.0)     # still on the line
    assert np.hypot(x - 5.0, y - 2.0) == pytest.approx(0.49, abs=0.01)


def test_no_impact_out_of_reach_or_before_the_bounce():
    assert impact_point((6.5, 2.0), (4.0, 24.0), (4.0, 6.0)) is None    # 2.5 m from the line
    assert impact_point((4.5, 9.0), (4.0, 24.0), (4.0, 6.0)) is None    # bounce still to come
    assert impact_point((4.0, 2.0), (4.0, 6.0), (4.0, 6.0)) is None     # no flight to follow


@pytest.mark.parametrize("impact_x, side, hand, expected", [
    (5.0, "near", "right", "forehand"),
    (3.0, "near", "right", "backhand"),
    (5.0, "far", "right", "backhand"),
    (3.0, "far", "right", "forehand"),
    (5.0, "near", "left", "backhand"),
    (4.05, "near", "right", None),
])
def test_stroke_side_on_the_court(impact_x, side, hand, expected):
    assert stroke_from_impact(impact_x, 4.0, side, hand) == expected


@pytest.mark.parametrize("shot_type, overhead, category", [
    ("flat", "", "groundstroke"),
    ("slice", "", "slice"),
    ("volley", None, "volley"),
    ("flat", "serve", "serve"),
    ("slice", "smash", "smash"),
    ("unknown", "", "unknown"),
])
def test_the_colour_tells_the_type_of_shot(shot_type, overhead, category):
    assert shot_category(shot_type, overhead) == category


@pytest.mark.parametrize("stroke, overhead, letter", [
    ("forehand", "", "F"),
    ("backhand", None, "B"),
    ("unknown", "", "?"),
    ("forehand", "serve", ""),
    ("backhand", "smash", ""),
])
def test_the_letter_tells_the_side(stroke, overhead, letter):
    assert shot_side(stroke, overhead) == letter


def test_a_contact_just_before_or_after_a_bounce_moves_to_the_hit():
    events = _events((100.0, 500, 300, 10.0, 0.5, BOUNCE_FAR),
                     (112.0, 530, 280, 3.0, 9.0, HIT_FAR))
    for contact in (92, 106):
        assert move_contacts_off_bounces([(contact, 2, 1.0)], events, 30.0)[0] == [(112, 2, 1.0)]
    assert move_contacts_off_bounces([(80, 2, 1.0)], events, 30.0)[0] == [(80, 2, 1.0)]


def test_the_shot_between_two_of_one_player_comes_from_the_events():
    events = _events((60.4, 700, 200, 3.0, 9.0, HIT_FAR))
    ball = pd.DataFrame({"frame": [50, 60, 70], "cx": [1.0, 2.0, 3.0], "cy": [300.0, 100.0, 300.0]})
    hits, ball_at = fill_missing_hits([(30, 1, 1.0), (90, 1, 1.0)], events, ball, 30.0)
    assert hits == [(30, 1, 1.0), (60, 2, 0.0), (90, 1, 1.0)]
    assert ball_at == {60: (700.0, 200.0)}


def test_without_an_event_the_shot_is_where_the_ball_turned_back():
    ball = pd.DataFrame({"frame": [50, 60, 70], "cx": [1.0, 2.0, 3.0], "cy": [300.0, 100.0, 300.0]})
    hits, _ = fill_missing_hits([(30, 1, 1.0), (90, 1, 1.0)], _events(), ball, 30.0)
    assert (60, 2, 0.0) in hits


def test_two_shots_far_apart_are_two_points_and_a_rally_needs_no_filling():
    ball = pd.DataFrame({"frame": [100], "cx": [1.0], "cy": [100.0]})
    apart = [(30, 1, 1.0), (300, 1, 1.0)]
    assert fill_missing_hits(apart, _events(), ball, 30.0)[0] == apart
    rally = [(30, 1, 1.0), (90, 2, 1.0)]
    assert fill_missing_hits(rally, _events(), ball, 30.0)[0] == rally


def test_a_last_shot_going_nowhere_is_a_bounce_after_the_point(conv):
    back = _ball_from(conv, range(100, 120), 3.0, 1.0)      # towards the far player himself
    hits = [(50, 1, 1.0), (100, 2, 1.0)]
    assert drop_unanswered_bounces(hits, back, conv, 30.0) == [(50, 1, 1.0)]
    assert drop_unanswered_bounces(hits, back, conv, 30.0, keep={100}) == hits


def test_a_reply_proves_the_contact(conv):
    back = _ball_from(conv, range(100, 120), 3.0, 1.0)
    hits = [(100, 2, 1.0), (140, 1, 1.0)]
    assert drop_unanswered_bounces(hits, back, conv, 30.0)[0] == (100, 2, 1.0)


def test_a_smash_still_counts_if_a_stray_point_shows_up_on_the_striker_side_at_the_end(conv):
    boxes = _smash_boxes(conv, 80, y_m=6.0)
    ball = pd.concat([_falling_on(boxes, 80), _ball_from(conv, range(84, 100), 7.0, 20.0),
                      _ball_from(conv, range(100, 104), 5.0, 5.0)])
    assert detect_smashes(boxes, conv, 30.0, ball) == [(80, 2)]


def _standing(conv, pid, y_m, last=150, h=200.0):
    """A player standing at `y_m` for the whole clip, in the middle of the court."""
    m_to_px = np.linalg.inv(conv._H)
    u, v, w = m_to_px @ np.array([W_m / 2, y_m, 1.0])
    return {f: {pid: (u / w - 45, v / w - h, 90.0, h)} for f in range(last + 1)}


def test_the_first_shot_from_the_baseline_is_a_serve_whatever_the_motion(conv):
    boxes = _standing(conv, 2, -0.3)        # no raised box at all, as at the far end
    assert [s[:2] for s in detect_serves(boxes, conv, 30.0, [(40, 2, 1.0)])] == [(40, 2)]


def test_a_first_shot_from_far_behind_the_line_is_a_rally_shot(conv):
    boxes = _standing(conv, 1, L_m + 3.0)   # a clip starting during a rally
    assert detect_serves(boxes, conv, 30.0, [(40, 1, 1.0)]) == []


def test_a_shot_from_inside_the_court_or_in_a_rally_is_no_serve(conv):
    assert detect_serves(_standing(conv, 1, L_m - 3.0), conv, 30.0, [(40, 1, 1.0)]) == []
    boxes = _standing(conv, 1, L_m + 0.3)
    hits = [(10, 2, 1.0), (40, 1, 1.0)]     # the player on the baseline answers a shot
    assert (40, 1) not in [s[:2] for s in detect_serves(boxes, conv, 30.0, hits)]


def test_a_short_raised_phase_at_the_start_of_the_clip_still_gives_the_contact(conv):
    boxes = _standing(conv, 1, L_m + 0.3)
    x, y, w, h = boxes[13][1]
    for f in (12, 13, 14):                   # the clip starts halfway through the motion
        boxes[f][1] = (x, y - 120.0, w, h + 120.0)
    serves = detect_serves(boxes, conv, 30.0, [(13, 1, 1.0)])
    assert [s[:2] for s in serves] in ([(13, 1)], [(12, 1)], [(14, 1)])


def test_one_contact_counted_twice_is_kept_once():
    from analysis.shot_analysis import alternate_players
    hits = [(100, 2, 3.0), (115, 2, 0.0), (170, 1, 2.0)]      # 0.5 s apart: one contact
    out, inferred = alternate_players(hits, 30.0, keep={115})  # 115 is the smash
    assert out == [(115, 2, 0.0), (170, 1, 2.0)] and not inferred


def test_a_missed_reply_is_inferred_between_two_shots_of_one_player():
    from analysis.shot_analysis import alternate_players
    hits = [(210, 2, 2.0), (275, 2, 1.5)]                      # 2.2 s apart, same player
    out, inferred = alternate_players(hits, 30.0)
    assert out == [(210, 2, 2.0), (242, 1, 0.0), (275, 2, 1.5)] and inferred == {242}


def test_two_points_keep_their_shots():
    from analysis.shot_analysis import alternate_players
    hits = [(100, 1, 2.0), (400, 1, 2.0)]                      # 10 s apart: a new point
    assert alternate_players(hits, 30.0) == (hits, set())


def test_the_rule_that_decides_the_type_is_named():
    from analysis.shot_analysis import classify_shot_type

    def flight(time_s, depth_m, apex_m, ground_m=20.0):
        return {"time_s": time_s, "depth_m": depth_m, "apex_m": apex_m,
                "speed_ms": ground_m / time_s}

    cases = [(flight(0.8, 9.0, 1.4), "flight:flat"), (flight(1.3, 3.0, 2.3, 15.0), "flight:dropshot"),
             (flight(1.0, 9.0, 2.0), "flight:slow_slice"), (flight(1.0, 9.0, 2.6), "flight:slow_lob")]
    for f, rule in cases:
        assert classify_flight(f, with_rule=True) == (classify_flight(f), rule)
    air = {"in_air": True, "time_s": 0.5, "apex_m": 1.0, "rise_m": 0.2}
    assert classify_flight(air, with_rule=True) == (None, "air:none")
    far_fast = {"diefrac": 0.9, "peak_m": 45.0, "tail_m": 30.0}
    assert classify_shot_type(far_fast, "far", with_rule=True) == ("flat", "shape:R3_far")
    assert classify_shot_type(far_fast, "far") == "flat"
    assert classify_shot_type({"diefrac": np.nan}, "near", with_rule=True) == (
        "unknown", "shape:unknown")


def test_the_volley_and_lob_tests_give_their_values(conv):
    from analysis.shot_analysis import is_volley_values, lost_going_up_values
    ball = _comes_and_goes(conv, 120)
    v = is_volley_values(120, 1, NET + 3.0, (90, 2), _bounce_at(90, BOUNCE_FAR), ball, conv, 30.0)
    assert v["volley"] and v["why"] == "volley" and v["in_ms"] < 0 < v["out_ms"]
    far = is_volley_values(120, 1, L_m, (90, 2), _bounce_at(10, BOUNCE_NEAR), ball, conv, 30.0)
    assert not far["volley"] and far["why"] == "far_from_net"
    soon = lost_going_up_values(120, "near", None, 125, ball, conv, 30.0)
    assert not soon["lob"] and soon["why"] == "next_shot_soon"


def test_no_shot_on_a_bounce():
    from analysis.shot_analysis import HIT_NEAR, no_shot_on_a_bounce

    def ev(*rows):
        return pd.DataFrame(rows, columns=["frame", "event", "cx", "cy"])

    own = ev((100.5, BOUNCE_NEAR, 600.0, 700.0))
    # Nothing after the bounce: a bounce nobody hit, no shot.
    assert no_shot_on_a_bounce([(100, 1, 1.0)], own, 30.0)[0] == []
    # The player's hit event after it: the shot moves there.
    hits, ball_at = no_shot_on_a_bounce(
        [(100, 1, 1.0)], pd.concat([own, ev((115.2, HIT_NEAR, 610.0, 650.0))]), 30.0)
    assert hits == [(115, 1, 1.0)] and ball_at[115] == (610.0, 650.0)
    # Another contact of the player after it: that one is the shot.
    assert no_shot_on_a_bounce([(100, 1, 1.0), (112, 1, 0.5)], own, 30.0)[0] == [(112, 1, 0.5)]
    # A bounce on the other side: the ball is not at this player.
    far = ev((99.5, BOUNCE_FAR, 900.0, 300.0))
    assert no_shot_on_a_bounce([(100, 1, 1.0)], far, 30.0)[0] == []
    # A serve stays, and a contact 3 frames from the bounce is a shot.
    assert no_shot_on_a_bounce([(100, 1, 1.0)], own, 30.0, keep={100})[0] == [(100, 1, 1.0)]
    assert no_shot_on_a_bounce([(104, 1, 1.0)], own, 30.0)[0] == [(104, 1, 1.0)]


def test_a_shot_on_a_bounce_moves_to_where_the_ball_turns_back():
    from analysis.shot_analysis import no_shot_on_a_bounce
    events = pd.DataFrame([(331.4, BOUNCE_FAR, 900.0, 300.0)],
                          columns=["frame", "event", "cx", "cy"])
    # After the far bounce the ball goes on up the picture to the far player, who
    # sends it back down at frame 344: no contact, no hit event, only the turn.
    frames = list(range(330, 360))
    cy = [300.0 - 4.0 * (f - 330) if f <= 344 else 244.0 + 9.0 * (f - 344) for f in frames]
    ball = pd.DataFrame({"frame": frames, "cx": 900.0, "cy": cy})
    hits, ball_at = no_shot_on_a_bounce([(331, 2, 1.0)], events, 30.0, real_ball=ball)
    assert hits == [(344, 2, 1.0)] and ball_at[344] == (900.0, 244.0)
    # The ball going on the same way (nobody hits it): the shot goes.
    still = ball.assign(cy=[300.0 - 4.0 * (f - 330) for f in frames])
    assert no_shot_on_a_bounce([(331, 2, 1.0)], events, 30.0, real_ball=still)[0] == []


def test_an_inferred_shot_goes_where_the_ball_came_closest():
    from analysis.shot_analysis import place_inferred_on_the_ball
    boxes = {f: {1: (580.0, 600.0, 60.0, 180.0), 2: (880.0, 220.0, 30.0, 90.0)}
             for f in range(0, 120)}
    frames = list(range(10, 110))
    # The ball goes from the far player to the near one and back: closest to the
    # near player at frame 62, 52 px from the box.
    cx = [900.0 - 4.0 * (f - 10) if f <= 62 else 692.0 + 4.0 * (f - 62) for f in frames]
    cy = [300.0 + 6.0 * (f - 10) if f <= 62 else 612.0 - 6.0 * (f - 62) for f in frames]
    ball = pd.DataFrame({"frame": frames, "cx": cx, "cy": cy})
    no_events = pd.DataFrame(columns=["frame", "event"])
    hits = [(10, 2, 1.0), (55, 1, 0.0), (100, 2, 1.0)]       # 55: inferred halfway
    out, still, placed = place_inferred_on_the_ball(hits, {55}, ball, boxes, no_events, 30.0)
    assert (62, 1, 0.0) in out and not still and placed[62] == (692.0, 612.0)
    # The ball never near the near player: still inferred, not where it is seen far.
    far = ball.assign(cx=1200.0, cy=200.0)
    far = far[(far["frame"] < 40) | (far["frame"] > 50)]       # unseen 40-50
    out, still, placed = place_inferred_on_the_ball(hits, {55}, far, boxes, no_events, 30.0)
    assert not placed and still == {45} and (45, 1, 0.0) in out


def test_the_shape_of_a_ball_unseen_after_the_contact_is_neutral():
    from analysis.shot_analysis import _bowback
    assert _bowback(np.full(26, np.nan)) == 0.0
    assert _bowback(np.r_[np.nan, 500.0, np.full(24, np.nan)]) == 0.0


def _two_players(conv, contact1, contact2, last=150):
    boxes = _server_boxes(conv, 1, 0, last, contact1)
    for f, players in _server_boxes(conv, 2, 0, last, contact2).items():
        boxes[f].update(players)
    return boxes


def test_two_serves_at_once_keep_the_one_the_ball_confirms(conv):
    boxes = _two_players(conv, 41, 40)
    # The ball says player 1 served (their hit at 41), though player 2's arm went
    # up a frame earlier: one serve, player 1's.
    assert [s[:2] for s in detect_serves(boxes, conv, 30.0, [(41, 1, 1.0)])] == [(41, 1)]
    # Without the ball, the first.
    assert [s[:2] for s in detect_serves(boxes, conv, 30.0, [])] == [(40, 2)]


def test_no_serve_while_the_ball_is_in_play(conv):
    boxes = _server_boxes(conv, 1, 0, 150, 67)
    # The ball flies on the far half in the second before: a rally shot.
    rally = _ball_from(conv, range(25, 60), 2.0, 6.0)
    assert detect_serves(boxes, conv, 30.0, [], real_ball=rally) == []
    # The ball tossed above the server: a serve.
    x, y, w, h = boxes[50][1]
    toss = pd.DataFrame({"frame": range(30, 64), "cx": x + w / 2, "cy": y - 20.0})
    assert [s[0] for s in detect_serves(boxes, conv, 30.0, [], real_ball=toss)] == [67]


def test_the_servers_hit_after_the_toss_is_the_serve(conv):
    boxes = _server_boxes(conv, 1, 0, 150, 40)
    # The arm went up at 40 for the toss; the server hits the ball at 62.
    assert [s[0] for s in detect_serves(boxes, conv, 30.0, [(62, 1, 1.0)])] == [62]


def _straight(frames, start, step):
    return pd.DataFrame({"frame": frames, "cx": [start[0] + step[0] * (f - frames[0]) for f in frames],
                         "cy": [start[1] + step[1] * (f - frames[0]) for f in frames]})


def test_a_contact_is_where_the_ball_turns_near_a_player():
    from analysis.shot_analysis import detect_contacts
    boxes = {f: {1: (900.0, 600.0, 80.0, 200.0)} for f in range(0, 80)}
    # Down the picture to the near player, then away and to the side: a hit at 40.
    ball = pd.concat([_straight(list(range(20, 41)), (700.0, 300.0), (12.0, 18.0)),
                      _straight(list(range(41, 60)), (952.0, 642.0), (-4.0, -22.0))])
    found = detect_contacts(ball, boxes, 30.0)
    assert len(found) == 1 and found[0][1] == 1 and abs(found[0][0] - 40) <= 1
    # The same ball flying on past the player: no contact.
    flying = _straight(list(range(20, 60)), (700.0, 300.0), (6.0, 10.0))
    assert detect_contacts(flying, boxes, 30.0) == []


def test_the_ball_cannot_cross_the_court_in_a_few_frames(conv):
    from analysis.shot_analysis import ball_cannot_get_there
    boxes = _two_players(conv, 1000, 1000, last=200)          # at the two baselines
    hits = [(100, 1, 0.3), (106, 2, 0.1), (140, 2, 0.2)]
    # 24 m in 6 frames is 120 m/s: player 2's "shot" at 106 is not one.
    assert ball_cannot_get_there(hits, boxes, conv, 30.0) == [(100, 1, 0.3), (140, 2, 0.2)]
    assert ball_cannot_get_there(hits, boxes, conv, 30.0, keep={106}) == [(106, 2, 0.1),
                                                                       (140, 2, 0.2)]


def test_of_two_contacts_too_close_the_striker_is_where_the_ball_turns(conv):
    from analysis.shot_analysis import ball_cannot_get_there
    boxes = _two_players(conv, 1000, 1000, last=200)
    hits = [(100, 2, 0.6), (103, 1, 0.3)]
    # The ball comes down to player 1 and goes back up: player 1 hit it, though
    # player 2's turn looked stronger (at the net the ball is near both).
    ball = pd.concat([_ball_from(conv, list(range(85, 102)), 5.0, 20.0),
                      _ball_from(conv, list(range(104, 118)), 20.0, 8.0)])
    assert ball_cannot_get_there(hits, boxes, conv, 30.0, real_ball=ball) == [(103, 1, 0.3)]
    # Without the ball, or with a ball flying on without turning: the stronger.
    assert ball_cannot_get_there(hits, boxes, conv, 30.0) == [(100, 2, 0.6)]
    flying = _ball_from(conv, list(range(85, 118)), 5.0, 22.0)
    assert ball_cannot_get_there(hits, boxes, conv, 30.0, real_ball=flying) == [(100, 2, 0.6)]


def test_a_shot_never_lands_on_the_strikers_own_side():
    from analysis.shot_analysis import no_bounce_on_own_side
    hits = [(100, 1, 1.0), (110, 2, 0.5)]
    # Player 1 hits, the ball passes by player 2 and lands on their side: no shot.
    own = _events((125.0, 500, 300, 10.0, 0.5, BOUNCE_FAR))
    assert no_bounce_on_own_side(hits, own, 30.0) == [(100, 1, 1.0)]
    assert no_bounce_on_own_side(hits, own, 30.0, keep={110}) == hits
    # Landing on player 1's side, or after player 1 played again: a shot.
    other = _events((125.0, 500, 700, 10.0, 0.5, BOUNCE_NEAR))
    assert no_bounce_on_own_side(hits, other, 30.0) == hits
    again = hits + [(120, 1, 0.5)]
    assert no_bounce_on_own_side(again, own, 30.0) == again


def test_a_bounce_is_answered_by_the_hit_read_after_it():
    from analysis.shot_analysis import HIT_NEAR, answer_the_bounces
    # Player 2's hit seen only in the ball's path, after the bounce on their side,
    # and the ball then lands on player 1's side: the shot is added there.
    events = _events((100.0, 500, 300, 10.0, 0.5, BOUNCE_FAR),
                     (112.4, 520, 280, 3.0, 9.0, HIT_FAR),
                     (150.0, 600, 700, 10.0, 0.5, BOUNCE_NEAR))
    hits, ball_at = answer_the_bounces([(70, 1, 1.0)], events, 30.0)
    assert hits == [(70, 1, 1.0), (112, 2, 0.0)] and ball_at == {112: (520.0, 280.0)}
    # A contact of theirs already answers it.
    assert answer_the_bounces([(70, 1, 1.0), (110, 2, 0.5)], events, 30.0)[0] == [
        (70, 1, 1.0), (110, 2, 0.5)]
    # Nothing on the other side after it: the ball against the back fence, no shot.
    alone = events[events["event"] != BOUNCE_NEAR]
    assert answer_the_bounces([(70, 1, 1.0)], alone, 30.0)[0] == [(70, 1, 1.0)]
    # A hit event of the other player is no answer.
    other = _events((100.0, 500, 300, 10.0, 0.5, BOUNCE_FAR),
                    (112.4, 520, 280, 3.0, 9.0, HIT_NEAR),
                    (150.0, 600, 700, 10.0, 0.5, BOUNCE_NEAR))
    assert answer_the_bounces([(70, 1, 1.0)], other, 30.0)[0] == [(70, 1, 1.0)]
