"""A place on a player's body taken for the ball (BodySpots): gravity tells it apart."""

import pytest

from analysis.shot_analysis import _synthetic_court_csv
from tracking.ball_reach import BallReach
from tracking.ball_tracking import BodySpots, OnlinePathDP
from utils.court_converter import CourtConverter

# The synthetic court: far baseline at y = 300 px (x 700-1200), near one at y = 860.
FPS = 30.0


@pytest.fixture
def reach(tmp_path):
    path = tmp_path / "court.csv"
    _synthetic_court_csv(str(path))
    return BallReach(CourtConverter(str(path)), FPS)


def _player(f, speed=0.0):
    """A near player's box at frame f, moving sideways at `speed` px per frame."""
    return [(1, (900 + speed * f, 680, 60, 170))]


def _head(f, speed=0.0):
    return (930 + speed * f, 692)


def test_a_free_ball_stays_near_a_point_for_a_third_of_a_second_at_most():
    spots = BodySpots(FPS)
    assert spots.n == 11                       # 2 sqrt(2 x 0.15 / 9.81) s at 30 fps


def test_a_head_seen_now_and_then_on_a_moving_player_is_found(reach):
    spots = BodySpots(FPS, reach)
    flags = {}
    for f in range(0, 24, 2):                  # the detector sees it every other frame
        flags[f] = bool(spots.update(f, [_head(f, 4.0)], _player(f, 4.0))[0])
    assert not any(v for f, v in flags.items() if f < spots.n)
    assert flags[12] and flags[22]
    assert spots.on_spot(*_head(30, 4.0), [b for _, b in _player(30, 4.0)])
    assert not spots.on_spot(930 + 120, 845, [b for _, b in _player(30, 4.0)])


def test_a_ball_flying_across_a_player_is_not(reach):
    spots = BodySpots(FPS, reach)
    for f in range(12):
        assert not spots.update(f, [(880 + 9 * f, 700 + 6 * f)], _player(f)).any()


def test_a_ball_at_the_feet_and_then_at_the_head_is_not(reach):
    spots = BodySpots(FPS, reach)
    assert not spots.update(0, [(930, 840)], _player(0)).any()
    assert not spots.update(14, [_head(14)], _player(14)).any()


def test_a_known_spot_drops_a_candidate_there_for_the_third_frame_in_a_row(reach):
    spots = BodySpots(FPS, reach)
    for f in range(0, 24, 2):
        spots.update(f, [_head(f)], _player(f))
    later = [bool(spots.update(f, [_head(f)], _player(f))[0]) for f in (90, 91, 92)]
    assert later == [False, False, True]


def test_the_path_search_keeps_its_old_choice_without_the_filter(reach):
    on = OnlinePathDP(FPS, reach=reach)
    off = OnlinePathDP(FPS, reach=reach, body_filter=False)
    assert on.body is not None and on.body.reach is reach
    assert off.body is None
    for f in range(0, 40):
        row = [(f, *(c - 6 for c in _head(f)), *(c + 6 for c in _head(f)), 0.8, 0.5, "crop")]
        on.push(f, row, dict(_player(f)))
        off.push(f, row, dict(_player(f)))
    on.flush()
    off.flush()
    assert on.body.n_dropped > 0
    assert len(on.final) < len(off.final)
