import numpy as np
import pandas as pd
import pytest

from utils.frame_times import (
    FrameTimes,
    RepeatWatch,
    difference_ratios,
    find_cadence,
    frame_times_beside,
    frames_csv_beside,
    load_frame_times,
    repeats_from_ratios,
    save_frame_times,
    times_from_track,
)


def _pulldown(n, phase=4, period=6):
    """Repeated frames of 25 fps footage delivered at 30 fps: one in six."""
    rep = np.arange(n) % period == phase
    rep[0] = False
    return rep


def test_without_repeats_the_time_is_the_frame():
    t = FrameTimes.identity(50)
    assert not t.any_repeated
    assert np.allclose(t.time(np.arange(50)), np.arange(50))
    assert np.allclose(t.frame([3.5, 10.2]), [3.5, 10.2])


def test_unique_frames_are_evenly_spaced_and_stay_near_their_index():
    t = FrameTimes(_pulldown(600))
    unique = np.flatnonzero(~t.repeated)
    steps = np.diff(t.time(unique))
    assert np.allclose(steps, 1.2)
    assert np.abs(t.time(np.arange(600)) - np.arange(600)).max() < 1.0


def test_frame_is_the_inverse_of_time():
    t = FrameTimes(_pulldown(300))
    unique = np.flatnonzero(~t.repeated).astype(float)
    assert np.allclose(t.frame(t.time(unique)), unique)
    assert t.frame([t.times[-1] + 5.0])[0] == pytest.approx(299 + 5.0)


def test_a_cadence_is_needed():
    assert find_cadence(_pulldown(300)) == (6, 4)
    rng = np.random.default_rng(0)
    scattered = np.zeros(300, bool)
    scattered[rng.choice(300, 8, replace=False)] = True
    assert find_cadence(scattered) is None
    ratios = np.ones(300)
    ratios[scattered] = 0.01
    assert not repeats_from_ratios(ratios).any()


def test_repeats_are_noise_next_to_the_median():
    d = np.full(60, 0.3)
    d[10::6] = 0.005
    d[22] = 0.1                         # a repeat compressed less well, where one is due
    d[31] = 0.1                         # a quiet frame where none is due
    rep = repeats_from_ratios(difference_ratios(d))
    assert list(np.flatnonzero(rep)) == list(range(10, 60, 6))


def test_the_live_watch_finds_the_repeated_frames():
    rng = np.random.default_rng(1)
    watch = RepeatWatch()
    frames, rep, said = [], _pulldown(200, phase=2), []
    for i in range(200):
        frames.append(frames[-1] if rep[i] else rng.integers(0, 255, (270, 480), np.uint8))
        said.append(watch.push(gray=frames[-1]))
    assert watch.cadence == (6, 2)
    assert not any(said[:30])                # no cadence yet: nothing is called repeated
    assert said[60:] == list(rep[60:])
    assert [watch.was_repeated(f) for f in range(30, 60)] == list(rep[30:60])
    assert not watch.was_repeated(500)
    found = watch.times().repeated
    assert (found[20:] == rep[20:]).all()


def test_the_track_shows_the_missed_phase():
    frames = [f for f in range(300) if f % 6 != 3 and f % 17 != 0]
    t = times_from_track(pd.DataFrame({"frame": frames}))
    assert t.any_repeated and t.repeated[9] and not t.repeated[10]
    steady = [f for f in range(300) if f % 17 != 0]
    assert not times_from_track(pd.DataFrame({"frame": steady})).any_repeated


def test_the_frames_csv_lives_beside_the_ball_csv(tmp_path):
    ball_csv = tmp_path / "ball_clip.csv"
    assert frames_csv_beside(str(ball_csv)) == str(tmp_path / "frames_clip.csv")
    times = FrameTimes(_pulldown(120))
    save_frame_times(times, frames_csv_beside(str(ball_csv)))
    back = frame_times_beside(str(ball_csv))
    assert (back.repeated == times.repeated).all()
    assert (load_frame_times(frames_csv_beside(str(ball_csv))).times == times.times).all()
