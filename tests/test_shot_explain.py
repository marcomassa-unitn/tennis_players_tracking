import numpy as np

from analysis.shot_explain import DECIDES, explain_bounce, explain_shot

FULL = {
    "frame": 1051, "player_id": 2, "side": "far", "hand": "right", "stroke": "backhand",
    "shot_type": "slice", "overhead": np.nan, "type_rule": "flight:slow_slice",
    "flight_rule": "flight:slow_slice", "contact_source": "ball", "stroke_source": "ball_side",
    "next_contact": 1098, "ball_cx": 1126.0, "player_cx": 1091.0,
    "shape_type": "flat", "shape_diefrac": 0.8, "shape_pace": 110.0, "shape_reach": 30.0,
    "shape_bb": 0.1, "shape_peak_m": 40.0, "shape_tail_m": 20.0,
    "flight_kind": "bounce", "bounce_frame": 1083.4, "flight_s": 1.07, "landing_depth_m": 6.7,
    "apex_m": 1.5, "flight_speed_ms": 18.0,
    "lost_why": "not_rising", "lost_rise_px": 0.4, "volley_why": "far_from_net",
    "volley_net_m": 12.9,
}


def test_the_deciding_step_is_marked_with_its_values_and_thresholds():
    lines = explain_shot(FULL)
    text = "\n".join(lines)
    assert "Type: SLICE" in text and "flight:slow_slice" in text
    decided = [line for line in lines if line.startswith(DECIDES)]
    assert len(decided) == 1 and "Flight to the bounce at frame 1083.4" in decided[0]
    assert "speed 18.0 m/s <= 21.0 m/s: yes" in text
    assert "apex 1.5 m >= 2.5 m: no" in text
    assert "rise 0.4 px/frame >= 2.0 px/frame: no" in text
    assert "12.9 m <= 9.0 m: no" in text
    assert all(line.isascii() for line in lines)


def test_an_old_row_is_explained_from_its_flight():
    old = {k: FULL[k] for k in ("frame", "player_id", "side", "hand", "stroke", "shot_type",
                                "landing_depth_m", "apex_m", "flight_speed_ms", "flight_s")}
    text = "\n".join(explain_shot(old))
    assert "flight:slow_slice" in text and "run the analysis again" in text


def test_an_inferred_shot_says_so_and_still_shows_its_values():
    text = "\n".join(explain_shot({**FULL, "type_rule": "inferred", "shot_type": "unknown",
                                   "guess_type": "slice", "guess_rule": "flight:slow_slice"}))
    assert "inferred" in text and "would give: SLICE (flight:slow_slice)" in text
    assert "Flight to the bounce at frame 1083.4" in text and "Volley:" in text


def test_a_bounce_is_explained_against_the_thresholds():
    row = {"frame": 174.7, "x_m": 5.9, "y_m": 19.8, "jump_up_ms": 13.6, "jump_side_ms": -2.3,
           "fit_gap_px": 1.1, "side": "near", "in_court": True, "reliable": True}
    text = "\n".join(explain_bounce(row))
    assert "13.6 m/s >= 5.0 m/s: yes" in text and "6.8 m/s: yes" in text


def test_a_runs_shots_get_the_values_of_the_analysis_done_again():
    import pandas as pd

    from analysis.shot_explain import EXPLAIN_COLUMNS, enrich_shots
    run = pd.DataFrame({"frame": [50, 90, 130], "player_id": [1, 2, 1],
                        "shot_type": ["flat", "slice", "lob"], "overhead": [None, None, None]})
    again = pd.DataFrame({"frame": [52, 88, 300], "player_id": [1, 2, 1],
                          "shot_type": ["flat", "flat", "lob"], "overhead": [None, None, None],
                          "type_rule": ["flight:flat", "shape:R3_far", "flight:slow_lob"],
                          "shape_pace": [100.0, 80.0, 50.0]})
    out = enrich_shots(run, again)
    assert list(out["shot_type"]) == ["flat", "slice", "lob"]          # the run's decisions
    assert list(out["recheck"]) == ["same", "different", "not_found"]
    assert out.loc[1, "recheck_type"] == "flat" and out.loc[1, "type_rule"] == "shape:R3_far"
    assert pd.isna(out.loc[2, "type_rule"])
    again2 = again.assign(shape_pace=[1.0, 2.0, 3.0])
    twice = enrich_shots(out, again2)                                 # done again: replaced
    assert list(twice.columns) == list(out.columns) and twice.loc[0, "shape_pace"] == 1.0
    assert set(EXPLAIN_COLUMNS) >= {"type_rule", "shape_pace"}


def test_a_shot_the_analysis_done_again_sees_differently_says_so():
    text = "\n".join(explain_shot({**FULL, "recheck": "different", "recheck_type": "flat",
                                   "recheck_frame": 1049}))
    assert "gives FLAT at frame 1049" in text
