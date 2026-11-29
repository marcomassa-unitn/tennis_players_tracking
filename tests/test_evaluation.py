import pytest

from evaluation.evaluate_tracking import bounce_metrics, bounces_between_shots, iou


def test_iou_identical_boxes():
    assert iou((10, 10, 50, 80), (10, 10, 50, 80)) == pytest.approx(1.0)


def test_iou_disjoint_boxes():
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0


def test_iou_partial_overlap():
    # Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_iou_degenerate_box():
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_bounce_metrics_pairs_closest_first_and_counts_hidden():
    gt = {100: (500.0, 400.0), 110: (600.0, 400.0), 200: None, 300: (10.0, 10.0)}
    pred = [(100.5, 503.0, 404.0), (108.4, 600.0, 400.0), (201.0, 0.0, 0.0), (250.0, 0.0, 0.0)]
    summary, rows = bounce_metrics(gt, pred, tolerance=2)
    assert (summary["tp"], summary["fp"], summary["fn"]) == (3, 1, 1)
    assert summary["precision"] == pytest.approx(0.75)
    assert summary["recall"] == pytest.approx(0.75)
    assert summary["recall_visible"] == pytest.approx(2 / 3)
    assert summary["median_err_px"] == pytest.approx(2.5)
    assert [r[-1] for r in rows].count("FP") == 1


def test_bounces_between_shots_expect_one_on_the_receivers_side():
    shots = [(10, 1, "serve"), (50, 2, "flat"), (90, 1, "flat"), (100, 2, "volley"),
             (130, 1, "lob"), (140, 2, "not_a_shot"), (400, 2, "flat")]
    bounces = [(30.0, "far"), (70.0, "near"), (75.0, "near"), (110.0, "near")]
    summary, rows = bounces_between_shots(shots, bounces)
    # 10->50: far ok; 50->90: two near = extra; 90->100 volley ok;
    # 100->130: near bounce expected, found one; 130->400 too far apart.
    assert [r[6] for r in rows] == ["ok", "extra", "ok", "ok"]
    assert summary == {"expected": 3, "ok": 2, "missed": 0, "extra": 1, "in_the_air": 1,
                       "bounce_before_volley": 0, "wrong_side": 0}
