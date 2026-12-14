"""The clips a comparison is limited to (compare_ball_models --clips)."""

import pytest

from evaluation.compare_ball_models import parse_clips


def test_single_clips_and_ranges():
    assert parse_clips("input1,input2,input11,input23-25") == {
        "input1", "input2", "input11", "input23", "input24", "input25"}


def test_a_test_clip_is_refused():
    with pytest.raises(SystemExit):
        parse_clips("input1,test3")
