"""Labels and clips of the public datasets for the motion ball detector."""

import json

import cv2
import numpy as np

from training.build_external_ball_dataset import (
    ExtClip,
    _scale_for,
    limit_clips,
    prev_step,
    racketvision_clips,
    read_racketvision_labels,
    read_tracknet_labels,
    tracknet_clips,
)


def test_racketvision_labels_keep_the_frames_and_the_unseen_ball(tmp_path):
    p = tmp_path / "000_ball.csv"
    p.write_text("Frame,Visibility,X,Y\n9,1,843,260\n13,0,0,0\n18,1,870,238\n")
    assert read_racketvision_labels(p) == {9: (843.0, 260.0), 13: None, 18: (870.0, 238.0)}
    assert read_racketvision_labels(p, scale=1.5)[9] == (843.0 * 1.5, 260.0 * 1.5)


def test_racketvision_clips_follow_the_split_files(tmp_path):
    root = tmp_path / "rv"
    (root / "tennis" / "info").mkdir(parents=True)
    (root / "tennis" / "videos").mkdir()
    for match in ("match1", "match2"):
        (root / "tennis" / "all" / match / "csv").mkdir(parents=True)
        (root / "tennis" / "all" / match / "csv" / "000_ball.csv").write_text(
            "Frame,Visibility,X,Y\n0,1,10,20\n")
        out = cv2.VideoWriter(str(root / "tennis" / "videos" / f"{match}_000.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 36))
        for _ in range(3):
            out.write(np.zeros((36, 64, 3), np.uint8))
        out.release()
    (root / "tennis" / "info" / "train.json").write_text(json.dumps([["match1", "000"]]))
    (root / "tennis" / "info" / "val.json").write_text(json.dumps([["match2", "000"]]))
    clips = racketvision_clips(str(root))
    assert [(c.name, c.split) for c in clips] == [("rv_match1_000", "train"),
                                                   ("rv_match2_000", "val")]
    # 36 lines are scaled to the 1080 the model sees, labels with them.
    assert clips[0].scale == 30.0 and clips[0].labels == {0: (300.0, 600.0)}
    assert all(frame.shape[0] == 1080 for _, frame in clips[0].frames())


def test_tracknet_labels_by_file_name(tmp_path):
    p = tmp_path / "Label.csv"
    p.write_text("file name,visibility,x-coordinate,y-coordinate,status\n"
                 "0000.jpg,1,600,300,0\n0001.jpg,0,,,0\n0002.jpg,2,610,290,1\n")
    names = [str(tmp_path / f"{i:04d}.jpg") for i in range(3)]
    assert read_tracknet_labels(p, names, scale=1.5) == {0: (900.0, 450.0), 1: None,
                                                         2: (915.0, 435.0)}


def test_tracknet_games_9_and_10_are_validation(tmp_path):
    for game in ("game1", "game9"):
        folder = tmp_path / game / "Clip1"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "0000.jpg"), np.zeros((720, 1280, 3), np.uint8))
        (folder / "Label.csv").write_text("file name,visibility,x-coordinate,y-coordinate,"
                                          "status\n0000.jpg,1,600,300,0\n")
    clips = {c.name: c for c in tracknet_clips(str(tmp_path))}
    assert clips["tn_game1_Clip1"].split == "train"
    assert clips["tn_game9_Clip1"].split == "val"
    assert clips["tn_game1_Clip1"].scale == 1.5


def test_a_limit_on_the_clips_keeps_some_validation():
    clips = ([ExtClip(f"t{i}", "train", 25.0, 10) for i in range(90)]
             + [ExtClip(f"v{i}", "val", 25.0, 10) for i in range(10)])
    few = limit_clips(clips, 40)
    assert len(few) == 40 and sum(c.split == "val" for c in few) == 4
    assert sum(c.split == "val" for c in limit_clips(clips, 5)) == 1
    assert limit_clips(clips, None) == clips


def test_the_previous_frame_is_about_a_thirtieth_of_a_second_back():
    assert prev_step(25.0) == 1 and prev_step(30.0) == 1
    assert prev_step(50.0) == 2 and prev_step(60.0) == 2
    assert _scale_for(1080) == 1.0 and _scale_for(2160) == 1.0 and _scale_for(720) == 1.5
