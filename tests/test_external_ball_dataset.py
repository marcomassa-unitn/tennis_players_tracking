"""Labels and clips of the public datasets for the motion ball detector."""

import json
import os

import cv2
import numpy as np

from training.build_external_ball_dataset import (
    BODY_SHARES,
    ExtClip,
    Players,
    _scale_for,
    between_frames,
    body_targets,
    build_clip,
    chord_within_reach,
    crop_clear,
    limit_clips,
    prev_step,
    racketvision_clips,
    read_racketvision_labels,
    read_racketvision_rackets,
    read_racketvision_track,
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


def test_racket_boxes_and_the_sources_own_tracker(tmp_path):
    folder = tmp_path / "racket" / "000"
    folder.mkdir(parents=True)
    (folder / "0020.json").write_text(json.dumps(
        [{"bbox_xywh": [100, 200, 60, 30], "keypoints": [[0, 0, 0]] * 5}]))
    (folder / "0032.json").write_text("[]")
    assert read_racketvision_rackets(str(folder), scale=2.0) == {20: [(200.0, 400.0, 120.0, 60.0)]}
    track = tmp_path / "results.csv"
    track.write_text("Frame,X,Y,Visibility,Confidence\n0,10,20,1,0.5\n1,0,0,0,0.1\n")
    assert read_racketvision_track(str(track)) == {0: (10.0, 20.0)}
    assert read_racketvision_track(str(tmp_path / "none.csv")) == {}


def test_the_frame_halfway_between_two_close_labels_with_the_ball():
    labels = {9: (1, 1), 14: (2, 2), 19: None, 24: (3, 3), 40: (4, 4), 41: (5, 5)}
    # 9-14: 0.2 s at 25 fps; 14-24 skips a label without the ball; 24-40 is too far
    # apart; 40-41 has no frame between.
    assert between_frames(labels, 25.0) == {11: (9, 14)}


def test_a_chord_by_a_player_may_hold_a_hit():
    player = [(1000, 600, 60, 170)]
    assert chord_within_reach((700, 650), (1300, 650), player)       # it crosses them
    assert not chord_within_reach((200, 300), (400, 320), player)


def test_a_crop_keeps_clear_of_where_the_ball_may_be():
    # crop at offset (0, 0), no shift, 1080p: frame px 0-320 grown by NEG_MARGIN (20)
    assert crop_clear((0, 0), 0, 0, 1.0, [((500, 500), (500, 500), 0.0)])
    assert not crop_clear((0, 0), 0, 0, 1.0, [((330, 100), (330, 100), 0.0)])
    # the chord itself misses the crop, its margin does not
    assert crop_clear((0, 0), 0, 0, 1.0, [((500, 0), (500, 600), 100.0)])
    assert not crop_clear((0, 0), 0, 0, 1.0, [((500, 0), (500, 600), 200.0)])


def test_head_feet_and_racket_targets():
    t = body_targets([(100, 200, 40, 100)], [(150, 220, 20, 10)])
    assert t["head"] == [(120.0, 207.0)] and t["feet"] == [(120.0, 295.0)]
    assert t["racket"] == [(160.0, 225.0)]
    assert abs(sum(BODY_SHARES.values()) - 1.0) < 1e-9


def test_the_players_are_the_persons_with_a_racket_then_followed():
    pick = Players(25.0, has_rackets=True)
    player, umpire = (1000, 600, 60, 170), (200, 400, 40, 90)
    assert pick(0, [player, umpire], [(1070, 650, 30, 20)]) == [player]
    moved = (1010, 605, 60, 170)
    assert pick(3, [moved, umpire]) == [moved]                      # no racket now
    assert pick(60, [moved, umpire]) == []                          # forgotten after 1 s
    assert Players(25.0, has_rackets=False)(0, [player, umpire]) == [player, umpire]


class _Persons:
    def __call__(self, frame):
        return np.array([[1200.0, 500.0, 80.0, 220.0]])


def test_hard_negatives_on_the_body_as_many_as_the_positives_by_a_player(tmp_path):
    # A 480x270 clip (scaled to 1080 lines): a player on the right, a ball flying
    # by them, labelled every 5 frames, a racket on the labelled frames.
    video = str(tmp_path / "rv.mp4")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (480, 270))
    rng = np.random.default_rng(0)
    base = rng.integers(60, 90, (270, 480, 3)).astype(np.uint8)
    labels, rackets = {}, {}
    for f in range(60):
        img = base.copy()
        cv2.rectangle(img, (300, 125), (320, 180), (200, 200, 200), -1)       # the player
        x, y = 100 + 3 * f, 150
        cv2.circle(img, (x, y), 2, (0, 255, 255), -1)
        out.write(img)
        if f % 5 == 4:
            labels[f] = (4.0 * x, 4.0 * y)
            rackets[f] = [(1290.0, 560.0, 40.0, 30.0)]
    out.release()
    clip = ExtClip("rv_test", "train", 25.0, 60, labels, video=video, scale=4.0,
                   rackets=rackets)
    count = build_clip(clip, str(tmp_path / "ds"), np.random.default_rng(1), _Persons())
    hard = count["hard"]
    assert hard["head"] + hard["feet"] + hard["racket"] > 0
    names = os.listdir(tmp_path / "ds" / "labels" / "train")
    body = [n for n in names if int(n[:-4].rsplit("_", 1)[1]) >= 100]
    assert len(body) == hard["head"] + hard["feet"] + hard["racket"]
    assert all((tmp_path / "ds" / "labels" / "train" / n).read_text() == "" for n in body)
