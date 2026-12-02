from evaluation.annotate import SHOT_KEYS, load_shot_labels, save_shot_labels


def test_shot_labels_round_trip_and_resume(tmp_path):
    path = tmp_path / "gt" / "shots_clip_gt.csv"
    assert load_shot_labels(str(path)) == {}                     # nothing yet: start over
    labels = {120: (1, "lob"), 45: (2, "flat"), 300: (2, "not_a_shot")}
    save_shot_labels(str(path), labels)
    assert load_shot_labels(str(path)) == labels
    assert path.read_text().splitlines()[:2] == ["frame,player_id,label", "45,2,flat"]


def test_every_shot_type_of_the_pipeline_has_a_key():
    labels = set(SHOT_KEYS.values())
    assert {"flat", "slice", "dropshot", "lob", "volley"} <= labels   # shot_type values
    assert {"smash", "serve"} <= labels                              # overhead values
    assert len(labels) == len(SHOT_KEYS)                             # one key per label


def test_hands_come_from_the_list_unless_given(tmp_path, monkeypatch):
    from utils import paths
    hands = tmp_path / "hands.csv"
    hands.write_text("clip,p1_hand,p2_hand\ninput16,left,right\n")
    monkeypatch.setattr(paths, "HANDS_CSV", str(hands))
    assert paths.clip_hands("data/input16.mp4") == ("left", "right")
    assert paths.clip_hands("data/input3.mp4") == ("right", "right")
    assert paths.clip_hands("data/input16.mp4", "right", "left") == ("right", "left")


def test_contact_labels_round_trip_and_resume(tmp_path):
    from evaluation.annotate import load_contact_labels, save_contact_labels
    path = tmp_path / "contacts.csv"
    labels = {
        120: {"frame": 117, "player_id": 1, "status": "seen", "run_frame": 120},
        200: {"frame": 200, "player_id": 2, "status": "not_a_shot", "run_frame": 200},
        ("added", 310, 2): {"frame": 310, "player_id": 2, "status": "added", "run_frame": None},
    }
    save_contact_labels(str(path), labels)
    assert load_contact_labels(str(path)) == labels


def test_the_zoom_frames_the_striker():
    import numpy as np

    from evaluation.annotate import _zoom
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert _zoom(frame, (900.0, 500.0, 60.0, 150.0)).shape == (360, 360, 3)
    assert _zoom(frame, None) is None
