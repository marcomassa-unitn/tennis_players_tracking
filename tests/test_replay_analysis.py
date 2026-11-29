import pandas as pd

from realtime.replay_analysis import final_positions, player_detections


def test_the_runs_csvs_give_back_its_final_positions_and_detections(tmp_path):
    ball = tmp_path / "ball.csv"
    pd.DataFrame({"frame": [1, 2, 3], "x": [10, 0, 30], "y": [20, 0, 40], "w": [8, 8, 10],
                  "h": [8, 8, 10], "cx": [14.2, 0.0, 35.0], "cy": [24.1, 0.0, 45.0],
                  "area": [64, 64, 100], "interpolated": [0, 1, 0]}).to_csv(ball, index=False)
    final = final_positions(str(ball))
    assert sorted(final) == [1, 3]                       # the filled frame is no position
    x1, y1, x2, y2 = final[1]
    assert ((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1) == (14.2, 24.1, 8)

    players = tmp_path / "players.csv"
    pd.DataFrame({"frame": [5, 6], "player_id": [1, 1], "x": [100, 101], "y": [200, 200],
                  "w": [50, 50], "h": [120, 120], "cx": [125.0, 126.0], "cy": [260.0, 260.0],
                  "area": [6000, 6000], "interpolated": [0, 1]}).to_csv(players, index=False)
    det = player_detections(str(players))
    assert list(det[1]) == [5] and det[1][5]["x1"] == 150.0 and det[1][5]["y1"] == 320.0
