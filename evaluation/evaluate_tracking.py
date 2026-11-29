"""
evaluation/evaluate_tracking.py

Quantitative tracking metrics against manual ground truth from
evaluation/annotate.py.

Player tracking (--gt): per-frame best-IoU matching of GT vs predicted
boxes, mean/median IoU, precision/recall at the IoU threshold, centre
error (px) and feet-point error (m, via the court homography), and an
ID-switch count. Per-frame detail goes to the clip's evaluation folder, as player_eval.csv.

Court keypoints (--court-gt): per-label pixel error and metric error
through the GT homography.

Ball (--ball-gt): on the annotated frames, precision / recall of the real
(non-interpolated) ball detections within --ball-radius px, centre error
of the matches, and the error of interpolated fills.

Usage (from project root):
    python evaluation/evaluate_tracking.py \\
        --gt   ground_truth/players_input2_gt.csv \\
        --pred outputs/input2/player_coordinates/players_input2.csv \\
        --court outputs/input2/court_coordinates/input2_court.csv \\
        --court-gt   ground_truth/court_input2_gt.csv \\
        --court-pred outputs/input2/court_coordinates/input2_court.csv

    python evaluation/evaluate_tracking.py \\
        --ball-gt   ground_truth/ball_input2_gt.csv \\
        --ball-pred outputs/input2/ball_coordinates/ball_input2.csv

    python evaluation/evaluate_tracking.py \\
        --bounce-gt   ground_truth/bounce_input2_gt.csv \\
        --bounce-pred outputs/input2/shot_analysis/bounces.csv \\
        --court       outputs/input2/court_coordinates/input2_court.csv

Bounces against the shot labels (--bounce-from-shots, annotate.py shots), for the
clips with no bounce labels: between two labelled shots less than 2.5 s apart the
ball must bounce exactly once on the receiver's side, unless the second is a
volley or a smash. A weaker check than --bounce-gt: it says nothing about where
or exactly when.

    python evaluation/evaluate_tracking.py --video data/input15.mp4 \\
        --bounce-from-shots ground_truth/shots_input15_gt.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.court_converter import _REAL_WORLD, CourtConverter
from utils.paths import clip_paths

# ── helpers ────────────────────────────────────────────────────────────────────

def load_boxes(path, valid_ids=None):
    """
    Read frame,player_id,x,y,w,h CSV into {frame: {pid: (x,y,w,h)}}.

    `valid_ids` (e.g. {1, 2} for GT) gates player_id: out-of-set rows are
    warned and skipped so a typo can't introduce a spurious third identity.
    """
    boxes = defaultdict(dict)
    skipped = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pid = int(row["player_id"])
            if valid_ids is not None and pid not in valid_ids:
                if skipped < 10:
                    print(f"  [warn] {path}: skipping row with player_id="
                          f"{pid} (expected one of {sorted(valid_ids)}), "
                          f"frame {row['frame']}")
                skipped += 1
                continue
            boxes[int(row["frame"])][pid] = (
                float(row["x"]), float(row["y"]),
                float(row["w"]), float(row["h"]),
            )
    if skipped:
        print(f"  [warn] {path}: skipped {skipped} row(s) with "
              f"unexpected player_id")
    return boxes


def iou(a, b):
    """Intersection-over-union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def center(box):
    """Box centroid as a 2-vector."""
    x, y, w, h = box
    return np.array([x + w / 2.0, y + h / 2.0])


def feet(box):
    """Bottom-centre (feet) point of the box, not its centroid."""
    x, y, w, h = box
    return (x + w / 2.0, y + h)


def match_boxes(gt, pred):
    """
    Brute-force the GT→pred assignment maximising summed IoU.

    Exhaustive permutation search is fine since each side has ≤2 boxes.
    Returns (gt_id, pred_id, iou) triples for the winning assignment.
    """
    gt_ids, pred_ids = list(gt), list(pred)
    if not gt_ids or not pred_ids:
        return []
    best, best_score = [], -1.0
    k = min(len(gt_ids), len(pred_ids))
    for perm in permutations(pred_ids, k):
        pairs = list(zip(gt_ids, perm))
        score = sum(iou(gt[g], pred[p]) for g, p in pairs)
        if score > best_score:
            best_score = score
            best = [(g, p, iou(gt[g], pred[p])) for g, p in pairs]
    return best


# ── player evaluation ──────────────────────────────────────────────────────────

def evaluate_players(gt_path, pred_path, court_path, iou_thr, out_dir):
    """
    Score predicted player boxes against GT, per annotated frame.

    Caveat on "ID switches": predicted ids are area-ordered connected
    components, not a re-id ground truth, so this counts assignment
    instability (the pred id matched to a GT player flipping between
    consecutive annotated frames), not true identity-swap errors.
    """
    # annotate.py labels P1=NEAR, P2=FAR, so only ids {1,2} are legitimate.
    gt_all = load_boxes(gt_path, valid_ids={1, 2})
    pred_all = load_boxes(pred_path)
    conv = CourtConverter(court_path) if court_path else None

    rows = []
    n_gt = n_pred = n_tp = 0
    ious, errs_px, errs_m = [], [], []
    last_assign = {}          # gt_id -> pred_id on the previous annotated frame
    id_switches = 0           # assignment flips, not re-id errors (see docstring)

    for frame in sorted(gt_all):
        gt = gt_all[frame]
        pred = pred_all.get(frame, {})
        n_gt += len(gt)
        n_pred += len(pred)

        for g, p, ov in match_boxes(gt, pred):
            err_px = float(np.linalg.norm(center(gt[g]) - center(pred[p])))
            err_m_val = None
            err_m = ""
            if conv is not None:
                fm_gt = np.array(conv.to_meters(*feet(gt[g])))
                fm_pr = np.array(conv.to_meters(*feet(pred[p])))
                err_m_val = float(np.linalg.norm(fm_gt - fm_pr))
                err_m = round(err_m_val, 3)
            ious.append(ov)
            # Gate position-error aggregation on IoU>=thr: match_boxes returns
            # a best assignment even for poor/zero overlaps, which would
            # otherwise pollute the centre/feet error means. precision/recall
            # use the same gate.
            if ov >= iou_thr:
                n_tp += 1
                errs_px.append(err_px)
                if err_m_val is not None:
                    errs_m.append(err_m_val)
            if g in last_assign and last_assign[g] != p:
                id_switches += 1
            last_assign[g] = p
            rows.append([frame, g, p, round(ov, 4), round(err_px, 2), err_m])

    os.makedirs(out_dir, exist_ok=True)
    detail = os.path.join(out_dir, "player_eval.csv")
    with open(detail, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "gt_id", "pred_id", "iou",
                     "center_err_px", "feet_err_m"])
        wr.writerows(rows)

    print("\n" + "=" * 56)
    print("  PLAYER TRACKING EVALUATION")
    print("=" * 56)
    print(f"  annotated frames      : {len(gt_all)}")
    print(f"  GT boxes / pred boxes : {n_gt} / {n_pred}")
    if ious:
        print(f"  mean IoU (matched)    : {np.mean(ious):.3f}")
        print(f"  median IoU            : {np.median(ious):.3f}")
        print(f"  recall  @IoU>={iou_thr}   : {n_tp / n_gt:.3f}")
        print(f"  precision @IoU>={iou_thr} : {n_tp / max(1, n_pred):.3f}")
        if errs_px:
            print(f"  centre error (px)     : mean {np.mean(errs_px):.1f}, "
                  f"median {np.median(errs_px):.1f}  (IoU>={iou_thr} only)")
        else:
            print(f"  centre error (px)     : n/a (no matches at IoU>={iou_thr})")
        if errs_m:
            print(f"  feet error (m)        : mean {np.mean(errs_m):.2f}, "
                  f"median {np.median(errs_m):.2f}  (IoU>={iou_thr} only)")
        print(f"  ID switches           : {id_switches}")
    else:
        print("  no overlapping frames between GT and predictions!")
    print(f"  per-frame detail      : {detail}")


# ── court evaluation ───────────────────────────────────────────────────────────

def load_court(path):
    """Read a court keypoints CSV into {label: (x, y)}."""
    pts = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pts[row["label"].strip()] = (float(row["x"]), float(row["y"]))
    return pts


def evaluate_court(gt_path, pred_path, out_dir):
    """Report per-keypoint pixel and metric error of detected vs GT court."""
    gt = load_court(gt_path)
    pred = load_court(pred_path)
    conv = CourtConverter(gt_path)   # homography built from the GT keypoints

    print("\n" + "=" * 56)
    print("  COURT KEYPOINT EVALUATION")
    print("=" * 56)
    print(f"  {'label':<6s} {'err px':>8s} {'err m':>8s}")

    errs_px, errs_m = [], []
    rows = []
    for label in ("TL", "TR", "BL", "BR", "STL", "STR", "SBL", "SBR"):
        if label not in gt or label not in pred:
            continue
        e_px = float(np.hypot(gt[label][0] - pred[label][0],
                              gt[label][1] - pred[label][1]))
        # metric error: detected point under the GT homography vs the
        # keypoint's real-world ITF position
        pm = np.array(conv.to_meters(*pred[label]))
        e_m = float(np.linalg.norm(pm - np.array(_REAL_WORLD[label])))
        errs_px.append(e_px)
        errs_m.append(e_m)
        rows.append([label, round(e_px, 2), round(e_m, 3)])
        print(f"  {label:<6s} {e_px:8.1f} {e_m:8.2f}")

    if errs_px:
        print(f"  {'mean':<6s} {np.mean(errs_px):8.1f} {np.mean(errs_m):8.2f}")

    os.makedirs(out_dir, exist_ok=True)
    detail = os.path.join(out_dir, "court_eval.csv")
    with open(detail, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["label", "err_px", "err_m"])
        wr.writerows(rows)
    print(f"  per-label detail      : {detail}")


# ── ball evaluation ────────────────────────────────────────────────────────────

def load_ball_gt(path):
    """{frame: (x, y) or None} from annotate.py ball (None = ball not visible)."""
    gt = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            gt[int(row["frame"])] = ((float(row["x"]), float(row["y"]))
                                     if int(row["visible"]) else None)
    return gt


def load_ball_pred(path):
    """{frame: (cx, cy, interpolated)} from a ball tracker CSV."""
    pred = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pred[int(row["frame"])] = (float(row["cx"]), float(row["cy"]),
                                       int(row.get("interpolated") or 0))
    return pred


def ball_metrics(gt, pred, radius):
    """Detection metrics of real (non-interpolated) ball positions vs GT.

    On each GT frame: a real detection within `radius` px of a visible ball is a
    true positive; a visible ball with no such detection is a false negative;
    a real detection with no visible ball, or farther than `radius`, is a false
    positive. Interpolated positions are scored separately (pixel error only).
    Returns (summary dict, per-frame rows).
    """
    tp = fp = fn = 0
    errs, interp_errs, rows = [], [], []
    for frame in sorted(gt):
        g = gt[frame]
        p = pred.get(frame)
        real = p is not None and not p[2]
        err = float(np.hypot(p[0] - g[0], p[1] - g[1])) if (p is not None and g) else None
        if real and g and err <= radius:
            tp += 1
            errs.append(err)
            outcome = "TP"
        elif real:
            fp += 1
            fn += 1 if g else 0
            outcome = "FP" if not g else "FP+FN"
        elif g:
            fn += 1
            outcome = "FN"
            if p is not None:
                interp_errs.append(err)
        else:
            outcome = "TN"
        rows.append([frame, int(g is not None), "" if p is None else int(not p[2]),
                     "" if err is None else round(err, 1), outcome])
    summary = {
        "frames": len(gt), "visible": sum(1 for g in gt.values() if g),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "median_err_px": float(np.median(errs)) if errs else float("nan"),
        "mean_err_px": float(np.mean(errs)) if errs else float("nan"),
        "interp_median_err_px": float(np.median(interp_errs)) if interp_errs else float("nan"),
    }
    return summary, rows


def evaluate_ball(gt_path, pred_path, radius, out_dir):
    """Print ball detection metrics vs GT and save the per-frame detail."""
    summary, rows = ball_metrics(load_ball_gt(gt_path), load_ball_pred(pred_path), radius)
    print("\n" + "=" * 56)
    print("  BALL TRACKING EVALUATION")
    print("=" * 56)
    print(f"  GT frames             : {summary['frames']} ({summary['visible']} with the ball visible)")
    print(f"  TP / FP / FN          : {summary['tp']} / {summary['fp']} / {summary['fn']}"
          f"  (match radius {radius:g} px)")
    print(f"  precision             : {summary['precision']:.3f}")
    print(f"  recall                : {summary['recall']:.3f}")
    print(f"  centre error (TP)     : median {summary['median_err_px']:.1f} px, "
          f"mean {summary['mean_err_px']:.1f} px")
    print(f"  interpolated fills    : median error {summary['interp_median_err_px']:.1f} px")
    os.makedirs(out_dir, exist_ok=True)
    detail = os.path.join(out_dir, "ball_eval.csv")
    with open(detail, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "gt_visible", "pred_real", "err_px", "outcome"])
        wr.writerows(rows)
    print(f"  per-frame detail      : {detail}")
    return summary


# ── bounce evaluation ──────────────────────────────────────────────────────────

def load_bounce_pred(path):
    """[(frame, cx, cy), ...] from analysis/bounce_detection.py."""
    with open(path, newline="") as f:
        return [(float(r["frame"]), float(r["cx"]), float(r["cy"])) for r in csv.DictReader(f)]


def bounce_metrics(gt, pred, tolerance, conv=None):
    """Detected bounces vs GT (`gt` as from load_ball_gt, None = contact hidden).

    Pairs are taken closest in time first, each bounce used once, at most
    `tolerance` frames apart. A bounce the GT marks as hidden still has to be found
    to count for `recall`; `recall_visible` leaves those out. Landing errors are
    measured on the visible pairs, in metres when a CourtConverter is given.
    """
    pairs = sorted((abs(p[0] - f), f, i) for f in gt for i, p in enumerate(pred)
                   if abs(p[0] - f) <= tolerance)
    used_gt, used_pred, matches = set(), set(), {}
    for _, f, i in pairs:
        if f not in used_gt and i not in used_pred:
            used_gt.add(f)
            used_pred.add(i)
            matches[f] = i

    rows, frame_errs, px_errs, m_errs = [], [], [], []
    for f in sorted(gt):
        if f not in matches:
            rows.append([f, "", "", "", "FN"])
            continue
        frame, cx, cy = pred[matches[f]]
        frame_errs.append(abs(frame - f))
        err_px = err_m = ""
        if gt[f] is not None:
            err_px = float(np.hypot(cx - gt[f][0], cy - gt[f][1]))
            px_errs.append(err_px)
            if conv is not None:
                err_m = float(np.hypot(*np.subtract(conv.to_meters(cx, cy),
                                                    conv.to_meters(*gt[f]))))
                m_errs.append(err_m)
        rows.append([f, frame, err_px, err_m, "TP"])
    rows += [["", pred[i][0], "", "", "FP"] for i in range(len(pred)) if i not in used_pred]

    tp = len(matches)
    visible = [f for f in gt if gt[f] is not None]
    tp_visible = sum(f in matches for f in visible)

    def median(values):
        return float(np.median(values)) if values else float("nan")

    return {
        "gt": len(gt), "visible": len(visible), "tp": tp,
        "fp": len(pred) - tp, "fn": len(gt) - tp,
        "precision": tp / len(pred) if pred else float("nan"),
        "recall": tp / len(gt) if gt else float("nan"),
        "recall_visible": tp_visible / len(visible) if visible else float("nan"),
        "median_frame_err": median(frame_errs),
        "median_err_px": median(px_errs),
        "median_err_m": median(m_errs),
    }, rows


def evaluate_bounces(gt_path, pred_path, tolerance, court_path, out_dir):
    """Print bounce metrics vs GT and save the per-bounce detail."""
    conv = CourtConverter(court_path) if court_path else None
    summary, rows = bounce_metrics(load_ball_gt(gt_path), load_bounce_pred(pred_path),
                                   tolerance, conv)
    print("\n" + "=" * 56)
    print("  BOUNCE DETECTION EVALUATION")
    print("=" * 56)
    print(f"  GT bounces            : {summary['gt']} ({summary['visible']} visible)")
    print(f"  TP / FP / FN          : {summary['tp']} / {summary['fp']} / {summary['fn']}"
          f"  (within {tolerance:g} frames)")
    print(f"  precision             : {summary['precision']:.3f}")
    print(f"  recall                : {summary['recall']:.3f}"
          f"  (visible only: {summary['recall_visible']:.3f})")
    print(f"  time error (TP)       : median {summary['median_frame_err']:.1f} frames")
    print(f"  landing error (TP)    : median {summary['median_err_px']:.1f} px"
          + (f", {summary['median_err_m']:.2f} m" if conv else ""))
    os.makedirs(out_dir, exist_ok=True)
    detail = os.path.join(out_dir, "bounce_eval.csv")
    with open(detail, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["gt_frame", "pred_frame", "err_px", "err_m", "outcome"])
        wr.writerows(rows)
    print(f"  per-bounce detail     : {detail}")
    return summary


# ── bounces against the shot labels ───────────────────────────────────────────

IN_THE_AIR = ("volley", "smash")


def bounces_between_shots(shots_gt, bounces, max_gap_s=2.5, fps=30.0, late=2):
    """Check the bounces against the labelled shots (see the module docstring).

    shots_gt: rows (frame, player_id, label); bounces: rows (frame, side).
    A bounce up to `late` frames after the next shot still counts (the label marks
    the stroke, the contact can follow). Returns (summary, rows).
    """
    shots = sorted((int(f), int(pid), str(label)) for f, pid, label in shots_gt
                   if label != "not_a_shot")
    rows = []
    for (a, pid, _), (b, _, label) in zip(shots[:-1], shots[1:]):
        if b - a > max_gap_s * fps:
            continue
        side = "far" if pid == 1 else "near"         # where the receiver stands
        inside = [(f, s) for f, s in bounces if a < f < b + late]
        there = sum(s == side for f, s in inside)
        if label in IN_THE_AIR:
            outcome = "ok" if not there else "bounce_before_volley"
        else:
            outcome = {0: "missed", 1: "ok"}.get(there, "extra")
        rows.append([a, b, label, side, there, len(inside) - there, outcome])
    expected = [r for r in rows if r[2] not in IN_THE_AIR]
    count = lambda rs, o: sum(r[6] == o for r in rs)   # noqa: E731
    return {
        "expected": len(expected),
        "ok": count(expected, "ok"),
        "missed": count(expected, "missed"),
        "extra": count(expected, "extra"),
        "in_the_air": len(rows) - len(expected),
        "bounce_before_volley": count(rows, "bounce_before_volley"),
        "wrong_side": sum(r[5] for r in rows),
    }, rows


def evaluate_bounces_from_shots(shots_path, pred_path, fps, out_dir):
    with open(shots_path, newline="") as f:
        shots = [(r["frame"], r["player_id"], r["label"]) for r in csv.DictReader(f)]
    with open(pred_path, newline="") as f:
        bounces = [(float(r["frame"]), r["side"]) for r in csv.DictReader(f)]
    summary, rows = bounces_between_shots(shots, bounces, fps=fps)
    print("\n" + "=" * 56)
    print("  BOUNCES AGAINST THE SHOT LABELS")
    print("=" * 56)
    print(f"  exchanges with a bounce : {summary['expected']}")
    print(f"  one bounce, right side  : {summary['ok']}"
          f" ({summary['ok'] / max(summary['expected'], 1):.0%})")
    print(f"  none / two or more      : {summary['missed']} / {summary['extra']}")
    print(f"  volleys, smashes        : {summary['in_the_air']}"
          f" ({summary['bounce_before_volley']} with a bounce before)")
    print(f"  bounces on the wrong side: {summary['wrong_side']}")
    os.makedirs(out_dir, exist_ok=True)
    detail = os.path.join(out_dir, "bounce_shots_eval.csv")
    with open(detail, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["shot_frame", "next_shot_frame", "next_label", "receiver_side",
                     "bounces_there", "bounces_elsewhere", "outcome"])
        wr.writerows(rows)
    print(f"  per-exchange detail     : {detail}")
    return summary


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    """Parse args and run player and/or court evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate player tracking and court detection vs GT")
    parser.add_argument("--video", default="data/input2.mp4",
                        help="clip to evaluate: gives the default results to read")
    parser.add_argument("--gt",
                        help="GT player boxes CSV (evaluation/annotate.py boxes)")
    parser.add_argument("--pred", default=None, help="tracker output CSV")
    parser.add_argument("--court", default=None,
                        help="court CSV used to convert errors to metres")
    parser.add_argument("--iou-thr", type=float, default=0.5, dest="iou_thr")
    parser.add_argument("--court-gt", dest="court_gt",
                        help="GT court keypoints CSV (annotate.py court)")
    parser.add_argument("--court-pred", dest="court_pred", default=None,
                        help="detected court keypoints CSV")
    parser.add_argument("--ball-gt", dest="ball_gt",
                        help="GT ball positions CSV (annotate.py ball)")
    parser.add_argument("--ball-pred", dest="ball_pred", default=None,
                        help="ball tracker CSV")
    parser.add_argument("--ball-radius", type=float, default=10.0, dest="ball_radius",
                        help="max distance (px) for a ball detection to match the GT")
    parser.add_argument("--bounce-gt", dest="bounce_gt",
                        help="GT bounces CSV (annotate.py bounce)")
    parser.add_argument("--bounce-pred", dest="bounce_pred", default=None,
                        help="bounces CSV (analysis/bounce_detection.py)")
    parser.add_argument("--bounce-tol", type=float, default=2.0, dest="bounce_tol",
                        help="max distance (frames) for a bounce to match the GT")
    parser.add_argument("--bounce-from-shots", dest="bounce_from_shots",
                        help="GT shots CSV (annotate.py shots): check the bounces against it")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output", default=None,
                        help="default: outputs/<video name>/evaluation")
    args = parser.parse_args()

    if not (args.gt or args.court_gt or args.ball_gt or args.bounce_gt
            or args.bounce_from_shots):
        parser.error("nothing to do: pass --gt, --court-gt, --ball-gt, --bounce-gt "
                     "and/or --bounce-from-shots")

    paths = clip_paths(args.video)
    args.pred = args.pred or paths["players_csv"]
    args.court_pred = args.court_pred or paths["court_csv"]
    args.ball_pred = args.ball_pred or paths["ball_csv"]
    args.bounce_pred = args.bounce_pred or paths["bounces_csv"]
    args.output = args.output or paths["eval_dir"]

    if args.gt:
        evaluate_players(args.gt, args.pred, args.court,
                         args.iou_thr, args.output)
    if args.court_gt:
        evaluate_court(args.court_gt, args.court_pred, args.output)
    if args.ball_gt:
        evaluate_ball(args.ball_gt, args.ball_pred, args.ball_radius, args.output)
    if args.bounce_gt:
        evaluate_bounces(args.bounce_gt, args.bounce_pred, args.bounce_tol, args.court,
                         args.output)
    if args.bounce_from_shots:
        evaluate_bounces_from_shots(args.bounce_from_shots, args.bounce_pred, args.fps,
                                    args.output)
    print()


if __name__ == "__main__":
    main()
