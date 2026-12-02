"""
analysis/shot_explain.py

Why a shot got its type, and what a bounce looked like: the values the rules read,
next to the thresholds they were compared with.

analyze_shots (shot_analysis.py) writes, beside each shot's type, the rule that
decided it (type_rule) and every value the chain of rules read: the outgoing
shape, the flight to the bounce or to the opponent, the lob lost going up and the
volley test. explain_shot() turns one row of shots.csv into lines of text, the
deciding step marked with ">>". A row written before those columns existed is
explained from its flight columns alone. Plain ASCII: the live viewer draws the
lines with OpenCV.

Results written before those columns existed (a real-time run, say) can be given
them without running the pipeline again: --enrich analyses the shots again on the
run's own ball track, players and bounces (the offline functions, over the whole
track instead of the live 10 s windows), and copies the values of each matching
shot (same player, a few frames apart) into the run's shots.csv. The run's own
decisions are kept; recheck_type says whether the analysis done again agrees.

Use (from project root):
    python analysis/shot_explain.py --video data/input22.mp4 --frame 1057
    python analysis/shot_explain.py --video data/input22.mp4 --all [--realtime]
    python analysis/shot_explain.py --video data/input22.mp4 --bounces
    python analysis/shot_explain.py --video data/input22.mp4 --realtime --enrich
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.bounce_detection import BOUNCE_PARAMS
from analysis.shot_analysis import (
    FLIGHT_PARAMS,
    OVERHEAD_PARAMS,
    SHOT_TYPE_PARAMS,
    classify_flight,
)
from utils.court_geometry import NET
from utils.paths import OUTPUT_ROOT, clip_paths

DECIDES = ">> "
STEP = "   "

CONTACT_SOURCES = {
    "ball": "the ball turned back near the player",
    "serve": "the server's motion (still on the baseline, arm raised)",
    "smash": "the striker's motion (arm raised inside the court)",
    "from_flight": "added: missing between two shots of one player, where the ball turned",
    "bounce_reply": "added: the reply to a bounce on the striker's side, at the hit read "
                    "from the ball's path (no contact of theirs found there)",
    "moved_off_bounce": "moved off a bounce on the striker's side to the hit after it "
                        "(no shot within 2 frames of a bounce)",
    "inferred": "inferred: the players alternate, a shot was missing (frame guessed)",
    "nearest_ball": "placed where the ball came closest to the player (within 0.8 box "
                    "heights): the contact found was away from the ball, or missing",
}
LOST_WHY = {
    "next_shot_soon": "the next shot came too soon",
    "few_points": "fewer than 2 ball positions around the contact",
    "not_rising": "the ball was not going up the picture",
    "not_high": "not above the striker's head (far) or the far baseline (near)",
    "seen_again": "the ball was seen again too soon",
    "lob": "lost going up and high: a lob",
}
VOLLEY_WHY = {
    "no_previous_shot": "no shot before it",
    "same_player": "the shot before was the same player's",
    "far_from_net": "played too far from the net",
    "bounced": "the ball bounced on this side first",
    "no_reversal": "the ball did not come in and go back",
    "volley": "inside the court, no bounce, the ball came and went back: a volley",
}


# ── formatting ─────────────────────────────────────────────────────────────────

def _val(row, key):
    """The row's value for `key`, None when missing, empty or NaN."""
    v = row.get(key)
    if v is None:
        return None
    if isinstance(v, str):
        return v or None
    try:
        return None if np.isnan(v) else v
    except TypeError:
        return v


def _f(v, digits=1, unit=""):
    if v is None:
        return "n/a"
    return f"{float(v):.{digits}f}{unit}"


def _test(value, op, threshold, digits=1, unit=""):
    """'12.0 m/s <= 21.0: yes' (no when the value is missing)."""
    if value is None:
        return f"n/a {op} {_f(threshold, digits, unit)}: no"
    ok = {"<": value < threshold, "<=": value <= threshold,
          ">": value > threshold, ">=": value >= threshold}[op]
    return f"{_f(value, digits, unit)} {op} {_f(threshold, digits, unit)}: {'yes' if ok else 'no'}"


def _mark(decides):
    return DECIDES if decides else STEP


# ── shots ──────────────────────────────────────────────────────────────────────

def _shape_lines(row, side, rule):
    p = SHOT_TYPE_PARAMS
    df, pace, reach = _val(row, "shape_diefrac"), _val(row, "shape_pace"), _val(row, "shape_reach")
    bb, peak, tail = _val(row, "shape_bb"), _val(row, "shape_peak_m"), _val(row, "shape_tail_m")
    shape_type = _val(row, "shape_type") or "n/a"
    decides = str(rule).startswith("shape:")
    out = [f"{_mark(decides)}Shape of the ball after the contact -> {shape_type}"
           f"  ({rule if decides else 'not used'})",
           f"{STEP}  diefrac {_f(df, 2)}  pace {_f(pace)}  reach {_f(reach)}  bowback {_f(bb, 2)}"
           f"  peak {_f(peak, 1, ' m/s')}  tail {_f(tail, 1, ' m/s')}"]
    if side == "far":
        out += [f"{STEP}  dropshot (far): diefrac {_test(df, '<', p['drop_diefrac'], 2)}"
                f", tail {_test(tail, '<', p['drop_tail_m'], 1, ' m/s')}",
                f"{STEP}  else flat if peak {_test(peak, '>=', p['far_peak_m'], 1, ' m/s')}"
                ", else slice"]
    else:
        out += [f"{STEP}  lob (near): diefrac {_test(df, '<', p['lob_diefrac'], 2)}, pace "
                f"{_test(pace, '<', p['lob_pace'])}, reach {_test(reach, '<', p['lob_reach'])}",
                f"{STEP}  slice (near): bowback {_test(bb, '>=', p['nslice_bb'], 2)}, diefrac "
                f"{_test(df, '<', p['nslice_diefrac'], 2)}, peak "
                f"{_test(peak, '<', p['nslice_peak_m'], 1, ' m/s')}",
                f"{STEP}  else flat"]
    return out


def _bounce_flight_lines(row, rule, serve):
    p = FLIGHT_PARAMS
    t, depth = _val(row, "flight_s"), _val(row, "landing_depth_m")
    apex, speed = _val(row, "apex_m"), _val(row, "flight_speed_ms")
    bounce_f = _val(row, "bounce_frame")
    decides = str(rule).startswith("flight:")
    where = f" at frame {_f(bounce_f)}" if bounce_f is not None else ""
    out = [f"{_mark(decides)}Flight to the bounce{where}: {_f(t, 2, ' s')}, lands "
           f"{_f(depth, 1, ' m')} from the net, apex {_f(apex, 1, ' m')}, mean ground speed "
           f"{_f(speed, 1, ' m/s')}"]
    if serve:
        out.append(f"{STEP}  a serve is never a dropshot")
    else:
        out.append(f"{STEP}  dropshot: depth {_test(depth, '<=', p['drop_depth_m'], 1, ' m')}"
                   f", speed {_test(speed, '<=', p['drop_max_speed_ms'], 1, ' m/s')}")
    out.append(f"{STEP}  slow ball (never flat): speed "
               f"{_test(speed, '<=', p['slow_max_speed_ms'], 1, ' m/s')}")
    out.append(f"{STEP}  then lob if apex {_test(apex, '>=', p['lob_apex_m'], 1, ' m')}"
               ", else slice")
    if decides:
        out.append(f"{STEP}  -> {rule}")
    return out


def _air_flight_lines(row, rule):
    p = FLIGHT_PARAMS
    t, apex, rise = _val(row, "flight_s"), _val(row, "apex_m"), _val(row, "air_rise_m")
    decides = rule == "air:lob"
    return [f"{_mark(decides)}No bounce: taken in the air at frame {_f(_val(row, 'next_contact'), 0)}"
            f" ({_val(row, 'flight_rule') or rule})",
            f"{STEP}  lob if flight {_test(t, '>=', p['slow_flight_s'], 2, ' s')}, apex "
            f"{_test(apex, '>=', p['air_lob_apex_m'], 1, ' m')}, rise "
            f"{_test(rise, '>=', p['air_lob_rise_m'], 1, ' m')}",
            f"{STEP}  otherwise the shape decides"]


def _lost_lines(row, rule):
    p = FLIGHT_PARAMS
    why = _val(row, "lost_why")
    decides = rule == "lost_going_up"
    if why is None:
        return [f"{STEP}Lob lost going up: not tested (serve, smash, already a lob, "
                "or no bounces)"]
    detail = {
        "not_rising": f"rise {_test(_val(row, 'lost_rise_px'), '>=', p['lost_rise_px'], 1, ' px/frame')}",
        "seen_again": f"unseen {_test(_val(row, 'lost_unseen_s'), '>=', p['lost_min_s'], 2, ' s')}",
        "lob": f"unseen {_test(_val(row, 'lost_unseen_s'), '>=', p['lost_min_s'], 2, ' s')}",
        "next_shot_soon": f"needs the next shot >= {p['slow_flight_s']} s later",
    }.get(why, "")
    return [f"{_mark(decides)}Lob lost going up: {LOST_WHY.get(why, why)}"
            + (f"  ({detail})" if detail else "")]


def _volley_lines(row, rule):
    p = FLIGHT_PARAMS
    why = _val(row, "volley_why")
    decides = rule == "volley"
    if why is None:
        return [f"{STEP}Volley: not tested (serve, smash, or no bounces)"]
    detail = {
        "far_from_net": f"{_test(_val(row, 'volley_net_m'), '<=', p['volley_net_m'], 1, ' m')}",
        "no_reversal": f"speed to the opponent before {_f(_val(row, 'volley_in_ms'), 1, ' m/s')}"
                       f" (< 0), after {_f(_val(row, 'volley_out_ms'), 1, ' m/s')} (> 0)",
        "volley": f"{_f(_val(row, 'volley_net_m'), 1, ' m')} from the net",
    }.get(why, "")
    return [f"{_mark(decides)}Volley: {VOLLEY_WHY.get(why, why)}"
            + (f"  ({detail})" if detail else "")]


def _overhead_lines(row):
    overhead = _val(row, "overhead")
    source = _val(row, "contact_source")
    if not overhead:
        return []
    if source in ("serve", "smash"):
        return [f"{DECIDES}Overhead: {overhead} ({CONTACT_SOURCES[source]})"]
    p = OVERHEAD_PARAMS
    return [f"{DECIDES}Overhead: {overhead} from the ball: above the head, coming down "
            f"({_test(_val(row, 'in_vy_px'), '>=', p['smash_incoming_down_px'], 1, ' px/frame')}),"
            f" driven down ({_test(_val(row, 'shape_rise'), '>=', p['smash_down_rise'])}),"
            f" low apex ({_test(_val(row, 'shape_apex_px'), '<=', p['smash_min_apex'], 1, ' px')})"]


def _stroke_line(row):
    stroke = _val(row, "stroke") or "unknown"
    source = _val(row, "stroke_source")
    if source == "impact_line":
        how = (f"impact on the flight line at x {_f(_val(row, 'impact_x_m'), 2, ' m')}, "
               f"feet at x {_f(_val(row, 'player_x_m'), 2, ' m')}")
    elif source == "ball_side":
        how = (f"ball at x {_f(_val(row, 'ball_cx'), 0, ' px')} beside the body at "
               f"{_f(_val(row, 'player_cx'), 0, ' px')}")
    elif "stroke_source" in row:
        how = "not told"
    else:
        how = "source not stored"
    return f"Stroke: {stroke}  ({how})"


def _legacy_rule(row):
    """The flight rule, from the flight columns of a row written before type_rule."""
    depth, speed = _val(row, "landing_depth_m"), _val(row, "flight_speed_ms")
    apex = _val(row, "apex_m")
    if depth is None or speed is None or apex is None:
        return None
    serve = _val(row, "overhead") == "serve"
    flight = {"depth_m": depth, "speed_ms": speed, "apex_m": apex}
    return classify_flight(flight, serve=serve, with_rule=True)[1]


def explain_shot(row, fps=30.0):
    """Lines of text: why this shot (a shots.csv row, as a dict) got its type."""
    row = dict(row)
    frame = int(_val(row, "frame") or 0)
    pid = _val(row, "player_id")
    side = _val(row, "side") or ("near" if (_val(row, "player_y_m") or 0) > NET else "far")
    shot_type = _val(row, "shot_type") or "unknown"
    overhead = _val(row, "overhead")
    rule = _val(row, "type_rule")
    legacy = rule is None
    if legacy:
        rule = _legacy_rule(row) or ""
    lines = [f"Shot at frame {frame} ({frame / fps:.2f} s)  P{pid} {side}, "
             f"{_val(row, 'hand') or ''}-handed",
             f"Type: {shot_type.upper()}" + (f"  overhead: {overhead}" if overhead else "")
             + (f"   decided by: {rule}" if rule else ""),
             _stroke_line(row)]
    if _val(row, "contact_source"):
        lines.append(f"Contact: {CONTACT_SOURCES.get(_val(row, 'contact_source'))}"
                     + (f"; next shot at frame {_f(_val(row, 'next_contact'), 0)}"
                        if _val(row, "next_contact") is not None else ""))
    lines += _recheck_lines(row)
    lines.append("")
    if rule == "inferred":
        guess, guess_rule = _val(row, "guess_type"), _val(row, "guess_rule")
        lines += [f"{DECIDES}The contact was inferred: no contact of this player was seen",
                  f"{STEP}  between two shots of the opponent, so one was added halfway;",
                  f"{STEP}  stroke and type are left unknown. Measured from that guessed frame,",
                  f"{STEP}  the rules would give: {(guess or 'n/a').upper()}"
                  + (f" ({guess_rule})" if guess_rule else ""), ""]
        rule = guess_rule or ""
    lines += _overhead_lines(row)
    if not legacy:
        lines += _shape_lines(row, side, rule)
    kind = _val(row, "flight_kind")
    if kind == "air":
        lines += _air_flight_lines(row, rule)
    elif kind == "bounce" or (legacy and _val(row, "landing_depth_m") is not None):
        lines += _bounce_flight_lines(row, rule, overhead == "serve")
    elif not legacy:
        lines.append(f"{STEP}No flight measured (no bounce found before the next shot)")
    if not legacy:
        lines += _lost_lines(row, rule)
        lines += _volley_lines(row, rule)
    else:
        lines += ["", "(old results: only the flight is stored;",
                  " run the analysis again to see every step)"]
    return lines


def _recheck_lines(row):
    """For a run's row given its values by --enrich: does the analysis done again agree?"""
    check = _val(row, "recheck")
    if check is None:
        return []
    if check == "not_found":
        return ["", "Note: the analysis done again on this run's track found no such shot;",
                " only the stored flight is explained below."]
    if check == "different":
        return ["", f"Note: done again on this run's track, the analysis gives "
                f"{(_val(row, 'recheck_type') or 'unknown').upper()} at frame "
                f"{_f(_val(row, 'recheck_frame'), 0)}: the steps below are that analysis'."]
    return []


# ── a run's results given the values of the analysis done again ────────────────

RECHECK_TOLERANCE = 6      # frames between a run's shot and the same shot done again
# The columns analyze_shots writes to say why (see its rows), and those --enrich adds.
EXPLAIN_COLUMNS = [
    "type_rule", "flight_rule", "guess_type", "guess_rule", "contact_source",
    "stroke_source", "next_contact",
    "shape_type", "shape_diefrac", "shape_pace", "shape_reach", "shape_bb", "shape_peak_m",
    "shape_tail_m", "shape_rise", "shape_apex_px", "in_vy_px",
    "flight_kind", "bounce_frame", "bounce_x_m", "bounce_y_m", "air_rise_m",
    "lost_why", "lost_rise_px", "lost_high", "lost_unseen_s",
    "volley_why", "volley_net_m", "volley_bounced", "volley_in_ms", "volley_out_ms",
]
RECHECK_COLUMNS = ["recheck", "recheck_type", "recheck_frame"]


def _label(row):
    overhead = _val(row, "overhead")
    return overhead if overhead in ("serve", "smash") else (_val(row, "shot_type") or "unknown")


def enrich_shots(run, again, tolerance=RECHECK_TOLERANCE):
    """The run's shots with the columns only `again` has (the analysis done again).

    Each shot of the run takes the values of the nearest shot of `again` by the same
    player within `tolerance` frames. Its own decisions (type, side, overhead, ...)
    are kept. recheck: "same" (same label), "different" (recheck_type and
    recheck_frame say what the analysis done again found) or "not_found".
    """
    run = run.drop(columns=[*EXPLAIN_COLUMNS, *RECHECK_COLUMNS], errors="ignore")
    extra = [c for c in EXPLAIN_COLUMNS if c in again.columns]
    rows, used = [], set()
    for r in run.to_dict("records"):
        cand = again[(again["player_id"] == r["player_id"])
                     & ((again["frame"] - r["frame"]).abs() <= tolerance)]
        cand = cand[~cand.index.isin(used)]
        out = dict(r)
        if cand.empty:
            out.update({c: None for c in extra})
            out.update(recheck="not_found", recheck_type=None, recheck_frame=None)
        else:
            i = (cand["frame"] - r["frame"]).abs().idxmin()
            used.add(i)
            a = again.loc[i].to_dict()
            out.update({c: a[c] for c in extra})
            same = _label(a) == _label(r)
            out.update(recheck="same" if same else "different", recheck_type=_label(a),
                       recheck_frame=a["frame"])
        rows.append(out)
    return pd.DataFrame(rows, columns=[*run.columns, *extra, *RECHECK_COLUMNS])


def recompute_shots(paths, video, fps=30.0):
    """The shots analysed again on a run's ball track, players and bounces."""
    from analysis.shot_analysis import (
        analyze_shots,
        clip_serves,
        load_ball_track,
        load_player_boxes,
        load_real_detections,
    )
    from utils.court_converter import CourtConverter
    from utils.paths import clip_hands

    boxes = load_player_boxes(paths["players_csv"])
    conv = CourtConverter(paths["court_csv"])
    hands = dict(zip((1, 2), clip_hands(video)))
    events = pd.read_csv(paths["events_csv"])
    return analyze_shots(load_ball_track(paths["ball_csv"]), boxes, conv, fps, hands,
                         events=events, real_ball=load_real_detections(paths["ball_csv"]),
                         serves=clip_serves(paths["ball_csv"], boxes, conv, fps))


# ── bounces ────────────────────────────────────────────────────────────────────

def explain_bounce(row, fps=30.0):
    """Lines of text: the corner of the ball's path read as this bounce (bounces.csv row)."""
    row = dict(row)
    p = BOUNCE_PARAMS
    frame = _val(row, "frame") or 0.0
    up, side = _val(row, "jump_up_ms"), _val(row, "jump_side_ms")
    gap = _val(row, "fit_gap_px")
    x, y = _val(row, "x_m"), _val(row, "y_m")
    reliable = _val(row, "reliable")
    limit = None if up is None else p["max_side_ratio"] * up
    return [f"Bounce at frame {_f(frame)} ({float(frame) / fps:.2f} s)  {_val(row, 'side')} side",
            f"Landing: x {_f(x, 2, ' m')}, y {_f(y, 2, ' m')} "
            f"({_f(None if y is None else abs(y - NET), 1, ' m')} from the net), "
            f"{'in' if _val(row, 'in_court') else 'out of'} the court",
            "",
            f"{STEP}Corner of two parabolas, velocity jump in m/s at the landing point:",
            f"{STEP}  pushed up the picture: {_test(up, '>=', p['min_bounce_up_ms'], 1, ' m/s')}",
            f"{STEP}  sideways: |{_f(side, 1)}| <= {p['max_side_ratio']} x up = "
            f"{_f(limit, 1, ' m/s')}: "
            f"{'yes' if side is not None and limit is not None and abs(side) <= limit else 'no'}",
            f"{STEP}  on the court, {p['court_margin_m']} m margin",
            f"{STEP}  parabolas meet within {_f(gap, 1, ' px')}: reliable landing point "
            f"if <= {p['reliable_gap_px']} px: {'yes' if reliable else 'no'}",
            f"{STEP}  then the rally order (hit, bounce on the other side, hit) "
            "kept it as a bounce:",
            f"{STEP}  before the ball reaches the other side the player here must hit it "
            f"(a corner or a contact of theirs {p['reply_from_s']}-{p['reply_s']} s after, "
            "or the ball unseen there)"]


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Why a shot got its type")
    parser.add_argument("--video", required=True)
    parser.add_argument("--realtime", action="store_true", help="the real-time results")
    parser.add_argument("--frame", type=float, default=None, help="the shot nearest this frame")
    parser.add_argument("--all", action="store_true", help="every shot")
    parser.add_argument("--bounces", action="store_true", help="the bounces instead")
    parser.add_argument("--enrich", action="store_true",
                        help="give the run's shots.csv the values of the analysis done "
                             "again on its own track (keeps the run's decisions)")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    paths = clip_paths(args.video, os.path.join(OUTPUT_ROOT, "realtime") if args.realtime
                       else OUTPUT_ROOT)
    if args.enrich:
        run = pd.read_csv(paths["shots_csv"])
        if "type_rule" in run.columns and "recheck" not in run.columns:
            print(f"{paths['shots_csv']}: the run already says why; left as it is.")
            return
        enriched = enrich_shots(run, recompute_shots(paths, args.video, args.fps))
        enriched.to_csv(paths["shots_csv"], index=False)
        counts = enriched["recheck"].value_counts().to_dict()
        print(f"Saved: {paths['shots_csv']}  ({len(enriched)} shots: "
              + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + ")")
        return
    path = paths["bounces_csv"] if args.bounces else paths["shots_csv"]
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}")
    rows = pd.read_csv(path)
    if args.frame is not None:
        rows = rows.iloc[[int((rows["frame"] - args.frame).abs().idxmin())]]
    elif not args.all:
        raise SystemExit("Pass --frame N or --all")
    explain = explain_bounce if args.bounces else explain_shot
    for r in rows.to_dict("records"):
        print("\n".join(explain(r, args.fps)))
        print("-" * 72)


if __name__ == "__main__":
    main()
