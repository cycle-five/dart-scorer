"""Statistics over the dart record: rows in, one JSON-ready dict out.

Pure: no HTTP, no OpenCV. Every number uses a dart's ``segment`` (the current
truth) and ignores deleted darts, except the scorer-accuracy block, which is
about the model.
"""

import re
import time
from collections import Counter
from datetime import date, datetime, timedelta

from .record import NotFound, flag_for, segment_name, segment_score

MAX_POSITIONS = 3000
MIN_DARTS_FOR_BEST_SESSION = 30
FULL_ROUND = 3

_RINGS = ("single", "double", "triple", "outer_bull", "bull", "miss")
_FLAGS = ("none", "?", "~", "!geo")


class ScopeError(ValueError):
    """The scope text is not one we understand; str(e) is shown to the owner."""


def parse_scope(text: str) -> dict:
    if text == "all":
        return {"kind": "all"}
    m = re.fullmatch(r"session:([0-9]+)", text)
    if m and int(m.group(1)) > 0:
        return {"kind": "session", "id": int(m.group(1))}
    m = re.fullmatch(r"day:(\d{4}-\d{2}-\d{2})", text)
    if m:
        try:
            date.fromisoformat(m.group(1))
        except ValueError:
            pass
        else:
            return {"kind": "day", "day": m.group(1)}
    raise ScopeError(
        f"unknown scope '{text}' (use all, session:<id> or day:YYYY-MM-DD)"
    )


def _local_midnight(d: date) -> float:
    return time.mktime(datetime(d.year, d.month, d.day).timetuple())


def scope_filter(scope: dict) -> dict:
    """Keyword arguments for ``Record.dart_rows``."""
    if scope["kind"] == "session":
        return {"session_id": scope["id"]}
    if scope["kind"] == "day":
        d = date.fromisoformat(scope["day"])
        return {"start": _local_midnight(d), "end": _local_midnight(d + timedelta(days=1))}
    return {}


def ring_of(segment: str) -> str:
    if segment == "MISS":
        return "miss"
    if segment == "S_BULL":
        return "outer_bull"
    if segment == "D_BULL":
        return "bull"
    return {"S": "single", "D": "double", "T": "triple"}[segment[0]]


def number_of(segment: str) -> int | None:
    if segment == "MISS":
        return None
    if segment.endswith("BULL"):
        return 25
    return int(segment[1:])


def _average(points: int, darts: int) -> float | None:
    return round(points / darts * 3, 1) if darts else None


def _is_live(r: dict) -> bool:
    return r["status"] != "deleted"


def _volume(live: list[dict]) -> dict:
    rounds = {r["round_id"] for r in live}
    spans: dict[int, list[float]] = {}
    for r in live:
        spans.setdefault(r["session_id"], []).append(r["created_at"])
    seconds = sum(max(ts) - min(ts) for ts in spans.values())
    return {"darts": len(live), "rounds": len(rounds), "sessions": len(spans),
            "seconds": float(seconds)}


def _group_rounds(live: list[dict]) -> list[list[dict]]:
    """Live darts grouped by round, in row (chronological) order."""
    groups: dict[int, list[dict]] = {}
    for r in live:
        groups.setdefault(r["round_id"], []).append(r)
    return list(groups.values())


def _round_info(group: list[dict]) -> dict:
    first = group[0]
    return {"total": sum(segment_score(r["segment"]) for r in group),
            "segments": [r["segment"] for r in group],
            "round_id": first["round_id"], "round_number": first["round_number"],
            "session_id": first["session_id"], "started_at": first["round_started_at"]}


def _best_round(full: list[dict]) -> dict | None:
    best = None
    for info in full:
        if best is None or info["total"] > best["total"]:
            best = info
    return best


def _bands(full: list[dict]) -> dict:
    bands = {"180": 0, "140": 0, "100": 0, "60": 0, "under_60": 0}
    for info in full:
        t = info["total"]
        if t == 180:
            bands["180"] += 1
        elif t >= 140:
            bands["140"] += 1
        elif t >= 100:
            bands["100"] += 1
        elif t >= 60:
            bands["60"] += 1
        else:
            bands["under_60"] += 1
    return bands


def _round_streak(full: list[dict], threshold: int) -> dict:
    best = current = 0
    for info in full:
        current = current + 1 if info["total"] >= threshold else 0
        best = max(best, current)
    return {"best": best, "current": current}


def _same_number_streak(live: list[dict]) -> dict:
    best, best_number = 0, None
    current, current_number = 0, None
    for r in live:
        n = number_of(r["segment"])
        if n is not None and n == current_number:
            current += 1
        else:
            current, current_number = (1, n) if n is not None else (0, None)
        if current > best:
            best, best_number = current, current_number
    return {"best": best, "best_number": best_number,
            "current": current, "current_number": current_number}


def _top_segments(live: list[dict]) -> list[dict]:
    counts = Counter(r["segment"] for r in live)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return [{"segment": s, "name": segment_name(s), "count": c} for s, c in ordered]


def _positions(live: list[dict]) -> list[list]:
    pts = [[round(r["board_x_mm"], 1), round(r["board_y_mm"], 1), r["segment"]]
           for r in live if r["board_x_mm"] is not None and r["board_y_mm"] is not None]
    return pts[-MAX_POSITIONS:] if MAX_POSITIONS > 0 else []


def _accuracy(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["model_segment"] is not None]
    reviewed = [r for r in scored if r["status"] in ("confirmed", "corrected")]
    by_flag = {f: {"reviewed": 0, "confirmed": 0} for f in _FLAGS}
    by_model: dict[tuple[str, str], dict] = {}
    corrections: Counter = Counter()
    for r in reviewed:
        ok = r["status"] == "confirmed"
        flag = flag_for(r["geo_agrees"], r["geo_confidence"]) or "none"
        by_flag[flag]["reviewed"] += 1
        by_flag[flag]["confirmed"] += ok
        m = by_model.setdefault((r["model"], r["model_kind"]),
                                {"model": r["model"], "model_kind": r["model_kind"],
                                 "reviewed": 0, "confirmed": 0})
        m["reviewed"] += 1
        m["confirmed"] += ok
        if r["status"] == "corrected" and r["model_segment"] != r["segment"]:
            corrections[(r["model_segment"], r["segment"])] += 1
    top = sorted(corrections.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return {
        "scored": len(scored),
        "reviewed": len(reviewed),
        "confirmed": sum(r["status"] == "confirmed" for r in reviewed),
        "corrected": sum(r["status"] == "corrected" for r in reviewed),
        "deleted": sum(r["status"] == "deleted" for r in scored),
        "added": sum(r["status"] == "added" for r in rows),
        "by_flag": by_flag,
        "by_model": [by_model[k] for k in sorted(by_model)],
        "top_corrections": [{"from": f, "to": t, "count": c} for (f, t), c in top],
    }


def _sessions(live: list[dict]) -> list[dict]:
    by_session: dict[int, list[dict]] = {}
    for r in live:
        by_session.setdefault(r["session_id"], []).append(r)
    out = []
    for sid in sorted(by_session):
        darts = by_session[sid]
        n = len(darts)
        out.append({
            "id": sid,
            "started_at": darts[0]["session_started_at"],
            "darts": n,
            "three_dart_average": _average(sum(segment_score(d["segment"]) for d in darts), n),
            "triple_share": round(sum(ring_of(d["segment"]) == "triple" for d in darts) / n, 3),
            "miss_share": round(sum(d["segment"] == "MISS" for d in darts) / n, 3),
        })
    return out


def _best_session(sessions: list[dict]) -> dict | None:
    best = None
    for s in sessions:
        if s["darts"] < MIN_DARTS_FOR_BEST_SESSION:
            continue
        if best is None or s["three_dart_average"] > best["average"]:
            best = {"session_id": s["id"], "started_at": s["started_at"],
                    "average": s["three_dart_average"], "darts": s["darts"]}
    return best


def summarize(rows: list[dict], scope: dict) -> dict:
    live = [r for r in rows if _is_live(r)]
    groups = _group_rounds(live)
    full = [_round_info(g) for g in groups if len(g) == FULL_ROUND]
    overfull = [{"round_id": g[0]["round_id"], "round_number": g[0]["round_number"],
                 "session_id": g[0]["session_id"], "darts": len(g)}
                for g in groups if len(g) > FULL_ROUND]
    points = sum(segment_score(r["segment"]) for r in live)
    best_round = _best_round(full)
    ring_counts = Counter(ring_of(r["segment"]) for r in live)
    numbers = {str(n): 0 for n in range(1, 21)}
    for r in live:
        n = number_of(r["segment"])
        if n is not None and n != 25:
            numbers[str(n)] += 1
    sessions = _sessions(live)
    return {
        "scope": scope,
        "volume": _volume(live),
        "scoring": {
            "points": points,
            "three_dart_average": _average(points, len(live)),
            "best_round": best_round,
            "bands": _bands(full),
        },
        "rings": {k: ring_counts.get(k, 0) for k in _RINGS},
        "numbers": numbers,
        "top_segments": _top_segments(live),
        "streaks": {
            "rounds_60": _round_streak(full, 60),
            "rounds_100": _round_streak(full, 100),
            "same_number": _same_number_streak(live),
        },
        "caveats": {
            "unreviewed_flagged": sum(
                r["status"] == "unreviewed"
                and flag_for(r["geo_agrees"], r["geo_confidence"]) is not None
                for r in live),
            "overfull_rounds": overfull,
        },
        "positions": _positions(live),
        "accuracy": _accuracy(rows),
        "sessions": sessions,
        "bests": {"round": best_round, "session_average": _best_session(sessions)},
    }


def compute(record, scope_text: str) -> dict:
    scope = parse_scope(scope_text)
    if scope["kind"] == "session" and not record.session_exists(scope["id"]):
        raise NotFound(f"No session {scope['id']}")
    return summarize(record.dart_rows(**scope_filter(scope)), scope)
