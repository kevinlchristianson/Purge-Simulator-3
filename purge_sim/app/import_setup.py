"""
Import setup: the step between picking KMZ / KML files and having a scenario.

The files are read once (stage()), then the setup page shows on a map what is in
them: every line, how the lines join into one route, where the gaps were bridged,
which lines were left out, and every named pin. The engineer picks which lines make
the route, the pig launch, the pig stop and the hydraulic endpoint (a pin, a route
end, or a point clicked on the map), and plan() answers each change with the
resulting route: direction, mileposts, purge length, the stretch behind the launch
and past the stop. create (importers.scenario_from_setup) builds the scenario from
the same plan, so what the page shows is what the scenario gets.

Mileposts in a plan run from the end of the route behind the launch (MP 0) toward
the pig stop, as every scenario's do. "Drawn" mileposts below are along the joined
route as it comes out of join_lines (the longest line's drawn direction).
"""

from __future__ import annotations

import math
import os
import secrets
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import profile_parser as pp
from ..engine.physics import haversine_miles

# Staged file sets kept in memory (one per open setup page; old ones are dropped).
_MAX_STAGED = 6
# A named pin this close to a route end stands for that end ("Reynolds Station").
END_PIN_MI = 0.25
# Line vertices sent to the page, per line and for the joined route.
_MAX_LINE_PTS = 1500
_MAX_ROUTE_PTS = 3000


class SetupError(ValueError):
    """Shown to the user as-is."""


class Staged:
    def __init__(self, files: List[str], lines: List[dict], pins: List[dict]):
        self.files, self.lines, self.pins = files, lines, pins
        self.created = time.time()


_store: Dict[str, Staged] = {}
_lock = threading.Lock()


def stage(paths: Sequence[str], names: Optional[Sequence[str]] = None) -> Tuple[str, Staged]:
    """Read every line and named pin of the KMZ / KML files. names: the files' own names
    (the paths may be temp copies). Returns (token, staged)."""
    names = list(names or [os.path.basename(p) for p in paths])
    lines, pins = [], []
    for path, name in zip(paths, names):
        if os.path.splitext(name)[1].lower() not in (".kmz", ".kml"):
            raise SetupError(f"{name} isn't a KMZ or KML file; the import setup page reads KMZ / KML only")
        try:
            root = pp._read_kml_root(path)
        except Exception as e:   # a broken zip or XML: say which file
            raise SetupError(f"Couldn't read {name}: {e}") from e
        lines += [dict(l, file=name) for l in pp._extract_lines(root)]
        pins += [dict(p, file=name) for p in pp._extract_pins(root)]
    if not lines:
        raise SetupError("No pipeline line found in " + ", ".join(names))
    st = Staged(names, lines, pins)
    token = secrets.token_urlsafe(12)
    with _lock:
        _store[token] = st
        for old in sorted(_store, key=lambda k: _store[k].created)[:-_MAX_STAGED]:
            _store.pop(old, None)
    return token, st


def get(token: str) -> Staged:
    with _lock:
        st = _store.get(token or "")
    if st is None:
        raise SetupError("This import setup has expired; pick the files again")
    return st


def discard(token: str) -> None:
    with _lock:
        _store.pop(token or "", None)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _cum_mi(pts) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum([haversine_miles(a[0], a[1], b[0], b[1])
                                             for a, b in zip(pts, pts[1:])])])


def _thin_idx(n: int, k: int) -> List[int]:
    if n <= k:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))


def _latlon(pts, k: int) -> List[list]:
    return [[round(pts[i][0], 6), round(pts[i][1], 6)] for i in _thin_idx(len(pts), k)]


_COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


def _bearing_word(a, b) -> str:
    """Compass direction from point a to point b (lat, lon)."""
    kx = math.cos(math.radians((a[0] + b[0]) / 2))
    dx, dy = (b[1] - a[1]) * kx, b[0] - a[0]
    if dx == 0 and dy == 0:
        return ""
    ang = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    return _COMPASS[int((ang + 22.5) // 45) % 8]


_OPPOSITE = {w: _COMPASS[(i + 4) % 8] for i, w in enumerate(_COMPASS)}


def _snap(lat: float, lon: float, lats, lons, mps) -> Tuple[float, float]:
    """(drawn milepost, offset ft) of the nearest point on the route."""
    lat0 = math.radians(float(np.mean(lats)))
    kx, ky = 69.172 * math.cos(lat0), 69.0
    x, y = np.asarray(lons) * kx, np.asarray(lats) * ky
    px, py = lon * kx, lat * ky
    dx, dy = np.diff(x), np.diff(y)
    L2 = dx * dx + dy * dy
    t = np.where(L2 > 0, ((px - x[:-1]) * dx + (py - y[:-1]) * dy) / np.where(L2 > 0, L2, 1), 0)
    t = np.clip(t, 0, 1)
    d = np.hypot(x[:-1] + t * dx - px, y[:-1] + t * dy - py)
    k = int(np.argmin(d))
    return float(mps[k] + t[k] * (mps[k + 1] - mps[k])), float(d[k]) * 5280.0


def _point_at(mp: float, lats, lons, mps) -> List[float]:
    return [round(float(np.interp(mp, mps, lats)), 6), round(float(np.interp(mp, mps, lons)), 6)]


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------

def _default_refs(pins_on: List[dict], total: float) -> Tuple[dict, dict, List[str]]:
    """Launch and stop from the pins' names, as the plain import does: Start / Launch(er) and
    End / Stop / Receiver. Without a stop pin, the stop is the route end farther from the
    launch, named after a pin there if there is one. Returns (launch ref, stop ref, notes)."""
    notes = []
    start = next((p for p in pins_on if pp._START_RE.match(p["name"])), None)
    end = next((p for p in pins_on if pp._END_RE.match(p["name"])), None)
    if start and end and start is not end:
        notes.append(f"Pig launch and stop taken from the pins named {start['name']} and {end['name']}.")
        return {"pin": start["i"]}, {"pin": end["i"]}, notes
    if start:
        far = "b" if start["mp"] < total / 2 else "a"
        x = total if far == "b" else 0.0
        near = [p for p in pins_on if p is not start and abs(p["mp"] - x) <= END_PIN_MI]
        if near:
            notes.append(f"Pig launch at the pin named {start['name']}. No pin is named End or Stop, so the pig "
                         f"stop is {near[0]['name']}, the pin at the far end of the route.")
            return {"pin": start["i"]}, {"pin": near[0]["i"]}, notes
        notes.append(f"Pig launch at the pin named {start['name']}. No pin is named End or Stop, so the pig "
                     "stop is the far end of the route.")
        return {"pin": start["i"]}, {"end": far}, notes
    if end:
        far = "b" if end["mp"] < total / 2 else "a"
        notes.append(f"Pig stop at the pin named {end['name']}. No pin is named Start or Launch, so the launch "
                     "is the far end of the route.")
        return {"end": far}, {"pin": end["i"]}, notes
    notes.append("No pin is named Start / Launch or End / Stop, so the purge runs the whole route as the file "
                 "draws it. Pick the launch and stop.")
    return {"end": "a"}, {"end": "b"}, notes


def _clean_ref(ref) -> Optional[dict]:
    if not isinstance(ref, dict):
        return None
    if "pin" in ref:
        try:
            return {"pin": int(ref["pin"])}
        except (TypeError, ValueError):
            return None
    if ref.get("end") in ("a", "b"):
        return {"end": ref["end"]}
    try:
        lat, lon = float(ref["lat"]), float(ref["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return {"lat": lat, "lon": lon}


def plan(st: Staged, choices: Optional[dict] = None) -> dict:
    return _plan(st, choices)[0]


def _plan(st: Staged, choices: Optional[dict] = None) -> Tuple[dict, list]:
    """Everything the setup page draws for these choices, and the route it would import.
    choices: {lines: [line index, ...] or None (the automatic join),
              launch / stop / endpoint: {pin: i} | {end: 'a'|'b'} | {lat, lon}; endpoint None =
              the pig stop, skip_pins: [pin index, ...] not imported}.
    Returns (the page's view, the joined route's points in scenario order)."""
    choices = dict(choices or {})
    errors: List[str] = []
    n = len(st.lines)
    auto = pp.join_lines_detail(st.lines)
    want = choices.get("lines")
    if want is None:   # every line; any that doesn't meet the route is shown as not joined
        include = list(range(n))
    else:
        include = sorted({int(i) for i in want if 0 <= int(i) < n})
    if not include:
        raise SetupError("Pick at least one line for the route")
    sub = [st.lines[i] for i in include]
    det = auto if want is None else pp.join_lines_detail(sub)
    idx = (lambda k: k) if want is None else (lambda k: include[k])
    order = [{"line": idx(o["line"]), "flipped": o["flipped"]} for o in det["order"]]
    left = [idx(k) for k in det["left"]]
    pts = det["pts"]
    lats = np.array([q[0] for q in pts], dtype=float)
    lons = np.array([q[1] for q in pts], dtype=float)
    mps = _cum_mi(pts)
    total = float(mps[-1])

    # pins on the drawn route
    pins = []
    skip = {int(i) for i in (choices.get("skip_pins") or [])}
    for i, p in enumerate(st.pins):
        mp, off = _snap(p["lat"], p["lon"], lats, lons, mps)
        pins.append({"i": i, "name": p["name"], "file": p["file"], "lat": p["lat"], "lon": p["lon"],
                     "mp": mp, "offset_ft": round(off), "on_route": off <= pp.PIN_MAX_OFFSET_FT,
                     "skip": i in skip})
    pins_on = sorted([p for p in pins if p["on_route"]], key=lambda p: p["mp"])

    # the route's ends, named by compass and by a pin sitting on them
    a_pt, b_pt = pts[0], pts[-1]
    wa = _bearing_word(b_pt, a_pt) or "start"
    ends = {}
    for key, x, word in (("a", 0.0, wa), ("b", total, _OPPOSITE.get(wa, "end"))):
        near = [p for p in pins_on if abs(p["mp"] - x) <= END_PIN_MI]
        label = f"{word.capitalize()} end" + (f", at {near[0]['name']}" if near else "")
        ends[key] = {"label": label, "lat": round(pts[0 if key == 'a' else -1][0], 6),
                     "lon": round(pts[0 if key == 'a' else -1][1], 6)}

    d_launch, d_stop, default_notes = _default_refs(pins_on, total)
    refs = {"launch": _clean_ref(choices.get("launch")) or d_launch,
            "stop": _clean_ref(choices.get("stop")) or d_stop,
            "endpoint": _clean_ref(choices.get("endpoint"))}
    if "launch" in choices or "stop" in choices:
        default_notes = []

    def resolve(ref) -> Tuple[Optional[float], str]:
        if ref is None:
            return None, ""
        if "pin" in ref:
            p = next((q for q in pins if q["i"] == ref["pin"]), None)
            if p is None:
                return None, "an unknown pin"
            if not p["on_route"]:
                errors.append(f"{p['name']} is {p['offset_ft'] / 5280:.1f} mi off the route")
                return None, p["name"]
            return p["mp"], p["name"]
        if "end" in ref:
            return (0.0 if ref["end"] == "a" else total), ends[ref["end"]]["label"]
        mp, off = _snap(ref["lat"], ref["lon"], lats, lons, mps)
        if off > pp.PIN_MAX_OFFSET_FT:
            errors.append(f"The point picked on the map is {off / 5280:.1f} mi off the route")
        return mp, "the point picked on the map"

    launch, launch_name = resolve(refs["launch"])
    stop, stop_name = resolve(refs["stop"])
    exit_, exit_name = resolve(refs["endpoint"])
    reverse = False
    out_pins = []
    summary = {}
    if launch is not None and stop is not None:
        if abs(stop - launch) < 0.05:
            errors.append("The pig launch and pig stop are at the same place")
        reverse = launch > stop

        def m(x):   # drawn milepost -> scenario milepost (MP 0 behind the launch)
            return total - x if reverse else x

        L, S = m(launch), m(stop)
        E = m(exit_) if exit_ is not None else None
        if E is not None and E < S - 0.01:
            errors.append(f"The hydraulic endpoint ({exit_name}) is before the pig stop; it has to be at the "
                          "stop or further down the line")
        if E is not None and E <= S + 0.01:
            E = None
        # a point clicked on the map is named by its milepost
        if "lat" in refs["launch"]:
            launch_name = f"MP {L:.2f} (picked on the map)"
        if "lat" in refs["stop"]:
            stop_name = f"MP {S:.2f} (picked on the map)"
        if E is not None and "lat" in refs["endpoint"]:
            exit_name = f"MP {E:.2f} (picked on the map)"
        lp = _point_at(launch, lats, lons, mps)
        sp = _point_at(stop, lats, lons, mps)
        word = _bearing_word(lp, sp)
        summary = {
            "launch_mp": round(L, 3), "stop_mp": round(S, 3),
            "endpoint_mp": round(E, 3) if E is not None else None,
            "purge_mi": round(S - L, 2), "behind_launch_mi": round(L, 2), "past_stop_mi": round(total - S, 2),
            "route_mi": round(total, 2), "launch_name": launch_name, "stop_name": stop_name,
            "endpoint_name": exit_name if E is not None else "", "reversed": reverse,
            "direction": f"{_OPPOSITE.get(word, '')} to {word}" if word else "",
            "launch_pt": lp, "stop_pt": sp,
            "endpoint_pt": _point_at(exit_, lats, lons, mps) if E is not None else None,
        }
        for p in pins:
            out_pins.append({**p, "mp": round(m(p["mp"]), 3) if p["on_route"] else None})
        r_pts = pts[::-1] if reverse else pts
        r_mps = total - mps[::-1] if reverse else mps
    else:
        out_pins = [{**p, "mp": round(p["mp"], 3) if p["on_route"] else None} for p in pins]
        r_pts, r_mps = pts, mps
    ri = _thin_idx(len(r_pts), _MAX_ROUTE_PTS)

    notes = list(det["notes"])
    if len(include) < n:
        notes.insert(0, f"Lines left out by hand: {n - len(include)} of {n}.")
    notes += default_notes
    far = [p for p in pins if not p["on_route"]]
    if far:
        notes.append("Pins too far from the route to use: " + ", ".join(
            f"{p['name']} ({p['offset_ft'] / 5280:.1f} mi off)" for p in far) + ".")
    elev = np.array([np.nan if q[2] is None else q[2] for q in pts], dtype=float)
    has_elev = pp.elevation_status(elev) != "none"

    view = {
        "files": st.files,
        "lines": [{"i": i, "name": l["name"] or f"Line {i + 1}", "file": l["file"],
                   "length_mi": round(auto["lengths_mi"][i] if auto["lengths_mi"] else 0.0, 2),
                   "included": i in include, "in_route": any(o["line"] == i for o in order),
                   "latlon": _latlon(l["pts"], _MAX_LINE_PTS)}
                  for i, l in enumerate(st.lines)],
        "order": order, "left_out": left,
        "joins": [{"line": idx(j["line"]), "gap_ft": j["gap_ft"], "lat": j["lat"], "lon": j["lon"]}
                  for j in det["joins"]],
        "route": {"latlon": [[round(r_pts[i][0], 6), round(r_pts[i][1], 6)] for i in ri],
                  "mp": [round(float(r_mps[i]), 3) for i in ri]},
        "ends": ends, "pins": out_pins, "choices": refs, "summary": summary,
        "has_elevation": bool(has_elev), "errors": errors, "notes": notes,
    }
    return view, list(r_pts)


def route_profile(st: Staged, choices: Optional[dict] = None) -> Tuple["pp.ProfileData", dict]:
    """The ProfileData the plan describes (oriented launch -> stop, pins placed, launch and
    stop set), plus the plan. Raises SetupError if the plan has errors."""
    pl, pts = _plan(st, choices)
    if pl["errors"]:
        raise SetupError("; ".join(pl["errors"]))
    sm = pl["summary"]
    prof = pp._build_profile_from_lat_lon_elev(pts, elev_in_meters=True)
    prof.source = "KMZ:" + ", ".join(st.files)
    prof.pins = [{"name": p["name"], "mp": p["mp"], "offset_ft": p["offset_ft"]}
                 for p in sorted(pl["pins"], key=lambda p: p["mp"] if p["mp"] is not None else 0)
                 if p["on_route"] and not p["skip"]]
    prof.launch_mp, prof.stop_mp = sm["launch_mp"], sm["stop_mp"]
    notes = [f"Set up on the import setup page from {', '.join(st.files)}."] + \
        [x for x in pl["notes"] if not x.startswith(("No pin is named", "Pig launch"))]
    msg = (f"Pig launch at {sm['launch_name']} (MP {sm['launch_mp']:.2f}), pig stop at {sm['stop_name']} "
           f"(MP {sm['stop_mp']:.2f}): a {sm['purge_mi']:.2f} mi purge, {sm['direction']}.")
    if sm["reversed"]:
        msg += " The route was reversed from the file's drawn direction so mileposts run toward the stop."
    if sm["behind_launch_mi"] > 0.05:
        msg += f" The route starts {sm['behind_launch_mi']:.2f} mi behind the launch."
    if sm["endpoint_mp"] is not None:
        msg += f" Hydraulic endpoint at {sm['endpoint_name']} (MP {sm['endpoint_mp']:.2f})."
    elif sm["past_stop_mi"] > 0.05:
        msg += f" The route goes on {sm['past_stop_mi']:.2f} mi past the stop (no hydraulic endpoint set there)."
    notes.append(msg)
    prof.notes = notes
    return prof, pl
