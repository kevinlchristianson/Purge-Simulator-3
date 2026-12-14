"""
Pipeline profile parsers for non-ILI data sources.

Supports four input paths:
  1. KMZ / KML (Google Earth format), with or without altitudes
  2. KMZ → GPSVisualizer TXT export (tab-delimited with lat/lon/altitude columns)
  3. Client Excel / CSV with lat/lon/elevation or milepost/elevation
  4. Simple milepost+elevation text file

All parsers return a ProfileData with:
  - mileposts (miles, relative to start)
  - elevations (feet)
  - lat/lon arrays (if available)
  - elevation_status: 'full', 'partial' or 'none'

A file without elevations (most pipeline KMZs are 2D) is NOT given a flat 0 ft
profile: its missing elevations are NaN and elevation_status says so, so the
caller can look them up (purge_sim/data/elevation.py) or refuse the import.

Ported and cleaned from Purge_Modeling_Program_v29.py.
"""

from __future__ import annotations

import math
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import pandas as pd

try:
    from lxml import etree as ET
    _LXML_AVAILABLE = True
except ImportError:
    import xml.etree.ElementTree as ET
    _LXML_AVAILABLE = False

from ..engine.physics import haversine_miles
from ..engine.constants import COL_LAT, COL_LON, COL_ELEV, COL_MP


@dataclass
class ProfileData:
    """Parsed elevation profile — all units converted to miles and feet."""
    mileposts: np.ndarray       # relative to start, in miles
    elevations_ft: np.ndarray
    lat: Optional[np.ndarray] = None
    lon: Optional[np.ndarray] = None
    source: str = ""
    elevation_status: str = "full"   # 'full' | 'partial' (some NaN) | 'none' (all NaN)
    # KMZ/KML only. pins: named Point placemarks near the route, [{name, mp, offset_ft}] on
    # this profile's mileposts. parts: each line in the file (when it has more than one),
    # [{name, lat, lon, mileposts, elevations_ft, length_mi}],
    # so a caller can pick one line instead of the joined route. notes: what the join did.
    pins: List[dict] = field(default_factory=list)
    parts: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # KMZ/KML only: mileposts of pins named Start / End (or launch / pig stop / receiver) on
    # this profile. With both, the route is oriented so mileposts run from Start toward End.
    launch_mp: Optional[float] = None
    stop_mp: Optional[float] = None

    @property
    def needs_elevation(self) -> bool:
        return self.elevation_status != "full"

    @property
    def start_mp(self) -> float:
        return float(self.mileposts[0])

    @property
    def end_mp(self) -> float:
        return float(self.mileposts[-1])

    @property
    def total_length_mi(self) -> float:
        return float(self.mileposts[-1] - self.mileposts[0])

    def elevation_profile_array(self) -> np.ndarray:
        """Return [[mp, elev_ft], ...] array for SimConfig.elevation_profile."""
        return np.column_stack([self.mileposts, self.elevations_ft])


# ---------------------------------------------------------------------------
# KML/KMZ helpers
# ---------------------------------------------------------------------------

def _lname(tag) -> str:
    if isinstance(tag, str) and '}' in tag:
        return tag.split('}', 1)[1]
    return tag


def _parse_kml_coordinates(coord_text: str) -> List[tuple]:
    """Parse 'lon,lat,alt' tokens from KML <coordinates>."""
    pts = []
    for token in (coord_text or '').strip().split():
        try:
            parts = token.split(',')
            if len(parts) < 2:
                continue
            lon  = float(parts[0])
            lat  = float(parts[1])
            elev = float(parts[2]) if len(parts) > 2 and parts[2] else None
            pts.append((lat, lon, elev))
        except (ValueError, IndexError):
            continue
    return pts


def _parse_gx_coord(text: str) -> Optional[tuple]:
    """Parse 'lon lat alt' from gx:coord."""
    try:
        parts = (text or '').strip().split()
        if len(parts) < 2:
            return None
        return (float(parts[1]), float(parts[0]), float(parts[2]) if len(parts) > 2 else None)
    except ValueError:
        return None


# Lines whose ends are this close are joined end to end into one route. A pipeline KMZ is
# often drawn as several lines meeting at stations or valves, with small gaps between them.
JOIN_GAP_FT = 5280.0
# A gap bigger than this is joined but reported.
JOIN_NOTE_GAP_FT = 100.0
# Named pins further than this from the route are left out.
PIN_MAX_OFFSET_FT = 2640.0
_FT_PER_MI = 5280.0


def _iter_placemarks(root):
    for pm in root.iter():
        if _lname(pm.tag) == 'Placemark':
            yield pm


def _pm_name(pm) -> str:
    for ch in pm:
        if _lname(ch.tag) == 'name' and ch.text:
            return ch.text.strip()
    return ''


def _extract_lines(root) -> List[dict]:
    """Every LineString in the file (each one of a MultiGeometry counts), as
    [{name, pts: [(lat, lon, elev_m)]}] in file order. Falls back to gx:Track, then to any
    <coordinates> outside a Polygon, when the file has no LineString."""
    lines = []
    for pm in _iter_placemarks(root):
        name = _pm_name(pm)
        for ls in pm.iter():
            if _lname(ls.tag) != 'LineString':
                continue
            for ch in ls.iter():
                if _lname(ch.tag) == 'coordinates' and getattr(ch, 'text', None):
                    pts = _parse_kml_coordinates(ch.text)
                    if len(pts) >= 2:
                        lines.append({'name': name, 'pts': pts})
    if not lines:   # a LineString outside any Placemark
        for ls in root.iter():
            if _lname(ls.tag) == 'LineString':
                for ch in ls.iter():
                    if _lname(ch.tag) == 'coordinates' and getattr(ch, 'text', None):
                        pts = _parse_kml_coordinates(ch.text)
                        if len(pts) >= 2:
                            lines.append({'name': '', 'pts': pts})
    if lines:
        return lines
    for tr in root.iter():
        if _lname(tr.tag) == 'Track':
            pts = []
            for ch in tr.iter():
                if _lname(ch.tag) == 'coord' and getattr(ch, 'text', None):
                    p = _parse_gx_coord(ch.text)
                    if p:
                        pts.append(p)
            if len(pts) >= 2:
                lines.append({'name': '', 'pts': pts})
    if lines:
        return lines
    best: List[tuple] = []
    for ch in root.iter():
        if _lname(ch.tag) == 'coordinates' and getattr(ch, 'text', None):
            pts = _parse_kml_coordinates(ch.text)
            if len(pts) > len(best):
                best = pts
    return [{'name': '', 'pts': best}] if len(best) >= 2 else []


def _extract_pins(root) -> List[dict]:
    """Named Point placemarks (stations, valves...) as [{name, lat, lon}]."""
    pins = []
    for pm in _iter_placemarks(root):
        name = _pm_name(pm)
        if not name:
            continue
        for pt in pm.iter():
            if _lname(pt.tag) != 'Point':
                continue
            for ch in pt.iter():
                if _lname(ch.tag) == 'coordinates' and getattr(ch, 'text', None):
                    pts = _parse_kml_coordinates(ch.text)
                    if pts:
                        pins.append({'name': name, 'lat': pts[0][0], 'lon': pts[0][1]})
    return pins


def _line_length_mi(pts) -> float:
    return float(sum(haversine_miles(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:])))


def _gap_ft(p, q) -> float:
    return haversine_miles(p[0], p[1], q[0], q[1]) * _FT_PER_MI


def _label(line: dict, i: int) -> str:
    return f'"{line["name"]}"' if line['name'] else f"line {i + 1}"


def join_lines(lines: List[dict], max_gap_ft: float = JOIN_GAP_FT) -> tuple:
    """Join lines end to end into one route. Starts from the longest line, in the direction
    it is drawn, and keeps adding whichever remaining line has an end closest to either end
    of the route (flipped as needed) while that gap is within max_gap_ft.
    Returns (pts, notes). A line that doesn't meet an end (a lateral off the middle, or a
    separate pipeline) is left out and named in the notes."""
    d = join_lines_detail(lines, max_gap_ft)
    return d['pts'], d['notes']


def join_lines_detail(lines: List[dict], max_gap_ft: float = JOIN_GAP_FT) -> dict:
    """join_lines() with its working shown, for the import setup page:
    {pts, notes, order: [{line, flipped}] in route order, left: [line index],
     joins: [{line, gap_ft, lat, lon}] (where each added line meets the route), lengths_mi}."""
    out = {'pts': [], 'notes': [], 'order': [], 'left': [], 'joins': [], 'lengths_mi': []}
    if not lines:
        return out
    lens = [_line_length_mi(l['pts']) for l in lines]
    out['lengths_mi'] = lens
    if len(lines) == 1:
        out.update(pts=list(lines[0]['pts']), order=[{'line': 0, 'flipped': False}])
        return out
    seed = max(range(len(lines)), key=lambda i: lens[i])
    route = list(lines[seed]['pts'])
    used = [seed]
    order = [{'line': seed, 'flipped': False}]
    left = [i for i in range(len(lines)) if i != seed]
    gaps = []
    while left:
        best = None   # (gap, i, at_start, flip)
        for i in left:
            pts = lines[i]['pts']
            for at_start, end in ((True, route[0]), (False, route[-1])):
                for flip, tip in ((False, pts[0]), (True, pts[-1])):
                    g = _gap_ft(end, tip)
                    if best is None or g < best[0]:
                        best = (g, i, at_start, flip)
        g, i, at_start, flip = best
        if g > max_gap_ft:
            break
        pts = list(lines[i]['pts'])
        meet = route[0] if at_start else route[-1]
        # attach so the line's touching tip sits next to the route end
        if at_start:
            seg = pts if flip else pts[::-1]          # ends at its touching tip
            if g < 1.0:
                seg = seg[:-1]
            route = seg + route
            # in route order this line runs toward the old start: drawn order unless flipped
            order.insert(0, {'line': i, 'flipped': not flip})
        else:
            seg = pts[::-1] if flip else pts          # starts at its touching tip
            if g < 1.0:
                seg = seg[1:]
            route = route + seg
            order.append({'line': i, 'flipped': flip})
        used.append(i)
        left.remove(i)
        out['joins'].append({'line': i, 'gap_ft': round(g, 1), 'lat': meet[0], 'lon': meet[1]})
        if g > JOIN_NOTE_GAP_FT:
            gaps.append(f"{g:,.0f} ft gap bridged where {_label(lines[i], i)} meets the route")
    notes = []
    if len(used) > 1:
        notes.append(f"The file has {len(lines)} lines; {len(used)} were joined end to end into one "
                     f"{_line_length_mi(route):.2f} mi route ("
                     + ", ".join(f"{_label(lines[i], i)} {lens[i]:.2f} mi" for i in sorted(used)) + ").")
    notes += [g[0].upper() + g[1:] + "." for g in gaps]
    if left:
        notes.append("Left out, not touching either end of the route (a lateral or a separate line?): "
                     + ", ".join(f"{_label(lines[i], i)} {lens[i]:.2f} mi" for i in left) + ".")
    out.update(pts=route, notes=notes, order=order, left=left)
    return out


def _place_pins(pins: List[dict], lats: np.ndarray, lons: np.ndarray, mps: np.ndarray) -> tuple:
    """Milepost of each pin on the route (nearest point on the nearest segment)."""
    placed, notes = [], []
    if len(lats) < 2:
        return placed, notes
    lat0 = math.radians(float(np.mean(lats)))
    kx, ky = 69.172 * math.cos(lat0), 69.0   # miles per degree, local flat projection
    x, y = lons * kx, lats * ky
    far = []
    for pin in pins:
        px, py = pin['lon'] * kx, pin['lat'] * ky
        dx, dy = np.diff(x), np.diff(y)
        L2 = dx * dx + dy * dy
        t = np.where(L2 > 0, ((px - x[:-1]) * dx + (py - y[:-1]) * dy) / np.where(L2 > 0, L2, 1), 0)
        t = np.clip(t, 0, 1)
        cx, cy = x[:-1] + t * dx, y[:-1] + t * dy
        d = np.hypot(cx - px, cy - py)
        k = int(np.argmin(d))
        off_ft = float(d[k]) * _FT_PER_MI
        mp = float(mps[k] + t[k] * (mps[k + 1] - mps[k]))
        if off_ft > PIN_MAX_OFFSET_FT:
            far.append(f"{pin['name']} ({off_ft / _FT_PER_MI:.1f} mi off)")
            continue
        placed.append({'name': pin['name'], 'mp': round(mp, 3), 'offset_ft': round(off_ft)})
    placed.sort(key=lambda p: p['mp'])
    if placed:
        notes.append("Named pins on the route: " + ", ".join(f"{p['name']} MP {p['mp']:.2f}" for p in placed) + ".")
    if far:
        notes.append("Named pins left out, too far from the route: " + ", ".join(far) + ".")
    return placed, notes


def _extract_coords_from_kml_root(root) -> List[tuple]:
    """(lat, lon, elev_m) of the route: every line in the file joined end to end."""
    return join_lines(_extract_lines(root))[0]


# Pin names that mark the purge ends: "Start", "Launch", "Launcher", "Pig launch" ... and
# "End", "Stop", "Pig stop", "Receiver", "Receipt" ... (case doesn't matter).
_START_RE = re.compile(r'^\s*(start|launch(er)?|pig\s+launch(er)?|purge\s+start)\b', re.I)
_END_RE = re.compile(r'^\s*(end|stop|pig\s+stop|(pig\s+)?receiver|receipt|purge\s+end)\b', re.I)


def _end_pin(placed: List[dict], pattern) -> Optional[dict]:
    hits = [p for p in placed if pattern.match(p['name'])]
    return hits[0] if hits else None


# A named pin this close to an end of the route counts as that end of the purge when the file
# names only one of Start / End (e.g. "Launcher" + "Reynolds Station" at the far end).
ROUTE_END_PIN_MI = 0.25


def _purge_end_pins(placed: List[dict], total_mi: float) -> tuple:
    """(start, end, note): the pins that mark the purge ends. Pins named Start / End win. With
    only one of them, another named pin at an end of the route (a station, a tank) is taken as
    the other end, the farthest such pin from the named one."""
    start, end = _end_pin(placed, _START_RE), _end_pin(placed, _END_RE)
    if (start is None) == (end is None):
        return start, end, None
    named = start or end
    at_ends = [p for p in placed if p is not named
               and (p['mp'] <= ROUTE_END_PIN_MI or total_mi - p['mp'] <= ROUTE_END_PIN_MI)]
    if not at_ends:
        return start, end, None
    other = max(at_ends, key=lambda p: abs(p['mp'] - named['mp']))
    if start is not None:
        return start, other, (f"No pin is named End, so {other['name']} (at the end of the route) "
                              "was taken as the pig stop.")
    return other, end, (f"No pin is named Start, so {other['name']} (at the end of the route) "
                        "was taken as the pig launch.")


def _route_from_lines_pins(lines: List[dict], pins: List[dict]) -> tuple:
    """Join the lines; if pins named Start and End are both on the route, run it from the
    Start end toward End (reversed if drawn the other way). Returns (pts, notes)."""
    pts, notes = join_lines(lines)
    if len(pts) < 2 or not pins:
        return pts, notes
    lats = np.array([q[0] for q in pts], dtype=float)
    lons = np.array([q[1] for q in pts], dtype=float)
    mps = np.concatenate([[0.0], np.cumsum([haversine_miles(a[0], a[1], b[0], b[1])
                                            for a, b in zip(pts, pts[1:])])])
    placed, _ = _place_pins(pins, lats, lons, mps)
    start, end, _ = _purge_end_pins(placed, float(mps[-1]))
    if start and end and start['mp'] > end['mp']:
        pts = pts[::-1]
        notes.append(f"The route was reversed so it runs from {start['name']} toward {end['name']} "
                     "(the file draws it the other way).")
    return pts, notes


def _profile_from_lines_pins(lines: List[dict], pins: List[dict], source: str, what: str) -> ProfileData:
    pts, notes = _route_from_lines_pins(lines, pins)
    if not pts:
        raise ValueError(f"No pipeline coordinates found in {what}")
    profile = _build_profile_from_lat_lon_elev(pts, elev_in_meters=True)
    profile.source = source
    profile.notes = notes
    if len(lines) > 1:
        profile.parts = []
        for l in lines:
            part = _build_profile_from_lat_lon_elev(l['pts'], elev_in_meters=True)
            profile.parts.append({'name': l['name'], 'lat': part.lat, 'lon': part.lon,
                                  'mileposts': part.mileposts, 'elevations_ft': part.elevations_ft,
                                  'length_mi': part.total_length_mi})
    profile.pins, more = _place_pins(pins, profile.lat, profile.lon, profile.mileposts)
    profile.notes += more
    start, end, guess = _purge_end_pins(profile.pins, profile.total_length_mi)
    if guess:
        profile.notes.append(guess)
    if start:
        profile.launch_mp = start['mp']
    if end:
        profile.stop_mp = end['mp']
    if start and end:
        total = profile.total_length_mi
        msg = (f"Pig launch set at {start['name']} (MP {start['mp']:.2f}) and pig stop at "
               f"{end['name']} (MP {end['mp']:.2f}), a {abs(end['mp'] - start['mp']):.2f} mi purge.")
        if start['mp'] > 0.05:
            msg += f" The route starts {start['mp']:.2f} mi before {start['name']}."
        if total - end['mp'] > 0.05:
            msg += (f" It goes on {total - end['mp']:.2f} mi past {end['name']}: if the liquid exits further "
                    "down the line, set that as the Hydraulic Endpoint in Job setup.")
        profile.notes.append(msg)
    return profile


def _profile_from_kml_root(root, what: str, file_path: str) -> ProfileData:
    return _profile_from_lines_pins(_extract_lines(root), _extract_pins(root),
                                    f"{what}:{os.path.basename(file_path)}", f"{what}: {file_path}")


def _read_kml_root(file_path: str):
    """The KML document of a .kmz or .kml file, parsed safely."""
    if zipfile.is_zipfile(file_path):   # a KMZ, whatever its name
        with zipfile.ZipFile(file_path, 'r') as z:
            kml_names = [n for n in z.namelist() if n.lower().endswith('.kml')]
            if not kml_names:
                raise ValueError(f"No KML file found inside KMZ: {file_path}")
            # Prefer doc.kml
            main_kml = next((n for n in kml_names if 'doc' in n.lower()), kml_names[0])
            kml_data = z.read(main_kml)
    else:
        with open(file_path, 'rb') as f:
            kml_data = f.read()
    if _LXML_AVAILABLE:
        parser = ET.XMLParser(resolve_entities=False, no_network=True, recover=True)
        return ET.fromstring(kml_data, parser)
    return ET.fromstring(kml_data.decode('utf-8', errors='replace'))


def parse_kml_files(file_paths: List[str]) -> ProfileData:
    """Several KMZ / KML files read as one: every line in them joined into one route, every
    named pin placed on it (e.g. the pipeline's KMZ plus separate Start.kmz and End.kmz)."""
    if len(file_paths) == 1:
        return parse_profile(file_paths[0])
    lines, pins = [], []
    for fp in file_paths:
        root = _read_kml_root(fp)
        lines += _extract_lines(root)
        pins += _extract_pins(root)
    names = ", ".join(os.path.basename(f) for f in file_paths)
    if not lines:
        raise ValueError(f"No pipeline line found in {names}")
    profile = _profile_from_lines_pins(lines, pins, "KMZ:" + names, names)
    profile.notes.insert(0, f"Read together: {names}.")
    return profile


def elevation_status(elevs: np.ndarray) -> str:
    """'none' when nothing usable is there (no values, or all exactly 0: KML's clamp-to-ground
    placeholder), 'partial' when some points are missing, else 'full'."""
    finite = np.isfinite(elevs)
    if not finite.any() or not np.any(elevs[finite] != 0.0):
        return "none"
    return "full" if finite.all() else "partial"


def _build_profile_from_lat_lon_elev(
    pts: List[tuple],   # (lat, lon, elev_m)
    elev_in_meters: bool = True,
) -> ProfileData:
    """Build ProfileData from lat/lon/elev points."""
    lats  = np.array([p[0] for p in pts], dtype=float)
    lons  = np.array([p[1] for p in pts], dtype=float)
    elevs = np.array([np.nan if p[2] is None else p[2] for p in pts], dtype=float)
    status = elevation_status(elevs)
    if status == "none":
        elevs = np.full(len(pts), np.nan)

    if elev_in_meters:
        elevs = elevs * 3.28084  # m → ft

    # Compute mileposts from lat/lon
    mps = [0.0]
    for i in range(1, len(lats)):
        d = haversine_miles(lats[i-1], lons[i-1], lats[i], lons[i])
        mps.append(mps[-1] + d)
    mps = np.array(mps, dtype=float)

    return ProfileData(
        mileposts=mps,
        elevations_ft=elevs,
        lat=lats,
        lon=lons,
        elevation_status=status,
    )


def parse_kmz(file_path: str) -> ProfileData:
    """
    Parse a KMZ file (zipped KML). Extracts the pipeline centerline (every line in the file, joined end to end) and
    elevation profile, plus any named pins near the route.
    Elevation data is in meters in KML (converted to feet).
    """
    return _profile_from_kml_root(_read_kml_root(file_path), "KMZ", file_path)


def parse_kml(file_path: str) -> ProfileData:
    """Parse a KML file directly."""
    return _profile_from_kml_root(_read_kml_root(file_path), "KML", file_path)


# ---------------------------------------------------------------------------
# Flexible TXT/CSV/Excel parser (GPSVisualizer output or client spreadsheet)
# ---------------------------------------------------------------------------

def _detect_col(cols_lower: dict[str, str], aliases: List[str]) -> Optional[str]:
    for a in aliases:
        if a in cols_lower:
            return cols_lower[a]
    return None


def parse_txt_csv(file_path: str, elevation_units: str = 'auto') -> ProfileData:
    """
    Parse a TXT or CSV file with flexible column detection.
    Handles GPSVisualizer output (lat/lon/altitude) and simple milepost+elevation files.

    elevation_units: 'Feet', 'Meters', or 'auto' (auto-detect from column name)
    """
    df = None
    for sep in [None, '\t', ',', ';', '|']:
        try:
            kw = {'sep': sep, 'engine': 'python', 'on_bad_lines': 'skip'} if sep is None else \
                 {'sep': sep, 'on_bad_lines': 'skip'}
            df = pd.read_csv(file_path, **kw)
            if df is not None and len(df.columns) >= 2:
                break
        except Exception:
            continue

    if df is None or len(df.columns) < 2:
        raise ValueError(f"Could not parse TXT/CSV: {file_path}")

    cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
    lat_col  = _detect_col(cols_lower, [a.lower() for a in COL_LAT])
    lon_col  = _detect_col(cols_lower, [a.lower() for a in COL_LON])
    elev_col = _detect_col(cols_lower, [a.lower() for a in COL_ELEV])
    mp_col   = _detect_col(cols_lower, [a.lower() for a in COL_MP])

    has_gps  = lat_col is not None and lon_col is not None
    has_elev = elev_col is not None
    has_mp   = mp_col is not None

    if not has_gps and not has_mp:
        raise ValueError(f"No lat/lon or milepost column in {file_path}. Columns: {list(df.columns)}")
    if not has_elev and not has_gps:
        raise ValueError(f"No elevation column in {file_path}. Columns: {list(df.columns)}")

    if has_gps:
        df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
        df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
        df = df.dropna(subset=[lat_col, lon_col])
    if has_elev:
        df[elev_col] = pd.to_numeric(df[elev_col], errors='coerce')
    if has_mp:
        df[mp_col] = pd.to_numeric(df[mp_col], errors='coerce')
        df = df.dropna(subset=[mp_col])

    if len(df) < 2:
        raise ValueError(f"Fewer than 2 valid rows in {file_path}")

    # Compute mileposts
    if has_gps:
        lats = df[lat_col].to_numpy(dtype=float)
        lons = df[lon_col].to_numpy(dtype=float)
        mps  = [0.0]
        for i in range(1, len(lats)):
            mps.append(mps[-1] + haversine_miles(lats[i-1], lons[i-1], lats[i], lons[i]))
        mps_arr = np.array(mps, dtype=float)
    else:
        mps_raw = df[mp_col].to_numpy(dtype=float)
        rng = float(np.nanmax(mps_raw) - np.nanmin(mps_raw))
        if rng > 500:          # likely feet
            mps_arr = (mps_raw - mps_raw[0]) / 5280.0
        elif 50 < rng < 500:   # likely km
            mps_arr = (mps_raw - mps_raw[0]) * 0.621371
        else:                  # already miles
            mps_arr = mps_raw - mps_raw[0]

    # Elevations
    if has_elev:
        elevs = df[elev_col].to_numpy(dtype=float)
        valid = np.isfinite(elevs)
        if valid.sum() >= 2:
            elevs = np.where(valid, elevs,
                             np.interp(np.arange(len(elevs)), np.where(valid)[0], elevs[valid]))

        col_lower = elev_col.lower()
        units_in_name = '(m)' in col_lower or '_m' in col_lower or col_lower.endswith(' m')
        if units_in_name or elevation_units == 'Meters':
            elevs = elevs * 3.28084
    else:
        elevs = np.full(len(mps_arr), np.nan)   # lat/lon only: elevation still to be looked up

    n = min(len(mps_arr), len(elevs))
    profile = ProfileData(
        mileposts=mps_arr[:n],
        elevations_ft=elevs[:n],
        lat=df[lat_col].to_numpy(dtype=float)[:n] if has_gps else None,
        lon=df[lon_col].to_numpy(dtype=float)[:n] if has_gps else None,
        source=f"TXT:{os.path.basename(file_path)}",
        elevation_status=elevation_status(elevs[:n]),
    )
    return profile


def parse_excel_profile(file_path: str, sheet_index: int = 0,
                         elevation_units: str = 'auto') -> ProfileData:
    """
    Parse a client-supplied Excel with elevation/milepost data (not a Rosen ILI file).
    Tries to auto-detect headers in the first 10 rows.
    """
    # Try to find header row
    probe = pd.read_excel(file_path, sheet_name=sheet_index, header=None, nrows=15)
    header_row = 0
    for i, row in probe.iterrows():
        row_text = ' '.join(str(v).lower() for v in row if pd.notna(v))
        if any(k in row_text for k in ('elevation', 'milepost', 'latitude', 'altitude', 'elev')):
            header_row = i
            break

    df = pd.read_excel(file_path, sheet_name=sheet_index, header=header_row)
    cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}

    lat_col  = _detect_col(cols_lower, [a.lower() for a in COL_LAT])
    lon_col  = _detect_col(cols_lower, [a.lower() for a in COL_LON])
    elev_col = _detect_col(cols_lower, [a.lower() for a in COL_ELEV])
    mp_col   = _detect_col(cols_lower, [a.lower() for a in COL_MP])

    has_gps  = lat_col is not None and lon_col is not None
    has_elev = elev_col is not None
    has_mp   = mp_col is not None

    if not has_gps and not has_mp:
        raise ValueError(f"No usable columns found in {file_path}. Columns: {list(df.columns)}")

    if has_gps:
        df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
        df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
        df = df.dropna(subset=[lat_col, lon_col])
    if has_elev:
        df[elev_col] = pd.to_numeric(df[elev_col], errors='coerce')
    if has_mp:
        df[mp_col] = pd.to_numeric(df[mp_col], errors='coerce')
        df = df.dropna(subset=[mp_col])

    if len(df) < 2:
        raise ValueError(f"Fewer than 2 valid rows in {file_path}")

    if has_gps:
        lats = df[lat_col].to_numpy(dtype=float)
        lons = df[lon_col].to_numpy(dtype=float)
        mps = [0.0]
        for i in range(1, len(lats)):
            mps.append(mps[-1] + haversine_miles(lats[i-1], lons[i-1], lats[i], lons[i]))
        mps_arr = np.array(mps, dtype=float)
    else:
        mps_raw = df[mp_col].to_numpy(dtype=float)
        rng = float(np.nanmax(mps_raw) - np.nanmin(mps_raw))
        if rng > 500:
            mps_arr = (mps_raw - mps_raw[0]) / 5280.0
        elif 50 < rng < 500:
            mps_arr = (mps_raw - mps_raw[0]) * 0.621371
        else:
            mps_arr = mps_raw - mps_raw[0]

    if has_elev:
        elevs = df[elev_col].to_numpy(dtype=float)
        valid = np.isfinite(elevs)
        if valid.sum() >= 2:
            elevs = np.where(valid, elevs,
                             np.interp(np.arange(len(elevs)), np.where(valid)[0], elevs[valid]))
        col_lower = elev_col.lower()
        if '(m)' in col_lower or elevation_units == 'Meters':
            elevs = elevs * 3.28084
    else:
        elevs = np.full(len(mps_arr), np.nan)   # lat/lon only: elevation still to be looked up

    n = min(len(mps_arr), len(elevs))
    return ProfileData(
        mileposts=mps_arr[:n],
        elevations_ft=elevs[:n],
        lat=df[lat_col].to_numpy(dtype=float)[:n] if has_gps else None,
        lon=df[lon_col].to_numpy(dtype=float)[:n] if has_gps else None,
        source=f"Excel:{os.path.basename(file_path)}",
        elevation_status=elevation_status(elevs[:n]),
    )


def parse_profile(file_path: str, elevation_units: str = 'auto') -> ProfileData:
    """
    Auto-dispatch parser based on file extension.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.kmz':
        return parse_kmz(file_path)
    elif ext == '.kml':
        return parse_kml(file_path)
    elif ext in ('.xlsx', '.xls', '.xlsm'):
        return parse_excel_profile(file_path, elevation_units=elevation_units)
    elif ext in ('.txt', '.csv', '.tsv'):
        return parse_txt_csv(file_path, elevation_units=elevation_units)
    else:
        # Try TXT parser as fallback
        return parse_txt_csv(file_path, elevation_units=elevation_units)
