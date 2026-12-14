"""
Build a new scenario from a raw data file (Rosen ILI Excel, point-by-point (PxP)
pressure sheet, KMZ/KML, TXT/CSV, Excel profile). kind='auto' works out which one a
file is (purge_sim/data/formats.py).

This is the first step of every new job. The parsers already exist in
purge_sim/data; this turns their output into a ScenarioInputs the app can edit,
save and run. Everything the parser can't know (fluid, drive limits, which
detected stations really pump) is left at defaults for the user, or the
assistant, to set and justify.

A KMZ (or GPS file) without elevations gets them from USGS 3DEP during import
(purge_sim/data/elevation.py), unless the user's settings say to ask first.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..data.elevation import (DEFAULT_SPACING_FT, FT_PER_M, describe_source, fetch_route_elevation,
                              spot_check_altitudes, thin_route)
from ..data.scenario import Scenario, ScenarioInputs, ScenarioMeta
from . import settings


def _from_ili(path: str, fmt: str = "ili") -> Tuple[ScenarioInputs, List[str]]:
    """A Rosen ILI tally or a PxP pressure sheet: both parse to ILIData (elevation, per-point
    MOP, pipe geometry, stations, check valves)."""
    if fmt == "pxp":
        from ..data.pxp_parser import parse_pxp
        d = parse_pxp(path)
    else:
        from ..data.ili_parser import parse_ili
        d = parse_ili(path)
    elev = [[float(m), float(e)] for m, e in d.elevation_profile]
    inp = ScenarioInputs(
        purge_start_mp=round(float(elev[0][0]), 3),
        purge_end_mp=round(float(elev[-1][0]), 3),
        elevation_profile=elev,
        pipe_segments=[{"start_mp": float(s), "end_mp": float(e), "od_in": float(od), "wt_in": float(wt)}
                       for s, e, od, wt in d.pipe_geometry.segments],
        mop_joints=[{"mp": float(j.mp), "mop_psig": float(j.mop_psig), "elevation_ft": float(j.elevation_ft),
                     "od_in": float(j.od_in), "wt_in": float(j.wt_in)} for j in d.mop_joints],
        check_valves=[{"mp": float(cv.mp), "name": cv.name, "is_pump_station": bool(cv.is_pump_station)}
                      for cv in d.check_valves()],
        # 30 psig suction matches the desktop app's ILI import default.
        pump_stations=[{"mp": float(ps.mp), "name": ps.name, "suction_psig": 30.0}
                       for ps in d.pump_station_configs()],
        data_source=d.format,
        data_file=os.path.basename(path),
        elevation_source={"provider": "file", "file": os.path.basename(path)},
    )
    inp.landmarks = list(d.landmarks)
    if len(d.route_latlon) >= 2:   # a PxP sheet with x/y columns: keep the route for the map
        inp.route_latlon = thin_route([p[0] for p in d.route_latlon], [p[1] for p in d.route_latlon])
    if d.bpcv_record is not None:
        b = d.bpcv_record
        inp.bpcv = {"mp": float(b.mp), "elevation_ft": float(b.elevation_ft), "name": f"{b.site} BPCV"}
    notes = list(d.notes)
    if d.system_name:
        notes.insert(0, f"System: {d.system_name}.")
    if d.sg_light or d.sg_heavy:
        sgs = " / ".join(f"{v:g}" for v in (d.sg_light, d.sg_heavy) if v)
        notes.append(f"The sheet's specified gravity (light / heavy): {sgs}. Product is not set from it.")
    return inp, notes


class ElevationConfirmNeeded(ValueError):
    """The file has no elevation and the user asked to confirm before a USGS lookup."""

    def __init__(self, points: int, length_mi: float):
        self.points, self.length_mi = points, length_mi
        super().__init__(f"This file has no elevation data. Look up its {length_mi:.1f} mi route in "
                         "USGS 3DEP? That sends the route's coordinates to the USGS service.")


def _check_kml_altitudes(p, elev_ft, source: dict, fetch_elevation: Optional[bool], spacing_ft: float,
                         progress_cb) -> Tuple[np.ndarray, dict, List[str], bool]:
    """A KMZ that has altitudes: check a few of them against USGS 3DEP before trusting them.
    Pipeline KMZs sometimes carry feet in KML's meters field (CHS Santa Rita 16" did), which
    would read 3.28x too high. Returns (elevations ft, source, notes, replaced by a lookup)."""
    name = source["file"]
    if fetch_elevation is False or (fetch_elevation is None and settings.elevation_ask_first()):
        source["altitude_check"] = {"verdict": "unverified", "reason": "lookups need confirmation"}
        return elev_ft, source, [f"The altitudes in {name} were used as meters, unchecked against USGS 3DEP. "
                                 "If the profile looks about 3.3x too high, they were feet."], False
    chk = spot_check_altitudes(p.lat, p.lon, elev_ft)
    source["altitude_check"] = chk
    v = chk["verdict"]
    if v == "ok":
        return elev_ft, source, [], False
    if v == "feet":
        return elev_ft / FT_PER_M, source, [
            f"The altitudes in {name} are in feet, not meters as KML specifies (they match USGS 3DEP within "
            f"{chk['median_diff_if_feet_ft']:g} ft read as feet, and are off by {chk['median_diff_ft']:,.0f} ft "
            "read as meters). They were read as feet."], False
    if v == "mismatch":
        res = fetch_route_elevation(p.lat, p.lon, spacing_ft=spacing_ft, progress_cb=progress_cb)
        new = dict(res.source, altitude_check=chk, _profile=res.profile())
        return elev_ft, new, [
            f"The altitudes in {name} disagree with USGS 3DEP by a median {chk['median_diff_ft']:,.0f} ft, "
            "so the whole profile was looked up in 3DEP instead."], True
    return elev_ft, source, [f"Couldn't check the altitudes in {name} against USGS 3DEP "
                             f"({chk.get('reason', 'no answer')}); they were used as meters, as KML specifies."], False


def _from_profile(path: str, fetch_elevation: Optional[bool] = None,
                  spacing_ft: float = DEFAULT_SPACING_FT, progress_cb=None,
                  extra_paths: Sequence[str] = ()) -> Tuple[ScenarioInputs, List[str]]:
    """fetch_elevation: None follows the ask-first setting, True looks up, False refuses.
    extra_paths: more KMZ / KML files read with `path` as one (more lines, Start / End pins)."""
    from ..data.profile_parser import parse_kml_files, parse_profile
    p = parse_kml_files([path, *extra_paths]) if extra_paths else parse_profile(path)
    return _inputs_from_parsed(p, os.path.basename(path), fetch_elevation, spacing_ft, progress_cb)


def _inputs_from_parsed(p, fname: str, fetch_elevation: Optional[bool] = None,
                        spacing_ft: float = DEFAULT_SPACING_FT,
                        progress_cb=None) -> Tuple[ScenarioInputs, List[str]]:
    """ScenarioInputs from a parsed profile (ProfileData): elevations looked up or checked,
    pins as map landmarks, launch / stop from p.launch_mp / p.stop_mp. fname: the main file."""
    path = fname
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    data_source = {"kmz": "KMZ", "kml": "KMZ", "xlsx": "Excel", "xls": "Excel", "xlsm": "Excel"}.get(ext, "TXT")
    has_route = p.lat is not None and p.lon is not None
    notes: List[str] = []
    if p.needs_elevation:
        if not has_route:
            raise ValueError(f"{os.path.basename(path)} has no usable elevations and no coordinates to "
                             "look them up from")
        if fetch_elevation is None:
            fetch_elevation = not settings.elevation_ask_first()
            if not fetch_elevation:
                raise ElevationConfirmNeeded(len(p.lat), p.total_length_mi)
        if not fetch_elevation:
            raise ValueError(f"{os.path.basename(path)} has no elevation data; import a profile with "
                             "elevations (for example a GPSVisualizer TXT export) or allow the USGS lookup")
        res = fetch_route_elevation(p.lat, p.lon, spacing_ft=spacing_ft, progress_cb=progress_cb)
        elev = res.profile()
        source = res.source
        if p.elevation_status == "partial":
            notes.append("The file had elevations on only some points; all were replaced by the USGS lookup.")
        data_source += "+USGS"
    else:
        elev_ft = np.asarray(p.elevations_ft, dtype=float)
        source = {"provider": "file", "file": os.path.basename(path)}
        if ext in ("kmz", "kml") and has_route:
            elev_ft, source, more, looked_up = _check_kml_altitudes(
                p, elev_ft, source, fetch_elevation, spacing_ft, progress_cb)
            notes += more
            if looked_up:
                data_source += "+USGS"
        if source.get("provider") == "file":
            elev = [[float(m), float(e)] for m, e in zip(p.mileposts, elev_ft)]
        else:
            elev = source.pop("_profile")
    start, end = float(elev[0][0]), float(elev[-1][0])
    # named pins (stations, valves) from a KMZ: map-only landmarks, on the final profile's mileposts
    scale = (end - start) / p.total_length_mi if p.total_length_mi > 0 else 1.0
    landmarks = [{"mp": round(start + pin["mp"] * scale, 3), "kind": "map_pin", "name": pin["name"]}
                 for pin in p.pins]
    # pins named Start / End (launch / pig stop) set the purge; the rest of the route is kept
    launch = start + p.launch_mp * scale if p.launch_mp is not None else start
    stop = start + p.stop_mp * scale if p.stop_mp is not None else end
    if stop <= launch:
        launch, stop = start, end
    inputs = ScenarioInputs(
        purge_start_mp=round(launch, 3),
        purge_end_mp=round(stop, 3),
        elevation_profile=elev,
        elevation_source=source,
        route_latlon=thin_route(p.lat, p.lon) if has_route else [],
        # Placeholder geometry: a profile file carries no pipe data. Must be set per job.
        pipe_segments=[{"start_mp": start, "end_mp": end, "od_in": 24.0, "wt_in": 0.313}],
        data_source=data_source,
        data_file=os.path.basename(path),
        landmarks=landmarks,
    )
    if landmarks:
        notes.append("The named pins are on the map only; enter any that are pump stations, check valves or "
                     "the launch / pig stop in Job setup.")
    return inputs, list(p.notes) + notes + list(source.get("flags", []))


def scenario_from_file(path: str, kind: str, name: str, fetch_elevation: Optional[bool] = None,
                       spacing_ft: float = DEFAULT_SPACING_FT, progress_cb=None,
                       extra_paths: Sequence[str] = ()) -> Tuple[Scenario, List[str]]:
    """Returns the scenario and any notes about its data (shown to the user).
    kind: 'auto' (or blank) detects the format; 'ili', 'pxp' or 'profile' forces one.
    extra_paths: more KMZ / KML files imported with `path` as one route (e.g. Start.kmz and
    End.kmz pins, or the pipeline drawn in several files). Profile imports only."""
    from ..data.formats import FORMAT_LABELS, detect_format
    kind = (kind or "auto").lower()
    if kind == "auto":
        kind = detect_format(path)
    if kind not in FORMAT_LABELS:
        raise ValueError("kind must be 'auto', 'ili', 'pxp' or 'profile'")
    notes: List[str] = []
    extra_paths = list(extra_paths or [])
    bad = [os.path.basename(f) for f in extra_paths if os.path.splitext(f)[1].lower() not in (".kmz", ".kml")]
    if extra_paths and (kind in ("ili", "pxp") or bad
                        or os.path.splitext(path)[1].lower() not in (".kmz", ".kml")):
        raise ValueError("Only KMZ / KML files can be imported together (a pipeline line plus Start / End "
                         "pins, or a line in several files); import other files one at a time")
    files = [os.path.basename(f) for f in (path, *extra_paths)]
    if kind in ("ili", "pxp"):
        inputs, notes = _from_ili(path, kind)
    else:
        inputs, notes = _from_profile(path, fetch_elevation, spacing_ft, progress_cb, extra_paths)
    meta_notes = [f"Imported from {', '.join(files)} as a {FORMAT_LABELS[kind]}."]
    if inputs.elevation_source.get("provider") != "file":
        meta_notes.append(describe_source(inputs.elevation_source))
    meta_notes += notes
    meta = ScenarioMeta(name=name or os.path.splitext(os.path.basename(path))[0],
                        source_files=files,
                        notes="\n".join(meta_notes),
                        # Everything the file can't tell us is still a default; the job intake
                        # (intake.py) asks for it instead of treating those defaults as answers.
                        intake={"fresh_import": True, "format": kind})
    return Scenario(meta=meta, inputs=inputs), notes


def scenario_from_setup(staged, choices: dict, name: str, fetch_elevation: Optional[bool] = None,
                        spacing_ft: float = DEFAULT_SPACING_FT, progress_cb=None,
                        client: str = "", pipeline: str = "") -> Tuple[Scenario, List[str]]:
    """A scenario from the import setup page (import_setup.py): the KMZ / KML files it staged,
    with the lines, launch, stop and hydraulic endpoint picked there. The endpoint goes into
    the job setup answers, so Job setup shows it and applies it with the rest."""
    from . import import_setup
    p, plan = import_setup.route_profile(staged, choices)
    files = list(staged.files)
    # the biggest file (the route) names the data; pins-only files ride along
    main = max(files, key=lambda f: sum(1 for l in staged.lines if l["file"] == f))
    inputs, notes = _inputs_from_parsed(p, main, fetch_elevation, spacing_ft, progress_cb)
    inputs.data_file = main
    meta_notes = [f"Imported from {', '.join(files)} as a KMZ route (import setup page)."]
    if inputs.elevation_source.get("provider") != "file":
        meta_notes.append(describe_source(inputs.elevation_source))
    meta_notes += notes
    intake = {"fresh_import": True, "format": "profile"}
    ep = plan["summary"].get("endpoint_mp")
    if ep is not None:
        # on the final profile's mileposts (the elevation lookup can shift them by rounding)
        prof = inputs.elevation_profile
        scale = (prof[-1][0] - prof[0][0]) / p.total_length_mi if p.total_length_mi > 0 else 1.0
        x = min(prof[0][0] + ep * scale, prof[-1][0])
        intake["answers"] = {"fluid_exit_mp": round(x, 3)}
    meta = ScenarioMeta(name=name or os.path.splitext(main)[0], client=client or "", pipeline=pipeline or "",
                        source_files=files, notes="\n".join(meta_notes), intake=intake)
    return Scenario(meta=meta, inputs=inputs), notes
