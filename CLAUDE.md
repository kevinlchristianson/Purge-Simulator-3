# Purge Simulator — Project Context for Claude Code

This file is read automatically by Claude Code as persistent project context. Keep it
honest and current — if you (Claude) make a structural change that invalidates something
here, update this file in the same session, don't leave it stale.

---

## What This Project Is

**Purge Simulator v30** — a Python/Tkinter desktop app that models nitrogen-displacement
("purge") operations on liquid pipelines: a pig driven by N2 gas pressure displaces the
liquid product ahead of it.

It started as a rebuild of one specific reference pipeline (a 24" crude line, Portland ME
→ Montreal QC, ~236 mi, "SP→MT") reverse-engineered from a client animation. It has since
been used, unmodified in its core engine, to model **11 real, distinct client pipeline
purges** — different diameters (3"–24"), different fluids (crude, diesel, butane, NGL),
different constraints (speed-capped, drive-capped, friction-dominated, pump-and-BPCV
jobs). See the memory index for the full list of jobs and what each one taught the engine.

Entry points:
- `python app.py` — the standalone app: a local server + browser UI with the in-app Claude
  assistant (`purge_sim/app/`). Packages to a no-Python-needed program with
  `packaging/purge_simulator.spec` (PyInstaller).
- `python main.py` — launches the Tkinter desktop app
- `python run_headless.py <scenario.json>` — runs a scenario with no GUI; this is how
  every real client job has actually been run so far. Auto-generates an xlsx report and
  animation GIF as a side effect.

The v29 predecessor (`Purge_Modeling_Program_v29.py`, a single ~4,800-line file) is fully
superseded and archived outside the repo at `C:\Users\kevin\PurgeSimArchive\` — it is no
longer a reference for current behavior.

---

## Architecture

```
purge_sim/
  engine/
    simulator.py      — simulate(config) -> SimResults. Main timestep loop: pig position,
                         N2 segment inventories, check-valve cascade, booster transfers,
                         pump shutdown eval, BPCV state, per-joint MOP check, injection rate.
                         Lean strategy runs SP as a HOLD controller (smooth_injection, default
                         on), the way a nitrogen pumper is run: the rate that feeds the pig at
                         target speed at a slow-moving drive setpoint, plus a gentle trim on the
                         setpoint error (HOLD_*), ramp-limited to the job's own rate over 2 h
                         (4x faster below min speed). It never chases the pig's speed step by step,
                         and once off (the column coasts the pig home) it stays off unless really
                         needed. At launch the pump is already at that rate at the drive the
                         launch needs (the crew brings it to rate before releasing the pig), and the
                         launch is resolved with column-fraction steps so the pig doesn't lurch. False = the old per-step pressure fix.
                         Pack-and-coast is unchanged. A stalled pig is never pumped past the drive
                         cap, and a run with the pig stalled, no booster coming and the face not
                         rising for stuck_stall_hr (2 h) aborts with the reason (else max_stall_hr 48 h);
                         status_cb reports the stall while it lasts (the app shows it by the bar)
    physics.py         — pure, stateless physics functions (friction, Z-factor, haversine, etc.).
                         Friction factor is Churchill 1977 (darcy_friction_factor / _array): one
                         smooth curve, = 64/Re laminar, within 0.1% of Swamee-Jain turbulent. Every
                         friction calc in the engine (solver, BPCV, MOP check, lookahead) uses it;
                         don't add another copy. Each SimStep carries reynolds + flow_regime
                         (laminar < 2000 < transitional < 4000 < turbulent), a label only
    constants.py       — NPS tables, roughness, fluid/N2 property lookups
    segment_model.py   — N2Segment: gas column divided into segments by check valves/boosters,
                         each an isolated SCF inventory; pressure via Peng-Robinson EOS
    check_valve.py     — mainline check-valve state machine (open when upstream P >= downstream P)
    booster.py         — booster compressor logic: draws upstream N2, discharges downstream,
                         holds its mainline check valve closed while running
    bpcv.py            — Back Pressure Control Valve: set point = min across downstream joints
                         of (MOP - static head - friction to that joint)
    pump_stations.py   — pump shutdown logic: shuts down when no longer hydraulically
                         necessary, hard 1-mile safety limit ahead of the pig. Also
                         effective_exit_window(): the pig's exit is the nearest thing
                         downstream of it (running pump suction, else BPCV, else tank inlet),
                         as a (minimum, maximum) inlet pressure
    pig_solver.py       — bisects pig velocity so N2 drive pressure = liquid resistance ahead.
                         The exit MODULATES (SimConfig.exit_behavior, default): it holds its
                         minimum and raises its inlet pressure to hold the pig at max speed, up
                         to what it can hold (exit_max_pressure_psig / a station's
                         max_suction_psig / the BPCV's downstream-MOP maximum; default MOP at the
                         exit). Past that, or with exit_behavior 'fixed', the pig overspeeds and
                         the step is flagged (SimStep.overspeed, endpoint_added_psi). When a crest
                         ahead, not the exit, sets the drive, the exit also holds the column back so
                         the crest stays at the slack floor: SimStep.peak_hold_psi, included in
                         exit_psig (reports, charts, HGL label show it); what it can't hold
                         (peak_hold_short_psi, e.g. a fixed exit) flags slack_line_risk. Injection
                         and station shutdowns read the exit's minimum, never the raised value,
                         so the N2 controller can't fight the throttle. The old taper/step/ramp
                         exit schedules are relics kept only so old scenarios load (the Inputs tab
                         shows them, with a note, only while a scenario still carries one)
    mop_check.py       — per-joint pressure vs MOP every timestep, from the HGL
    hgl.py             — Hydraulic Grade Line: full-route pressure profile at one timestep
                         (gas side behind pig, liquid side ahead); feeds the profile chart,
                         the MOP check, and optimization/debugging. compute_hgl(full_system=True)
                         runs past the pig stop to the hydraulic endpoint (fluid_exit_mp): the
                         second "whole hydraulic system" chart the Profile/Map/Charts tabs, client
                         page (profile.system) and GIF (stacked frames) show when the purge stops
                         short of it
    roadmap.py         — pre-run pressure "corridor": ceiling(x)/floor(x) envelope the pig
                         must stay inside at every milepost, computed once before the sim runs
    backward_pass.py   — theoretical minimum-N2 floor, walking backward from the endpoint
    optimizer.py       — forward booster-spread deployment planner (which station, when to
                         mobilize) to hit a target N2 budget without stalling the pig
    animation.py        — generate_animation(): GIF/MP4 export of the animated profile chart
    formatted_report.py — client-facing xlsx: Purge Report table (every 1/4 mi, miles from
                         0, optional valve/AGM/station rows) + embedded charts
    purge_report.py     — comprehensive 7-sheet technical xlsx (full run-data record);
                         also purge_report_rows(), the 1/4-mile Purge Report rows both client
                         reports share
    log_export.py       — human-readable + CSV run log export; exit_condition_text() /
                         legacy_exit_schedule() describe the exit for every report
    precheck.py         — pre-run job check, no simulation: speed- vs drive-capped (and the speed
                         the cap allows), friction share, laminar / transitional (speed range crosses Re
                         2000-4000), descents steeper than friction,
                         flat pack limit under MOP (at rest / moving), min pack-and-coast N2,
                         vapor check, endpoint_hold (back-pressure the exit must add to hold max
                         speed against gravity / the packed column vs what it can add, and the
                         overspeed if not); exit_pressure_at_stop() for a liquid exit past the
                         pig stop
    rate_planner.py     — steady-injection planner: runs the job the strategy's way, then tries one
                         flat SP rate (same N2, same injection time), then the fewest extra rates
                         (least-squares fit to the reference's cumulative N2, +/-5-10% N2 fallbacks)
                         until every rule passes (completes, MOP, no vent, slack/stall/speed no worse
                         than the reference, pressure cap never holds the pump back, <=10% slower).
                         The engine pumps a schedule exactly via SimConfig.injection_schedule
                         [(hours, scfm), ...] (ScenarioInputs.injection_schedule, [[h, scfm], ...]),
                         capped only by drive cap / spread pressure / MOP (SimStep.injection_held_back)
    config_builder.py   — build_sim_config(ScenarioInputs) -> SimConfig; the one place a scenario
                         becomes an engine config (headless runner, tests and the app all use it).
                         Drops pump stations past the exit (the pig stop, or fluid_exit_mp)
  app/                  — standalone app (python app.py), standard-library HTTP server
    workspace.py       — open scenario, edits (validated; hard rule 4 enforced on edits), runs,
                         result views, exports, plan_rate_schedule / apply_rate_schedule (the
                         steady-injection planner; Overview card, /api/rate_plan, assistant tool
                         plan_injection_schedule). The UI and the assistant act only through it.
                         Library is filed Client > Pipeline > Scenario from meta.client /
                         meta.pipeline (else the folders, else "Unfiled"); user saves go to
                         <Client>/<Pipeline>/ under PurgeSimScenarios. Delete moves a user file to
                         PurgeSimScenarios/.deleted/; bundled ones are only hidden (settings
                         hidden_scenarios)
    assistant.py       — Claude API tool loop over the Workspace (list/load/read/edit/run/sweep/
                         job setup/pre-run check/save). Key from ANTHROPIC_API_KEY or
                         ~/.purge_sim/settings.json.
    intake.py          — job intake: the questions every new job answers (route direction,
                         pig stop vs liquid exit, pipe size/WT/grade, product, MOP basis,
                         drive/N2 limits, speeds, strategy) -> ScenarioInputs, with every
                         unstated default reported as an assumption and written into a
                         "Job setup" notes block. Answers persist in meta.intake. The app's
                         Job setup tab and the assistant's set_job_setup both use it
    server.py          — JSON API + page; 127.0.0.1 only, Host check, per-launch token
    importers.py       — new scenario from ILI / KMZ / TXT / Excel via data/ parsers; several
                         KMZ/KML files can be imported together (extra_paths; the Import dialog
                         takes several files, sent in one body with ?sizes= / ?filenames=)
    import_setup.py    — the Import setup page behind KMZ / KML imports: stage() reads every line
                         and pin, plan(choices) answers each change (lines in the route, launch /
                         stop / hydraulic endpoint as a pin, route end or clicked point) with the
                         joined route, direction, mileposts and notes; importers.scenario_from_setup
                         builds the scenario from the same plan (endpoint -> intake answer
                         fluid_exit_mp). /api/import/stage|plan|create|cancel
    client_report.py   — client web page export: one self-contained .html per run (summary,
                         profile scrubber, map, charts, job basis, Purge Report table), layout in
                         static/report_template.html. The Map section (only when the scenario has
                         route_latlon) is the Map tab's view (gis.map_view) driven by the profile's
                         frames, with vendored Leaflet written into the page (_leaflet(), no CDN);
                         report_static.map_still() draws the no-script still SVG. Reports tab also zips every deliverable.
                         purge_table() is also the app's Table tab (/api/results/table), so the
                         two always show the same rows
    report_static.py   — the client page's text, tables and still SVG charts written straight into
                         the html, so it reads in phone mail previews that run no scripts (iPhone
                         Mail showed a blank page); in a browser the page script swaps in the live charts
    gis.py             — Map tab geometry: milepost per route vertex (route_latlon scaled to the
                         profile's milepost span), stations/CVs/boosters/BPCV placed on it, and
                         route_from_file() to add a KMZ route to a scenario without one (direction
                         picked from the file's elevations when it has any; for a KMZ with several
                         lines, the single line that fits the scenario's length if it fits better
                         than the joined route). Profile is untouched
    settings.py, paths.py — API key/model; bundled vs user dirs (works frozen by PyInstaller)
    static/index.html  — the whole UI, vanilla JS + inline SVG charts, no CDN
    static/vendor/leaflet/ — Leaflet 1.9.4 (BSD-2), vendored for the Map tab so it works offline;
                         only basemap tiles (USGS topo/imagery, OSM) need internet
  data/
    ili_parser.py      — Rosen ILI Excel parser (auto-detects pump stations, check valves,
                         BPCV, per-joint MOP from the "Additional description" column)
    pxp_parser.py      — point-by-point (PxP) MOP/operating pressure sheet parser (operator
                         format, e.g. P66 GL-09). Returns the same ILIData as ili_parser.
                         Mileposts = 'Dist. from Origin'; MOP = the sheet's MOP column (not
                         MOP Limit); a station at either end of the file is dropped as the
                         launch/receipt site, with a note
    landmarks.py       — map-only features from ILI/PxP rows: block valves, launchers/receivers,
                         aerial markers, above-ground markers, crossings -> inputs.landmarks.
                         PxP uses its feature codes + valve column only; ILI uses free text.
                         The engine never reads them
    formats.py         — detect_format(path): 'ili' / 'pxp' / 'profile' from the first rows
                         of each sheet; imports default to kind='auto'
    xlsx_reader.py     — stdlib xlsx cell reader; avoids openpyxl parsing chart sheets
                         (~20 s on a PxP workbook before reading a cell)
    profile_parser.py  — KMZ / KMZ+GPSVisualizer-TXT / client Excel / plain milepost-elevation
                         text parsers for non-ILI data sources. A file with no elevations
                         (most pipeline KMZs) comes back NaN with elevation_status='none',
                         never a flat 0 ft profile. A KMZ/KML with several lines is joined end to
                         end (join_lines: longest line first, as drawn; ends within 1 mi); named
                         Point placemarks come back as pins with mileposts, imported as map-only
                         'map_pin' landmarks. Pins named Start / End (launch, pig stop, receiver)
                         orient the route Start -> End and become launch_mp / stop_mp (the import
                         sets the purge from them, keeping the route past End). parse_kml_files()
                         reads several KMZ/KML files as one (route + separate Start.kmz / End.kmz)
    pipe_catalog.py    — NPS -> OD, STD/XS wall, API 5L SMYS, flange-class ratings, Barlow check
    fluids.py          — product library (SG, viscosity, vapor pressure + 100 psi margin)
    elevation.py       — built-in elevation lookup for those files: USGS 3DEP point queries
                         (US only, no key): the ImageServer getSamples batch service (200 points a request), falling back to the one-point EPQS; 250 ft default spacing + route vertices + peak
                         refinement, gap fill/flags, sqlite cache in ~/.purge_sim/. Used by the
                         app's import, its Re-fetch, the assistant's fetch_elevation tool, the
                         Tkinter KMZ load and tools/kmz_elevations.py. Don't fetch elevation
                         by other means in a session; use this
    scenario.py        — JSON save/load of full simulation input state (human-readable,
                         inline arrays, hand-editable; does NOT store results). meta carries name,
                         client, pipeline, details (library filing) and notes. Carries
                         elevation_source (provenance) and route_latlon (for re-fetching)
  ui/
    main_window.py      — Tkinter root: left config panel (30%) / right results panel (70%),
                         persists between runs
    config_panel.py     — all simulation inputs, 8 collapsible sections (data source through
                         gas boosters)
    results_panel.py    — tabbed output: Overview, Pig Speed, Pressure + MOP, N2 Inventory,
                         Boosters, Optimizer — six tabs, matplotlib canvases embedded in Tkinter
    charts.py            — matplotlib chart functions, including plot_pipeline_profile() (the
                         dual-axis animated profile chart — used by animation.py and the xlsx
                         reports, NOT yet wired into a live results_panel tab, see Open Items)
    scenario_manager.py — directory-backed named-scenario collection, thin wrapper on data/scenario.py
  portable.py           — portable mode: a PurgeSimData folder next to app.py / the .exe holds
                         scenarios, outputs, settings and the elevation cache (sets the PURGE_SIM_*
                         env vars at startup), so the app runs from an external drive. On with
                         --portable or "Purge Simulator.bat"; automatic once the folder exists
  branding.py           — company branding (Settings > Branding): EnerMech default, plain, or custom
                         name/colors/logo, kept in ~/.purge_sim/settings.json. Feeds the app header,
                         the client html page and the xlsx fills ("brand:<key>" colors). Chart data
                         colors are not branded. EnerMech logo files in app/static/brand/
tools/                  — one-off per-client build/sweep/verify scripts (not part of the app)
app.py                  — standalone app entry point (opens the browser UI)
main.py                 — Tkinter GUI entry point
run_headless.py          — headless entry point (the one actually used for every real job)
packaging/              — PyInstaller spec + Windows build script for the standalone app
```

---

## Repo Data Policy

- `scenarios/<ClientJob>/*.json` — **tracked in git.** These are the real engineering
  inputs, human-readable and diffable, and each carries real rationale in `meta.notes` /
  `source_files` (why a drive pressure or MOP model was chosen, tender context, etc.).
  Client and pipeline names are fine to keep (public info). **Internal file-system paths
  are NOT fine** — scrub any `D:/...`, `C:\Users\...` etc. down to a bare filename before
  committing. This repo is intended to eventually be pushed to GitHub; nothing with a local
  path should ever be in its history.
- `deliverables/<ClientJob>/<variant>/` — **gitignored.** Client-facing output (xlsx, GIF,
  MP4, zip) — fully regeneratable from the matching scenario JSON. Never overwrite an
  existing variant folder; always create a new, distinctly labeled one (Kevin keeps prior
  variants side-by-side for RFQ comparison).
- `dev/<experiment>/` — **gitignored.** Internal engine-tuning experiments on the original
  reference pipeline (booster siting, coast-tuning, N2-minimization runs) — not client work,
  don't confuse these with `deliverables/`.
- `__pycache__/`, `*.pyc`, `*.pkl` (sim caches), root-level generated GIF/PNG exports,
  `.claude/` — all gitignored, pure build/session artifacts.

---

## Hard Engineering Rules (do not violate without flagging it explicitly)

1. **No N2 venting as a relied-upon mechanism.** `_bleed_gas_to_mop` exists only as a
   last-resort gas-side safety net. Any vent > 0 in a result is a red flag to fix by control,
   not to accept.
2. **Zero slack line is the default target, not a hard invariant.** The engine never silently
   tolerates it: any timestep where achievable drive can't clear `min_liquid_psig` sets
   `slack_line_risk` (flagged per-step in the results chart, the CSV log, and the full xlsx's
   "Slack Line Risk" column) — the run keeps going, it doesn't abort or get hidden. Every
   validated job so far holds this with margin (zero slack steps) at the default 25 psig floor.
   Accepting nonzero slack for a specific job is a real client-facing engineering call, made by
   explicitly lowering `slack_floor_psig` (ScenarioInputs / SimConfig, default 25 psig, the
   lowest liquid pressure allowed at any high point ahead of the pig; negative = vacuum, down
   to -14.7) with Kevin's sign-off — never by suppressing or reinterpreting the flag itself.
   Liquefied gases (butane, propane, NGL) can never be set below 25 psig: the app's edit
   check (workspace.slack_floor_problem) refuses it.
3. **The BPCV only drops the HGL, never lifts it.** It is a backpressure valve, not a pump —
   it sets exit backpressure and can clamp excess pressure, but cannot add head.
4. **Booster suction floor is 200 psi hard / 100 psi willing** — never model a booster
   drawing below that without Kevin explicitly signing off on a different floor for that job.

---

## Open Items (as of 2026-10-05)

1. **Pig-solver drive consistency.** The displayed station pressures/HGL use the corrected
   dynamic-suction/peak-clearing hydraulics, but the pig solver's own exit-pressure logic is
   simpler — so the simulated drive can let the green interface sit below the pump-held HGL
   in the chart. Wiring the corrected hydraulics into the solver itself is the main open
   engine item, but it raises N2 (keeping the column truly full over peaks isn't free) —
   this is a real tension with the lean/coast minimization strategy, not just a bug to fix.
2. **Live "Pipeline Profile" UI tab.** The standalone app (`app.py`) has one: a scrub
   slider over `hgl.compute_hgl()` per step (gas/liquid pressure, elevation, MOP, stations),
   plus a Map tab that plays the same steps over the route on a basemap (purged vs liquid,
   elevation, or pressure as % of MOP). The Tkinter `results_panel.py` still has neither.
   No bundled client scenario carries route coordinates yet; each needs its KMZ added once
   (Map tab, "Add route from KMZ") and saved.
3. **The real self-supporting gap is not the UI.** Every new client job still requires a
   Claude Code session to classify the input data (which stations are real pumps vs. BPCV
   vs. nothing, speed-capped vs. drive-capped vs. friction-dominated, which strategy to use)
   and hand-build the scenario JSON. None of that judgment lives in the software yet. A
   prettier UI or a future web frontend does not fix this on its own — see the roadmap
   discussion in recent sessions (repo cleanup → doc accuracy → capture that judgment in
   the software itself → only then consider a web frontend). The app's assistant is a first
   step: it can import data, classify and set up a scenario, run and compare variants
   in-app. Part of the judgment now lives in code: the job intake (`app/intake.py`) and
   the pre-run check (`engine/precheck.py`) cover pipe/product/MOP lookups, route
   direction, the liquid exit past the pig stop, job-type classification and pack-and-coast
   sizing. Still with the engineer: which detected stations really pump vs BPCV, and the
   final strategy call.
4. **Liquid exit past the pig stop.** Now in the engine: `fluid_exit_mp` (ScenarioInputs /
   SimConfig, the Job setup "Hydraulic Endpoint") puts the tank inlet past the pig stop; the
   exit holds `exit_pressure_run_psig` there and the pig pushes the column out to it at its own
   speed (`simulator.exit_end_mp`; roadmap, precheck, HGL and station filter follow). The intake
   used to bake the stretch into the exit pressure at the pig stop at target speed (Thunderbird
   Belle Creek to Elk Creek showed 1100.3 psig); old saved scenarios migrate when Job setup is
   applied again. The bundled Laurel/GL-08 scenarios carry an old `liquid_exit_mp` key the loader
   still drops (different name on purpose, so their results don't move); revisit them.

---

## Where to Look for More

- `MEMORY.md` (in Claude's memory directory) indexes the full job history, physics
  decisions, and feedback/preferences — read it, it's kept current across sessions.
- `animation_data.md` / `N2_displacement_full_extraction.md` — raw ground-truth data
  extracted from the original reference animation. Historical reference material, not
  current-state claims; left as-is.
