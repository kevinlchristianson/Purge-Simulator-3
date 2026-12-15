"""
Main simulation loop: simulate(config) -> SimResults

The simulator advances pig position in time steps, updating:
  1. Pig position (from pig_solver)
  2. N2 segment inventories (injection + booster transfers + pig advance)
  3. Check valve state machine (cascade merges)
  4. Booster activations and SCF transfers
  5. Pump station shutdown evaluations
  6. BPCV state
  7. Per-joint MOP check
  8. Injection SCFM computation (minimum to maintain booster suction floors)

All time in hours, mileposts in miles, pressures in psig, SCF in standard cubic feet.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable, Tuple

import numpy as np
from scipy.interpolate import interp1d

from .constants import ATM_PSI, N2_TEMP_F_DEFAULT
from .physics import (
    pipe_area_ft2, pipe_volume_ft3,
    scfm_from_pig_velocity, psig_to_psia, psia_to_psig,
    static_head_psi, liquid_friction_loss_psi, gas_friction_loss_psi,
    target_exit_pressure, fts_to_bph, bph_to_fts, mph_to_fts,
    darcy_friction_factor, liquid_reynolds, flow_regime,
)
from .segment_model import N2Segment, SegmentList, PipeGeometry, scf_from_pressure_volume
from .check_valve import CheckValve, evaluate_check_valves, insert_check_valve_boundary
from .booster import (
    BoosterConfig, BoosterState, BoosterSpread,
    step_booster, active_booster_mps, activate_booster_if_pig_passed,
)
from .bpcv import BPCVConfig, BPCVState, step_bpcv
from .pump_stations import (
    PumpStationConfig, PumpStationState, StationStatus,
    evaluate_shutdowns, effective_exit_window, next_active_station,
)
from .pig_solver import PigSolverConfig, PigSolverResult, solve_pig_speed, minimum_n2_floor_to_sustain_flow
from .mop_check import (
    MOPJoint, MOPCheckResult, MOPStatus,
    check_mop_liquid_side, check_mop_gas_side,
    build_gas_pressure_profile, mop_summary, thin_mop_joints,
)
from .roadmap import Roadmap, build_roadmap
from .optimizer import plan_booster_sites, BoosterSitePlan


# Coast lookahead (miles): how far ahead the coast controller checks for the worst
# upcoming floor before cutting SP injection. Large enough to give the pig a cushion
# to clear the next climb without stalling; small enough to keep coasting on real
# descents. ~15 mi ≈ several hours of lead at target speed on this route. (Smaller horizons
# coast more aggressively — leaner but they stall the pig on the next climb; 15 is the clean,
# ~stall-free operating point. See the coast ramp below for the injection taper.)
COAST_HORIZON_MI = 15.0

# Coast ramp band (psi): instead of an abrupt on/off cut, injection tapers linearly from
# full (when the pig face is at/below the worst-ahead floor) to zero (when it is this many
# psi above it). The gradual taper lets the column draw down smoothly and lets injection
# resume early enough to clear the next climb without stalling the pig.
COAST_RAMP_BAND_PSI = 50.0

# Smooth SP injection (lean strategy, SP the only gas source behind the pig). A nitrogen
# pumper is run at a RATE the operator trims, not slammed between zero and full flow, and the
# column pressure is whatever the liquid resistance demands at the speed that rate gives.
# So the controller sets a rate, not a pressure:
#   Q_set = SCFM that moves the pig at TARGET speed with gas at the AIM pressure
#           (= the pump rate that would hold the aim pressure steady at target speed).
# That alone is a self-regulating loop: below target speed the pig vacates less than Q_set
# fills, so the column builds; above it, more, so the column draws down; at the aim and at
# target the pressure holds. The aim is the floor-defending target the lean strategy already
# computes (local drive for target speed, the next station handoff, the roadmap's upcoming
# climbs, capped by MOP). The coast taper then scales Q_set toward zero when the stored
# column already covers the worst floor ahead, and below min speed Q_set goes to max rate.
# Finally the rate may change by at most injection_ramp_scfm_per_hr (default for SP alone:
# the job's target-speed rate over HOLD_RAMP_HR; with boosters, the full range over
# SMOOTH_RAMP_FULL_RANGE_HR; SMOOTH_RECOVERY_RAMP_MULT x faster below min speed; a cut
# at the MOP cap is immediate, a trip not a trim).
SMOOTH_RAMP_FULL_RANGE_HR = 2.0
SMOOTH_RECOVERY_RAMP_MULT = 4.0
# Margin (psi) above the drive that holds target speed, the controller's local face aim.
SMOOTH_TARGET_MARGIN_PSI = 10.0
# Drive-pressure setpoint: how fast the requested drive may rise toward the lean aim (psi per
# hour; cfg.drive_setpoint_slew_psi_per_hr overrides). It may fall SMOOTH_SETPOINT_DOWN_MULT
# times faster (backing the pump off is cheap, and a slow fall keeps injecting into a column
# the descent is already drawing down). A cap (MOP / max drive) applies at once.
SMOOTH_SETPOINT_SLEW_PSI_PER_HR = 60.0
SMOOTH_SETPOINT_DOWN_MULT = 2.0
# Adaptive step: the pig may advance at most this fraction of the gas column per step, so a
# short column near the launch isn't halved in pressure by one 0.1-mile step (the start-up
# stall/lurch: 0 mph, 3 mph, 0 mph...).
MAX_STEP_COLUMN_FRACTION = 0.05
# ...and while the column is shorter than this, the step may go below cfg.dt_min_hr (down to
# SMOOTH_DT_MIN_HR) so the start-up resolves: the launch charge is spent in seconds and the pig
# settles to the speed the ramping pump feeds, instead of lurching 3 mph / 0 mph / 3 mph.
STARTUP_COLUMN_MI = 1.0
SMOOTH_DT_MIN_HR = 1.0e-5
# Hold controller (smooth_injection, SP the only source): how a nitrogen pumper is run. The
# crew brings the pump up to the rate that feeds the pig at target speed at the drive the job
# needs, then holds that drive with slow, small trims: never chasing the pig's speed step by
# step, never off and back on for a dip.
# The gap between setpoint and pig face is closed over this many hours (trim gain).
HOLD_TRIM_TIME_HR = 1.0
# Floor on the trim: a gap of this many psi asks for the whole target-speed rate again.
HOLD_TRIM_RATE_PSI = 100.0
# Once the pump is off (the column coasts the pig), it restarts only when the rate asked for
# reaches this fraction of the target-speed rate, not for every small dip.
HOLD_RESTART_FRACTION = 0.25
# Default ramp limit: the job's target-speed rate, reached over this many hours.
HOLD_RAMP_HR = 2.0


# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Complete simulation configuration — all inputs in one place."""

    # --- Pipeline geometry ---
    pipe_geometry: PipeGeometry           # variable OD/WT along route
    elevation_profile: np.ndarray         # shape (N, 2): [[mp, elev_ft], ...]
    purge_start_mp: float = 0.0
    purge_end_mp: float = 236.0

    # --- Fluid ---
    fluid_sg: float = 0.85
    fluid_viscosity_cst: float = 2.7
    fluid_roughness_ft: float = 0.00015   # default pipe roughness

    # --- N2 gas ---
    n2_temperature_f: float = N2_TEMP_F_DEFAULT
    n2_initial_pressure_psig: float = 50.0   # pressure at purge start

    # --- Exit / endpoint ---
    # The MINIMUM inlet pressure the tank / final exit holds (the legacy position schedule,
    # exit_pressure_behavior, moves it between run and end; every job since has used
    # constant_run, so run == end and the schedule is a relic kept so old scenarios load).
    exit_pressure_run_psig: float = 50.0
    exit_pressure_end_psig: float = 10.0
    exit_pressure_behavior: str = 'taper_last_n_miles'
    throttle_down_miles: float = 5.0
    # How the exit (whatever is nearest downstream of the pig: a running pump's suction, the
    # BPCV, or the tank inlet) behaves when the pig would exceed max_speed_mph:
    #   'modulating' (the norm): the client's SCADA raises that inlet pressure above its
    #       minimum by just enough to hold the pig at max speed (pump slowing, tank inlet
    #       valve pinching, BPCV set point rising), up to what the device can hold; past that
    #       the pig overspeeds and the step is flagged.
    #   'fixed': the inlet pressure stays at its minimum; the pig overspeeds, flagged.
    exit_behavior: str = 'modulating'
    # The most the tank inlet / final exit can hold (psig). None = the MOP at the pig stop.
    # A pump station's limit is PumpStationConfig.max_suction_psig; the BPCV's is the set
    # point its downstream MOP allows (bpcv.compute_bpcv_set_point).
    exit_max_pressure_psig: Optional[float] = None
    # Where the liquid actually leaves (the hydraulic endpoint), when it is past the pig stop:
    # the tank inlet / final exit sits here and holds exit_pressure_run_psig as its minimum,
    # and the pig pushes the whole column out to it at its own speed (friction and terrain
    # past the stop included). None = the exit is at the pig stop (purge_end_mp).
    fluid_exit_mp: Optional[float] = None

    # --- Slack line ---
    # Lowest liquid pressure (psig) the column ahead of the pig may have at any high point;
    # the drive that can't hold it at min speed flags slack_line_risk. Negative = vacuum.
    slack_floor_psig: float = 25.0

    # --- Pig speed limits ---
    min_speed_mph: float = 0.5
    max_speed_mph: float = 6.0
    target_speed_mph: float = 3.0

    # --- MOP check ---
    mop_joints: List[MOPJoint] = field(default_factory=list)
    mop_warning_fraction: float = 0.95
    # Operating margin below MOP for the DRIVE (gas-side) ceiling. 1.0 = drive right up
    # to MOP (only the 0.95 safety bleed backstops it). Set to 0.90 to hold the pig-face
    # drive — and therefore the boosters and injection — a hard 10% below MOP at all
    # times. Scales the gas-side ceiling everywhere it is computed (roadmap + fallback),
    # so the solver, injection, and booster stages all respect the margin (no overshoot
    # that later has to be bled). Default 1.0 leaves existing scenarios unchanged.
    drive_ceiling_fraction: float = 1.0
    # How far ahead the controller reads the pressure roadmap when capping drive.
    # The pig-adjacent N2 persists behind the pig until consumed, so the cap honors
    # the LOWEST ceiling within this horizon — drawing the column down BEFORE a
    # low-MOP valley instead of over-building and venting. 0 = react at current mp.
    mop_lookahead_mi: float = 8.0

    # --- Infrastructure ---
    check_valves: List[CheckValve] = field(default_factory=list)
    booster_configs: List[BoosterConfig] = field(default_factory=list)
    pump_stations: List[PumpStationConfig] = field(default_factory=list)
    bpcv: Optional[BPCVConfig] = None

    # Explicit booster deployment override: if set, deploy EXACTLY these booster MPs (snapped
    # to the nearest booster_config) instead of the optimizer's auto-siting. None = optimizer.
    deployed_booster_mps: Optional[List[float]] = None

    # --- Injection limits ---
    max_injection_psig: float = 200.0
    max_injection_scfm: float = 5000.0
    # Smooth SP injection (see SMOOTH_RAMP_FULL_RANGE_HR). True = SP is run as a rate
    # controller (rate for target speed at the aim pressure, ramp-limited); False = the
    # earlier per-step pressure fix (on/off at the timestep). Lean strategy only:
    # pack-and-coast keeps its own deliberate pack-then-cut schedule.
    smooth_injection: bool = True
    # Max change in SP injection rate (SCFM per hour). None = max_injection_scfm /
    # SMOOTH_RAMP_FULL_RANGE_HR.
    injection_ramp_scfm_per_hr: Optional[float] = None
    # How fast the requested drive pressure may rise (psi per hour; falls 2x faster).
    # None = SMOOTH_SETPOINT_SLEW_PSI_PER_HR.
    drive_setpoint_slew_psi_per_hr: Optional[float] = None

    # Allow boosters to inject FRESH N2 (last-resort makeup) when recompression alone cannot
    # hold the pig. Default OFF: boosters recompress upstream gas only, fed by SP injection.
    allow_booster_fresh: bool = False

    # PACK-AND-COAST strategy (operator-style): if n2_budget_scf is set, hold drive near the
    # MOP ceiling (drive_mop_fraction * MOP) while injecting, until this much N2 has been
    # injected; then cut SP and let the stored compressed column do PV work to finish the run.
    # None = the lean floor-defending controller (default).
    n2_budget_scf: Optional[float] = None
    drive_mop_fraction: float = 0.9

    # FIXED RATE SCHEDULE (the steady-injection planner, engine/rate_planner.py): SP pumps
    # exactly these rates, [(hours, scfm), ...] back to back from t = 0, then stops. It
    # replaces whatever the strategy above would have pumped (lean or pack-and-coast), so the
    # crew holds a rate instead of trimming it every few minutes. The only thing that cuts
    # it is a pressure limit: SP never pumps the column past the drive cap / spread pressure
    # / MOP cap, and a step it has to hold back is flagged (SimStep.injection_held_back), as
    # the crew would have to change rate there. None = the strategy's own controller.
    injection_schedule: Optional[List[Tuple[float, float]]] = None

    # --- MAOP / drive envelope ---
    maop_psig: float = 1200.0
    max_drive_psig: float = 1000.0        # operator-chosen max N2 drive behind pig

    # --- Spread logistics ---
    # n_spreads = 0 means unlimited (every booster activates when pig passes, v29 behavior)
    n_spreads: int = 0
    mob_time_hr: float = 18.0             # travel + rig-up time per spread move (hours)

    # --- Simulation control ---
    dt_hr: float = 1.0 / 60.0            # default 1-minute timesteps
    max_steps: int = 100_000
    adaptive_dt: bool = True
    dt_min_hr: float = 1.0 / 3600.0      # 1-second minimum step
    dt_max_hr: float = 5.0 / 60.0        # 5-minute maximum step
    max_stall_hr: float = 48.0           # abort if pig stalled this long with no progress
    # Abort sooner when the pig is stalled, no booster is running or on its way, and the pig
    # face has not risen in this long: the drive is at its cap and nothing else can change.
    stuck_stall_hr: float = 2.0


# ---------------------------------------------------------------------------
# Per-timestep record
# ---------------------------------------------------------------------------

@dataclass
class SimStep:
    t_hr: float
    pig_mp: float
    pig_elevation_ft: float
    pig_speed_mph: float

    # N2 gas column
    total_scf: float
    injection_scfm: float
    injection_psig: float
    pig_face_psig: float
    segments: List[dict]   # segment_model.summary() list

    # Pressure profile (mp, psig) pairs for N2 gas side
    gas_pressure_profile: List[tuple]

    # Exit condition
    exit_psig: float
    exit_mp: float
    exit_description: str

    # MOP checks
    mop_violations: int
    mop_warnings: int
    worst_mop_mp: Optional[float]
    worst_mop_margin: Optional[float]
    mop_results: List[MOPCheckResult] = field(default_factory=list)

    # Booster states
    booster_states: List[dict] = field(default_factory=list)

    # Pump station pressures (one entry per station per timestep)
    # Each dict: {mp, name, discharge_psig, suction_psig, status}
    #   status: 'bypassed' | 'running' | 'shutdown'
    #   bypassed  — pig has passed; discharge_psig is N2 gas pressure at that location
    #   running   — pump active ahead of pig; discharge_psig is liquid HGL discharge
    #   shutdown  — pump offline, pig hasn't passed; discharge_psig is passive liquid HGL
    station_pressures: List[dict] = field(default_factory=list)

    # Pump station events
    station_shutdown_events: List[dict] = field(default_factory=list)

    # Flags
    slack_line_risk: bool = False
    meter_valve_active: bool = False      # pig at/above target speed (surplus drive)

    # Exit modulation (see SimConfig.exit_behavior). exit_psig above is what the exit held
    # this step = exit_min_psig + endpoint_added_psi + peak_hold_psi; exit_max_psig is the
    # most it could hold (inf = no limit known). overspeed: the exit ran out of room and the
    # pig ran over max_speed_mph by overspeed_mph. endpoint_added_psi is the max-speed
    # throttle; peak_hold_psi is the back-pressure that keeps a crest ahead at the slack
    # floor (the liquid past it would otherwise run away to the exit). peak_hold_short_psi:
    # what the exit couldn't hold of that (fixed exit, or past its maximum); the crest goes
    # slack and slack_line_risk is set.
    exit_min_psig: float = 0.0
    exit_max_psig: float = math.inf
    endpoint_added_psi: float = 0.0
    overspeed: bool = False
    overspeed_mph: float = 0.0
    peak_hold_psi: float = 0.0
    peak_hold_short_psi: float = 0.0

    # Liquid column flow regime at the pig's speed: Reynolds number and 'laminar' (< 2000),
    # 'transitional' (2000-4000) or 'turbulent'. Friction is Churchill (one smooth curve), so
    # this is a label for the reader, not a switch in the math.
    reynolds: float = 0.0
    flow_regime: str = ""

    # Fixed rate schedule only (SimConfig.injection_schedule): the rate the schedule called
    # for this step, and whether a pressure limit made SP pump less than that.
    scheduled_scfm: Optional[float] = None
    injection_held_back: bool = False


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

@dataclass
class SimResults:
    config: SimConfig
    steps: List[SimStep] = field(default_factory=list)
    completed: bool = False
    abort_reason: str = ""
    wall_time_s: float = 0.0
    total_scf_injected: float = 0.0       # fresh N2 injected at SP
    total_scf_booster_fresh: float = 0.0  # fresh N2 injected at booster stations
    total_scf_vented: float = 0.0   # N2 bled off to hold gas column under MOP

    @property
    def total_scf_n2(self) -> float:
        """All fresh nitrogen put into the line (SP + every booster's own injection)."""
        return self.total_scf_injected + self.total_scf_booster_fresh
    roadmap: Optional["Roadmap"] = None   # pre-run pressure corridor (feasibility + caps)
    booster_plan: Optional["BoosterSitePlan"] = None  # roadmap-driven booster siting
    spread_events: List[dict] = field(default_factory=list)
    # Each entry: {spread_id, from_mp, to_mp, reason, t_hr, arrive_at_hr}

    @property
    def times_hr(self) -> List[float]:
        return [s.t_hr for s in self.steps]

    @property
    def pig_mileposts(self) -> List[float]:
        return [s.pig_mp for s in self.steps]

    @property
    def pig_speeds_mph(self) -> List[float]:
        return [s.pig_speed_mph for s in self.steps]

    @property
    def total_scf_history(self) -> List[float]:
        return [s.total_scf for s in self.steps]

    @property
    def injection_scfm_history(self) -> List[float]:
        return [s.injection_scfm for s in self.steps]

    @property
    def pig_face_pressure_history(self) -> List[float]:
        return [s.pig_face_psig for s in self.steps]

    def time_frame_indices(self, n_frames: int) -> List[int]:
        """Step indices for an animation with frames evenly spaced in elapsed time.

        Steps are not even in time (sub-second at launch, up to 5 min later), so picking
        every k-th step spends most of the playback on the first minutes. This picks the
        step nearest each of n_frames evenly spaced times; first and last step always in.
        """
        return time_frame_indices([s.t_hr for s in self.steps], n_frames)


def time_frame_indices(times_hr: List[float], n_frames: int) -> List[int]:
    """Indices into times_hr (ascending) nearest n_frames evenly spaced times, deduplicated."""
    n = len(times_hr)
    if n == 0:
        return []
    if n <= n_frames:
        return list(range(n))
    t = np.asarray(times_hr, dtype=float)
    tgt = np.linspace(t[0], t[-1], max(2, n_frames))
    hi = np.clip(np.searchsorted(t, tgt), 1, n - 1)
    lo = hi - 1
    idx = np.where(np.abs(t[lo] - tgt) <= np.abs(t[hi] - tgt), lo, hi)
    return sorted(set(int(i) for i in idx) | {0, n - 1})


# ---------------------------------------------------------------------------
# Main simulator
# ---------------------------------------------------------------------------

def exit_end_mp(cfg) -> float:
    """Milepost of the tank inlet / final exit: the hydraulic endpoint when the liquid leaves
    past the pig stop (SimConfig.fluid_exit_mp), else the pig stop."""
    fx = getattr(cfg, 'fluid_exit_mp', None)
    if fx is not None and float(fx) > cfg.purge_end_mp:
        return float(fx)
    return float(cfg.purge_end_mp)


def compute_initial_n2_pressure(
    cfg: SimConfig,
    elevation_at: Callable[[float], float],
) -> float:
    """
    Auto-compute the N2 startup pressure needed to push the pig at target speed
    from the purge start to the first active exit point.

    First exit = first pump station (suction psig), then BPCV, then end-of-line.
    Returns a value clamped between (exit_psig + 5) and (MAOP × 0.9), and never above the
    drive cap or MAOP.
    """
    # First active exit point
    if cfg.pump_stations:
        first = min(cfg.pump_stations, key=lambda s: s.mp)
        exit_mp   = first.mp
        exit_psig = first.suction_psig
    elif cfg.bpcv:
        exit_mp   = cfg.bpcv.mp
        exit_psig = cfg.bpcv.set_point_psig
    else:
        exit_mp   = exit_end_mp(cfg)
        exit_psig = cfg.exit_pressure_run_psig

    L_ft    = max(0.0, exit_mp - cfg.purge_start_mp) * 5280.0
    od, wt  = cfg.pipe_geometry.od_wt_at(cfg.purge_start_mp)
    id_ft   = (od - 2.0 * wt) / 12.0
    v_fts   = mph_to_fts(cfg.target_speed_mph)

    friction_psi = liquid_friction_loss_psi(
        L_ft, id_ft, v_fts,
        cfg.fluid_sg, cfg.fluid_viscosity_cst, cfg.fluid_roughness_ft,
    )
    head_psi = static_head_psi(elevation_at(exit_mp) - elevation_at(cfg.purge_start_mp),
                                cfg.fluid_sg)

    p = exit_psig + friction_psi + head_psi
    p = max(exit_psig + 5.0, min(p, cfg.maop_psig * 0.9))
    # never pack the launcher past the drive cap or MOP, even when the exit alone needs more
    # (the pig then can't start, and the run reports it instead of starting over MOP)
    return float(min(p, cfg.max_drive_psig, cfg.maop_psig))


def _compute_mop_cap(
    mj_mp, mj_mop, mj_elev,
    pig_mp: float,
    exit_mp: float,
    pig_elevation_ft: float,
    od_in: float,
    wt_in: float,
    cfg: "SimConfig",
    gas_lookahead_mi: float = 20.0,
) -> float:
    """
    Highest pig-face N2 pressure (psig) the weakest joint can tolerate — the MOP
    hard ceiling. MOP is zero-tolerance, so this caps injection, booster discharge,
    AND the drive used by the pig-speed solver.

    Gas side:    min MOP of joints in the N2 column (purge_start → pig_mp), with a
                 lookahead so the face ramps DOWN before a low-MOP joint enters
                 the column rather than after.

    Liquid side: min_j [ MOP_j + friction(pig→j) + head(j vs peak ahead) ] for
                 downstream j. This is PROACTIVE — it looks ahead at the terrain
                 rather than only the pig's current elevation.

                 The static-head term uses the HIGHEST elevation between the pig and
                 joint j (a running max), not the current pig elevation. Reason: the
                 pig must climb any intervening peak, and the liquid column behind that
                 peak presses down on joint j with its full static head. So the binding
                 moment for j is when the pig sits on the upcoming peak. Capping for that
                 now means the system never builds pressure it would later have to vent
                 as the pig crests the peak and descends toward a low-elevation joint.

                 Friction is evaluated at MIN speed (a slower pig produces less friction
                 drop → higher downstream pressure → lower safe ceiling), guaranteeing
                 the cap holds at whatever speed the solver chooses, including below
                 min_speed.

    Returns math.inf when there are no joints (no constraint).
    """
    mop_cap = math.inf
    if mj_mp is None:
        return mop_cap

    # Gas side cap (scaled by the operating margin below MOP)
    g_hi = int(np.searchsorted(mj_mp, pig_mp + gas_lookahead_mi, side='right'))
    if g_hi > 0:
        mop_cap = cfg.drive_ceiling_fraction * float(np.min(mj_mop[:g_hi]))

    # Liquid side cap (joints between pig and exit), conservative min-speed friction
    pig_idx = int(np.searchsorted(mj_mp, pig_mp, side='right'))
    l_hi    = int(np.searchsorted(mj_mp, exit_mp, side='right'))
    if pig_idx < l_hi:
        lj_mps   = mj_mp  [pig_idx:l_hi]
        lj_mops  = mj_mop [pig_idx:l_hi]
        lj_elevs = mj_elev[pig_idx:l_hi]
        _D_ft = (od_in - 2.0 * wt_in) / 12.0
        _v    = mph_to_fts(cfg.min_speed_mph)
        _m    = 0.3048
        _D_m, _v_m = _D_ft * _m, _v * _m
        _rho = 999.0 * cfg.fluid_sg
        _nu  = cfg.fluid_viscosity_cst * 1e-6
        _Re  = _v_m * _D_m / max(1e-12, _nu)
        _eps = cfg.fluid_roughness_ft * _m
        _f   = darcy_friction_factor(_Re, _eps / _D_m if _D_m > 0 else 0.0)
        _fric_pft = _f / _D_m * 0.5 * _rho * _v_m**2 / 6894.757 * _m
        _L_arr    = (lj_mps - pig_mp) * 5280.0
        # Proactive lookahead: the static head pressing on joint j is set by the
        # HIGHEST point the liquid column reaches between the pig and j, not the
        # pig's current elevation. Take a running max of the downstream elevations
        # (seeded with the pig's own elevation) so an upcoming peak caps drive NOW —
        # before the system builds pressure that the peak would later make illegal.
        run_max_elev = np.maximum(np.maximum.accumulate(lj_elevs), pig_elevation_ft)
        _head_arr = (lj_elevs - run_max_elev) * cfg.fluid_sg * 62.4 / 144.0
        liq_cap   = float(np.min(lj_mops + _fric_pft * _L_arr + _head_arr))
        mop_cap   = min(mop_cap, liq_cap)

    return mop_cap


def _segment_mop_ceiling(seg_lo_mp, seg_hi_mp, mj_mp, mj_mop) -> float:
    """Minimum joint MOP (psig) over the pipe a segment occupies, [seg_lo_mp, seg_hi_mp].

    This is the highest pressure that segment of N2 may legally hold. A booster
    compressing into this segment must never target above it — that is the proactive,
    per-location gas-side cap that replaces after-the-fact venting.
    Returns math.inf when there are no joints in range (no constraint).
    """
    if mj_mp is None:
        return math.inf
    lo = int(np.searchsorted(mj_mp, seg_lo_mp, side='left'))
    hi = int(np.searchsorted(mj_mp, seg_hi_mp, side='right'))
    if hi > lo:
        return float(np.min(mj_mop[lo:hi]))
    return math.inf


def _bleed_gas_to_mop(
    segs: SegmentList,
    mj_mp, mj_mop,
    n2_temperature_f: float,
) -> float:
    """
    LAST-RESORT gas-overpressure relief. Vents N2 from any segment whose pressure
    exceeds the MOP of the pipe THAT GAS ACTUALLY SITS IN (its own weakest joint).

    This is purely a gas-side safety net and should almost never fire: the roadmap
    drive/target caps draw the column down before it can over-pressurize its own pipe.
    It deliberately does NOT enforce the downstream-liquid ceiling — that is a limit on
    how hard the pig may PRESS the liquid (handled by capping drive and pig speed), not
    a reason to vent gas. Venting gas to satisfy a liquid-side limit is exactly the
    waste this model is built to avoid, so it is kept out of here.

    Returns total SCF vented this call.
    """
    if mj_mp is None:
        return 0.0
    vented = 0.0
    n = len(segs)
    for i in range(n):
        seg = segs[i]
        lo = int(np.searchsorted(mj_mp, seg.upstream_mp,   side='left'))
        hi = int(np.searchsorted(mj_mp, seg.downstream_mp, side='right'))
        ceiling = float(np.min(mj_mop[lo:hi])) if hi > lo else math.inf
        if math.isfinite(ceiling) and seg.pressure_psig > ceiling:
            target_scf = seg.scf_at_pressure(max(0.0, ceiling))
            excess = seg.scf - target_scf
            if excess > 0:
                vented += seg.remove_scf(excess)
    return vented


def _compute_station_pressures(
    station_states: List[PumpStationState],
    pig_mp: float,
    pig_face_psig: float,
    exit_psig: float,
    exit_mp: float,
    gas_profile: List[tuple],
    od_in: float,
    wt_in: float,
    sg: float,
    viscosity_cst: float,
    roughness_ft: float,
    flow_bph: float,
    elevation_at,
    ultimate_mp: Optional[float] = None,
    ultimate_psig: Optional[float] = None,
    slack_floor_psig: float = 25.0,
) -> List[dict]:
    """
    Estimate pressure at each pump station for the current timestep.

    Bypassed stations (pig has passed): N2 gas pressure at their milepost, read from
    the step-function gas_profile.

    Running stations ahead of pig: liquid HGL discharge pressure. Computed by working
    from the exit condition backwards through the chain of running pumps. Each pump's
    discharge = pressure needed to push liquid to its downstream target (next pump
    suction or final exit), accounting for friction and static head.

    Shutdown stations ahead of pig (pump offline, pig hasn't reached them): passive
    liquid HGL pressure. Computed from pig face forward using friction and static head —
    the pig is pushing liquid through these points without pump assist.
    """
    D_ft  = (od_in - 2.0 * wt_in) / 12.0
    area  = pipe_area_ft2(od_in, wt_in)
    v_fts = bph_to_fts(flow_bph, area) if area > 0 else 0.0

    def _fric_and_head(from_mp: float, to_mp: float) -> tuple[float, float]:
        L_ft = max(0.0, to_mp - from_mp) * 5280.0
        fric = liquid_friction_loss_psi(L_ft, D_ft, v_fts, sg, viscosity_cst, roughness_ft)
        head = static_head_psi(elevation_at(to_mp) - elevation_at(from_mp), sg)
        return fric, head

    def _gas_pressure_at(mp: float) -> float:
        # Step-function lookup: largest mp in gas_profile that is <= target mp.
        # gas_profile is sorted ascending by mp.
        psig = pig_face_psig  # fallback if mp is beyond all gas profile points
        for gmp, gp in gas_profile:
            if gmp <= mp:
                psig = gp
            else:
                break
        return psig

    # --- Split stations by status ---
    running_ahead = sorted(
        [s for s in station_states if s.is_active and s.mp > pig_mp],
        key=lambda s: s.mp,
    )
    shutdown_ahead = [
        s for s in station_states
        if s.status == StationStatus.SHUT_DOWN and s.mp > pig_mp
    ]

    # --- Running pumps ahead: dynamic suction + peak-clearing discharge ---
    # A pump raises its SUCTION just enough to keep the liquid full (>= margin) over the
    # highest point UPSTREAM of it (between it and the previous anchor — pig or previous pump),
    # and DISCHARGES just enough to keep the HGL above the terrain (Tug/Sutton Mtn) all the way
    # to the next anchor (next pump suction, or the BPCV / tankage). The BPCV is NOT a pump —
    # it only sets the downstream backpressure; it never lifts the upstream HGL.
    grad = sg * 62.4 / 144.0
    margin_psi = slack_floor_psig   # keep the liquid column full over peaks (default 25 psig)

    def _peak_clear_discharge(a_mp: float, b_mp: float) -> float:
        # Min discharge pressure at a_mp keeping HGL >= terrain+margin over [a_mp, b_mp].
        # Sample finely (0.1 mi) so no sharp terrain peak between samples is missed.
        n = max(2, int(abs(b_mp - a_mp) / 0.1) + 1)
        ea, best = elevation_at(a_mp), 0.0
        for k in range(n + 1):
            x = a_mp + (b_mp - a_mp) * k / n
            fric, _ = _fric_and_head(a_mp, x)
            best = max(best, (elevation_at(x) - ea) * grad + margin_psi + fric)
        return best

    def _antislack_suction(prev_mp: float, p_mp: float) -> float:
        # Min suction at p_mp keeping HGL >= terrain+margin over the upstream [prev_mp, p_mp].
        # Sample finely (0.1 mi) so no sharp terrain peak between samples is missed.
        n = max(2, int(abs(p_mp - prev_mp) / 0.1) + 1)
        ep, best = elevation_at(p_mp), 0.0
        for k in range(n + 1):
            x = prev_mp + (p_mp - prev_mp) * k / n
            fric, _ = _fric_and_head(x, p_mp)
            best = max(best, (elevation_at(x) - ep) * grad + margin_psi - fric)
        return best

    ra = sorted(running_ahead, key=lambda s: s.mp)
    suction_by_mp: dict[float, float] = {}
    for i, st in enumerate(ra):
        prev_mp = ra[i - 1].mp if i > 0 else pig_mp
        suction_by_mp[st.mp] = max(st.config.suction_psig, _antislack_suction(prev_mp, st.mp))
    # The nearest running pump is the pig's exit; when it modulates (raises its suction to
    # hold the pig at max speed) the suction it shows is the pressure it is holding.
    if ra and abs(ra[0].mp - exit_mp) < 1e-6:
        suction_by_mp[ra[0].mp] = max(suction_by_mp[ra[0].mp], exit_psig)

    # The discharge chain ends at the ULTIMATE downstream anchor (the BPCV, or tankage) —
    # NOT the pig's near exit. The pig's exit can be the first pump itself (degenerate); a
    # pump must discharge toward what's beyond it (over Tug/Sutton to the BPCV).
    discharge_by_mp: dict[float, float] = {}
    nxt_mp = ultimate_mp if ultimate_mp is not None else exit_mp
    nxt_p  = ultimate_psig if ultimate_psig is not None else exit_psig
    for st in reversed(ra):
        fric_n, head_n = _fric_and_head(st.mp, nxt_mp)
        discharge_by_mp[st.mp] = max(_peak_clear_discharge(st.mp, nxt_mp),
                                     nxt_p + fric_n + head_n)
        nxt_mp, nxt_p = st.mp, suction_by_mp[st.mp]

    # --- Shutdown stations ahead of pig: passive liquid HGL from pig face forward ---
    passive_by_mp: dict[float, float] = {}
    for station in shutdown_ahead:
        fric, head = _fric_and_head(pig_mp, station.mp)
        passive_by_mp[station.mp] = pig_face_psig - fric - head

    # --- Assemble results ---
    out = []
    for s in sorted(station_states, key=lambda st: st.mp):
        behind_pig = s.mp <= pig_mp  # pig has passed; station now in N2 gas column
        if behind_pig:
            p = _gas_pressure_at(s.mp)
            out.append({
                'mp': s.mp, 'name': s.config.name,
                'discharge_psig': p, 'suction_psig': p,
                'status': 'bypassed',
            })
        elif s.is_active:
            # Running pump ahead of pig — dynamic suction + peak-clearing discharge
            out.append({
                'mp': s.mp, 'name': s.config.name,
                'discharge_psig': discharge_by_mp.get(s.mp, pig_face_psig),
                'suction_psig': suction_by_mp.get(s.mp, s.config.suction_psig),
                'status': 'running',
            })
        else:
            # Pump is offline, pig hasn't passed it yet — passive liquid HGL
            p = passive_by_mp.get(s.mp, pig_face_psig)
            out.append({
                'mp': s.mp, 'name': s.config.name,
                'discharge_psig': p, 'suction_psig': p,
                'status': 'shutdown',
            })
    return out


def schedule_average_scfm(schedule: List[Tuple[float, float]], t0: float, t1: float) -> float:
    """Average SP rate (SCFM) a fixed schedule [(hours, scfm), ...] calls for over [t0, t1]
    hours from the start; 0 once the schedule has run out."""
    if t1 <= t0:
        t1 = t0 + 1e-9
    scf_min = 0.0     # SCFM x hours
    start = 0.0
    for hours, scfm in schedule:
        end = start + max(0.0, float(hours))
        lo, hi = max(t0, start), min(t1, end)
        if hi > lo:
            scf_min += float(scfm) * (hi - lo)
        start = end
        if start >= t1:
            break
    return scf_min / (t1 - t0)


def simulate(cfg: SimConfig, progress_cb: Optional[Callable[[float], None]] = None,
             status_cb: Optional[Callable[[str], None]] = None) -> SimResults:
    """
    Run the purge simulation.

    Args:
        cfg:         full simulation configuration
        progress_cb: optional callback(fraction_complete) called each step
        status_cb:   optional callback(text) when the pig stalls (and while it stays stalled),
                     so a caller can show why progress isn't moving

    Returns:
        SimResults with full timestep history
    """
    t_wall_start = time.monotonic()
    results = SimResults(config=cfg)

    # --- Thin MOP joints (one-time preprocessing) ---
    # Reduces 33,000+ ILI joints to ~300–700 hydraulically critical points:
    # elevation peaks/valleys (RDP ε=3 ft), MOP step-change boundaries (≥25 psig),
    # and per-interval worst-case MOP. The full joint list stays in cfg for the
    # scenario file; only the thinned list is used during the loop.
    mop_joints = thin_mop_joints(cfg.mop_joints) if cfg.mop_joints else []

    # Rebuild BPCV downstream joints and upstream elevation array from the thinned set.
    # Both the MOP cap (downstream) and slack-line floor (upstream) benefit from reduction.
    thinned_elev_profile: Optional[np.ndarray] = None
    if cfg.bpcv is not None and mop_joints:
        from .bpcv import BCPVDownstreamJoint
        cfg.bpcv.downstream_joints = [
            BCPVDownstreamJoint(mp=j.mp, mop_psig=j.mop_psig, elevation_ft=j.elevation_ft)
            for j in mop_joints if j.mp > cfg.bpcv.mp
        ]
        # Thinned elevation profile for upstream slack-line check (pig → BPCV section)
        thinned_elev_profile = np.array(
            [[j.mp, j.elevation_ft] for j in mop_joints if j.mp <= cfg.bpcv.mp],
            dtype=float,
        ) if mop_joints else None

    # --- Pre-sort MOP joint arrays for fast per-step cap computation ---
    # Sorted numpy arrays allow O(log N) slicing each step instead of list comprehension.
    if mop_joints:
        _mj_mp   = np.array([j.mp          for j in mop_joints], dtype=float)
        _mj_mop  = np.array([j.mop_psig    for j in mop_joints], dtype=float)
        _mj_elev = np.array([j.elevation_ft for j in mop_joints], dtype=float)
        _mj_sort = np.argsort(_mj_mp)
        _mj_mp, _mj_mop, _mj_elev = _mj_mp[_mj_sort], _mj_mop[_mj_sort], _mj_elev[_mj_sort]
    else:
        _mj_mp = _mj_mop = _mj_elev = None

    # MOP of the pipe at one milepost (the lower of the two joints either side of it), from
    # the full joint list; the flat MAOP when there are no joints; inf when neither is known.
    # The default limit on how far a modulating exit can raise its inlet pressure.
    if cfg.mop_joints:
        _all_mp  = np.array([j.mp for j in cfg.mop_joints], dtype=float)
        _all_mop = np.array([j.mop_psig for j in cfg.mop_joints], dtype=float)
        _all_ord = np.argsort(_all_mp)
        _all_mp, _all_mop = _all_mp[_all_ord], _all_mop[_all_ord]
    else:
        _all_mp = _all_mop = None

    def _mop_at_mp(mp: float) -> float:
        if _all_mp is None or _all_mp.size == 0:
            return float(cfg.maop_psig) if cfg.maop_psig else math.inf
        i = int(np.searchsorted(_all_mp, mp, side='right'))
        lo = _all_mop[max(0, i - 1)]
        hi = _all_mop[min(_all_mp.size - 1, i)]
        return float(min(lo, hi))

    def _exit_max_psig(exit_min: float, device_max: Optional[float], exit_mp: float) -> float:
        """The most the exit may raise its inlet pressure to while it holds the pig at max
        speed: the device's own limit when known, else the MOP at the exit; never below the
        minimum it holds. A fixed exit never raises it (max = min)."""
        if cfg.exit_behavior == 'fixed':
            return exit_min
        m = device_max if (device_max is not None and math.isfinite(device_max)) else _mop_at_mp(exit_mp)
        return max(exit_min, float(m))

    # --- Elevation interpolator ---
    elev_arr = np.asarray(cfg.elevation_profile, dtype=float)
    elev_interp = interp1d(elev_arr[:, 0], elev_arr[:, 1], kind='linear',
                           bounds_error=False, fill_value=(elev_arr[0, 1], elev_arr[-1, 1]))
    elevation_at: Callable[[float], float] = lambda mp: float(elev_interp(mp))

    # --- Build the pre-run pressure roadmap (the corridor) ---
    # ceiling(x) = max safe pig-face drive (gas + liquid MOP limits), floor(x) = min
    # drive to avoid a stall. The controller reads ceiling looking ahead so the column
    # is drawn down before low-MOP pipe instead of over-built and vented. Where
    # floor > ceiling the route is infeasible — reported here, before the run.
    roadmap = build_roadmap(_mj_mp, _mj_mop, _mj_elev, cfg, elevation_at)
    results.roadmap = roadmap

    # --- Roadmap-driven booster siting ---
    # Decide WHICH booster stations actually earn a spread before the run: only
    # those that relieve a gas-MOP bottleneck on a climb (where SP injection / the
    # last upstream booster cannot deliver the needed drive without overpressuring
    # an upstream joint). Stations on flats and the descent are skipped — there
    # gravity drives and a booster would only build gas that must later be vented.
    # planned_booster_mps gates live activation below; an empty plan (or no
    # roadmap) falls back to the legacy "every passed station" behavior so existing
    # scenarios are unchanged when siting can't be computed.
    booster_plan: Optional[BoosterSitePlan] = None
    planned_booster_mps: Optional[set] = None
    if roadmap is not None and cfg.booster_configs:
        booster_plan = plan_booster_sites(
            roadmap,
            [b.mp for b in cfg.booster_configs],
            cfg.purge_start_mp, cfg.purge_end_mp,
        )
        results.booster_plan = booster_plan
        planned_booster_mps = {
            min((b.mp for b in cfg.booster_configs), key=lambda m: abs(m - s))
            for s in booster_plan.sites_mp
        }
        # Explicit deployment override (scenario-pinned): deploy exactly these, ignore optimizer.
        if cfg.deployed_booster_mps is not None:
            planned_booster_mps = {
                min((b.mp for b in cfg.booster_configs), key=lambda m: abs(m - s))
                for s in cfg.deployed_booster_mps
            }
            booster_plan.sites_mp = sorted(planned_booster_mps)

    # --- Auto-compute initial N2 pressure (override user-supplied value) ---
    cfg.n2_initial_pressure_psig = compute_initial_n2_pressure(cfg, elevation_at)

    # --- Initialize segment list ---
    segs = SegmentList(cfg.pipe_geometry)
    segs.initialize_from_pig_at(
        pig_mp=cfg.purge_start_mp + 0.001,
        purge_start_mp=cfg.purge_start_mp,
        initial_pressure_psig=cfg.n2_initial_pressure_psig,
    )

    # --- Initialize booster states ---
    booster_states: List[BoosterState] = [
        BoosterState(config=bc) for bc in sorted(cfg.booster_configs, key=lambda b: b.mp)
    ]
    booster_boundary_inserted: set = set()   # track which MPs have had boundaries inserted

    # --- Initialize spread logistics ---
    # Each spread starts at one of the first N booster stations (pre-positioned before purge).
    # spread_assignment: booster_mp -> BoosterSpread currently assigned there
    spread_assignment: Dict[float, BoosterSpread] = {}
    if cfg.n_spreads > 0 and booster_states:
        # Pre-position spreads at the first planned (load-bearing) stations in pig
        # order. Falls back to the first N stations when no plan is available.
        if planned_booster_mps:
            target_stations = [bs.mp for bs in booster_states
                               if bs.mp in planned_booster_mps]
        else:
            target_stations = [bs.mp for bs in booster_states]
        for i in range(min(cfg.n_spreads, len(target_stations))):
            sp = BoosterSpread(spread_id=i,
                               current_mp=target_stations[i],
                               available_at_hr=0.0)
            spread_assignment[target_stations[i]] = sp

    # --- Initialize pump station states ---
    station_states: List[PumpStationState] = [
        PumpStationState(config=pc,
                         status=StationStatus.RUNNING if getattr(pc, 'enabled', True)
                         else StationStatus.SHUT_DOWN)
        for pc in sorted(cfg.pump_stations, key=lambda s: s.mp)
    ]

    # --- Initialize BPCV ---
    bpcv_state: Optional[BPCVState] = BPCVState(config=cfg.bpcv) if cfg.bpcv else None

    # --- Check valves: sorted by mp ---
    check_valves = sorted(cfg.check_valves, key=lambda v: v.mp)

    # --- Pig solver config (updated each step for variable pipe) ---
    pig_mp = cfg.purge_start_mp + 0.001
    t_hr   = 0.0
    dt_hr  = cfg.dt_hr
    total_scf_injected = 0.0       # fresh N2 injected at SP
    total_scf_booster_fresh = 0.0  # fresh N2 injected at booster stations (own N2 source)
    total_scf_vented   = 0.0
    stall_start_t_hr: Optional[float] = None   # time when pig first stalled (None = not stalled)
    stall_face_ref: Optional[tuple] = None     # (t_hr, pig face psig) when the face last rose in a stall
    stall_status_t = -1.0                      # last stall status report (sim hr)
    prev_injection_scfm = 0.0                  # SP rate last step (smooth-injection ramp)
    if cfg.smooth_injection and cfg.n2_budget_scf is None:
        # Launch with the pumper already at rate: the crew packs the launcher to the start
        # pressure and brings the pump up to the rate that feeds the pig at target speed
        # before the pig is released. Starting the ramp from zero instead lets the tiny launch
        # charge expand, the pig drops to a crawl and the first minutes flag as slack line.
        # (With SP alone the hold controller resizes this on the first step to the rate at
        # the drive the launch needs, not the start pressure, which can be far below it.)
        _od0, _wt0 = cfg.pipe_geometry.od_wt_at(cfg.purge_start_mp)
        prev_injection_scfm = min(cfg.max_injection_scfm, scfm_from_pig_velocity(
            mph_to_fts(cfg.target_speed_mph), pipe_area_ft2(_od0, _wt0),
            psig_to_psia(cfg.n2_initial_pressure_psig), cfg.n2_temperature_f))
    drive_setpoint_psig: Optional[float] = None  # smooth controller's requested drive
    hold_ramp_scfm_per_hr: Optional[float] = None  # smooth controller's pump ramp limit

    for step_num in range(cfg.max_steps):
        pig_elevation_ft = elevation_at(pig_mp)

        # --- Ensure check valve boundaries exist as pig approaches them ---
        for cv in check_valves:
            if pig_mp > cv.mp and cv.mp > cfg.purge_start_mp:
                insert_check_valve_boundary(segs, cv)

        # --- Spread arrivals: complete mobilizations that have finished ---
        if cfg.n_spreads > 0:
            for sp in spread_assignment.values():
                if sp.in_transit and t_hr >= sp.available_at_hr:
                    sp.arrive(t_hr)

        # Booster activation is demand-driven — see block after pig speed solve.

        # --- Get pipe props at pig location (needed for flow-rate conversions below) ---
        od_in, wt_in = cfg.pipe_geometry.od_wt_at(pig_mp)
        area_ft2 = pipe_area_ft2(od_in, wt_in)

        # --- BPCV update ---
        bpcv_set_point_psig: Optional[float] = None
        bpcv_set_point_max: Optional[float] = None
        bpcv_gas_constraint: Optional[float] = None
        if bpcv_state is not None:
            bpcv_result = step_bpcv(
                bpcv_state, pig_mp,
                target_flow_bph=fts_to_bph(mph_to_fts(cfg.target_speed_mph), area_ft2),
                fluid_sg=cfg.fluid_sg,
                fluid_viscosity_cst=cfg.fluid_viscosity_cst,
                elevation_profile=thinned_elev_profile if thinned_elev_profile is not None else cfg.elevation_profile,
                upstream_od_in=od_in,
                upstream_wt_in=wt_in,
                upstream_roughness_ft=cfg.fluid_roughness_ft,
            )
            bpcv_set_point_psig = bpcv_result['set_point_psig']
            bpcv_set_point_max = bpcv_result['set_point_max_psig']
            if bpcv_result['pig_has_passed']:
                # N2 must push through BPCV set point — add gas friction from pig to BPCV
                # This is an approximation; pig_solver handles the detailed balance
                bpcv_gas_constraint = bpcv_set_point_psig

        # --- Determine exit condition for pig's liquid push ---
        # The nearest thing downstream of the pig (running pump suction / BPCV / tank inlet)
        # holds exit_psig, its MINIMUM, and when the pig would exceed max speed it modulates
        # up to exit_max (SimConfig.exit_behavior). Everything that sizes injection or decides
        # a station shutdown reads the minimum; only the speed solve and what is displayed see
        # the raised pressure, so the N2 controller never fights the throttle.
        bpcv_mp   = cfg.bpcv.mp if cfg.bpcv else None
        tankage_mp = exit_end_mp(cfg)
        exit_psig, _exit_dev_max, exit_mp, exit_desc = effective_exit_window(
            station_states, pig_mp,
            bpcv_set_point_psig, bpcv_mp,
            tankage_psig=target_exit_pressure(pig_mp, {
                'exit_pressure_run': cfg.exit_pressure_run_psig,
                'exit_pressure_end': cfg.exit_pressure_end_psig,
                'exit_pressure_behavior': cfg.exit_pressure_behavior,
            }, cfg.purge_start_mp, cfg.purge_end_mp, cfg.throttle_down_miles),
            tankage_mp=tankage_mp,
            bpcv_max_psig=bpcv_set_point_max,
            tankage_max_psig=cfg.exit_max_pressure_psig,
        )
        exit_max = _exit_max_psig(exit_psig, _exit_dev_max, exit_mp)

        # --- MOP hard ceiling (computed BEFORE the speed solve) ---
        # MOP is zero-tolerance. mop_cap is the highest pig-face N2 pressure the
        # weakest joint (gas column or downstream liquid) can hold. It caps the
        # drive the pig-speed solver may use, so when the system could supply more
        # pressure than MOP allows the pig is throttled — below min_speed if needed
        # — instead of overpressuring a joint. It also caps injection and booster
        # discharge targets further below.
        #
        # Primary source is the pre-run roadmap, read with a forward horizon so the
        # column is drawn down BEFORE a low-ceiling valley (proactive — nothing to
        # vent). _compute_mop_cap remains the fallback when no roadmap exists.
        #
        # The proactive drawdown must never starve the pig below the drive it needs to
        # keep moving NOW: cap = min(ceiling_here, max(floor_here, min_ceiling_ahead)).
        # In feasible terrain floor <= ceiling, so when a low valley looms the cap eases
        # down toward the floor (pig slows, column not over-built) but never below it
        # (no artificial stall). Only a genuinely infeasible span can force a conflict.
        if roadmap is not None:
            _ceil_here  = roadmap.ceiling_at(pig_mp)
            _floor_here = roadmap.floor_at(pig_mp)
            _ahead      = roadmap.min_ceiling_ahead(pig_mp, cfg.mop_lookahead_mi)
            mop_cap = min(_ceil_here, max(_floor_here, _ahead))
        else:
            mop_cap = _compute_mop_cap(
                _mj_mp, _mj_mop, _mj_elev,
                pig_mp, exit_mp, pig_elevation_ft, od_in, wt_in, cfg,
            )
        mop_ceiling = mop_cap if (math.isfinite(mop_cap) and mop_cap > 0) else None

        # --- Pig speed solve ---
        pig_solver_cfg = PigSolverConfig(
            od_in=od_in,
            wt_in=wt_in,
            roughness_ft=cfg.fluid_roughness_ft,
            sg=cfg.fluid_sg,
            viscosity_cst=cfg.fluid_viscosity_cst,
            min_speed_mph=cfg.min_speed_mph,
            max_speed_mph=cfg.max_speed_mph,
            target_speed_mph=cfg.target_speed_mph,
            temperature_f=cfg.n2_temperature_f,
        )
        pig_face_psig = segs.pig_face_pressure_psig()
        pig_result: PigSolverResult = solve_pig_speed(
            pig_solver_cfg, pig_mp, pig_elevation_ft,
            exit_psig, exit_mp, exit_desc,
            pig_face_psig,
            elevation_at,
            bpcv_gas_constraint_psig=bpcv_gas_constraint,
            mop_drive_ceiling_psig=mop_ceiling,
            terrain_mp=_mj_mp, terrain_elev=_mj_elev, slack_margin_psi=cfg.slack_floor_psig,
            exit_max_psig=exit_max,
        )

        # --- Activate boosters (unconditional) ---
        # Each booster needs a segment boundary so it can maintain a pressure
        # differential. Physically this is the booster's discharge check valve.
        # If no check valve already exists at the booster's MP, auto-insert one.
        #
        # With spread logistics (n_spreads > 0): a booster activates as soon as
        # the pig passes the station and a spread is present and rigged up there.
        # The booster always provides value — even when the pig is at target speed,
        # the booster compresses upstream N2 downstream so injection only needs to
        # maintain the short upstream stub at suction floor pressure (not pig-face).
        # Without spread constraints: legacy unlimited-spread mode (every station fires).
        for bs in booster_states:
            if cfg.n_spreads > 0:
                spread = spread_assignment.get(bs.mp)
                if (spread is not None and spread.is_available_at(t_hr)
                        and not bs.requested and pig_mp > bs.mp):
                    bs.requested = True
                    newly = True
                else:
                    newly = False
            elif planned_booster_mps is not None and bs.mp not in planned_booster_mps:
                # Roadmap says this station is not load-bearing (flat/descent) —
                # don't fire it. Firing here only builds gas that must later vent.
                newly = False
            else:
                # Unlimited spreads (legacy): activate immediately when pig passes
                newly = activate_booster_if_pig_passed(bs, pig_mp)

            if newly and bs.mp not in booster_boundary_inserted:
                if not any(abs(existing_cv.mp - bs.mp) < 0.001 for existing_cv in check_valves):
                    bcv = CheckValve(mp=bs.mp, name=f"{bs.config.name} boundary")
                    insert_check_valve_boundary(segs, bcv)
                    check_valves.append(bcv)
                    check_valves.sort(key=lambda v: v.mp)
                booster_boundary_inserted.add(bs.mp)

        # --- Adaptive timestep ---
        _ramp_scfm_per_hr = (cfg.injection_ramp_scfm_per_hr
                             if cfg.injection_ramp_scfm_per_hr is not None
                             else cfg.max_injection_scfm / SMOOTH_RAMP_FULL_RANGE_HR)
        if cfg.adaptive_dt:
            if pig_result.pig_speed_mph > 0:
                dt_hr = 0.1 / max(0.001, pig_result.pig_speed_mph)   # 0.1-mile steps
            else:
                dt_hr = cfg.dt_hr
            _dt_min = cfg.dt_min_hr
            if cfg.smooth_injection and cfg.n2_budget_scf is None:
                # Keep each step small against the gas column behind the pig: the pig may
                # advance at most MAX_STEP_COLUMN_FRACTION of the column per step, and while
                # the column is short (start-up) one step's injection may add at most that
                # fraction of the column's SCF, with the step floor relaxed so it resolves.
                # Without this the launch charge is spent in one step (pig 3 mph, then
                # 0 mph, then 3 mph...) instead of settling to the speed the pump feeds.
                _col_mi = max(0.0, pig_mp - cfg.purge_start_mp)
                if pig_result.pig_speed_mph > 0:
                    dt_hr = min(dt_hr, MAX_STEP_COLUMN_FRACTION * _col_mi
                                / max(0.001, pig_result.pig_speed_mph))
                if _col_mi < STARTUP_COLUMN_MI:
                    _dt_min = SMOOTH_DT_MIN_HR
                    _col_scf = sum(sg.scf for sg in segs.segments)
                    _rate_est = min(cfg.max_injection_scfm, prev_injection_scfm
                                    + SMOOTH_RECOVERY_RAMP_MULT * _ramp_scfm_per_hr * cfg.dt_hr)
                    if _rate_est > 0 and _col_scf > 0:
                        dt_hr = min(dt_hr, MAX_STEP_COLUMN_FRACTION * _col_scf / (60.0 * _rate_est))
            dt_hr = max(_dt_min, min(dt_hr, cfg.dt_max_hr))
        else:
            dt_hr = cfg.dt_hr

        # --- Advance pig ---
        d_miles     = pig_result.pig_speed_mph * dt_hr
        new_pig_mp  = pig_mp + d_miles
        delta_vol   = segs.advance_pig(new_pig_mp)   # ft³ vacated by pig

        # --- Compute required injection ---
        # Injection must maintain the most-upstream segment above all booster suction floors
        min_suction_floor = 0.0
        for bs in booster_states:
            if bs.requested:
                min_suction_floor = max(min_suction_floor, bs.config.suction_min_psig)

        inj_seg = segs.injection_segment()
        inj_vol_ft3  = inj_seg.volume_ft3
        # Deficit: how much SCF we need to keep injection segment at floor pressure
        scf_at_floor = scf_from_pressure_volume(psig_to_psia(min_suction_floor), inj_vol_ft3, cfg.n2_temperature_f)
        scf_deficit  = max(0.0, scf_at_floor - inj_seg.scf)
        _smooth = cfg.smooth_injection and cfg.n2_budget_scf is None
        _rate_control = _smooth and not any(bs.requested and bs.mp < pig_mp
                                            for bs in booster_states)

        # Fill pressure determines how hard injection pushes.
        #
        # Meter valve active (pig at target speed): throttle to the minimum face pressure
        # needed to sustain current speed + a small margin.
        #
        # Drive-limited with boosters running: injection only needs to supply the booster
        # suction floor. The booster chain handles downstream pressure — injecting to
        # pig_face_psig would wastefully over-pressurize the upstream segment.
        #
        # Drive-limited with no boosters: injection is the sole pressure source; target
        # is pig face pressure (maintain what we have, booster-chain can't help here).
        #
        # Stalled (speed=0), no boosters: inject at max rate — the only way to build
        # pig face pressure is to keep pushing gas in from origin.
        is_stalled = (pig_result.pig_speed_mph == 0.0)

        # --- Patience: defend the FLOOR (min speed), do not chase TARGET speed ---
        # A pig riding below target speed but at/above min speed is the correct, leanest
        # plan — minimum drive at the pig face lays down the leanest column behind it, i.e.
        # the least total N2. Climbing a hill slowly on the floor is not an emergency.
        # The only thing worth defending is min speed (slack-line risk); only THEN do we
        # escalate drive toward the ceiling. Below `below_min` we are patient: target the
        # minimum face pressure (+ small margin), never rated discharge / MOP.
        below_min = pig_result.slack_line_risk or is_stalled

        # Minimum pig face needed to sustain the pig's current motion (= the floor: exit
        # pressure + friction + static head at the solved speed). On a climb where the pig
        # rides min speed this IS the min-speed floor. The exit's MINIMUM, not what a
        # modulating exit is holding to slow the pig: injection must never build to push
        # through the throttle (the throttle would only close harder).
        _min_face_psig = (pig_result.exit_min_psig
                          + pig_result.liquid_friction_psi
                          + pig_result.static_head_psi)

        if below_min and min_suction_floor > 0:
            # BELOW MIN SPEED (slack-line risk) with boosters: the current drive (already
            # MOP-capped) cannot hold min speed. Ramp booster output toward rated discharge
            # to recover, still bounded by mop_cap below. The only place we escalate.
            fill_pressure_psig = min_suction_floor
            pig_face_target_psig = max(
                (bs.config.discharge_psig for bs in booster_states if bs.requested),
                default=pig_face_psig,
            )
        elif min_suction_floor > 0:
            # PATIENT with boosters: hold the pig face at the LOCAL floor (+ margin). Do NOT
            # ramp to rated discharge to chase target speed, and do NOT pre-build to the
            # worst-ahead floor (that over-builds the whole stretch) — the coast gate below
            # handles climbs by simply not coasting when one is near. Injection stub only
            # needs the suction floor; the front booster is capped here (SCF/advance ∝ P).
            fill_pressure_psig = min_suction_floor
            pig_face_target_psig = _min_face_psig + 20.0
        elif _smooth and not is_stalled:
            # SMOOTH, no boosters: the aim is the drive that holds target speed (+ a small
            # margin), whichever side of target the pig is on. The split below (hold current
            # pressure under target / throttle to the min face over it) flipped the demand
            # every time the speed crossed target: SP banged between zero and full flow and
            # the pig speed saw-toothed with it.
            fill_pressure_psig = pig_result.drive_for_target_psig + SMOOTH_TARGET_MARGIN_PSI
            pig_face_target_psig = fill_pressure_psig
        elif pig_result.meter_valve_active and not is_stalled:
            # No boosters, pig at/above target: injection IS the pig face — throttle to the
            # minimum needed + margin.
            fill_pressure_psig = _min_face_psig + 20.0
            pig_face_target_psig = fill_pressure_psig
        else:
            # No boosters, coasting below target (or stalled): maintain current pig face and
            # ride it — do not build to chase target speed.
            fill_pressure_psig = pig_face_psig
            pig_face_target_psig = fill_pressure_psig

        # --- Transition lookahead: pre-build face to survive the next station shutdown ---
        #
        # Without this, injection targets only the *current* exit (e.g., NW suction 1 mile
        # ahead at 55 psig). When NW's 1-mile limit fires, pig suddenly must push 52 miles
        # to LS — far beyond current face pressure — and stalls.
        #
        # Fix: at all times, ensure face >= minimum needed to push from pig's current position
        # to the station AFTER the current exit target, at minimum speed. This means injection
        # continuously pre-builds the pressure cushion required for each upcoming handoff.
        if min_suction_floor == 0.0:
            _bpcv_mp_tl   = cfg.bpcv.mp if cfg.bpcv else None
            if _bpcv_mp_tl is not None and pig_mp < _bpcv_mp_tl:
                _ult_mp_tl   = _bpcv_mp_tl
                _ult_psig_tl = bpcv_set_point_psig if bpcv_set_point_psig is not None else cfg.exit_pressure_run_psig
            else:
                _ult_mp_tl   = exit_end_mp(cfg)
                _ult_psig_tl = cfg.exit_pressure_run_psig

            _cur_exit_sta = next_active_station(station_states, pig_mp)
            if _cur_exit_sta is not None:
                _after = sorted(
                    [s for s in station_states if s.is_active and s.mp > _cur_exit_sta.mp],
                    key=lambda s: s.mp,
                )
                _post_mp   = _after[0].mp                    if _after else _ult_mp_tl
                _post_psig = _after[0].config.suction_psig   if _after else _ult_psig_tl
                _D_ft_tl   = (od_in - 2.0 * wt_in) / 12.0
                _v_min_tl  = mph_to_fts(cfg.min_speed_mph)
                _L_tl      = max(0.0, _post_mp - pig_mp) * 5280.0
                _fric_tl   = liquid_friction_loss_psi(
                    _L_tl, _D_ft_tl, _v_min_tl,
                    cfg.fluid_sg, cfg.fluid_viscosity_cst, cfg.fluid_roughness_ft,
                )
                _head_tl   = static_head_psi(
                    elevation_at(_post_mp) - pig_elevation_ft, cfg.fluid_sg,
                )
                _transition_floor = max(0.0, _post_psig + _fric_tl + _head_tl)
                fill_pressure_psig     = max(fill_pressure_psig,     _transition_floor)
                pig_face_target_psig   = max(pig_face_target_psig,   _transition_floor)

        # --- Proactive, CAPACITY-DERIVED drive target (the no-slack mandate) ------------
        # AIM the pig face at the worst upcoming peak-clearing floor, projected back to here
        # at the fastest pressure-build slope the equipment can actually sustain — not at the
        # peak-blind exit-only `_min_face_psig`, and not over a guessed fixed horizon. The pig
        # face is built by the pig-adjacent booster recompressing the upstream column forward
        # (limited by its throughput), fed by SP; when no booster is behind the pig yet, SP is
        # the sole source. Converting that mass rate to a drive-build slope (psi/mile) and
        # projecting each future floor back along it (roadmap.capacity_projected_floor) gives
        # the EXACT lead distance to start building: a fast build discounts distant climbs
        # (build just-in-time), a slow build starts early. If even the max slope can't reach a
        # floor in time, the speed solver lets the pig slow rather than go slack (an equipment
        # limit, not a modeling fudge).
        _front_bs = max((bs for bs in booster_states if bs.requested and bs.mp < pig_mp),
                        key=lambda b: b.mp, default=None)
        _booster_behind = _front_bs is not None
        if roadmap is not None:
            _area = math.pi / 4.0 * ((od_in - 2.0 * wt_in) / 12.0) ** 2
            if _booster_behind:
                _build_scfm = _front_bs.config.max_flow_scfm     # booster relays forward (limiter)
                _bay_len_mi = max(0.1, pig_mp - _front_bs.mp)     # pig-face bay it pressurizes
            else:
                _build_scfm = cfg.max_injection_scfm             # SP is the sole source
                _bay_len_mi = max(0.1, pig_mp - cfg.purge_start_mp)
            _bay_vol = _bay_len_mi * 5280.0 * _area
            _p_psia = psig_to_psia(max(pig_face_psig, 0.0))
            _scf_per_psi = max(1e-6,
                scf_from_pressure_volume(_p_psia + 1.0, _bay_vol, cfg.n2_temperature_f)
                - scf_from_pressure_volume(_p_psia, _bay_vol, cfg.n2_temperature_f))
            _dP_dt_max = _build_scfm * 60.0 / _scf_per_psi        # psi per hour
            _v_build   = max(pig_result.pig_speed_mph, cfg.min_speed_mph)
            _dP_dx_max = _dP_dt_max / _v_build                    # psi per mile of travel
            _target = roadmap.capacity_projected_floor(pig_mp, _dP_dx_max)
            if not _booster_behind and not _rate_control:
                # (Under the smooth drive-pressure controller the setpoint follows the
                # capacity projection alone: it asks for the climb's drive when the pump can
                # build it in time, and holds the column lean until then.)
                # Pre-first-booster, SP is the sole source and can't pressurize a long column
                # quickly, so the capacity projection discounts distant climbs to ~0 (it "gives
                # up"). But the right play is to build EARLY — from mile zero while the column is
                # short — and carry it forward, so the pig arrives at the first station with drive
                # already up instead of catching up after it sheds. So target the worst upcoming
                # floor directly and let SP build toward it at max from the start.
                _target = max(_target, roadmap.max_floor_ahead(pig_mp, 80.0))
            pig_face_target_psig = max(pig_face_target_psig, _target)
            if not _booster_behind:    # SP itself must build the column to the target
                fill_pressure_psig = max(fill_pressure_psig, _target)

        # --- PACK-AND-COAST: pack the line hot until the N2 budget is spent ---
        # While injecting (budget not yet spent), aim the drive at drive_mop_fraction * MOP
        # (the gas-side ceiling). The MOP cap below still clips it back before a low-MOP bay
        # ahead. Once the budget is reached, SP cuts (further down) and the stored column coasts.
        if cfg.n2_budget_scf is not None and roadmap is not None \
                and total_scf_injected < cfg.n2_budget_scf:
            _pack = cfg.drive_mop_fraction * roadmap.ceiling_at(pig_mp)
            pig_face_target_psig = max(pig_face_target_psig, _pack)
            fill_pressure_psig   = max(fill_pressure_psig,   _pack)
            # The CONNECTED N2 column behind the pig cannot be packed above its OWN weakest joint
            # — the bay-based ceiling misses a lower-MOP joint further back in the same column,
            # which is exactly what trips the gas-side safety bleed (a 1-psi overshoot vented as
            # ~48k SCF over 55 mi). Cap pack + fill at drive_mop_fraction * min(MOP behind pig).
            if _mj_mp is not None:
                _behind = _mj_mop[_mj_mp <= pig_mp]
                if _behind.size:
                    _gas_cap = cfg.drive_mop_fraction * float(np.min(_behind))
                    pig_face_target_psig = min(pig_face_target_psig, _gas_cap)
                    fill_pressure_psig   = min(fill_pressure_psig,   _gas_cap)

        # --- Apply MOP hard ceiling to injection / pig-face targets ---
        # mop_cap was computed before the speed solve (and already capped the drive
        # the solver was allowed to use). Here it also caps the pressure injection
        # and the booster chain aim for, so the actual pig-face pressure relaxes
        # down to the ceiling rather than overpressuring a joint.
        if math.isfinite(mop_cap) and mop_cap > 0:
            fill_pressure_psig   = min(fill_pressure_psig,   mop_cap)
            pig_face_target_psig = min(pig_face_target_psig, mop_cap)

        # SCF to fill the volume vacated by pig advance.
        # When boosters run, this mass enters the injection stub, is compressed by the
        # booster chain, and fills the expanding pig face volume. Mass is conserved through
        # the chain, so the injection amount must be calculated at pig face target pressure
        # (not at the stub fill pressure, which is much lower).
        # SP injects the gas MASS that fills the volume vacated by the pig — this is the
        # primary, continuous N2 source. When boosters are active they RECOMPRESS this SP
        # gas forward (free — no new molecules) to hold drive on the climbs; SP still has to
        # supply the mass. (Booster fresh N2 is a brief last-resort only — see allow_fresh
        # below.) So SP carries the majority of total N2, with boosters supplemental — as in
        # the reference, where SP injects continuously and LS/HW fire big but briefly.
        scf_to_fill_new_vol = scf_from_pressure_volume(
            psig_to_psia(pig_face_target_psig), delta_vol, cfg.n2_temperature_f
        )
        scf_inject = scf_deficit + scf_to_fill_new_vol

        # Drive-limited with NO booster behind the pig (incl. pre-first-booster): SP is the
        # sole pressure source, so pressurize the injection column to fill_pressure to build
        # the pig face directly. (Gated on a booster actually being behind the pig, not on the
        # scenario having zero boosters — pre-NW the pig has none behind it even though the run
        # uses boosters, and previously the build never fired there, leaving the column slack.)
        if _rate_control:
            # --- SMOOTH DRIVE-PRESSURE CONTROLLER (SP the only source; see SMOOTH_* above) ---
            # Drive pressure drives the pig. The engine requests a drive-pressure SETPOINT
            # that moves slowly (slew-limited toward the lean aim: local drive for target
            # speed, next station handoff, roadmap climbs, MOP cap), and the nitrogen pump
            # trims its rate slowly toward delivering it (see HOLD_* above): the rate that
            # feeds the pig at target speed at the setpoint, plus a gentle trim on the
            # setpoint error, then the ramp limit below. Above the setpoint the pump backs off
            # and the stored column coasts the pig; below it the pump builds. Once off, it
            # stays off until it's really needed (HOLD_RESTART_FRACTION).
            _aim = pig_face_target_psig
            if drive_setpoint_psig is None:
                drive_setpoint_psig = max(_aim, pig_face_psig, 0.0)
            _slew = (cfg.drive_setpoint_slew_psi_per_hr
                     if cfg.drive_setpoint_slew_psi_per_hr is not None
                     else SMOOTH_SETPOINT_SLEW_PSI_PER_HR) * dt_hr
            drive_setpoint_psig = min(max(_aim, drive_setpoint_psig - _slew * SMOOTH_SETPOINT_DOWN_MULT),
                                      drive_setpoint_psig + _slew)
            if math.isfinite(mop_cap) and mop_cap > 0:
                drive_setpoint_psig = min(drive_setpoint_psig, mop_cap)   # a cap is immediate
            # Feed-forward: the rate that feeds the pig at TARGET speed with gas at the
            # setpoint. It moves only as the setpoint (and pipe size) moves, never with the
            # pig's speed from one step to the next.
            _q_ff = scfm_from_pig_velocity(mph_to_fts(cfg.target_speed_mph), area_ft2,
                                           psig_to_psia(drive_setpoint_psig), cfg.n2_temperature_f)
            # Trim: close the gap between the setpoint and the pig face over
            # HOLD_TRIM_TIME_HR, using the column's own size (SCF per psi), so a long column
            # is trimmed as gently as a short one.
            _col_vol = sum(sg.volume_ft3 for sg in segs.segments)
            _p_face_psia = psig_to_psia(max(pig_face_psig, 0.0))
            _scf_per_psi = max(1e-6, scf_from_pressure_volume(_p_face_psia + 1.0, _col_vol, cfg.n2_temperature_f)
                               - scf_from_pressure_volume(_p_face_psia, _col_vol, cfg.n2_temperature_f))
            _trim_hr = HOLD_TRIM_TIME_HR
            if below_min or pig_result.pig_speed_mph < cfg.min_speed_mph:
                _trim_hr /= SMOOTH_RECOVERY_RAMP_MULT     # under min speed: close the gap faster
            # ...and never weaker than HOLD_TRIM_RATE_PSI: a short launch column takes almost
            # no gas to pressurize, but the rate it is fed still has to cover the gap.
            _q_trim = (drive_setpoint_psig - pig_face_psig) * max(
                _scf_per_psi / (60.0 * _trim_hr),
                _q_ff / HOLD_TRIM_RATE_PSI * HOLD_TRIM_TIME_HR / _trim_hr)
            _q_set = _q_ff + _q_trim
            if prev_injection_scfm <= 0.0 and _q_set < HOLD_RESTART_FRACTION * _q_ff:
                _q_set = 0.0   # once off, the pump stays off until it's really needed again
            if hold_ramp_scfm_per_hr is None:
                # The pump's ramp limit, sized to this job: the target-speed rate at the
                # first setpoint, reached over HOLD_RAMP_HR (unless the scenario sets one).
                hold_ramp_scfm_per_hr = (cfg.injection_ramp_scfm_per_hr
                                         if cfg.injection_ramp_scfm_per_hr is not None
                                         else max(_q_ff, 100.0) / HOLD_RAMP_HR)
                # Launch: the crew brings the pump up to that rate before releasing the pig.
                prev_injection_scfm = min(cfg.max_injection_scfm, _q_ff)
            scf_inject = max(0.0, _q_set) * dt_hr * 60.0
        elif not pig_result.meter_valve_active and not _booster_behind:
            target_scf = inj_seg.scf_at_pressure(fill_pressure_psig)
            scf_inject = max(scf_inject, target_scf - inj_seg.scf)

        # Stalled with no booster behind: inject at max rate — the only way to build pig-face
        # pressure and recover when there is no booster to relay it forward. Never past the
        # drive cap: without it a pig that can't move (exit + head above the cap) had gas
        # pumped in without limit, to absurd pig-face pressures.
        _stall_cap = min(mop_cap if (math.isfinite(mop_cap) and mop_cap > 0) else math.inf,
                         cfg.max_drive_psig)
        if is_stalled and not _booster_behind and pig_face_psig < _stall_cap:
            scf_inject = max(scf_inject, cfg.max_injection_scfm * dt_hr * 60.0)

        # --- COAST: ride the stored column instead of injecting more ---
        # If the gas already behind the pig exceeds the worst drive the NEXT STRETCH will
        # demand, SP injection is unnecessary — the compressed column does PV-work driving
        # the pig as it expands into the vacated volume (boosters recompress it forward).
        # This is the reference's "shut off N2, expansion will keep the pig going." It stops
        # the descent over-build: instead of SP topping the pig face to a pressure that then
        # sits in the line at the end, the high climb column is drawn DOWN to the floor.
        #
        # We compare against max_floor_ahead (the highest floor over a lookahead horizon),
        # NOT the local floor — so the pig keeps enough cushion for the worst upcoming climb
        # and does not coast down into a stall. On a genuine descent the floor stays low
        # ahead, so coasting continues and the high climb column is harvested down.
        #
        # RAMPED, not on/off: injection scales linearly from full (pig face at/below the
        # worst-ahead floor) to zero (a band above it). The abrupt cut was what stalled the
        # pig — it coasted to empty, then injection couldn't recover fast enough into a climb.
        # The taper resumes injection gradually as the column draws down, smoothing recovery.
        if roadmap is not None and not below_min and cfg.n2_budget_scf is None \
                and not _rate_control:
            floor_ahead = roadmap.max_floor_ahead(pig_mp, COAST_HORIZON_MI)
            over = pig_face_psig - floor_ahead
            if over >= COAST_RAMP_BAND_PSI:
                coast_frac = 0.0                       # well above floor — full coast
            elif over <= 0.0:
                coast_frac = 1.0                       # at/below floor — full injection
            else:
                coast_frac = 1.0 - over / COAST_RAMP_BAND_PSI
            scf_inject *= coast_frac

        # Cap by max rate
        max_scf_step = cfg.max_injection_scfm * dt_hr * 60.0
        scf_inject = min(max(0.0, scf_inject), max_scf_step)

        # Smooth: the SP rate may move at most the ramp from the previous step's rate — the
        # operator trims the pumper, never slams it (also applied to lean runs with boosters).
        if _smooth:
            _ramp = (hold_ramp_scfm_per_hr if (_rate_control and hold_ramp_scfm_per_hr is not None)
                     else _ramp_scfm_per_hr)
            if below_min or pig_result.pig_speed_mph < cfg.min_speed_mph:
                _ramp *= SMOOTH_RECOVERY_RAMP_MULT       # start-up / recovery: bring the pump up fast
            _want = scf_inject / max(1e-12, dt_hr * 60.0)
            _lo = prev_injection_scfm - _ramp * dt_hr
            _hi = prev_injection_scfm + _ramp * dt_hr
            if math.isfinite(mop_cap) and mop_cap > 0 and pig_face_psig >= mop_cap:
                _lo = 0.0   # at the MOP cap: cut at once, never ramp gas into it
            _rate = min(max(_want, _lo), _hi, cfg.max_injection_scfm)
            scf_inject = max(0.0, _rate) * dt_hr * 60.0

        # A stalled pig with nothing behind it: don't pump the column past the drive cap.
        if is_stalled and not _booster_behind and math.isfinite(_stall_cap):
            scf_inject = min(scf_inject, max(0.0, inj_seg.scf_at_pressure(_stall_cap) - inj_seg.scf))

        # PACK-AND-COAST: once the N2 budget is spent, SP is OFF — the stored compressed column
        # does PV work (boosters may still recompress it forward) to finish the run.
        if cfg.n2_budget_scf is not None and total_scf_injected >= cfg.n2_budget_scf:
            scf_inject = 0.0

        # FIXED RATE SCHEDULE: SP pumps the scheduled rate (its average over this step), and
        # nothing else, except where that would push the column past a pressure limit.
        scheduled_scfm: Optional[float] = None
        injection_held_back = False
        if cfg.injection_schedule is not None:
            scheduled_scfm = min(cfg.max_injection_scfm,
                                 schedule_average_scfm(cfg.injection_schedule, t_hr, t_hr + dt_hr))
            scf_inject = scheduled_scfm * dt_hr * 60.0
            _p_cap = min(cfg.max_injection_psig, cfg.max_drive_psig,
                         mop_cap if (math.isfinite(mop_cap) and mop_cap > 0) else math.inf)
            if math.isfinite(_p_cap) and scf_inject > 0:
                _room = max(0.0, inj_seg.scf_at_pressure(_p_cap) - inj_seg.scf)
                if scf_inject > _room + 1e-6:
                    injection_held_back = scf_inject - _room > 0.01 * scf_inject
                    scf_inject = _room

        inj_seg.add_scf(scf_inject)
        total_scf_injected += scf_inject

        # Compute injection pressure (the first segment's current pressure)
        injection_psig = inj_seg.pressure_psig
        injection_scfm = scf_inject / max(1e-12, dt_hr * 60.0)
        prev_injection_scfm = injection_scfm

        # --- Step boosters ---
        # The pig-adjacent (front) booster gets a discharge cap at the floor target so it
        # holds the pig face at the minimum needed pressure (leanest column). Earlier
        # boosters recompress-only and self-limit to the forward MOP ceiling (mop_cap).
        # The cap is applied whenever we are PATIENT (pig at >= min speed). Only when the
        # pig is genuinely below min speed (slack-line recovery) do we uncap the front
        # booster so it can ramp toward rated discharge (still bounded by mop_cap) to
        # restore min speed. Chasing target speed never uncaps anything.
        if (not below_min) and min_suction_floor > 0:
            last_active_mp = max(
                (bs.mp for bs in booster_states if bs.requested and bs.mp < pig_mp),
                default=-1.0,
            )
        else:
            last_active_mp = -1.0  # uncap only during genuine below-min recovery (or no boosters)

        active_mps = active_booster_mps(booster_states)
        # The pig-adjacent (front) booster — largest-MP requested booster behind the pig —
        # is the only one allowed to inject FRESH N2 (last resort). Its downstream segment is
        # the pig-face bay, so its fresh makeup drives the pig directly. Upstream boosters
        # recompress-only (relay existing gas forward).
        front_booster_mp = max(
            (bs.mp for bs in booster_states if bs.requested and bs.mp < pig_mp),
            default=-1.0,
        )
        booster_step_results = []
        for bs in booster_states:
            if bs.mp < pig_mp:  # only boosters the pig has passed
                # A run_at_max booster is never floor-throttled: it drops the pig-adjacent
                # lean cap and targets the forward MOP ceiling (below), so it holds max flow
                # and pre-builds drive instead of chasing the minimum pig-face pressure.
                is_pig_adjacent = (last_active_mp >= 0 and abs(bs.mp - last_active_mp) < 0.001
                                   and not bs.config.run_at_max)
                tgt_discharge = pig_face_target_psig if is_pig_adjacent else None
                # Per-booster PROACTIVE MOP cap, looking ahead along the gas's FORWARD
                # PATH. A booster's gas does not stay in its immediate downstream
                # segment — as intervening booster boundaries merge while the pig
                # advances, that gas flows forward and eventually occupies every stretch
                # of pipe between the booster and the pig. So the binding limit is the
                # MINIMUM MOP over the whole path [booster -> pig]. Storing gas any higher
                # guarantees it will later sit in pipe rated below it and have to be
                # relieved. Capping here means the column is never over-built in the first
                # place — the pig simply slows (the speed solver allows sub-min speed)
                # where terrain/MOP cannot support full drive, instead of building
                # pressure that must be vented.
                local_cap = _segment_mop_ceiling(bs.mp, pig_mp, _mj_mp, _mj_mop)
                # FLOOR-BIASED: every booster stage honors the pig-face forward ceiling
                # (mop_cap), not just the pig-adjacent one. In a connected gas column the
                # pressure is ~uniform, so an upstream stage that builds its segment above
                # the forward ceiling simply pre-loads gas that the pig will drag into
                # lower-MOP pipe and have to vent. Capping ALL stages at mop_cap keeps the
                # whole column lean and drawn down ahead of a low-MOP valley — the
                # reference model's strategy (a low N2 column, never over-built, that
                # rides expansion through climbs rather than venting). This also closes
                # the drive-limited hole where last_active_mp = -1 left every booster
                # uncapped against the forward lookahead.
                if math.isfinite(mop_cap) and mop_cap > 0:
                    local_cap = min(local_cap, mop_cap)
                if math.isfinite(local_cap) and local_cap > 0:
                    tgt_discharge = min(tgt_discharge, local_cap) if tgt_discharge is not None \
                                    else local_cap
                # Fresh N2 is a LAST-RESORT, below-min-speed recovery tool — NOT a way to
                # hold the pig face at the floor. On a descent gravity keeps the pig fast, so
                # below_min stays False, fresh never fires, and the high climb column expands
                # forward to drive the pig (coast mode) — ending the line lean. Fresh only
                # fires at the front booster when the pig genuinely cannot hold min speed.
                bsr = step_booster(bs, segs, dt_hr, pig_face_psig,
                                   target_discharge_psig=tgt_discharge,
                                   allow_fresh=(cfg.allow_booster_fresh and below_min
                                                and abs(bs.mp - front_booster_mp) < 1e-9))
                booster_step_results.append({
                    'mp': bs.mp,
                    'name': bs.config.name,
                    **bsr,
                })
                total_scf_booster_fresh += bsr.get('scf_fresh_injected', 0.0)
        active_mps = active_booster_mps(booster_states)

        # --- Release spreads from spent booster stations ---
        # Spreads move forward when:
        #   1. Their booster shuts down (suction too low or no SCF to transfer)
        #   2. Proactive: pig is close enough to the next uncovered station that the
        #      spread must leave NOW to arrive before the pig (mob_time + 2h margin).
        if cfg.n_spreads > 0:
            covered_mps = set(spread_assignment.keys())

            for mp in list(spread_assignment.keys()):
                if mp not in spread_assignment:
                    continue  # already released this iteration
                spread = spread_assignment[mp]
                if spread.in_transit:
                    continue

                # Find next uncovered booster station ahead. Only move spreads to
                # planned (load-bearing) stations — skip flat/descent stations the
                # roadmap left out, so the limited spreads go where they relieve a
                # real MOP bottleneck.
                next_target = None
                for next_bs in sorted(booster_states, key=lambda b: b.mp):
                    if (next_bs.mp > mp and next_bs.mp not in covered_mps
                            and (planned_booster_mps is None
                                 or next_bs.mp in planned_booster_mps)):
                        next_target = next_bs.mp
                        break
                if next_target is None:
                    continue  # no forward station to move to

                # Forced release: booster at this station shut down
                booster_shut_down = any(
                    abs(bsr['mp'] - mp) < 0.001
                    and bsr['shutoff_reason'] in ('suction_too_low', 'no_scf_to_transfer')
                    for bsr in booster_step_results
                )

                # Proactive release: pig has passed this station and the spread must
                # leave NOW or it will miss the pig at next_target.
                # Use actual pig speed (floor = target/2) so the spread won't release
                # while the pig is stalled or slow — it stays and lets the booster run.
                # When the pig recovers toward target speed, the timing naturally re-arms.
                effective_speed = max(pig_result.pig_speed_mph, cfg.target_speed_mph * 0.5)
                t_to_next = (next_target - pig_mp) / effective_speed
                # Also require pig to have traveled a minimum distance past this station
                # before we release, so the booster gets at least a few hours of service.
                min_hold_miles = max(5.0, cfg.mob_time_hr * cfg.target_speed_mph / 6.0)
                proactive_release = (
                    pig_mp > mp
                    and pig_mp < next_target
                    and pig_mp - mp >= min_hold_miles
                    and t_to_next <= cfg.mob_time_hr + 2.0
                )

                if booster_shut_down or proactive_release:
                    reason = 'suction_shutoff' if booster_shut_down else 'proactive'
                    del spread_assignment[mp]
                    covered_mps.discard(mp)
                    spread_assignment[next_target] = spread
                    covered_mps.add(next_target)
                    spread.mobilize_to(next_target, t_hr, cfg.mob_time_hr)
                    results.spread_events.append({
                        'spread_id': spread.spread_id,
                        'from_mp': mp,
                        'to_mp': next_target,
                        'reason': reason,
                        't_hr': t_hr,
                        'arrive_at_hr': spread.available_at_hr,
                    })
                    for old_bs in booster_states:
                        if abs(old_bs.mp - mp) < 0.001:
                            old_bs.requested = False
                            break

        # --- Check valve cascade merges ---
        evaluate_check_valves(segs, check_valves, active_mps)

        # --- Last-resort gas-overpressure relief ---
        # Pure gas-side safety net: vents only a segment that exceeds the MOP of its
        # OWN pipe. The roadmap drive/target caps should keep this from firing; any
        # venting here flags a spot the proactive drawdown could not fully prevent.
        scf_vented = _bleed_gas_to_mop(segs, _mj_mp, _mj_mop, cfg.n2_temperature_f)
        total_scf_vented += scf_vented
        # Pig-face pressure may have dropped after the bleed; refresh for the MOP
        # check and step record below so they reflect the relieved state.
        pig_face_psig = segs.pig_face_pressure_psig()

        # --- Pump station shutdowns ---
        # Ultimate endpoint for hydraulic necessity check: BPCV (if upstream) or tankage
        if bpcv_mp is not None and pig_mp < bpcv_mp:
            _ult_psig = bpcv_set_point_psig if bpcv_set_point_psig is not None else cfg.exit_pressure_run_psig
            _ult_mp   = bpcv_mp
        else:
            _ult_psig = cfg.exit_pressure_run_psig
            _ult_mp   = exit_end_mp(cfg)

        # Cap effective pig-face at the injection-rate-limited sustainable pressure.
        # The initial N2 fill at 900 psig is transient — once the pig moves, injection
        # alone can only sustain P = Q_inj * 14.7 / (60 * v_tgt * A).  Using the raw
        # 900 psig peak causes all stations to appear hydraulically unnecessary at t=0.
        _v_tgt = mph_to_fts(cfg.target_speed_mph)
        _inj_floor_psia = cfg.max_injection_scfm * ATM_PSI / max(1e-9, 60.0 * _v_tgt * area_ft2)
        _inj_floor_psig = max(0.0, _inj_floor_psia - ATM_PSI)
        _face_for_shutdown = min(pig_face_psig, _inj_floor_psig)

        shutdown_events = evaluate_shutdowns(
            station_states, pig_mp, _face_for_shutdown,
            ultimate_endpoint_psig=_ult_psig,
            ultimate_endpoint_mp=_ult_mp,
            flow_bph=fts_to_bph(mph_to_fts(cfg.target_speed_mph), area_ft2),
            od_in=od_in, wt_in=wt_in,
            sg=cfg.fluid_sg, viscosity_cst=cfg.fluid_viscosity_cst,
            roughness_ft=cfg.fluid_roughness_ft,
            elevation_at=elevation_at,
            sim_time_hr=t_hr,
            terrain_mp=_mj_mp, terrain_elev=_mj_elev, slack_margin_psi=cfg.slack_floor_psig,
        )

        # --- MOP check and station pressures ---
        gas_profile = build_gas_pressure_profile(segs.summary())
        # Ultimate downstream anchor for the pump discharge chain: the BPCV (its set point)
        # while the pig is upstream of it, otherwise tankage at the route end.
        if cfg.bpcv is not None and pig_mp < cfg.bpcv.mp:
            _ult_mp = cfg.bpcv.mp
            _ult_p  = bpcv_set_point_psig if bpcv_set_point_psig is not None else cfg.exit_pressure_run_psig
        else:
            _ult_mp = exit_end_mp(cfg)
            _ult_p  = cfg.exit_pressure_run_psig
        station_pressures = _compute_station_pressures(
            station_states, pig_mp, pig_face_psig,
            pig_result.exit_psig - pig_result.peak_hold_psi, exit_mp, gas_profile,
            od_in, wt_in,
            cfg.fluid_sg, cfg.fluid_viscosity_cst, cfg.fluid_roughness_ft,
            # Size the station hydraulics at the ACTUAL flow (the pig's speed) so the
            # suction/discharge are consistent with the friction the HGL is drawn at.
            flow_bph=fts_to_bph(mph_to_fts(max(0.0, pig_result.pig_speed_mph)), area_ft2),
            elevation_at=elevation_at,
            ultimate_mp=_ult_mp, ultimate_psig=_ult_p,
            slack_floor_psig=cfg.slack_floor_psig,
        )
        mop_liq = check_mop_liquid_side(
            pig_mp, pig_face_psig, mop_joints,
            pig_result.exit_psig, exit_mp,
            fts_to_bph(mph_to_fts(pig_result.pig_speed_mph), area_ft2),
            cfg.fluid_sg, cfg.fluid_viscosity_cst, cfg.fluid_roughness_ft,
            cfg.mop_warning_fraction,
            pig_elevation_ft=pig_elevation_ft,
        )
        mop_gas = check_mop_gas_side(
            pig_mp, cfg.purge_start_mp, gas_profile, mop_joints, cfg.mop_warning_fraction,
        )
        all_mop = mop_liq + mop_gas
        mop_sum = mop_summary(all_mop)

        # --- Record step ---
        step = SimStep(
            t_hr=t_hr,
            pig_mp=pig_mp,
            pig_elevation_ft=pig_elevation_ft,
            pig_speed_mph=pig_result.pig_speed_mph,
            total_scf=segs.total_scf(),
            injection_scfm=injection_scfm,
            injection_psig=injection_psig,
            pig_face_psig=pig_face_psig,
            segments=segs.summary(),
            gas_pressure_profile=gas_profile,
            exit_psig=pig_result.exit_psig,
            exit_mp=exit_mp,
            exit_description=exit_desc,
            mop_violations=mop_sum['n_violations'],
            mop_warnings=mop_sum['n_warnings'],
            worst_mop_mp=mop_sum['worst_violation_mp'],
            worst_mop_margin=mop_sum['worst_violation_margin'],
            mop_results=all_mop,
            booster_states=booster_step_results,
            station_pressures=station_pressures,
            station_shutdown_events=shutdown_events,
            slack_line_risk=pig_result.slack_line_risk or pig_result.peak_hold_short_psi > 0.0,
            meter_valve_active=pig_result.meter_valve_active,
            exit_min_psig=pig_result.exit_min_psig,
            exit_max_psig=exit_max,
            endpoint_added_psi=pig_result.endpoint_added_psi,
            peak_hold_psi=pig_result.peak_hold_psi,
            peak_hold_short_psi=pig_result.peak_hold_short_psi,
            overspeed=pig_result.overspeed,
            overspeed_mph=pig_result.overspeed_mph,
            scheduled_scfm=scheduled_scfm,
            injection_held_back=injection_held_back,
        )
        step.reynolds = liquid_reynolds((od_in - 2.0 * wt_in) / 12.0,
                                        mph_to_fts(pig_result.pig_speed_mph), cfg.fluid_viscosity_cst)
        step.flow_regime = flow_regime(step.reynolds) if step.reynolds > 0 else ""
        results.steps.append(step)

        # --- Progress callback ---
        if progress_cb:
            frac = (pig_mp - cfg.purge_start_mp) / max(1e-6, cfg.purge_end_mp - cfg.purge_start_mp)
            progress_cb(min(1.0, frac))

        # --- Advance time and pig ---
        t_hr   += dt_hr
        pig_mp  = new_pig_mp

        # --- Termination ---
        if pig_mp >= cfg.purge_end_mp:
            results.completed = True
            break

        if pig_result.pig_speed_mph <= 0.0 and step_num > 10:
            if stall_start_t_hr is None:
                stall_start_t_hr = t_hr
            stall_duration_hr = t_hr - stall_start_t_hr
            if stall_face_ref is None or pig_face_psig > stall_face_ref[1] + 1.0:
                stall_face_ref = (t_hr, pig_face_psig)
            no_help = not any(bs.requested or bs.running for bs in booster_states)
            if status_cb and t_hr - stall_status_t >= 0.25:
                stall_status_t = t_hr
                status_cb(f"Pig stalled at MP {pig_mp:.2f} for {stall_duration_hr:.1f} h "
                          f"(pig face {pig_face_psig:.0f} psig, needs to beat {exit_psig:.0f} psig exit at MP {exit_mp:.1f})")
            if no_help and t_hr - stall_face_ref[0] >= cfg.stuck_stall_hr:
                results.abort_reason = (
                    f"Pig can't move at MP {pig_mp:.2f}: the pig face is at {pig_face_psig:.0f} psig and can't "
                    f"go higher (drive cap or N2 budget), which is not enough to push the liquid to the "
                    f"{exit_psig:.0f} psig exit at MP {exit_mp:.1f}. Lower the exit pressure, raise the drive "
                    f"cap if MOP allows, or add a booster or a downstream pump station. See the pre-run check.")
                break
            if stall_duration_hr >= cfg.max_stall_hr:
                # Determine whether the stall is a flow bottleneck or pressure issue
                flow_limited_boosters = [
                    bsr for bsr in booster_step_results
                    if bsr.get('running') and bsr.get('flow_limited')
                ]
                if flow_limited_boosters:
                    stations = ', '.join(bsr.get('name', f"MP {bsr['mp']:.2f}")
                                        for bsr in flow_limited_boosters)
                    results.abort_reason = (
                        f"Pig stalled — booster throughput is the bottleneck at: {stations}. "
                        f"Spread SCFM capacity is the limiting factor; add compressors to the spread."
                    )
                else:
                    results.abort_reason = (
                        f"Pig stalled for {stall_duration_hr:.1f} hr — "
                        f"insufficient drive pressure (pig face {pig_face_psig:.0f} psig, "
                        f"exit {exit_psig:.0f} psig at MP {exit_mp:.1f})"
                    )
                break
        else:
            if stall_start_t_hr is not None and status_cb:
                status_cb("")   # moving again
            stall_start_t_hr = None  # reset if pig starts moving again
            stall_face_ref = None

    results.total_scf_injected = total_scf_injected
    results.total_scf_booster_fresh = total_scf_booster_fresh
    results.total_scf_vented = total_scf_vented
    results.wall_time_s = time.monotonic() - t_wall_start
    return results
