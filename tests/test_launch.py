"""Lean (smooth-injection) launch: the N2 pump is at rate when the pig is released, so the pig
starts at target speed instead of stalling while the pump ramps up from zero."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from purge_sim.data.scenario import load_scenario                      # noqa: E402
from purge_sim.engine.config_builder import build_sim_config          # noqa: E402
from purge_sim.engine.simulator import simulate                       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_lean_launch_starts_at_target_speed_without_slack_flags():
    sc = load_scenario(os.path.join(ROOT, "scenarios", "CHS_LaurelAllendale", "laurel_allendale_3mph.json"))
    cfg = build_sim_config(sc.inputs)
    assert cfg.smooth_injection and cfg.n2_budget_scf is None
    steps = simulate(cfg).steps
    launch = [s for s in steps if s.pig_mp - cfg.purge_start_mp < 0.25]
    assert min(s.pig_speed_mph for s in launch) >= cfg.min_speed_mph
    assert not any(s.slack_line_risk for s in launch)


def _rates(steps):
    return [(s.t_hr, s.injection_scfm) for s in steps]


def test_lean_pump_never_goes_off_and_back_on():
    """A nitrogen pumper holds the drive with slow trims: once it is off (the column coasts
    the pig home) it stays off, and it is never slammed between rates."""
    for rel in (("CHS_TipvilleSantaRita_East10", "tipville_east10_3mph.json"),
                ("MedBow", "medbow_sinclair_bartlett.json")):
        cfg = build_sim_config(load_scenario(os.path.join(ROOT, "scenarios", *rel)).inputs)
        rates = _rates(simulate(cfg).steps)
        on = [q > 0.5 for _, q in rates]
        assert on[0], rel
        first_off = next((i for i, x in enumerate(on) if not x), None)
        if first_off is not None:
            assert not any(on[first_off:]), f"{rel}: pump restarted after going off"
        # No step-to-step slams: over any half hour the rate moves less than the
        # spread's full range.
        for (t0, q0), (t1, q1) in zip(rates, rates[1:]):
            if t1 - t0 > 0:
                assert abs(q1 - q0) <= cfg.max_injection_scfm * max(t1 - t0, 1e-3) + 1.0, rel
