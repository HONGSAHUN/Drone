import numpy as np

from altsim.components import Part, airframe_parts, make_part, mass_properties
from altsim.model import SimParams, hover_trim
from altsim.scenarios import make_scenarios, run_scenario
from altsim.sim import Simulator


def test_parallel_axis_two_points():
    parts = [Part("a", 1.0, pos_m=(0.1, 0, 0)), Part("b", 1.0, pos_m=(-0.1, 0, 0))]
    mp = mass_properties(parts)
    assert np.allclose(mp.cg, 0)
    assert np.isclose(mp.inertia[1, 1], 2 * 1.0 * 0.1 ** 2)
    assert np.isclose(mp.inertia[0, 0], 0.0)


def test_symmetric_hover_trim_is_equal_and_matches_log():
    sp = SimParams()
    parts = airframe_parts(sp.geom.wheelbase_m) + [make_part({"preset": "battery_4s_1550", "pos_mm": (0, 0, 45)})]
    mp = mass_properties(parts)
    assert abs(mp.mass - 0.9) < 1e-9
    tr = hover_trim(mp, sp)
    assert np.allclose(tr["out"], tr["out"][0], atol=1e-6)
    # the logs hovered at 38.7 % with 900 g
    assert abs(tr["hover_throttle"] - 0.387) < 0.02


def test_forward_cg_loads_front_motors():
    sp = SimParams()
    parts = airframe_parts(sp.geom.wheelbase_m) + [make_part({"preset": "point_mass", "mass_g": 200, "pos_mm": (80, 0, 0)})]
    tr = hover_trim(mass_properties(parts), sp)
    front = tr["out"][[1, 3]].mean()
    rear = tr["out"][[0, 2]].mean()
    assert front > rear + 0.05


def test_althold_holds_with_correct_hover_and_climbs_with_high_hover():
    sp = SimParams()
    sp.baro.enable_rotor_effects = False
    parts = airframe_parts(sp.geom.wheelbase_m) + [make_part({"preset": "battery_4s_1550"})]
    mp = mass_properties(parts)
    tr = hover_trim(mp, sp)
    sp.bf.ap_hover_throttle = round(tr["ap_hover_throttle"])
    sc = make_scenarios(1000 + 1000 * tr["hover_throttle"], sp.bf.ap_hover_throttle, 0.2)["engage_centre"]
    _, good = run_scenario(Simulator(mp, sp), sc, seeds=1)
    assert good["err_rms_m"] < 0.5 and good["ground_strike"] == 0
    sp.bf.ap_hover_throttle = round(tr["ap_hover_throttle"]) + 135
    sc = make_scenarios(1000 + 1000 * tr["hover_throttle"], sp.bf.ap_hover_throttle, 0.2)["engage_centre"]
    _, bad = run_scenario(Simulator(mp, sp), sc, seeds=1)
    assert bad["first3s_excursion_m"] > 3.0
