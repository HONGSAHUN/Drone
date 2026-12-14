"""Test scenarios for ALTHOLD with a given aircraft layout.

Each scenario flies a scripted pilot: a manual take-off to a set height (the pilot holds
height by eye, modelled as a lagged PD loop on true height), then ALTHOLD is switched on and
the scenario's event happens. Results are scored on true height against the ALTHOLD target.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .model import hover_trim
from .sim import Disturbance, Inputs, SimResult, Simulator


class ManualPilot:
    """Throttle by eye: PD + slow I on true height, 0.2 s reaction lag, stick rate limited."""

    def __init__(self, hover_stick: float, height: Callable[[float], float], lag_s: float = 0.2):
        self.hover = hover_stick
        self.height = height
        self.stick = 1000.0
        self.i = 0.0
        self.lag = lag_s
        self.t_prev = 0.0

    def __call__(self, t: float, s: dict) -> float:
        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t
        e = self.height(t) - s["z"]
        self.i = min(max(self.i + 8.0 * e * dt, -80.0), 80.0)
        want = self.hover + 90.0 * e - 70.0 * s["vz"] + self.i
        if s["z"] <= 0.01 and self.height(t) > 0.05:
            want = max(want, self.hover + 120.0)       # firm take-off
        want = min(max(want, 1000.0), 1900.0)
        a = dt / (self.lag + dt)
        target = self.stick + a * (want - self.stick)
        step = 1500.0 * dt                             # max stick speed (units/s)
        self.stick = min(max(target, self.stick - step), self.stick + step)
        return self.stick


@dataclass
class Scenario:
    key: str
    title: str
    description: str
    duration: float
    engage_t: float
    pilot_factory: Callable
    disturb: Callable | None = None
    window: tuple = (0.0, 0.0)        # scoring window (s)
    params: dict = field(default_factory=dict)


def _ramp_height(h, t_up=1.5):
    return lambda t: 0.0 if t < 0.5 else min(h, h * (t - 0.5) / 3.0)


def make_scenarios(hover_stick: float, ap_hover: float, deadband: float) -> dict[str, Scenario]:
    """hover_stick: rcCommand the pilot uses for a level hover; ap_hover: ap_hover_throttle."""
    centre = ap_hover   # stick centred in the ALTHOLD deadband = no target change

    def pilot_engage(h=3.0, t_on=8.0, after="centre", events=()):
        def factory():
            mp = ManualPilot(hover_stick, _ramp_height(h))
            state = {"latched": None}

            def pilot(t, s):
                inp = Inputs()
                if t < t_on:
                    inp.throttle = mp(t, s)
                    return inp
                inp.althold = True
                if after == "keep":
                    if state["latched"] is None:
                        state["latched"] = mp.stick
                    inp.throttle = state["latched"]
                else:
                    inp.throttle = centre
                for (t0, t1, kind, val) in events:
                    if t0 <= t < t1:
                        if kind == "throttle":
                            inp.throttle = val
                        elif kind == "pitch":
                            inp.pitch_deg = val
                        elif kind == "roll":
                            inp.roll_deg = val
                return inp
            return pilot
        return factory

    def gust(t0, t1, w):
        return lambda t: Disturbance(wind=(0.0, 0.0, w if t0 <= t < t1 else 0.0))

    hi = ap_hover + deadband * (2000 - ap_hover)
    climb_stick = hi + 0.5 * (2000 - hi)
    sc = {
        "engage_centre": Scenario(
            "engage_centre", "engage, stick centred",
            "Manual climb to 3 m, ALTHOLD on at 8 s, stick moved to ap_hover_throttle (deadband centre).",
            30.0, 8.0, pilot_engage(after="centre"), None, (8.0, 30.0)),
        "engage_keep": Scenario(
            "engage_keep", "engage, stick left at manual hover",
            "As engage_centre, but the stick stays where the pilot hovered manually; outside the deadband the target moves.",
            30.0, 8.0, pilot_engage(after="keep"), None, (8.0, 30.0)),
        "climb_step": Scenario(
            "climb_step", "stick climb",
            "In ALTHOLD, stick above the deadband (half way to full) from 12 to 13.5 s, then centred.",
            30.0, 8.0, pilot_engage(after="centre", events=((12.0, 13.5, "throttle", climb_stick),)), None,
            (13.5, 30.0)),
        "forward_tilt": Scenario(
            "forward_tilt", "forward tilt 20 deg",
            "In ALTHOLD, pitch 20 deg nose down from 12 to 15 s, then level.",
            30.0, 8.0, pilot_engage(after="centre", events=((12.0, 15.0, "pitch", 20.0),)), None, (12.0, 30.0)),
        "downdraft": Scenario(
            "downdraft", "downdraft 3 m/s",
            "In ALTHOLD, 3 m/s downward air mass from 12 to 13.5 s.",
            30.0, 8.0, pilot_engage(after="centre"), gust(12.0, 13.5, -3.0), (12.0, 30.0)),
        "low_engage": Scenario(
            "low_engage", "engage at 0.6 m",
            "Manual climb to 0.6 m only, ALTHOLD on at 8 s. Sensitive to the near-ground baro error model.",
            25.0, 8.0, pilot_engage(h=0.6, after="centre"), None, (8.0, 25.0)),
        "long_hover": Scenario(
            "long_hover", "2 min hover",
            "ALTHOLD for 2 min; battery sag is taken up by the I term.",
            128.0, 8.0, pilot_engage(after="centre"), None, (8.0, 128.0)),
    }
    return sc


def score(res: SimResult, sc: Scenario) -> dict:
    d, t = res.data, res.t
    w = (t >= sc.window[0]) & (t <= sc.window[1])
    tgt = d["target"]
    valid = w & ~np.isnan(tgt)
    out = {}
    if valid.any():
        # The target lives in the FC's baro frame, which carries the baro bias. Score the
        # true height against the height the pilot intended: height at engage plus however
        # far the target has been moved since.
        k0 = int(np.argmax(~np.isnan(tgt)))
        intended = d["z"][k0] + (tgt - tgt[k0])
        err = d["z"][valid] - intended[valid]
        out["err_rms_m"] = float(np.sqrt(np.mean(err ** 2)))
        out["err_max_m"] = float(np.max(np.abs(err)))
        out["target_drift_m"] = float(tgt[valid][-1] - tgt[valid][0])
        # estimate error: what the FC thinks vs truth
        est_err = d["alt_est"][valid] - d["z"][valid]
        out["fc_estimate_err_rms_m"] = float(np.sqrt(np.mean((est_err - np.mean(est_err)) ** 2)))
        k = np.argmax(valid)
        # height change in the first 3 s after the window starts (engage transient)
        w3 = valid & (t <= t[k] + 3.0)
        out["first3s_excursion_m"] = float(np.max(np.abs(d["z"][w3] - d["z"][k])))
        out["final_I"] = float(d["ap_I"][valid][-1])
        out["I_max_abs"] = float(np.max(np.abs(d["ap_I"][valid])))
        out["throttle_mean"] = float(np.nanmean(d["throttle"][valid]))
    out["min_height_m"] = float(np.min(d["z"][w])) if w.any() else None
    outs = np.vstack([d["out1"], d["out2"], d["out3"], d["out4"]])
    out["max_motor_out"] = float(np.max(outs[:, w])) if w.any() else None
    out["sat_pct"] = res.meta.get("saturation_pct")
    out["ground_strike"] = 1.0 if res.meta.get("ground_strike_t") is not None else 0.0
    out["v_end"] = float(d["vbat"][-1])
    out["soc_used"] = float(d["soc"][0] - d["soc"][-1])
    return out


def run_scenario(sim: Simulator, sc: Scenario, seeds: int = 3) -> tuple[SimResult, dict]:
    """Run with `seeds` different baro-noise realisations (the same ones for every layout).

    Metrics are medians over the seeds, except worst cases: lowest height and largest error.
    The returned time series is seed 0.
    """
    first = None
    all_scores = []
    for k in range(max(seeds, 1)):
        res = sim.run(sc.duration, sc.pilot_factory(), sc.disturb, seed=1000 + k)
        all_scores.append(score(res, sc))
        if first is None:
            first = res
    agg = {}
    for key in all_scores[0]:
        vals = [s[key] for s in all_scores if s.get(key) is not None]
        if not vals:
            agg[key] = None
        elif key in ("min_height_m",):
            agg[key] = float(np.min(vals))
        elif key in ("err_max_m", "max_motor_out", "I_max_abs", "first3s_excursion_m", "ground_strike"):
            agg[key] = float(np.max(vals))
        else:
            agg[key] = float(np.median(vals))
    agg["seeds"] = len(all_scores)
    agg["min_height_each_seed"] = [s.get("min_height_m") for s in all_scores]
    return first, agg
