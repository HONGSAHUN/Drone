"""Monte Carlo evaluation: every scenario is flown N times per layout with dispersed parameters.

Dispersions (defaults below, override in the study file under [montecarlo]):
  baro noise realisation      new seed per run
  kt_pct                      thrust coefficient, uniform +-3 %
  tau_pct                     motor time constant, uniform +-20 %
  mass_g                      unmodelled mass at the CG, uniform +-20 g
  soc                         battery state of charge at start, uniform 0.85..0.98
  baro_rotor_pct              amplitude of the fitted near-ground baro error, uniform +-50 %

The same N dispersion draws are used for every layout, so differences between layouts are
not sampling noise. Runs are spread over processes.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .components import Part, mass_properties
from .model import hover_trim
from .scenarios import make_scenarios, score
from .sim import Simulator

DEFAULT_DISPERSION = {"runs": 20, "kt_pct": 3.0, "tau_pct": 20.0, "mass_g": 20.0, "soc": (0.85, 0.98),
                      "baro_rotor_pct": 50.0}

TRACE_KEYS = ("z", "target", "alt_est", "throttle", "out_max", "ap_I")


@dataclass
class Draw:
    seed: int
    kt: float
    tau: float
    mass_g: float
    soc: float
    baro_rotor: float


def draws(cfg: dict, seed0: int = 1000) -> list[Draw]:
    rng = np.random.default_rng(seed0)
    n = int(cfg["runs"])
    out = [Draw(seed0, 1.0, 1.0, 0.0, float(np.mean(cfg["soc"])), 1.0)]      # run 0 = nominal
    for k in range(1, n):
        out.append(Draw(seed0 + k,
                        1 + rng.uniform(-1, 1) * cfg["kt_pct"] / 100,
                        1 + rng.uniform(-1, 1) * cfg["tau_pct"] / 100,
                        rng.uniform(-1, 1) * cfg["mass_g"],
                        rng.uniform(*cfg["soc"]),
                        1 + rng.uniform(-1, 1) * cfg["baro_rotor_pct"] / 100))
    return out


def _apply(parts, sp, d: Draw):
    sp = copy.deepcopy(sp)
    sp.prop = replace(sp.prop, kt_g_per_rpm2=sp.prop.kt_g_per_rpm2 * d.kt)
    sp.motor = replace(sp.motor, tau_s=sp.motor.tau_s * d.tau)
    sp.battery = replace(sp.battery, soc_start=d.soc)
    sp.baro = replace(sp.baro, ground_m=sp.baro.ground_m * d.baro_rotor, wash_m=sp.baro.wash_m * d.baro_rotor)
    parts = list(parts)
    if abs(d.mass_g) > 1e-9:
        mp0 = mass_properties(parts)
        parts.append(Part("dispersion mass", d.mass_g / 1000.0, pos_m=tuple(mp0.cg)))
    return parts, sp


def _job(args):
    parts, sp, key, d, hover_stick, deadband, record_hz = args
    parts, sp = _apply(parts, sp, d)
    mp = mass_properties(parts)
    sc = make_scenarios(hover_stick, sp.bf.ap_hover_throttle, deadband)[key]
    res = Simulator(mp, sp).run(sc.duration, sc.pilot_factory(), sc.disturb, seed=d.seed, record_hz=record_hz)
    met = score(res, sc)
    dd = res.data
    tr = {"z": dd["z"], "target": dd["target"], "alt_est": dd["alt_est"], "throttle": dd["throttle"],
          "out_max": np.max(np.vstack([dd["out1"], dd["out2"], dd["out3"], dd["out4"]]), axis=0), "ap_I": dd["ap_I"]}
    return res.t, {k: v.astype(np.float32) for k, v in tr.items()}, met, (res if d.kt == 1.0 and d.mass_g == 0 else None)


def run_study(variants, keys, cfg: dict | None = None, record_hz: float = 50.0, workers: int | None = None,
              progress=print):
    """Return {variant_name: {scenario_key: {"t", "traces", "metrics", "nominal"}}}."""
    cfg = {**DEFAULT_DISPERSION, **(cfg or {})}
    ds = draws(cfg)
    workers = workers or max(1, (os.cpu_count() or 2))
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for v in variants:
            mp = mass_properties(v.parts)
            tr0 = hover_trim(mp, v.params)
            hover_stick = 1000 + 1000 * tr0["hover_throttle"]
            dead = v.params.bf.alt_hold_deadband / 100.0
            out[v.name] = {}
            for key in keys:
                jobs = [(v.parts, v.params, key, d, hover_stick, dead, record_hz) for d in ds]
                res = list(ex.map(_job, jobs))
                t = res[0][0]
                n = min(len(r[0]) for r in res)
                traces = {k: np.vstack([r[1][k][:n] for r in res]) for k in TRACE_KEYS}
                out[v.name][key] = {"t": t[:n], "traces": traces, "metrics": [r[2] for r in res],
                                    "nominal": res[0][3]}
            progress(f"{v.name}: {len(keys)} scenarios x {len(ds)} runs")
    return out, cfg


def summarise(metrics: list[dict]) -> dict:
    """median and 5th/95th percentiles per metric; probability for ground strikes."""
    keys = metrics[0].keys()
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metrics if isinstance(m.get(k), (int, float)) and m.get(k) is not None],
                        dtype=float)
        if not len(vals):
            continue
        if k == "ground_strike":
            out["p_strike"] = float(vals.mean())
        else:
            out[k] = (float(np.median(vals)), float(np.percentile(vals, 5)), float(np.percentile(vals, 95)))
    return out
