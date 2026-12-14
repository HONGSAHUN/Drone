"""python -m altsim <command>

  run        STUDY.toml [--out DIR] [--scenarios a,b] [--runs N] [--calib-logs LOG...] [--mass 0.9]
             writes DIR/report.html, DIR/png/*.png, DIR/metrics.csv (one row per run)
  trim       STUDY.toml                  mass, CG, hover outputs, ap_hover_throttle
  calibrate  LOG... --mass 0.9 [--out calib.json]
  presets                                part presets
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from .components import PRESETS, mass_properties
from .config import load_study
from .model import flight_time_estimate, hover_trim
from .montecarlo import run_study
from .scenarios import make_scenarios


def _statics(variants):
    out = []
    for v in variants:
        mp = mass_properties(v.parts)
        out.append({"mp": mp, "trim": hover_trim(mp, v.params), "flight": flight_time_estimate(mp, v.params)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m altsim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("study")
    p.add_argument("--out", default="altsim_out")
    p.add_argument("--scenarios", default=None)
    p.add_argument("--runs", type=int, default=None, help="Monte Carlo runs per scenario and layout")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--calib-logs", nargs="*", default=None)
    p.add_argument("--mass", type=float, default=None, help="mass the calibration logs were flown at [kg]")
    p = sub.add_parser("trim")
    p.add_argument("study")
    p = sub.add_parser("calibrate")
    p.add_argument("logs", nargs="+")
    p.add_argument("--mass", type=float, default=None)
    p.add_argument("--out", default="calib.json")
    sub.add_parser("presets")
    a = ap.parse_args(argv)

    if a.cmd == "presets":
        for k, v in PRESETS.items():
            print(f"{k:22s} {v.get('mass_g', '?'):>6} g  {str(v.get('size_mm')):>16} mm  {v.get('note', '')}")
        return 0
    if a.cmd == "calibrate":
        from .calibrate import calibrate, save
        save(calibrate(a.logs, a.mass), a.out)
        print(a.out)
        return 0

    study, variants = load_study(a.study)
    statics = _statics(variants)
    print(f"{'':3s}{'layout':44s}{'m g':>6s}{'CGx mm':>8s}{'hover out %':>24s}{'head %':>8s}{'T/W':>6s}"
          f"{'ap set':>8s}{'ap est':>8s}{'min':>6s}")
    for k, (v, st) in enumerate(zip(variants, statics)):
        mp, tr = st["mp"], st["trim"]
        print(f"({chr(97 + k)}){v.name[:43]:44s}{mp.mass*1000:6.0f}{mp.cg[0]*1000:8.1f}"
              f"{' '.join(f'{o*100:5.1f}' for o in tr['out']):>24s}{tr['headroom']*100:8.0f}{tr['tw_max']:6.2f}"
              f"{v.params.bf.ap_hover_throttle:8.0f}{tr['ap_hover_throttle']:8.0f}{st['flight']['hover_minutes']:6.1f}")
    if a.cmd == "trim":
        return 0

    keys = a.scenarios.split(",") if a.scenarios else study.get("scenarios")
    all_keys = list(make_scenarios(1400, 1400, 0.2))
    keys = keys or all_keys
    bad = [k for k in keys if k not in all_keys]
    if bad:
        print(f"unknown scenario(s) {bad}; choose from {all_keys}", file=sys.stderr)
        return 1
    mc_cfg = dict(study.get("montecarlo", {}))
    if a.runs:
        mc_cfg["runs"] = a.runs
    t0 = time.time()
    mc, mc_cfg = run_study(variants, keys, mc_cfg, workers=a.workers)
    print(f"{time.time() - t0:.0f} s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("w", newline="") as fh:
        w = None
        for v in variants:
            for k in keys:
                for i, m in enumerate(mc[v.name][k]["metrics"]):
                    row = {"layout": v.name, "scenario": k, "run": i, **{kk: vv for kk, vv in m.items()
                                                                          if not isinstance(vv, list)}}
                    if w is None:
                        w = csv.DictWriter(fh, fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
    cal = None
    if a.calib_logs:
        from .calibrate import calibrate
        cal = calibrate(a.calib_logs, a.mass)
    from .report import write_report
    sc = make_scenarios(1400, 1400, 0.2)
    write_report(study, variants, statics, {k: sc[k] for k in keys}, mc, mc_cfg, out / "report.html", cal, out / "png")
    print(out / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
