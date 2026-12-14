"""python -m bblog <command> ...

  report  LOG... [--out DIR] [--mass 0.9] [--wheelbase 0.225] [--kt 1.55e-6] [--mincheck 1050]
          writes DIR/report.html, DIR/png/<log>_<figure>.png, DIR/summary.json, DIR/checks.csv
  json    LOG... [--out summary.json]          analysis summary as JSON
  csv     LOG    [--out-dir csv/]              decoded frames as CSV (one file per log in the file)
  info    LOG...                               header summary and decode statistics
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .analysis import AnalysisConfig, analyze_many, jsonable
from .decoder import read_logs
from .report import write_report


def _load(paths):
    named = []
    for p in paths:
        logs = read_logs(p)
        for lg in logs:
            name = Path(p).stem + (f"#{lg.index + 1}" if len(logs) > 1 else "")
            named.append((name, lg))
    return named


def _cfg(a) -> AnalysisConfig:
    return AnalysisConfig(mass_kg=a.mass, wheelbase_m=a.wheelbase, kt_g_per_rpm2=a.kt, mincheck=a.mincheck)


def _print_summary(res):
    """Terminal summary in the spirit of ulog_info: one block per log, warnings listed."""
    for n, r in res.items():
        d = r["decode"]
        h = r["hover"]
        print(f"{n}: {r['firmware']}, {d['duration_s']:.1f} s at {d['log_rate_hz']:.0f} Hz, "
              f"lost {d['loss_pct']:.2f} %, airborne {r['airborne_s']:.1f} s, modes {','.join(r['modes_present'])}")
        if h:
            print(f"  hover {h['throttle_mean']*100:.1f} %  rpm {h.get('rpm_mean', 0):.0f}  "
                  f"ap_hover_throttle {r['settings'].get('ap_hover_throttle')} -> {h['ap_hover_throttle_suggested']}")
        for c in r["checks"]:
            if c["status"] == "WARN":
                print(f"  WARN {c['check']}: {c['value']} (ref {c['ref']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bblog", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "json"):
        p = sub.add_parser(name)
        p.add_argument("logs", nargs="+")
        p.add_argument("--out", default=None)
        p.add_argument("--mass", type=float, default=None, help="take-off mass in kg (as flown in these logs)")
        p.add_argument("--wheelbase", type=float, default=None, help="diagonal motor-to-motor distance in m")
        p.add_argument("--kt", type=float, default=None, help="prop thrust coefficient, grams per rpm^2")
        p.add_argument("--mincheck", type=int, default=1050, help="rx mincheck (not in the log header)")
        p.add_argument("--title", default="Blackbox report")
    p = sub.add_parser("csv")
    p.add_argument("log")
    p.add_argument("--out-dir", default=".")
    p = sub.add_parser("info")
    p.add_argument("logs", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd in ("report", "json"):
        named = _load(a.logs)
        if not named:
            print("no logs found", file=sys.stderr)
            return 1
        results = analyze_many([lg for _, lg in named], _cfg(a))
        res = {n: r for (n, _), r in zip(named, results)}
        if a.cmd == "report":
            out = Path(a.out or "bblog_out")
            if out.suffix == ".html":            # old style: a single file path
                out_html, png_dir = out, out.parent / (out.stem + "_png")
                out.parent.mkdir(parents=True, exist_ok=True)
            else:
                out.mkdir(parents=True, exist_ok=True)
                out_html, png_dir = out / "report.html", out / "png"
            note = []
            if a.mass:
                note.append(f"mass {a.mass:g} kg")
            if a.wheelbase:
                note.append(f"wheelbase {a.wheelbase*1000:g} mm")
            headers = {n: lg.header for n, lg in named}
            write_report(res, out_html, a.title, ("| " + ", ".join(note)) if note else "", headers, png_dir)
            base = out_html.parent
            (base / "summary.json").write_text(json.dumps({k: jsonable(v) for k, v in res.items()}, indent=1,
                                                          default=str), encoding="utf-8")
            with (base / "checks.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["log", "check", "value", "reference", "status"])
                for n, r in res.items():
                    for c in r["checks"]:
                        w.writerow([n, c["check"], c["value"], c["ref"], c["status"]])
            _print_summary(res)
            print(f"\n{out_html}")
        else:
            out = Path(a.out or "bblog_summary.json")
            out.write_text(json.dumps({k: jsonable(v) for k, v in res.items()}, ensure_ascii=False, indent=1, default=str),
                           encoding="utf-8")
            print(out)
        return 0
    if a.cmd == "csv":
        outdir = Path(a.out_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        for lg in read_logs(a.log):
            path = outdir / f"{Path(a.log).stem}.{lg.index + 1:02d}.csv"
            names = list(lg.main)
            with path.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(names)
                cols = [lg.main[n] for n in names]
                for row in zip(*cols):
                    w.writerow(row)
            print(f"{path}  {len(lg.main['time'])} rows")
        return 0
    if a.cmd == "info":
        for name, lg in _load(a.logs):
            s = lg.stats
            print(f"{name}: {lg.firmware} | {lg.header.get('Board information','')} | "
                  f"{len(lg.main['time'])} frames, {lg.time_s[-1] if len(lg.main['time']) else 0:.1f} s | "
                  f"corrupt {s.corrupt}, dropped {s.invalid_main} | debug_mode {lg.header.get('debug_mode')}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
