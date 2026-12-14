"""Study report: tables and figures, no narrative.

Table 1 vehicle layouts, Fig. 1 layouts, Table 2 Monte Carlo metrics (median [5 %, 95 %],
P(ground strike)), one figure per scenario with median and 5-95 % bands, a nominal-run state
grid per layout, the log-based model check, and the parameter-source table.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from bblog.plotstyle import apply as _apply_style  # noqa: E402
from bblog.report import CSS  # noqa: E402

from .components import motor_positions  # noqa: E402
from .montecarlo import summarise  # noqa: E402
from .plot import VARIANT_C, plot_band, plot_results  # noqa: E402

_apply_style()


def _png(fig, png_dir: Path | None = None, name: str | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    data = buf.getvalue()
    if png_dir is not None and name:
        (png_dir / f"{name}.png").write_bytes(data)
    return "data:image/png;base64," + base64.b64encode(data).decode()


def fig_layout(variants, statics):
    n = len(variants)
    fig, axs = plt.subplots(2, n, figsize=(2.4 * n, 4.6), squeeze=False)
    for k, (v, st) in enumerate(zip(variants, statics)):
        mp = st["mp"]
        mot = motor_positions(v.params.geom.wheelbase_m, v.params.geom.rotor_z_m)
        lim = max(0.13, v.params.geom.wheelbase_m * 0.55)
        for row in (0, 1):
            ax = axs[row, k]
            ax.set_aspect("equal")
            if row == 0:
                for mpos in mot:
                    ax.add_patch(Circle((-mpos[1], mpos[0]), 0.0635, fill=False, ls=":", color="#aaa"))
            for p in v.parts:
                cx, cy, cz = p.pos_m
                sx, sy, sz = p.size_m
                rx, ry, w, h = ((-cy - sy / 2, cx - sx / 2, sy, sx) if row == 0 else (cx - sx / 2, cz - sz / 2, sx, sz))
                col = "#b0b0b0" if p.name.startswith(("motor", "BP5")) else (
                    "#2ca02c" if p.name.startswith("battery") else "#ff7f0e")
                if w == 0:
                    ax.plot(rx, ry, "s", color=col, ms=4)
                else:
                    ax.add_patch(Rectangle((rx, ry), w, h, color=col, alpha=0.45, lw=0))
            cg = mp.cg
            if row == 0:
                ax.plot(-cg[1], cg[0], "k+", ms=10, mew=1.8)
                ax.set_title(f"({chr(97 + k)})", fontsize=9)
                ax.set_ylim(-lim, lim)
            else:
                ax.plot(cg[0], cg[2], "k+", ms=10, mew=1.8)
                ax.axhline(v.params.geom.rotor_z_m, color="#bbb", lw=0.8, ls="--")
                ax.set_ylim(-lim * 0.6, lim * 0.6)
            ax.set_xlim(-lim, lim)
            ax.set_xticks([])
            ax.set_yticks([])
    axs[0, 0].set_ylabel("top (x up)", fontsize=8)
    axs[1, 0].set_ylabel("side (x right)", fontsize=8)
    fig.tight_layout()
    return fig


def fig_scenario(sc, mc, names):
    fig, axs = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    for k, name in enumerate(names):
        c = VARIANT_C[k % len(VARIANT_C)]
        r = mc[name][sc.key]
        t, tr = r["t"], r["traces"]
        plot_band(axs[0], t, tr["z"], c, f"({chr(97 + k)}) {name}")
        plot_band(axs[1], t, tr["throttle"] * 100, c, None, lw=0.9)
        plot_band(axs[2], t, tr["out_max"] * 100, c, None, lw=0.9)
    for a in axs:
        a.axvline(sc.engage_t, color="k", lw=0.6, ls=":")
    axs[0].set_ylabel("z true [m]")
    axs[0].legend(loc="upper left", fontsize=7, ncol=2)
    axs[1].set_ylabel("throttle [%]")
    axs[2].set_ylabel("max motor [%]")
    axs[2].set_xlabel("time [s]")
    fig.align_ylabels(axs)
    fig.tight_layout()
    return fig


def fig_validation(cal):
    v = cal.get("validation", {})
    if "_t" not in v:
        return None
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.plot(v["_t"], v["_meas"], lw=0.8, color="#d62728", label="measured acc z [g]")
    ax.plot(v["_t"], v["_pred"], lw=0.8, color="#1f77b4", label="model from logged motor outputs")
    ax.set_xlabel("time [s] (airborne samples)")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title(f"R² {v['accel_from_motor_cmd_r2']:.2f}, rms {v['accel_err_rms_g']:.3f} g", fontsize=9)
    fig.tight_layout()
    return fig


def _q(x, nd=2, scale=1.0):
    if x is None:
        return "-"
    if isinstance(x, tuple):
        m, lo, hi = (v * scale for v in x)
        return f"{m:.{nd}f} <span class='sub'>[{lo:.{nd}f}, {hi:.{nd}f}]</span>"
    return f"{x * scale:.{nd}f}"


METRIC_COLS = [  # (metric, header, decimals, scale)
    ("first3s_excursion_m", "|Δz| 3 s after engage [m]", 2, 1),
    ("err_rms_m", "z error rms [m]", 2, 1),
    ("min_height_m", "min z [m]", 2, 1),
    ("target_drift_m", "target drift [m]", 2, 1),
    ("I_max_abs", "max |I| [thr]", 0, 1),
    ("max_motor_out", "max motor [%]", 0, 100),
]


def write_report(study, variants, statics, scenarios, mc, mc_cfg, out_path, cal=None, png_dir=None) -> Path:
    out_path = Path(out_path)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    names = [v.name for v in variants]
    lab = {n: f"({chr(97 + k)})" for k, n in enumerate(names)}

    rows = []
    for v, st in zip(variants, statics):
        mp, tr, ft = st["mp"], st["trim"], st["flight"]
        J = np.diag(mp.inertia) * 1e4
        flag = " WARN" if abs(v.params.bf.ap_hover_throttle - tr["ap_hover_throttle"]) > 30 else ""
        rows.append(
            f"<tr><td>{lab[v.name]}</td><td>{html.escape(v.name)}</td><td class='num'>{mp.mass*1000:.0f}</td>"
            f"<td class='num'>{mp.cg[0]*1000:+.1f}, {mp.cg[1]*1000:+.1f}, {mp.cg[2]*1000:+.1f}</td>"
            f"<td class='num'>{J[0]:.1f}, {J[1]:.1f}, {J[2]:.1f}</td>"
            f"<td class='num'>{' / '.join(f'{o*100:.0f}' for o in tr['out'])}</td>"
            f"<td class='num'>{tr['headroom']*100:.0f}</td><td class='num'>{tr['tw_max']:.2f}</td>"
            f"<td class='num'>{tr['current']:.1f}</td><td class='num'>{ft['hover_minutes']:.1f}</td>"
            f"<td class='num{flag}'>{v.params.bf.ap_hover_throttle:.0f}</td>"
            f"<td class='num'>{tr['ap_hover_throttle']:.0f}</td></tr>")
    t1 = ("<table><tr><th></th><th>layout</th><th>m [g]</th><th>CG x, y, z [mm]</th><th>Ixx, Iyy, Izz [1e-4 kg m²]</th>"
          "<th>hover out M1/M2/M3/M4 [%]</th><th>headroom [%]</th><th>T/W max</th><th>I hover [A]</th>"
          "<th>hover [min]</th><th>ap_hover set</th><th>ap_hover est.</th></tr>" + "".join(rows) + "</table>")

    t2 = []
    for key, sc in scenarios.items():
        body = []
        for n in names:
            s = summarise(mc[n][key]["metrics"])
            ps = s.get("p_strike", 0.0)
            cells = "".join(f"<td class='num'>{_q(s.get(m), nd, sc_)}</td>" for m, _, nd, sc_ in METRIC_COLS)
            body.append(f"<tr><td>{lab[n]}</td>{cells}<td class='num{' WARN' if ps > 0 else ''}'>{ps*100:.0f} %</td></tr>")
        head = "".join(f"<th>{h}</th>" for _, h, _, _ in METRIC_COLS)
        t2.append(f"<h3>{html.escape(sc.key)}</h3><div class='sub'>{html.escape(sc.description)}</div>"
                  f"<img src='{_png(fig_scenario(sc, mc, names), png_dir, 'scenario_' + key)}'>"
                  f"<table><tr><th></th>{head}<th>P(ground strike)</th></tr>{''.join(body)}</table>")

    nominal = []
    first = next(iter(scenarios))
    for k, n in enumerate(names):
        res = mc[n][first]["nominal"]
        if res is not None:
            img = _png(plot_results(res, f"{lab[n]} {n} | {first} | nominal run", scenarios[first].engage_t),
                       png_dir, f"states_{chr(97 + k)}_{first}")
            nominal.append(f"<img src='{img}'>")

    cal_html = ""
    if cal:
        m = cal.get("motor", {})
        b = cal.get("baro", {})
        vf = fig_validation(cal)
        rows_c = [("motor steady state", f"rpm + c rpm² = kv_eff dshot V; kv_eff {m.get('kv_eff', 0):.0f}, "
                                         f"c {m.get('load_c', 0):.3g}, rms {m.get('rpm_fit_rms', 0):.0f} rpm"),
                  ("motor time constant", f"{m.get('tau_s', 0)*1000:.0f} ms"),
                  ("thrust coefficient", f"{cal.get('prop', {}).get('kt_g_per_rpm2', float('nan')):.3g} g/rpm²"),
                  ("hover", f"{cal.get('hover_rpm', 0):.0f} rpm, {cal.get('hover_throttle', 0)*100:.1f} % throttle"),
                  ("baro", f"{b.get('rate_hz') or 0:.1f} Hz, noise {b.get('noise_m') or 0:.2f} m, "
                           f"take-off error {b.get('takeoff_dip_m') or 0:+.2f} m")]
        cal_html = ("<h2>Model check against logs</h2><table>" +
                    "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows_c) + "</table>" +
                    (f"<img src='{_png(vf, png_dir, 'model_check')}'>" if vf else ""))

    sp = variants[0].params
    src = [
        ("kv_eff, c, tau", f"{sp.motor.kv_eff:.0f}, {sp.motor.load_c:.3g}, {sp.motor.tau_s*1000:.0f} ms",
         "fit to LOG00090, LOG00092"),
        ("kT", f"{sp.prop.kt_g_per_rpm2:.3g} g/rpm²", "acc z vs rpm², 900 g (bench prior 1.55e-6)"),
        ("baro rate, noise", f"{sp.baro.rate_hz:.0f} Hz, {sp.baro.noise_m:.2f} m", "hover residuals in logs"),
        ("baro near-ground error", f"-{sp.baro.ground_m:.1f} m x TW on ground; "
                                  f"+{sp.baro.wash_m:.1f} m x TW / (1 + (h/{sp.baro.wash_h_m:.1f})²)",
         "fit by eye to 2 take-offs; dispersed in MC"),
        ("masses", "700 / 900 / 1300 g", "measured"),
        ("motor, prop, battery", "RS2205 2300KV, HQ 5x4.5x3, 4S 1550 mAh", "measured"),
        ("wheelbase", f"{sp.geom.wheelbase_m*1000:.0f} mm", "assumed"),
        ("payload part masses", "D455 103 g, rest of 400 g split", "D455 public reading, rest assumed"),
        ("prop electrical power", f"{sp.prop.power_w_per_rpm3:.3g} W/rpm³", "5x4.5x3 bench data, other motor"),
        ("battery R", f"{sp.battery.r_internal_ohm*1000:.0f} mOhm", "sag in LOG00090 with power model"),
        ("drag", f"{sp.aero.drag_lin_xy} / {sp.aero.drag_lin_z} N s/m, {sp.aero.drag_quad} N s²/m²", "assumed"),
        ("ALTHOLD, estimator, mixer, PID scaling", "Betaflight 2025.12.2", "ported from source"),
    ]
    t_src = ("<table><tr><th>parameter</th><th>value</th><th>source</th></tr>" +
             "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td class='sub'>{html.escape(c)}</td></tr>"
                     for a, b, c in src) + "</table>")
    disp = ", ".join(f"{k} {v}" for k, v in mc_cfg.items())

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(study.get('title', 'altsim'))}</title>
<style>{CSS}</style></head><body><main>
<h1>{html.escape(study.get('title', 'altsim study'))}</h1>
<div class="sub">altsim | {datetime.now().strftime('%Y-%m-%d %H:%M')} | {len(variants)} layouts x {len(scenarios)} scenarios x {mc_cfg['runs']} runs | dt {sp.dt*1000:.0f} ms, ALTHOLD 100 Hz</div>
<h2>Table 1. Layouts</h2>{t1}
<div class="sub">hover [min]: static hover to 20 % SoC, prop power model plus payload loads. ap_hover set in red: differs from estimate by more than 30.</div>
<img src="{_png(fig_layout(variants, statics), png_dir, 'layouts')}">
<h2>Table 2. Scenarios, Monte Carlo</h2>
<div class="sub">median [5 %, 95 %]; run 0 nominal. Dispersion: {html.escape(disp)}.</div>
{''.join(t2)}
<h2>Nominal runs, {html.escape(first)}</h2>{''.join(nominal)}
{cal_html}
<h2>Parameters and sources</h2>{t_src}
</main></body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
