"""Report: one page per log, figures first.

Layout follows the tools people already read: PX4 Flight Review (header table, flight-mode
background, setpoint green / measured red), Plasmatree PID-Analyzer (step response with error
band, response vs throttle, settings printed on the figure edge) and PIDtoolbox (throttle x
frequency spectrograms of gyro prefilter, gyro and D-term). Every figure is also written as PNG.
"""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import BOX_BITS, QUADX_POS, jsonable, psd, time_spectrogram  # noqa: E402
from .plotstyle import apply as _apply_style  # noqa: E402

_apply_style()

AXES = ("roll", "pitch", "yaw")
C_SP, C_MEAS = "#2ca02c", "#d62728"          # Flight Review: setpoint green, estimated red
C_RAW, C_BF, C_FUSED = "#9a9a9a", "#ff7f0e", "#1f77b4"
MOTOR_C = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
MODE_BG = (("ALTHOLD", "#d9f2d9"), ("POSHOLD", "#fde9d2"), ("ANGLE", "#e8eef8"), ("ARM", "#f2f2f2"))
PROTOCOLS = {0: "PWM", 1: "ONESHOT125", 2: "ONESHOT42", 3: "MULTISHOT", 4: "BRUSHED", 5: "DSHOT150",
             6: "DSHOT300", 7: "DSHOT600", 8: "PROSHOT1000", 9: "DISABLED"}


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _mode_background(ax, sig, air=None):
    """Shade by the highest-priority active mode (Flight Review style)."""
    t = sig.t
    code = np.zeros(sig.n, int)
    for k, (name, _) in enumerate(MODE_BG[::-1], start=1):
        code[(sig.mode_bits >> BOX_BITS[name]) & 1 == 1] = k
    if not sig.mode_bits.any() and air is not None:
        code = air.astype(int)
    colors = ["#ffffff"] + [c for _, c in MODE_BG[::-1]]
    edges = np.flatnonzero(np.diff(code)) + 1
    for a, b in zip(np.concatenate([[0], edges]), np.concatenate([edges, [sig.n - 1]])):
        if code[a]:
            ax.axvspan(t[a], t[b], color=colors[code[a]], lw=0, zorder=0)


def _edge_text(fig, r):
    """Settings printed along the right edge, as PID-Analyzer does."""
    s = r["settings"]
    l1 = (f"{r['firmware']} | {r['board']} | PID roll {s.get('rollPID', '')}  pitch {s.get('pitchPID', '')}  "
          f"yaw {s.get('yawPID', '')} | TPA {s.get('tpa_rate', '')}% @ {s.get('tpa_breakpoint', '')}")
    l2 = (f"gyro_lpf1 {s.get('gyro_lpf1_static_hz', '')} Hz | dterm_lpf1 {s.get('dterm_lpf1_static_hz', '')} Hz | "
          f"rpm filter {s.get('rpm_filter_harmonics', '')} harmonics | dyn notch {s.get('dyn_notch_count', '')} x "
          f"{s.get('dyn_notch_min_hz', '')}-{s.get('dyn_notch_max_hz', '')} Hz")
    fig.text(0.995, 0.5, l1 + "\n" + l2, rotation=90, va="center", ha="left", fontsize=6, color="#666",
             linespacing=1.6)


def fig_overview(r):
    sig, air = r["_sig"], r["_air"]
    bf, fu = r["_bf_alt"], r["_fused"]
    t = sig.t
    fig, axs = plt.subplots(3, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1.2, 1]})
    ax = axs[0]
    _mode_background(ax, sig, air)
    if sig.baro is not None:
        ax.plot(t, sig.baro - (fu["z0"] if fu else 0.0), color=C_RAW, lw=0.7, label="baro raw")
    if bf:
        ax.plot(t, bf["alt_log"], color=C_BF, lw=1.1, label="FC estimate (position.c replica)")
    if fu:
        ax.plot(t, fu["alt_log"], color=C_FUSED, lw=1.1, label="baro + accel smoother")
    for s in r["_althold"]:
        a, b = s["idx"]
        ax.plot(t[a:b], s["target"], color="k", lw=1.0, ls="--", label="ALTHOLD target")
    ax.set_ylabel("height [m]")
    ax.legend(loc="upper left", ncol=4)
    ax = axs[1]
    _mode_background(ax, sig, air)
    ax.plot(t, sig.rc_throttle, color="#555", lw=0.8)
    ax.set_ylabel("rcCommand[3]")
    ax2 = ax.twinx()
    ax2.plot(t, sig.motor.mean(axis=1) * 100, color=C_FUSED, lw=0.6)
    ax2.set_ylabel("motor mean [%]", color=C_FUSED)
    ax2.grid(False)
    ax = axs[2]
    _mode_background(ax, sig, air)
    if sig.vbat is not None:
        ax.plot(t, sig.vbat, color=C_MEAS, lw=0.8)
        ax.set_ylabel("vbat [V]")
    ax.set_xlabel("time [s]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in MODE_BG]
    fig.legend(handles, [n for n, _ in MODE_BG], loc="upper right", ncol=4, fontsize=7, frameon=False,
               bbox_to_anchor=(0.99, 1.02))
    fig.align_ylabels(axs)
    fig.tight_layout()
    return fig


def fig_tracking(r):
    sig, air = r["_sig"], r["_air"]
    fig, axs = plt.subplots(3, 1, figsize=(11, 6.0), sharex=True)
    for k, ax in enumerate(axs):
        _mode_background(ax, sig, air)
        ax.plot(sig.t, sig.setpoint[:, k], color=C_SP, lw=0.9, label="setpoint")
        ax.plot(sig.t, sig.gyro[:, k], color=C_MEAS, lw=0.6, label="gyro")
        ax.set_ylabel(f"{AXES[k]} [deg/s]")
    axs[0].legend(loc="upper left", ncol=2)
    axs[-1].set_xlabel("time [s]")
    fig.tight_layout()
    return fig


def fig_response(r):
    """PID-Analyzer layout: throttle with TPA line, response vs throttle, mean response with band."""
    sig, air, steps = r["_sig"], r["_air"], r["_steps"]
    s = r["settings"]
    tpa_bp = (s.get("tpa_breakpoint", 1350) - 1000) / 10.0
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.8, 1.4, 1.4], hspace=0.35, wspace=0.25)
    m = air if air.any() else np.ones(sig.n, bool)
    im = None
    for k, name in enumerate(AXES):
        ax = fig.add_subplot(gs[0, k])
        ax.plot(sig.t[m], sig.throttle[m] * 100, color="#555", lw=0.6)
        ax.axhline(tpa_bp, color="r", lw=0.8)
        ax.set_ylim(0, 100)
        ax.set_title(name)
        if k == 0:
            ax.set_ylabel("throttle [%]")
        ax = fig.add_subplot(gs[1, k])
        st = steps.get(name)
        if st:
            bins = np.linspace(0, 100, 11)
            img = np.full((len(bins) - 1, len(st["t"])), np.nan)
            thr = st["throttle"] * 100
            for b in range(len(bins) - 1):
                sel = (thr >= bins[b]) & (thr < bins[b + 1])
                if sel.sum() >= 2:
                    img[b] = st["all"][sel].mean(axis=0)
            im = ax.imshow(img, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=2,
                           extent=[0, st["t"][-1] * 1000, 0, 100], interpolation="nearest")
            ax.axhline(tpa_bp, color="r", lw=0.8)
        else:
            ax.text(0.5, 0.5, "not enough setpoint input", ha="center", va="center", transform=ax.transAxes,
                    color="#888", fontsize=8)
        ax.grid(False)
        if k == 0:
            ax.set_ylabel("throttle [%]")
        ax = fig.add_subplot(gs[2, k])
        if st:
            ax.fill_between(st["t"] * 1000, st["step"] - st["std"], st["step"] + st["std"], color="#9ecae1", lw=0)
            ax.plot(st["t"] * 1000, st["step"], color="#08519c", lw=1.3)
            ax.text(0.98, 0.05, f"n={st['n_windows']}  peak {st['peak']:.2f}  t50 {st['t50_ms']:.0f} ms",
                    transform=ax.transAxes, ha="right", fontsize=7.5)
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_ylim(0, 2)
        ax.set_xlabel("time [ms]")
        if k == 0:
            ax.set_ylabel("response")
    if im is not None:
        cax = fig.add_axes([0.92, 0.40, 0.008, 0.22])
        fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)
    _edge_text(fig, r)
    return fig


def _smooth_f(db, width=5):
    """Moving average along frequency (PIDtoolbox 'smooth' control); empty bins stay empty."""
    k = np.ones(width) / width
    out = np.full_like(db, np.nan)
    for i, row in enumerate(db):
        if np.isfinite(row).all():
            out[i] = np.convolve(row, k, mode="same")
    return out


def fig_noise(r):
    """Throttle x frequency maps (PID-Analyzer, PIDtoolbox) with motor 1x and 3x overlaid."""
    specs, sig, air = r["_specs"], r["_sig"], r["_air"]
    rows = [("gyro_prefilt", "gyro prefilt"), ("gyro", "gyro"), ("dterm", "D-term")]
    fig, axs = plt.subplots(3, 3, figsize=(11, 8.2), sharex=True, sharey=True)
    mask = air if air.sum() > sig.fs else np.ones(sig.n, bool)
    motor_line = None
    if sig.rpm is not None:
        edges = np.linspace(0, 1, 26)
        k = np.clip(np.digitize(sig.throttle[mask], edges) - 1, 0, 24)
        hz = sig.rpm[mask].mean(axis=1) / 60.0
        mh = np.array([hz[k == b].mean() if np.any(k == b) else np.nan for b in range(25)])
        motor_line = ((edges[:-1] + edges[1:]) / 2 * 100, mh)
    vmax = None
    for i, (key, label) in enumerate(rows):
        for j in range(3):
            ax = axs[i, j]
            sp = specs.get(key, [None] * 3)[j]
            if sp and not (np.nanmax(sp["db"]) > -100):
                sp = None                     # all zeros: field not logged (yaw D-term)
            if not sp:
                ax.text(0.5, 0.5, "not logged", ha="center", va="center", color="#888", fontsize=8,
                        transform=ax.transAxes)
                ax.set_facecolor("#f4f4f4")
            else:
                if vmax is None:
                    vmax = float(np.nanpercentile(sp["db"], 99.5))
                ctr = (sp["edges"][:-1] + sp["edges"][1:]) / 2 * 100
                ax.pcolormesh(ctr, sp["freq"], _smooth_f(sp["db"]).T, cmap="viridis", shading="nearest",
                              vmin=vmax - 60, vmax=vmax)
                if motor_line is not None:
                    for h in (1, 3):
                        ax.plot(motor_line[0], motor_line[1] * h, color="w", lw=0.8, ls="--")
            ax.grid(False)
            if i == 0:
                ax.set_title(AXES[j])
            if j == 0:
                ax.set_ylabel(f"{label}\nfrequency [Hz]")
            if i == 2:
                ax.set_xlabel("throttle [%]")
    axs[0, 0].set_ylim(0, sig.fs / 2)
    axs[0, 0].set_xlim(0, 100)
    fig.tight_layout(rect=(0, 0, 0.98, 1))
    _edge_text(fig, r)
    return fig


def fig_psd(r):
    sig, hover, air = r["_sig"], r["_hover"], r["_air"]
    mask = hover if hover.sum() > 2048 else (air if air.sum() > 2048 else np.ones(sig.n, bool))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    motor_hz = float(np.mean(sig.rpm[mask]) / 60.0) if sig.rpm is not None else None
    for k, ax in enumerate(axs):
        f, p = psd(sig.gyro_raw[mask, k], sig.fs, 2048)
        f2, p2 = psd(sig.gyro[mask, k], sig.fs, 2048)
        if len(f):
            ax.semilogy(f, p, color=C_RAW, lw=0.7, label="gyro prefilt")
            ax.semilogy(f2, p2, color=C_FUSED, lw=0.8, label="gyro")
        if motor_hz:
            for h in (1, 2, 3):
                ax.axvline(motor_hz * h, color=C_MEAS, lw=0.6, ls=":")
        ax.set_title(AXES[k])
        ax.set_xlabel("frequency [Hz]")
    axs[0].set_ylabel("PSD [(deg/s)²/Hz]")
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    return fig


def fig_actuators(r):
    sig, air, cg = r["_sig"], r["_air"], r["cg"]
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.55], hspace=0.15)
    ax = fig.add_subplot(gs[0, :3])
    _mode_background(ax, sig, air)
    from scipy import signal as _sg
    b, a = _sg.butter(2, 10.0 / (sig.fs / 2))
    lp = _sg.filtfilt(b, a, sig.motor_raw, axis=0)
    for i in range(4):
        ax.plot(sig.t, sig.motor_raw[:, i], color=MOTOR_C[i], lw=0.3, alpha=0.18)
    for i in range(4):
        ax.plot(sig.t, lp[:, i], color=MOTOR_C[i], lw=1.0, label=f"motor[{i}]")
    ax.set_ylabel("DShot (10 Hz LP, raw faint)")
    ax.legend(loc="upper left", ncol=4)
    ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(gs[1, :3], sharex=ax)
    _mode_background(ax2, sig, air)
    if sig.rpm is not None:
        for i in range(4):
            ax2.plot(sig.t, sig.rpm[:, i], color=MOTOR_C[i], lw=0.5)
        ax2.set_ylabel("rpm")
    ax2.set_xlabel("time [s]")
    ax = fig.add_subplot(gs[:, 3])
    ax.set_aspect("equal")
    ax.axis("off")
    if cg:
        share = np.array(cg["thrust_share"])
        for i, (x, y) in enumerate(QUADX_POS):
            ax.add_patch(plt.Circle((-y, x), 0.45, fill=False, color=MOTOR_C[i], lw=1.5))
            ax.text(-y, x, f"M{i + 1}\n{share[i] * 100:.1f}%", ha="center", va="center", fontsize=7)
        ax.plot([-1, 1], [-1, 1], color="#bbb", lw=0.8)
        ax.plot([-1, 1], [1, -1], color="#bbb", lw=0.8)
        ax.plot(-cg["cg_frac_y"] * 5, cg["cg_frac_x"] * 5, "k+", ms=10, mew=2)
        ax.text(0, 1.55, "front", ha="center", fontsize=8)
        ax.text(0, -1.75, "hover thrust share, CG x5", ha="center", fontsize=7, color="#666")
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.9, 1.8)
    return fig


def fig_accel(r):
    sig = r["_sig"]
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    sp = [time_spectrogram(sig.acc[:, k], sig.fs) for k in range(3)]
    tot = 10 * np.log10(sum(10 ** (s["db"] / 10) for s in sp))
    axs[0].pcolormesh(sp[0]["t"] + sig.t[0], sp[0]["f"], tot, cmap="viridis", shading="auto",
                      vmin=np.percentile(tot, 5), vmax=np.percentile(tot, 99.7))
    axs[0].set_ylabel("acc x+y+z PSD\nfrequency [Hz]")
    axs[0].grid(False)
    for k, c in zip(range(3), ("#d62728", "#2ca02c", "#1f77b4")):
        axs[1].plot(sig.t, sig.acc[:, k], color=c, lw=0.3, label="xyz"[k])
    axs[1].set_ylabel("acc [g]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend(loc="upper left", ncol=3)
    fig.tight_layout()
    return fig


def fig_estimator(r):
    sig, air = r["_sig"], r["_air"]
    fu, bf = r["_fused"], r["_bf_alt"]
    if not fu or sig.baro is None or air.sum() < sig.fs:
        return None
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0))
    res = (sig.baro - fu["z0"] - fu["alt_log"])[air]
    axs[0].hist(res, bins=60, color=C_RAW)
    axs[0].set_xlabel("baro raw - smoother [m]")
    axs[0].set_title(f"std {np.std(res):.2f} m", fontsize=8)
    _mode_background(axs[1], sig, air)
    axs[1].plot(sig.t, fu["vz_log"], color=C_FUSED, lw=0.9, label="smoother")
    if bf:
        axs[1].plot(sig.t, bf["vario_log"], color=C_BF, lw=0.9, label="FC vario")
    axs[1].set_ylabel("vz [m/s]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend(loc="upper left")
    if bf:
        e = (bf["alt_log"] - fu["alt_log"])[air]
        axs[2].hist(e, bins=60, color=C_BF)
        axs[2].set_xlabel("FC estimate - smoother [m]")
        axs[2].set_title(f"std {np.std(e):.2f} m", fontsize=8)
    fig.tight_layout()
    return fig


FIGURES = [
    ("overview", "Height, throttle, battery", fig_overview),
    ("tracking", "Rate tracking", fig_tracking),
    ("response", "Step response", fig_response),
    ("noise", "Throttle vs frequency", fig_noise),
    ("psd", "Gyro PSD, steady hover", fig_psd),
    ("actuators", "Actuator outputs", fig_actuators),
    ("accel", "Acceleration spectrum and raw", fig_accel),
    ("estimator", "Altitude estimator", fig_estimator),
]

CSS = """
body{margin:0;font:13px/1.45 -apple-system,BlinkMacSystemFont,"Helvetica Neue","Apple SD Gothic Neo","Noto Sans KR",Arial,sans-serif;color:#222;background:#fff}
main{max-width:1180px;margin:0 auto;padding:18px 20px 48px}
h1{font-size:18px;font-weight:600;margin:0 0 2px}h2{font-size:15px;font-weight:600;margin:28px 0 6px;border-bottom:1px solid #ddd;padding-bottom:3px}
h3{font-size:13px;font-weight:600;margin:18px 0 4px;color:#333}
.sub{color:#777;font-size:12px}
table{border-collapse:collapse;font-size:12px;margin:4px 0}th,td{padding:3px 12px 3px 0;text-align:left;vertical-align:top;border-bottom:1px solid #eee}
th{font-weight:600;color:#555}td.num{font-variant-numeric:tabular-nums}
.kv td:first-child{color:#666;padding-right:18px}.cols{display:flex;gap:40px;flex-wrap:wrap}
.OK{color:#2e7d32}.WARN{color:#c62828;font-weight:600}.INFO{color:#888}
img{max-width:100%;display:block;margin:2px 0 8px}
nav a{margin-right:12px;color:#1f77b4;text-decoration:none}
details summary{cursor:pointer;color:#1f77b4}
"""


def _kv(rows):
    return "<table class='kv'>" + "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in rows) + "</table>"


def _f(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else html.escape(str(v))


def header_rows(name, r, log_header):
    d, s, b = r["decode"], r["settings"], r["battery"]
    try:
        proto = PROTOCOLS.get(int(log_header.get("motor_pwm_protocol")), "?")
    except (TypeError, ValueError):
        proto = "?"
    left = [("Log", html.escape(name)), ("Firmware", html.escape(r["firmware"])), ("Board", html.escape(r["board"])),
            ("Duration", f"{d['duration_s']:.1f} s"),
            ("Logging", f"{d['log_rate_hz']:.0f} Hz, looptime {s.get('looptime', '?')} us"),
            ("Frames", f"{d['main_frames']}, lost {d['dropped_frames']} ({d['loss_pct']:.2f} %)")]
    right = [("Modes", ", ".join(r["modes_present"]) or "-"), ("Airborne", f"{r['airborne_s']:.1f} s"),
             ("Motor protocol", f"{proto}, bidir {s.get('dshot_bidir', '?')}"),
             ("Battery", f"{_f(b.get('v_start'))} V start, {_f(b.get('v_min'))} V min"),
             ("debug_mode", html.escape(str(r.get("debug_mode")))),
             ("Disarm", ", ".join(e.get("reason", "") for e in r["events"] if e["name"] == "DISARM") or "-")]
    return f"<div class='cols'>{_kv(left)}{_kv(right)}</div>"


def checks_html(rows):
    body = "".join(f"<tr><td>{html.escape(c['check'])}</td><td class='num'>{html.escape(c['value'])}</td>"
                   f"<td class='sub'>{html.escape(c['ref'])}</td><td class='{c['status']}'>{c['status']}</td></tr>"
                   for c in rows)
    return f"<table><tr><th>check</th><th>value</th><th>reference</th><th></th></tr>{body}</table>"


def peaks_html(r):
    pk = r["noise"].get("peaks", [])
    if not pk:
        return ""
    body = "".join(f"<tr><td class='num'>{p['hz']:.0f}</td><td>{p['kind']}</td><td class='num'>{p['raw_rms_dps']:.1f}</td>"
                   f"<td class='num'>{p['filtered_rms_dps']:.2f}</td><td class='num'>{p['attenuation_db']:.0f}</td></tr>"
                   for p in pk)
    return ("<table><tr><th>Hz</th><th>source</th><th>prefilt rms [deg/s]</th><th>filtered rms</th>"
            f"<th>attenuation [dB]</th></tr>{body}</table>")


def log_section(name, r, log_header, png_dir: Path | None):
    imgs = []
    for key, title, fn in FIGURES:
        fig = fn(r)
        if fig is None:
            continue
        data = _png(fig)
        if png_dir is not None:
            (png_dir / f"{name}_{key}.png").write_bytes(data)
        extra = peaks_html(r) if key == "psd" else ""
        imgs.append(f"<h3>{html.escape(title)}</h3>"
                    f"<img src='data:image/png;base64,{base64.b64encode(data).decode()}'>{extra}")
    params = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
                     for k, v in sorted(log_header.items()) if not k.startswith("Field "))
    return (f"<section id='{html.escape(name)}'><h2>{html.escape(name)}</h2>{header_rows(name, r, log_header)}"
            f"<h3>Checks</h3>{checks_html(r['checks'])}{''.join(imgs)}"
            f"<details><summary>Parameters</summary><table>{params}</table></details></section>")


def comparison_table(results):
    head = ("<tr><th>log</th><th>airborne s</th><th>hover s</th><th>hover thr %</th><th>ap_hover est.</th>"
            "<th>hover rpm</th><th>height std m</th><th>baro take-off m</th><th>V start</th><th>V min</th>"
            "<th>lost %</th><th>WARN</th></tr>")
    rows = []
    for n, r in results.items():
        h = r["hover"]
        warn = sum(c["status"] == "WARN" for c in r["checks"])
        rows.append(
            f"<tr><td><a href='#{html.escape(n)}'>{html.escape(n)}</a></td><td class='num'>{r['airborne_s']:.1f}</td>"
            f"<td class='num'>{r['hover_s']:.1f}</td><td class='num'>{_f(h['throttle_mean'] * 100 if h else None, 1)}</td>"
            f"<td class='num'>{h.get('ap_hover_throttle_suggested', '-') if h else '-'}</td>"
            f"<td class='num'>{_f(h.get('rpm_mean') if h else None, 0)}</td>"
            f"<td class='num'>{_f(r['hold_manual'].get('alt_std_m'))}</td>"
            f"<td class='num'>{_f(r['baro'].get('takeoff_dip_m'))}</td>"
            f"<td class='num'>{_f(r['battery'].get('v_start'))}</td><td class='num'>{_f(r['battery'].get('v_min'))}</td>"
            f"<td class='num'>{r['decode']['loss_pct']:.2f}</td><td class='num'>{warn}</td></tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def write_report(results: dict, out_html: Path, title: str = "Blackbox report", config_note: str = "",
                 headers: dict | None = None, png_dir: Path | None = None) -> Path:
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    headers = headers or {}
    sections = "".join(log_section(n, r, headers.get(n, {}), png_dir) for n, r in results.items())
    nav = "".join(f"<a href='#{html.escape(n)}'>{html.escape(n)}</a>" for n in results)
    data = html.escape(json.dumps({k: jsonable(v) for k, v in results.items()}, indent=1, default=str))
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><main><h1>{html.escape(title)}</h1>
<div class="sub">bblog | {datetime.now().strftime('%Y-%m-%d %H:%M')} | {len(results)} log(s) {html.escape(config_note)}</div>
<nav>{nav}</nav>
<h2>Summary</h2>{comparison_table(results)}
{sections}
<h2>Data</h2><details><summary>summary.json</summary><pre style="font-size:11px;white-space:pre-wrap">{data}</pre></details>
</main></body></html>"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html
