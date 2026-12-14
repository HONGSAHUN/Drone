"""Plots for simulator output.

`plot_results(res)` draws the standard state/command grid for one run (as RotorPy's
`plot=True` does); `plot_band(...)` draws Monte Carlo median and 5-95 % bands.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bblog.plotstyle import apply as _apply_style  # noqa: E402

_apply_style()

MOTOR_C = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
VARIANT_C = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f")


def plot_results(res, title: str = "", engage_t: float | None = None):
    d, t = res.data, res.t
    fig, axs = plt.subplots(3, 2, figsize=(11, 7.2), sharex=True)
    ax = axs[0, 0]
    ax.plot(t, d["z"], color="k", lw=1.2, label="z true")
    ax.plot(t, d["alt_est"], color="#ff7f0e", lw=0.9, label="FC estimate")
    ax.plot(t, d["baro"], color="#9a9a9a", lw=0.5, label="baro")
    ax.plot(t, d["target"], color="#2ca02c", lw=1.0, ls="--", label="ALTHOLD target")
    ax.set_ylabel("height [m]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7)
    ax = axs[0, 1]
    ax.plot(t, d["vz"], color="k", lw=1.0, label="vz true")
    ax.plot(t, d["vario"], color="#ff7f0e", lw=0.9, label="FC vario")
    ax.set_ylabel("vz [m/s]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7)
    ax = axs[1, 0]
    ax.plot(t, d["roll"], color="#d62728", lw=0.9, label="roll")
    ax.plot(t, d["pitch"], color="#2ca02c", lw=0.9, label="pitch")
    ax.set_ylabel("attitude [deg]")
    ax.legend(loc="upper left", fontsize=7)
    ax = axs[1, 1]
    for k, c in zip(("ap_P", "ap_I", "ap_D", "ap_F"), ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")):
        ax.plot(t, d[k], color=c, lw=0.9, label=k[3:])
    ax.set_ylabel("ALTHOLD terms [thr units]")
    ax.legend(loc="upper left", ncol=4, fontsize=7)
    ax = axs[2, 0]
    for i in range(4):
        ax.plot(t, d[f"out{i + 1}"] * 100, color=MOTOR_C[i], lw=0.8, label=f"M{i + 1}")
    ax.plot(t, d["throttle"] * 100, color="k", lw=0.8, ls="--", label="throttle")
    ax.set_ylabel("motor out [%]")
    ax.set_xlabel("time [s]")
    ax.legend(loc="upper left", ncol=5, fontsize=7)
    ax = axs[2, 1]
    ax.plot(t, d["vbat"], color="#d62728", lw=0.9)
    ax.set_ylabel("vbat [V]", color="#d62728")
    a2 = ax.twinx()
    a2.plot(t, d["current"], color="#7f7f7f", lw=0.7)
    a2.set_ylabel("current [A]", color="#7f7f7f")
    a2.grid(False)
    ax.set_xlabel("time [s]")
    if engage_t is not None:
        for a in axs.flat:
            a.axvline(engage_t, color="k", lw=0.5, ls=":")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_band(ax, t, traces, color, label, lw=1.3):
    med = np.nanmedian(traces, axis=0)
    lo = np.nanpercentile(traces, 5, axis=0)
    hi = np.nanpercentile(traces, 95, axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(t, med, color=color, lw=lw, label=label)
