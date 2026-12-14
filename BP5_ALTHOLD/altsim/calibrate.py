"""Identify simulator parameters from Betaflight blackbox logs (uses the bblog package).

    python -m altsim calibrate LOG00090.BFL LOG00092.BFL --mass 0.9 --out calib.json

What comes out
  motor.kv_eff, motor.load_c : steady state  rpm + c rpm^2 = kv_eff * dshot * V   (least squares)
  motor.tau_s                : first-order lag of rpm behind that steady state      (grid search)
  prop.kt_g_per_rpm2         : body-z accel = 4 kT rpm^2 / m  in flight             (needs --mass)
  hover throttle, baro noise and update rate, battery sag against the power model
and a validation of the thrust model: predicted thrust/weight from the logged motor outputs
(through the motor model) against the measured body-z acceleration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import optimize, signal

from bblog.analysis import AnalysisConfig, analyze_many, to_signals
from bblog.decoder import read_logs

from .model import MotorParams, PropParams


def _lp(x, fs, fc=5.0):
    b, a = signal.butter(2, fc / (fs / 2))
    return signal.filtfilt(b, a, x, axis=0)


def calibrate(paths: list[str], mass_kg: float | None = None) -> dict:
    logs = [lg for p in paths for lg in read_logs(p)]
    results = analyze_many(logs, AnalysisConfig(mass_kg=mass_kg))
    flown = [(lg, r) for lg, r in zip(logs, results) if r["airborne_s"] > 3 and r["_sig"].rpm is not None]
    if not flown:
        raise SystemExit("no log with real flight and motor rpm telemetry")
    out: dict = {"logs": [Path(p).name for p in paths], "used": len(flown)}

    # ---- motor steady state
    X, R = [], []
    for lg, r in flown:
        s = r["_sig"]
        lo, hi = (lg.header_ints("motorOutput") + [158, 2047])[:2]
        d = _lp(s.motor, s.fs)
        rp = _lp(s.rpm, s.fs)
        v = _lp(s.vbat, s.fs)[:, None].repeat(4, axis=1)
        keep = s.motor.mean(axis=1) > 0.02
        dshot = (lo + d * (hi - lo)) / 2047.0
        X.append((dshot * v)[keep].ravel())
        R.append(rp[keep].ravel())
    X, R = np.concatenate(X), np.concatenate(R)

    def model(p, x):
        kv, c = p
        return (-1 + np.sqrt(1 + 4 * c * kv * x)) / (2 * c)

    fit = optimize.least_squares(lambda p: model(p, X) - R, [2300.0, 1e-5], x_scale=[1000.0, 1e-5])
    kv, c = fit.x
    out["motor"] = {"kv_eff": float(kv), "load_c": float(c),
                    "rpm_fit_rms": float(np.sqrt(np.mean(fit.fun ** 2))), "rpm_range": [float(R.min()), float(R.max())]}

    # ---- motor time constant on the longest flight
    lg, r = max(flown, key=lambda z: z[1]["airborne_s"])
    s = r["_sig"]
    lo, hi = (lg.header_ints("motorOutput") + [158, 2047])[:2]
    rss = model((kv, c), (lo + s.motor * (hi - lo)) / 2047.0 * s.vbat[:, None])
    air = r["_air"]
    dt = 1.0 / s.fs
    best = None
    for tau in np.arange(0.01, 0.09, 0.005):
        k = dt / (tau + dt)
        yv = signal.lfilter([k], [1, -(1 - k)], rss, axis=0, zi=rss[:1] * (1 - k))[0]
        e = float(np.sqrt(np.mean((yv[air] - s.rpm[air]) ** 2)))
        if best is None or e < best[1]:
            best = (float(tau), e)
    out["motor"]["tau_s"] = best[0]
    out["motor"]["tau_fit_rms_rpm"] = best[1]

    # ---- thrust coefficient and validation
    cs = [rr["thrust_calibration"]["c_used"] for _, rr in flown if rr["thrust_calibration"].get("c_used")]
    c_acc = float(np.median(cs))
    out["thrust_accel_c"] = c_acc
    out["hover_rpm"] = float(1.0 / np.sqrt(c_acc))
    if mass_kg:
        out["prop"] = {"kt_g_per_rpm2": c_acc * mass_kg * 1000.0 / 4.0}
    # validation: logged motor outputs -> motor model -> thrust/weight vs measured accel
    mp = MotorParams(kv_eff=kv, load_c=c, tau_s=best[0], output_low=lo, output_high=hi)
    k = dt / (mp.tau_s + dt)
    yv = signal.lfilter([k], [1, -(1 - k)], rss, axis=0, zi=rss[:1] * (1 - k))[0]
    tw_pred = _lp(c_acc * np.mean(yv ** 2, axis=1), s.fs, 2.0)
    accz = _lp(s.acc[:, 2], s.fs, 2.0)
    res = (accz - tw_pred)[air]
    ss = np.sum((accz[air] - accz[air].mean()) ** 2)
    out["validation"] = {
        "log": Path(paths[0]).name if len(paths) == 1 else "longest flight",
        "accel_from_motor_cmd_r2": float(1 - np.sum(res ** 2) / ss),
        "accel_err_rms_g": float(np.sqrt(np.mean(res ** 2))),
        "_t": s.t[air], "_pred": tw_pred[air], "_meas": accz[air],
    }

    # ---- hover, baro, battery
    hov = [rr["hover"] for _, rr in flown if rr["hover"]]
    if hov:
        w = np.array([h["seconds"] for h in hov])
        out["hover_throttle"] = float(np.average([h["throttle_mean"] for h in hov], weights=w))
        out["ap_hover_throttle_suggested"] = int(round(np.average([h["ap_hover_throttle_suggested"] for h in hov], weights=w)))
    rates = [rr["baro"].get("update_hz") for _, rr in flown if rr["baro"].get("update_hz")]
    out["baro"] = {"rate_hz": float(np.median(rates)) if rates else None}
    noise = []
    for _, rr in flown:
        sg, fu, hv = rr["_sig"], rr["_fused"], rr["_hover"]
        if fu and hv.any():
            nb = np.concatenate([[True], np.diff(sg.baro) != 0])
            e = (sg.baro - fu["z0"] - fu["alt_log"])[hv & nb]
            if len(e) > 20:
                noise.append(float(np.median(np.abs(e - np.median(e))) * 1.4826))
    out["baro"]["noise_m"] = float(np.median(noise)) if noise else None
    dips = [rr["baro"].get("takeoff_dip_m") for _, rr in flown if rr["baro"].get("takeoff_dip_m") is not None]
    out["baro"]["takeoff_dip_m"] = float(np.median(dips)) if dips else None
    # battery internal resistance against the prop power model (logged current is often miscalibrated)
    pp = PropParams()
    rs = []
    for _, rr in flown:
        sg, hv = rr["_sig"], rr["_hover"]
        if hv.sum() < sg.fs:
            continue
        p = np.sum(pp.power_w(sg.rpm), axis=1)
        i_model = p / sg.vbat
        rest = sg.motor.mean(axis=1) < 0.05
        if rest.sum() < 10:
            continue
        v_rest = float(np.median(sg.vbat[rest][: int(sg.fs)]))
        rs.append(float((v_rest - np.median(sg.vbat[hv])) / np.median(i_model[hv])))
        out.setdefault("current_check", []).append({
            "model_hover_current_a": float(np.median(i_model[hv])),
            "logged_hover_current_a": float(np.median(sg.amps[hv])) if sg.amps is not None else None,
        })
    if rs:
        out["battery"] = {"r_internal_ohm_upper_bound": float(np.median(rs)),
                          "note": "includes the small SoC drop during the flight, so it is an upper bound"}
    return out


def save(calib: dict, path: str) -> None:
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items() if not k.startswith("_")}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    Path(path).write_text(json.dumps(clean(calib), indent=1, ensure_ascii=False), encoding="utf-8")
