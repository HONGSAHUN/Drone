"""Flight analysis for Betaflight logs, aimed at altitude-hold (ALTHOLD) research.

Everything here works from a decoded `BlackboxLog` (see decoder.py) and returns
plain dicts / numpy arrays so the results can be plotted, exported or compared.

Conventions
-----------
* time in seconds from the first logged frame
* body frame as Betaflight: x forward, y left, z up (accelerometer reads +1 g at rest)
* altitude in metres, vertical speed positive up
* "throttle" is the mixer throttle 0..1 that Betaflight logs in setpoint[3]
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .decoder import BlackboxLog

G = 9.80665

# rcModeActivationMask bits (Betaflight 2025.12 boxId_e)
BOX_BITS = {
    "ARM": 0, "ANGLE": 1, "HORIZON": 2, "MAG": 3, "ALTHOLD": 4, "HEADFREE": 5,
    "CHIRP": 6, "PASSTHRU": 7, "FAILSAFE": 8, "POSHOLD": 9, "GPSRESCUE": 10,
}

# Betaflight debug_mode index -> name (2025.12 debug.h order); only the ones we decode
DEBUG_MODES = {
    0: "NONE", 1: "CYCLETIME", 2: "BATTERY", 3: "GYRO_FILTERED", 4: "ACCELEROMETER",
    13: "ALTITUDE", 14: "FFT", 15: "FFT_TIME", 16: "FFT_FREQ", 50: "BARO",
    51: "AUTOPILOT_ALTITUDE", 90: "AUTOPILOT_POSITION",
}

# Betaflight QUADX motor order (motor index -> position, x forward, y LEFT, in units of half the motor spacing)
QUADX_POS = np.array([
    [-1.0, -1.0],  # motor 1: rear right
    [+1.0, -1.0],  # motor 2: front right
    [-1.0, +1.0],  # motor 3: rear left
    [+1.0, +1.0],  # motor 4: front left
])

DISARM_REASONS = {
    0: "ARMING_DISABLED", 1: "FAILSAFE", 2: "THROTTLE_TIMEOUT", 3: "STICKS", 4: "SWITCH",
    5: "CRASH_PROTECTION", 6: "RUNAWAY_TAKEOFF", 7: "GPS_RESCUE", 8: "SERIAL_COMMAND", 9: "LANDING",
}


# ----------------------------------------------------------------------------
# small filters that mirror Betaflight's filter.c
# ----------------------------------------------------------------------------
def pt1_gain(f_cut: float, dt: float) -> float:
    rc = 1.0 / (2.0 * np.pi * f_cut)
    return dt / (rc + dt)


def pt2_gain(f_cut: float, dt: float) -> float:
    # Betaflight: cutoff correction for cascaded order 2
    order = 2.0
    corr = 1.0 / np.sqrt(2.0 ** (1.0 / order) - 1.0)
    return pt1_gain(f_cut * corr, dt)


def pt2_apply(x: np.ndarray, k: float, init: float = 0.0) -> np.ndarray:
    y = np.empty_like(x, dtype=float)
    s1 = s2 = init
    for i, v in enumerate(x):
        s1 += k * (v - s1)
        s2 += k * (s1 - s2)
        y[i] = s2
    return y


# ----------------------------------------------------------------------------
# unit conversion
# ----------------------------------------------------------------------------
@dataclass
class Signals:
    t: np.ndarray
    fs: float
    gyro: np.ndarray          # (N,3) deg/s, filtered
    gyro_raw: np.ndarray      # (N,3) deg/s, unfiltered
    setpoint: np.ndarray      # (N,3) deg/s
    pid: dict                 # P,I,D,F (N,3) in Betaflight pid units (1000 = full motor range)
    acc: np.ndarray           # (N,3) g, body
    quat: np.ndarray          # (N,4) w,x,y,z
    throttle: np.ndarray      # mixer throttle 0..1 (setpoint[3]/1000)
    rc_throttle: np.ndarray   # rcCommand[3] 1000..2000
    rc: np.ndarray            # (N,3) rcCommand roll/pitch/yaw
    motor: np.ndarray         # (N,4) motor output fraction 0..1
    motor_raw: np.ndarray     # (N,4) DShot value
    rpm: np.ndarray | None    # (N,4) mechanical rpm
    vbat: np.ndarray | None   # V
    amps: np.ndarray | None   # A (as logged; calibration not guaranteed)
    baro: np.ndarray | None   # m, relative to the FC's baro calibration
    debug: np.ndarray         # (N,8)
    debug_mode: str
    mode_bits: np.ndarray     # rcModeActivationMask at every main frame
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)

    def has_mode(self, name: str) -> np.ndarray:
        return (self.mode_bits >> BOX_BITS[name]) & 1 == 1


def _col(log: BlackboxLog, name: str, default=None):
    return log.main.get(name, default)


def _stack(log, fmt, n, default=0.0):
    cols = []
    for i in range(n):
        c = _col(log, fmt.format(i))
        cols.append(c.astype(float) if c is not None else np.full(len(log.main["time"]), default))
    return np.stack(cols, axis=1)


def mode_bits_series(log: BlackboxLog) -> np.ndarray:
    """rcModeActivationMask at every main frame, from S frames and FLIGHT_MODE events."""
    t = log.main["time"]
    changes: list[tuple[int, int]] = []
    if log.slow and "flightModeFlags" in log.slow:
        for ts, f in zip(log.slow["time"], log.slow["flightModeFlags"]):
            changes.append((int(ts), int(f)))
    for ev in log.events:
        if ev.get("name") == "FLIGHT_MODE":
            changes.append((int(ev["time"]), int(ev["flags"])))
            # the bits before the event are known too
            changes.append((int(ev["time"]) - 1, int(ev["last_flags"])))
    if not changes:
        return np.zeros(len(t), dtype=np.int64)
    changes.sort()
    ct = np.array([c[0] for c in changes])
    cf = np.array([c[1] for c in changes])
    idx = np.searchsorted(ct, t, side="right") - 1
    out = np.where(idx >= 0, cf[np.clip(idx, 0, None)], cf[0])
    return out.astype(np.int64)


def to_signals(log: BlackboxLog) -> Signals:
    m = log.main
    t = log.time_s
    dt = np.median(np.diff(t)) if len(t) > 1 else 1e-3
    fs = 1.0 / dt
    lo, hi = (log.header_ints("motorOutput") + [158, 2047])[:2]
    motor_raw = _stack(log, "motor[{}]", 4)
    motor = np.clip((motor_raw - lo) / max(hi - lo, 1), 0.0, 1.0)
    rpm = None
    if "eRPM[0]" in m:
        poles = log.header_int("motor_poles", 14)
        rpm = _stack(log, "eRPM[{}]", 4) * 100.0 / (poles / 2.0)
    q3 = _stack(log, "imuQuaternion[{}]", 3) / 32767.0
    w = np.sqrt(np.clip(1.0 - np.sum(q3 ** 2, axis=1), 0.0, 1.0))
    quat = np.column_stack([w, q3])
    acc1g = log.header_int("acc_1G", 2048)
    hires = 10.0 if log.header_int("blackbox_high_resolution", 0) else 1.0
    dm = log.header_int("debug_mode", 0)
    pid = {
        "P": _stack(log, "axisP[{}]", 3),
        "I": _stack(log, "axisI[{}]", 3),
        "D": np.column_stack([_stack(log, "axisD[{}]", 2), np.zeros(len(t))]) if "axisD[2]" not in m else _stack(log, "axisD[{}]", 3),
        "F": _stack(log, "axisF[{}]", 3),
    }
    return Signals(
        t=t, fs=fs,
        gyro=_stack(log, "gyroADC[{}]", 3) / hires,
        gyro_raw=_stack(log, "gyroUnfilt[{}]", 3) / hires,
        setpoint=_stack(log, "setpoint[{}]", 3) / hires,
        pid=pid,
        acc=_stack(log, "accSmooth[{}]", 3) / acc1g,
        quat=quat,
        throttle=_col(log, "setpoint[3]", np.zeros(len(t))).astype(float) / 1000.0,
        rc_throttle=_col(log, "rcCommand[3]", np.full(len(t), 1000)).astype(float) / hires,
        rc=_stack(log, "rcCommand[{}]", 3) / hires,
        motor=motor, motor_raw=motor_raw, rpm=rpm,
        vbat=m["vbatLatest"].astype(float) / 100.0 if "vbatLatest" in m else None,
        amps=m["amperageLatest"].astype(float) / 100.0 if "amperageLatest" in m else None,
        baro=m["baroAlt"].astype(float) / 100.0 if "baroAlt" in m else None,
        debug=_stack(log, "debug[{}]", 8),
        debug_mode=DEBUG_MODES.get(dm, str(dm)),
        mode_bits=mode_bits_series(log),
    )


# ----------------------------------------------------------------------------
# attitude helpers
# ----------------------------------------------------------------------------
def rot_row2(quat: np.ndarray) -> np.ndarray:
    """Third row of Betaflight's rMat: maps body vectors to the earth 'up' component."""
    w, x, y, z = quat.T
    return np.column_stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def euler_deg(quat: np.ndarray) -> np.ndarray:
    """roll, pitch, yaw in degrees (Betaflight sign conventions: roll right +, pitch nose up +)."""
    w, x, y, z = quat.T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.column_stack([roll, -pitch, yaw])


def tilt_deg(quat: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(rot_row2(quat)[:, 2], -1, 1)))


def vertical_acc(sig: Signals) -> np.ndarray:
    """Earth-frame upward specific force minus gravity, m/s^2."""
    r = rot_row2(sig.quat)
    a_up_g = np.sum(r * sig.acc, axis=1)
    return (a_up_g - 1.0) * G


# ----------------------------------------------------------------------------
# segmentation
# ----------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of True runs."""
    if not len(mask):
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.where(d == 1)[0]
    stops = np.where(d == -1)[0]
    return list(zip(starts, stops))


def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    runs = _runs(~mask)
    for a, b in runs:
        if a > 0 and b < len(mask) and (b - a) <= max_gap:
            out[a:b] = True
    return out


def _drop_short(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for a, b in _runs(mask):
        if b - a < min_len:
            out[a:b] = False
    return out


def thrust_calibration(sig: Signals) -> dict:
    """Identify c in  acc_z_body[g] = c * mean(rpm^2)  from the log itself.

    In the air the accelerometer measures thrust/mass along the body z axis, so it follows
    rpm^2. On the ground the normal force pins it at 1 g whatever the motors do. A sharp
    ratio that tracks rpm^2 with high correlation therefore means real flight, and gives
    the hover speed sqrt(1/c) and kT/m = c/4 without knowing the mass.
    """
    if sig.rpm is None or sig.n < 200:
        return {"ok": False}
    b, a = signal.butter(2, 2.0 / (sig.fs / 2), "low")
    az = signal.filtfilt(b, a, sig.acc[:, 2])
    S = signal.filtfilt(b, a, np.mean(sig.rpm ** 2, axis=1))
    hi = S > 0.3 * S.max()
    if hi.sum() < sig.fs:
        return {"ok": False}
    r = az[hi] / S[hi]
    hist, edges = np.histogram(r, bins=60)
    k = int(np.argmax(hist))
    c = 0.5 * (edges[k] + edges[k + 1])
    inl = hi & (np.abs(az - c * S) < 0.05)
    if inl.sum() > 20:
        # refine with least squares through the origin on the inliers
        c = float(np.sum(az[inl] * S[inl]) / np.sum(S[inl] ** 2))
        inl = hi & (np.abs(az - c * S) < 0.05)
    corr = float(np.corrcoef(az[inl], S[inl])[0, 1]) if inl.sum() > 20 else 0.0
    spread = float(np.std(S[inl]) / np.mean(S[inl])) if inl.sum() > 20 else 0.0
    secs = float(inl.sum() / sig.fs)
    ok = corr > 0.8 and secs > 3.0 and spread > 0.04
    return {"ok": ok, "c": float(c), "hover_rpm": float(np.sqrt(1.0 / c)) if c > 0 else None,
            "corr": corr, "inlier_s": secs, "rpm2_spread": spread}


def detect_airborne(sig: Signals, c: float | None = None) -> tuple[np.ndarray, dict]:
    """Decide which samples are in the air.

    With a thrust calibration c (see thrust_calibration) a sample is airborne when the
    motors make at least ~85 % of the weight AND the body-z accelerometer follows the
    thrust. Without one, fall back to motion of the vertical acceleration and attitude.
    """
    fs = sig.fs
    armed = sig.has_mode("ARM") if sig.mode_bits.any() else np.ones(sig.n, bool)
    b, a = signal.butter(2, 2.0 / (fs / 2), "low")
    info: dict = {}
    if c and sig.rpm is not None:
        az = signal.filtfilt(b, a, sig.acc[:, 2])
        S = signal.filtfilt(b, a, np.mean(sig.rpm ** 2, axis=1))
        tw = c * S                                   # thrust / weight
        air = armed & (tw > 0.85) & (np.abs(az - tw) < 0.12)
        info.update(method="thrust", thrust_to_weight=tw)
    else:
        b4, a4 = signal.butter(2, 4.0 / (fs / 2), "low")
        azv = signal.filtfilt(b4, a4, vertical_acc(sig)) if sig.n > 30 else vertical_acc(sig)
        tilt = tilt_deg(sig.quat)
        win = max(int(0.5 * fs), 5)
        kernel = np.ones(win) / win

        def rolling_std(x):
            m1 = np.convolve(x, kernel, "same")
            m2 = np.convolve(x * x, kernel, "same")
            return np.sqrt(np.clip(m2 - m1 * m1, 0, None))

        moving = (rolling_std(azv) > 0.15) | (rolling_std(tilt) > 0.4)
        air = armed & (sig.motor.mean(axis=1) > 0.25) & moving
        info.update(method="motion")
    air = _close_gaps(air, int(1.5 * fs))
    air = _drop_short(air, int(1.0 * fs))
    return air, info


# ----------------------------------------------------------------------------
# altitude estimation
# ----------------------------------------------------------------------------
def baro_update_rate(sig: Signals) -> float:
    if sig.baro is None:
        return 0.0
    changes = np.count_nonzero(np.diff(sig.baro) != 0)
    return changes / max(sig.t[-1] - sig.t[0], 1e-6)


def betaflight_altitude_replica(sig: Signals, altitude_lpf: int = 300, altitude_d_lpf: int = 100,
                                armed: np.ndarray | None = None) -> dict:
    """Re-run Betaflight 2025.12 calculateEstimatedAltitude() (baro only, no GPS) at 100 Hz.

    Returns the filtered relative altitude (m) and its derivative (m/s) that ALTHOLD would
    have used, resampled to the log time base.
    """
    if sig.baro is None:
        return {}
    rate = 100.0
    dt = 1.0 / rate
    tt = np.arange(sig.t[0], sig.t[-1], dt)
    baro_cm = np.interp(tt, sig.t, sig.baro * 100.0)
    arm = np.ones(len(tt), bool) if armed is None else np.interp(tt, sig.t, armed.astype(float)) > 0.5
    k_alt = pt2_gain(altitude_lpf / 100.0, dt)
    k_der = pt2_gain(altitude_d_lpf / 100.0, dt)
    alt = np.zeros(len(tt))
    der = np.zeros(len(tt))
    s1 = s2 = d1 = d2 = 0.0
    new_off = baro_cm[0]
    off = baro_cm[0]
    was_armed = False
    prev = 0.0
    for i in range(len(tt)):
        if not arm[i]:
            new_off = 0.2 * baro_cm[i] + 0.8 * new_off
            z = 0.0
            was_armed = False
        else:
            if not was_armed:
                off = new_off
                was_armed = True
            z = baro_cm[i] - off
        s1 += k_alt * (z - s1)
        s2 += k_alt * (s1 - s2)
        d = (s2 - prev) * rate
        prev = s2
        d1 += k_der * (d - d1)
        d2 += k_der * (d1 - d2)
        alt[i] = s2
        der[i] = d2
    return {
        "t": tt,
        "alt": alt / 100.0,
        "vario": der / 100.0,
        "alt_log": np.interp(sig.t, tt, alt / 100.0),
        "vario_log": np.interp(sig.t, tt, der / 100.0),
    }


def ground_reference(sig: Signals, airborne: np.ndarray | None) -> float:
    """Baro altitude of the take-off spot: median while disarmed/idle before the first spin-up."""
    if sig.baro is None:
        return 0.0
    first_air = int(np.argmax(airborne)) if airborne is not None and airborne.any() else sig.n
    idle = (np.arange(sig.n) < first_air) & (sig.motor.mean(axis=1) < 0.12)
    if idle.sum() > 10:
        return float(np.median(sig.baro[idle]))
    return float(np.median(sig.baro[: max(int(0.5 * sig.fs), 1)]))


def fuse_altitude(sig: Signals, baro_sigma: float = 0.25, acc_sigma: float = 0.6,
                  airborne: np.ndarray | None = None) -> dict:
    """Three-state Kalman smoother (altitude, vertical speed, accel bias) from baro + accel.

    This is the analysis-side 'best estimate' of height above the take-off spot, used to judge
    baro noise and hold quality; it is not what the FC uses.
    * before take-off the craft is known to sit at the take-off spot: position and speed are
      pinned there, and baro readings taken while the props spin on the ground are ignored
      (prop wash corrupts them)
    * on the ground after a landing only the speed is pinned (the landing spot may differ)
    * a Rauch-Tung-Striebel backward pass removes filter lag
    """
    if sig.baro is None:
        return {}
    z0 = ground_reference(sig, airborne)
    step = max(int(round(sig.fs / 200.0)), 1)
    t = sig.t[::step]
    dt = np.median(np.diff(t))
    b, a = signal.butter(2, 20.0 / (sig.fs / 2), "low")
    az_full = signal.filtfilt(b, a, vertical_acc(sig)) if sig.n > 30 else vertical_acc(sig)
    az = az_full[::step]
    baro = sig.baro[::step] - z0
    spinning = sig.motor.mean(axis=1)[::step] > 0.12
    new_baro = np.concatenate([[True], np.diff(baro) != 0])
    n = len(t)
    F = np.array([[1, dt, -0.5 * dt * dt], [0, 1, -dt], [0, 0, 1]])
    B = np.array([0.5 * dt * dt, dt, 0.0])
    Q = np.diag([0.25 * dt ** 4, dt ** 2, 0.0]) * acc_sigma ** 2
    Q[2, 2] = (0.02 ** 2) * dt
    H = np.array([1.0, 0.0, 0.0])
    Hv = np.array([0.0, 1.0, 0.0])
    R = baro_sigma ** 2
    x = np.array([0.0, 0.0, 0.0])
    P = np.diag([0.05, 0.05, 0.5])
    xs = np.zeros((n, 3)); Ps = np.zeros((n, 3, 3)); xp = np.zeros((n, 3)); Pp = np.zeros((n, 3, 3))
    air = np.zeros(n, bool) if airborne is None else airborne[::step]
    first_air = int(np.argmax(air)) if air.any() else n

    def upd(x, P, h, z, r):
        S = h @ P @ h + r
        K = P @ h / S
        return x + K * (z - h @ x), P - np.outer(K, h @ P)

    for i in range(n):
        x = F @ x + B * az[i]
        P = F @ P @ F.T + Q
        xp[i] = x; Pp[i] = P
        if not air[i]:
            x, P = upd(x, P, Hv, 0.0, 0.01 ** 2)
            if i < first_air:
                x, P = upd(x, P, H, 0.0, 0.02 ** 2)
            elif new_baro[i] and not spinning[i]:
                x, P = upd(x, P, H, baro[i], R)
        elif new_baro[i]:
            x, P = upd(x, P, H, baro[i], R)
        xs[i] = x; Ps[i] = P
    xsm = xs.copy()
    for i in range(n - 2, -1, -1):
        C = Ps[i] @ F.T @ np.linalg.inv(Pp[i + 1])
        xsm[i] = xs[i] + C @ (xsm[i + 1] - xp[i + 1])
    return {
        "t": t, "z0": z0,
        "alt": xsm[:, 0], "vz": xsm[:, 1], "acc_bias": xsm[:, 2],
        "alt_log": np.interp(sig.t, t, xsm[:, 0]),
        "vz_log": np.interp(sig.t, t, xsm[:, 1]),
    }


# ----------------------------------------------------------------------------
# hover, thrust and battery
# ----------------------------------------------------------------------------
def steady_hover_mask(sig: Signals, airborne: np.ndarray, vz: np.ndarray,
                      max_vz: float = 0.3, max_tilt: float = 12.0) -> np.ndarray:
    tilt = tilt_deg(sig.quat)
    win = max(int(0.3 * sig.fs), 3)
    vz_s = np.convolve(vz, np.ones(win) / win, "same")
    mask = airborne & (np.abs(vz_s) < max_vz) & (tilt < max_tilt) & (sig.motor.max(axis=1) < 0.98)
    # keep away from take-off/landing transients
    for a, b in _runs(airborne):
        guard = int(1.0 * sig.fs)
        mask[a:min(a + guard, b)] = False
        mask[max(b - guard, a):b] = False
    return _drop_short(mask, int(0.5 * sig.fs))


def hover_throttle(sig: Signals, hover: np.ndarray, mincheck: int = 1050) -> dict:
    """Hover throttle and the ap_hover_throttle value that reproduces it in ALTHOLD.

    ALTHOLD (autopilot_multirotor.c) outputs newThrottle in 1000..2000 units and maps it to
    0..1 with scaleRangef(newThrottle, max(mincheck,1000), 2000, 0, 1). Manual flight logs
    the mixer throttle 0..1 in setpoint[3]. Matching both gives
        ap_hover_throttle = mincheck + (2000 - mincheck) * hover_fraction.
    Tilt is compensated the same way ALTHOLD does (divide by cos tilt).
    """
    if hover.sum() < 10:
        return {}
    cos_t = np.clip(rot_row2(sig.quat)[:, 2], 0.5, 1.0)
    thr_level = sig.throttle * cos_t     # throttle that would be needed level
    mot_level = sig.motor.mean(axis=1) * cos_t
    h = hover
    out = {
        "throttle_mean": float(np.mean(thr_level[h])),
        "throttle_std": float(np.std(thr_level[h])),
        "motor_mean": float(np.mean(mot_level[h])),
        "rc_throttle_mean": float(np.mean(sig.rc_throttle[h])),
        "seconds": float(h.sum() / sig.fs),
        "mincheck_assumed": mincheck,
    }
    f = out["throttle_mean"]
    out["ap_hover_throttle_suggested"] = int(round(mincheck + (2000 - mincheck) * f))
    if sig.rpm is not None:
        out["rpm_mean"] = float(np.mean(sig.rpm[h].mean(axis=1)))
        out["rpm_sq_mean"] = float(np.mean(np.mean(sig.rpm[h] ** 2, axis=1)))
    if sig.vbat is not None:
        v = sig.vbat[h]
        out["vbat_mean"] = float(np.mean(v))
    return out


def battery_stats(sig: Signals, air: np.ndarray) -> dict:
    if sig.vbat is None:
        return {}
    v = sig.vbat
    out = {
        "v_start": float(np.median(v[: max(int(0.5 * sig.fs), 1)])),
        "v_end": float(np.median(v[-max(int(0.5 * sig.fs), 1):])),
        "v_min": float(v.min()),
    }
    cells = log_cells = int(np.clip(np.round(out["v_start"] / 3.9), 1, 8))
    out["cells"] = cells
    out["v_min_per_cell"] = out["v_min"] / cells
    if sig.amps is not None:
        i = sig.amps
        out["i_max"] = float(i.max())
        out["i_mean_air"] = float(i[air].mean()) if air.any() else 0.0
        trap = getattr(np, "trapezoid", None) or np.trapz
        mah = trap(np.clip(i, 0, None), sig.t) / 3.6
        out["mah_used"] = float(mah)
        # internal resistance from fast load changes (high-pass both signals)
        if sig.n > 100 and np.ptp(i) > 2:
            b, a = signal.butter(2, 0.5 / (sig.fs / 2), "high")
            dv = signal.filtfilt(b, a, v)
            di = signal.filtfilt(b, a, i)
            sel = np.abs(di) > 0.3
            if sel.sum() > 50:
                r = -np.polyfit(di[sel], dv[sel], 1)[0]
                cc = -np.corrcoef(di[sel], dv[sel])[0, 1]
                if cc > 0.8:
                    out["r_internal_ohm_apparent"] = float(r)
                    out["r_fit_corr"] = float(cc)
        if air.any():
            p_air = float(np.mean((v * i)[air]))
            out["power_air_w"] = p_air
    return out


def thrust_coefficient_check(sig: Signals, hover: np.ndarray, mass_kg: float | None,
                             kt_g_per_rpm2: float | None) -> dict:
    """Cross-check logged mass, prop data and current sensor at hover."""
    out: dict = {}
    if sig.rpm is None or hover.sum() < 10:
        return out
    rpm2 = float(np.mean(np.sum(sig.rpm[hover] ** 2, axis=1)))
    if kt_g_per_rpm2:
        thrust_g = kt_g_per_rpm2 * rpm2
        out["hover_thrust_from_props_g"] = thrust_g
        if mass_kg:
            out["thrust_to_mass_ratio"] = thrust_g / (mass_kg * 1000.0)
    if mass_kg:
        out["kt_identified_g_per_rpm2"] = mass_kg * 1000.0 / rpm2
    return out


def cg_from_thrust(sig: Signals, hover: np.ndarray, wheelbase_m: float | None = None) -> dict:
    """Centre of gravity offset from the hover thrust split (T ~ rpm^2).

    In steady hover the thrust-weighted mean of motor positions sits under the CG.
    Positions use the Betaflight QUADX order and a square X frame. Offsets are given as a
    fraction of the motor's x (or y) distance from the centre and, if the wheelbase
    (diagonal motor-to-motor distance) is known, in mm (x forward, y left).
    Motor-to-motor differences (worn bearings, bent props) look the same as a CG offset,
    so treat this as an indicator, not a measurement.
    """
    if hover.sum() < 10:
        return {}
    if sig.rpm is not None:
        w = np.mean(sig.rpm[hover] ** 2, axis=0)
        source = "rpm^2"
    else:
        w = np.mean(sig.motor[hover], axis=0) ** 2
        source = "motor command^2"
    share = w / w.sum()
    c = share @ QUADX_POS
    out = {"thrust_share": share.tolist(), "cg_frac_x": float(c[0]), "cg_frac_y": float(c[1]), "source": source}
    if wheelbase_m:
        half = wheelbase_m / (2.0 * np.sqrt(2.0))
        out["cg_x_mm"] = float(c[0] * half * 1000)
        out["cg_y_mm"] = float(c[1] * half * 1000)
    # yaw balance: motors 1 & 4 spin one way, 2 & 3 the other in QUADX
    out["yaw_pair_ratio"] = float((share[0] + share[3]) / (share[1] + share[2]))
    out["roll_I_mean"] = float(np.mean(sig.pid["I"][hover, 0]))
    out["pitch_I_mean"] = float(np.mean(sig.pid["I"][hover, 1]))
    out["yaw_I_mean"] = float(np.mean(sig.pid["I"][hover, 2]))
    return out


# ----------------------------------------------------------------------------
# hold quality
# ----------------------------------------------------------------------------
def hold_quality(t, alt, vz, mask, fs) -> dict:
    if mask.sum() < fs:
        return {}
    out = {"seconds": float(mask.sum() / fs)}
    segs = [(a, b) for a, b in _runs(mask) if b - a > fs]
    if not segs:
        return {}
    devs, drifts, ptp = [], [], []
    for a, b in segs:
        z = alt[a:b]
        tt = t[a:b]
        k, c = np.polyfit(tt, z, 1)
        drifts.append(k)
        devs.append(z - np.mean(z))
        ptp.append(np.ptp(z))
    d = np.concatenate(devs)
    out["alt_std_m"] = float(np.std(d))
    out["alt_ptp_m"] = float(max(ptp))
    out["drift_m_per_s"] = float(np.mean(np.abs(drifts)))
    out["vz_rms"] = float(np.sqrt(np.mean(vz[mask] ** 2)))
    return out


def althold_segments(sig: Signals, bf_alt: dict, cfg: dict) -> list[dict]:
    """Per ALTHOLD activation: reconstruct the target exactly as alt_hold_multirotor.c does."""
    if not sig.mode_bits.any():
        return []
    on = sig.has_mode("ALTHOLD")
    segs = []
    hover_thr = cfg.get("ap_hover_throttle", 1275)
    deadband = cfg.get("alt_hold_deadband", 20) / 100.0
    climb = cfg.get("alt_hold_climb_rate", 50) * 10.0 / 100.0  # m/s
    for a, b in _runs(on):
        if b - a < int(0.5 * sig.fs):
            continue
        tt = sig.t[a:b]
        alt = bf_alt["alt_log"][a:b]
        target = np.empty_like(alt)
        tgt = alt[0]
        lo = hover_thr - deadband * (hover_thr - 1000)
        hi = hover_thr + deadband * (2000 - hover_thr)
        prev_t = tt[0]
        for i in range(len(tt)):
            rc = sig.rc_throttle[a + i]
            f = 0.0
            if deadband > 0:
                if rc < lo:
                    f = (rc - 1000) / (lo - 1000) - 1.0
                elif rc > hi:
                    f = (rc - hi) / (2000 - hi)
            v = f * climb
            if abs(alt[i] - tgt) < climb * 1.0:
                tgt += v * (tt[i] - prev_t)
            prev_t = tt[i]
            target[i] = tgt
        if sig.debug_mode == "AUTOPILOT_ALTITUDE":
            target = sig.debug[a:b, 3] / 100.0
        err = alt - target
        segs.append({
            "t0": float(tt[0]), "t1": float(tt[-1]),
            "target": target, "alt": alt, "err_rms": float(np.sqrt(np.mean(err ** 2))),
            "err_max": float(np.max(np.abs(err))),
            "idx": (a, b),
        })
    return segs


# ----------------------------------------------------------------------------
# spectra, tracking
# ----------------------------------------------------------------------------
def psd(x: np.ndarray, fs: float, nperseg: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    n = min(nperseg, len(x))
    if n < 32:
        return np.array([]), np.array([])
    f, p = signal.welch(x - np.mean(x), fs=fs, nperseg=n, noverlap=n // 2, window="hann")
    return f, p


def noise_summary(sig: Signals, mask: np.ndarray) -> dict:
    out: dict = {}
    if mask.sum() < 512:
        mask = np.ones(sig.n, bool)
    for ax, name in enumerate(["roll", "pitch", "yaw"]):
        fr, pr = psd(sig.gyro_raw[mask, ax], sig.fs)
        ff, pf = psd(sig.gyro[mask, ax], sig.fs)
        if not len(fr):
            continue
        band = fr > 20
        peak = fr[band][np.argmax(pr[band])]
        out[name] = {
            "raw_rms_dps": float(np.std(sig.gyro_raw[mask, ax])),
            "filt_rms_dps": float(np.std(sig.gyro[mask, ax])),
            "raw_peak_hz": float(peak),
            "hf_reduction_db": float(10 * np.log10(np.sum(pr[fr > 80]) / max(np.sum(pf[ff > 80]), 1e-12))),
        }
    acc_hf = sig.acc[mask] - signal.medfilt(sig.acc[mask], [31, 1]) if mask.sum() > 31 else sig.acc[mask] * 0
    out["acc_vibration_rms_g"] = [float(v) for v in np.std(acc_hf, axis=0)]
    if sig.rpm is not None:
        out["motor_hz_mean"] = float(np.mean(sig.rpm[mask]) / 60.0)
    return out


def spectral_peaks(sig: Signals, mask: np.ndarray, max_peaks: int = 6) -> list[dict]:
    """Strong peaks in the unfiltered gyro, and how much of each gets through the filters.

    A peak is called motor-related if it sits within 7 % of 1x, 2x or 3x the mean motor
    frequency (3x = blade pass of a 3-blade prop). Peaks that stay put while the motor speed
    changes are usually frame, mount or loose-part resonances, or a control-loop oscillation.
    """
    if mask.sum() < 2048:
        mask = np.ones(sig.n, bool)
    nper = 2048
    fr = pf = pr = None
    for ax in range(3):
        f, p = psd(sig.gyro_raw[mask, ax], sig.fs, nper)
        f2, p2 = psd(sig.gyro[mask, ax], sig.fs, nper)
        if not len(f):
            return []
        pr = p if pr is None else pr + p
        pf = p2 if pf is None else pf + p2
        fr = f
    motor_hz = float(np.mean(sig.rpm[mask]) / 60.0) if sig.rpm is not None else None
    sel = fr > 15
    idx, props = signal.find_peaks(np.log10(pr[sel] + 1e-12), prominence=0.8, distance=4)
    order = np.argsort(pr[sel][idx])[::-1][:max_peaks]
    df = fr[1] - fr[0]
    out = []
    for k in sorted(idx[order]):
        f0 = float(fr[sel][k])
        band = (fr > f0 - 4) & (fr < f0 + 4)
        raw_rms = float(np.sqrt(np.sum(pr[band]) * df))
        filt_rms = float(np.sqrt(np.sum(pf[band]) * df))
        kind = "other"
        if motor_hz:
            per_motor = np.mean(sig.rpm[mask], axis=0) / 60.0
            lo_m, hi_m = float(per_motor.min()), float(per_motor.max())
            for h, name in [(1, "motor 1x"), (2, "motor 2x"), (3, "blade pass (3x)"), (4, "motor 4x")]:
                if h * lo_m * 0.95 <= f0 <= h * hi_m * 1.05:
                    kind = name
                    break
        out.append({"hz": f0, "kind": kind, "raw_rms_dps": raw_rms, "filtered_rms_dps": filt_rms,
                    "attenuation_db": float(20 * np.log10(raw_rms / max(filt_rms, 1e-9)))})
    return out


def motor_noise(sig: Signals, mask: np.ndarray) -> dict:
    if mask.sum() < sig.fs:
        return {}
    b, a = signal.butter(2, 20.0 / (sig.fs / 2), "low")
    lp = signal.filtfilt(b, a, sig.motor, axis=0)
    hf = (sig.motor - lp)[mask]
    return {"hf_std_pct": [float(v * 100) for v in np.std(hf, axis=0)],
            "mean_pct": [float(v * 100) for v in np.mean(sig.motor[mask], axis=0)]}


def tracking(sig: Signals, mask: np.ndarray) -> dict:
    out = {}
    if mask.sum() < 100:
        return out
    for ax, name in enumerate(["roll", "pitch", "yaw"]):
        e = sig.setpoint[mask, ax] - sig.gyro[mask, ax]
        out[name] = {
            "err_rms_dps": float(np.sqrt(np.mean(e ** 2))),
            "sp_rms_dps": float(np.sqrt(np.mean(sig.setpoint[mask, ax] ** 2))),
            "I_mean": float(np.mean(sig.pid["I"][mask, ax])),
        }
    return out


def step_response(sp: np.ndarray, gyro: np.ndarray, fs: float, throttle: np.ndarray | None = None,
                  win_s: float = 1.5, hop_s: float = 0.2, resp_s: float = 0.5, min_sp: float = 20.0) -> dict:
    """Step response by Wiener deconvolution, as in Plasmatree PID-Analyzer.

    1.5 s Hann windows shifted by 0.2 s; each gives a 0.5 s response. Windows whose setpoint
    never exceeds `min_sp` deg/s carry no information and are dropped. Returns the mean, its
    standard deviation, every window's response and the mean throttle of each window.
    """
    n, hop, m = int(win_s * fs), max(int(hop_s * fs), 1), int(resp_s * fs)
    if len(sp) < n:
        return {}
    w = np.hanning(n)
    steps, thr = [], []
    for s in range(0, len(sp) - n, hop):
        x = sp[s:s + n]
        if np.max(np.abs(x)) < min_sp:
            continue
        X = np.fft.rfft((x - x.mean()) * w)
        Y = np.fft.rfft((gyro[s:s + n] - gyro[s:s + n].mean()) * w)
        H = np.conj(X) * Y / (np.abs(X) ** 2 + 1e-4 * np.max(np.abs(X) ** 2) + 1e-12)
        st = np.cumsum(np.fft.irfft(H, n)[:m])
        if 0.1 < st[-m // 5:].mean() < 3.0:
            steps.append(st)
            thr.append(float(np.mean(throttle[s:s + n])) if throttle is not None else np.nan)
    if len(steps) < 3:
        return {}
    steps = np.array(steps)
    mean, std = steps.mean(axis=0), steps.std(axis=0)
    t = np.arange(m) / fs
    final = float(mean[int(0.6 * m):].mean())
    rise = int(np.argmax(mean >= 0.5 * final))
    return {"t": t, "step": mean, "std": std, "all": steps, "throttle": np.array(thr), "n_windows": len(steps),
            "peak": float(mean.max()), "t50_ms": float(t[rise] * 1000), "settle": final}


def throttle_spectrogram(x: np.ndarray, throttle: np.ndarray, fs: float, nperseg: int = 512,
                         bins: int = 25) -> dict:
    """Mean amplitude spectrum per throttle bin (PID-Analyzer / PIDtoolbox 'throttle x freq').

    Hann windows with 50 % overlap; each window is put in the bin of its mean throttle and the
    bins are averaged, so the picture does not depend on how long each throttle was held.
    Returned in dB of deg/s (or the signal's unit).
    """
    hop = nperseg // 2
    if len(x) < nperseg:
        return {}
    w = np.hanning(nperseg)
    nwin = (len(x) - nperseg) // hop + 1
    idx = np.arange(nperseg)[None, :] + hop * np.arange(nwin)[:, None]
    seg = x[idx]
    seg = (seg - seg.mean(axis=1, keepdims=True)) * w
    amp = np.abs(np.fft.rfft(seg, axis=1)) * 2.0 / w.sum()
    thr = throttle[idx].mean(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(thr, edges) - 1, 0, bins - 1)
    out = np.full((bins, amp.shape[1]), np.nan)
    count = np.bincount(k, minlength=bins)
    for b in range(bins):
        if count[b]:
            out[b] = amp[k == b].mean(axis=0)
    return {"freq": np.fft.rfftfreq(nperseg, 1.0 / fs), "edges": edges, "db": 20 * np.log10(out + 1e-6),
            "count": count}


def time_spectrogram(x: np.ndarray, fs: float, nperseg: int = 256) -> dict:
    f, t, S = signal.spectrogram(x - np.mean(x), fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    return {"f": f, "t": t, "db": 10 * np.log10(S + 1e-12)}


def checks_table(r: dict) -> list[dict]:
    """One row per check: name, value, reference, status (OK / WARN / INFO). No prose."""
    rows = []
    s, d = r["settings"], r["decode"]

    def add(name, value, ref, status):
        rows.append({"check": name, "value": value, "ref": ref, "status": status})

    add("Frame loss", f"{d['loss_pct']:.2f} % ({d['corrupt_frames']} corrupt)", "< 0.1 %",
        "WARN" if d["loss_pct"] > 0.1 else "OK")
    add("ALTHOLD engaged", "yes" if "ALTHOLD" in r["modes_present"] else "no", "", "INFO")
    add("Airborne / steady hover", f"{r['airborne_s']:.1f} s / {r['hover_s']:.1f} s", "", "INFO")
    h = r["hover"]
    if h:
        add("Hover throttle (tilt-comp.)", f"{h['throttle_mean']*100:.1f} %  (rc {h['rc_throttle_mean']:.0f})", "", "INFO")
        cur = s.get("ap_hover_throttle")
        add("ap_hover_throttle", f"{cur} set / {h['ap_hover_throttle_suggested']} est.",
            f"|diff| < 30 (mincheck {h['mincheck_assumed']} assumed)",
            "WARN" if cur is not None and abs(cur - h["ap_hover_throttle_suggested"]) > 30 else "OK")
    b = r["baro"]
    if b.get("takeoff_dip_m") is not None:
        add("Baro error at take-off", f"{b['takeoff_dip_m']:+.2f} m", "|e| < 0.5 m",
            "WARN" if abs(b["takeoff_dip_m"]) > 0.5 else "OK")
    if b.get("ground_spinup_shift_m") is not None:
        add("Baro shift, motors on ground", f"{b['ground_spinup_shift_m']:+.2f} m", "|e| < 0.3 m",
            "WARN" if abs(b["ground_spinup_shift_m"]) > 0.3 else "OK")
    if r["hold_manual"]:
        add("Height std, manual hover", f"{r['hold_manual']['alt_std_m']:.2f} m", "", "INFO")
    for p in r["noise"].get("peaks", []):
        if p["kind"] == "other" and p["hz"] < 150 and p["filtered_rms_dps"] > 2.0:
            add("Peak not tracking rpm", f"{p['hz']:.0f} Hz, {p['filtered_rms_dps']:.1f} deg/s after filters",
                "< 2 deg/s", "WARN")
            break
    mn = r.get("motor_noise") or {}
    if mn:
        v = max(mn["hf_std_pct"])
        add("Motor output noise (> 20 Hz)", f"{v:.1f} %", "< 5 %", "WARN" if v > 5 else "OK")
    if r["airborne_s"] > 0:
        add("Motor saturation", f"{r['motor_saturation_pct']:.1f} % of flight", "< 1 %",
            "WARN" if r["motor_saturation_pct"] > 1 else "OK")
    cg = r["cg"]
    if cg.get("cg_x_mm") is not None:
        add("CG offset from thrust split", f"x {cg['cg_x_mm']:+.1f} mm, y {cg['cg_y_mm']:+.1f} mm", "", "INFO")
    bat = r["battery"]
    if bat.get("grams_per_watt_hover"):
        add("Hover efficiency from logged current", f"{bat['grams_per_watt_hover']:.1f} g/W", "3 to 6 g/W (5\" tri-blade)",
            "WARN" if bat["grams_per_watt_hover"] > 9 else "OK")
    if bat.get("v_min_per_cell"):
        add("Min cell voltage", f"{bat['v_min_per_cell']:.2f} V", "> 3.5 V", "WARN" if bat["v_min_per_cell"] < 3.5 else "OK")
    dm = r.get("debug_mode")
    add("debug_mode", str(dm), "AUTOPILOT_ALTITUDE for ALTHOLD tests", "OK" if dm == "AUTOPILOT_ALTITUDE" else "INFO")
    return rows


# ----------------------------------------------------------------------------
# top-level
# ----------------------------------------------------------------------------
@dataclass
class AnalysisConfig:
    mass_kg: float | None = None
    wheelbase_m: float | None = None          # diagonal motor-to-motor distance
    thrust_c: float | None = None             # shared thrust calibration (acc_z[g] = c * mean rpm^2)
    kt_g_per_rpm2: float | None = None        # prop thrust coefficient, g per rpm^2
    mincheck: int = 1050


def settings_of_interest(log: BlackboxLog) -> dict:
    keys = ["ap_hover_throttle", "ap_throttle_min", "ap_throttle_max", "ap_altitude_p", "ap_altitude_i",
            "ap_altitude_d", "ap_altitude_f", "alt_hold_deadband", "alt_hold_climb_rate", "altitude_source",
            "altitude_lpf", "altitude_d_lpf", "altitude_prefer_baro", "baro_hardware", "thr_hover", "debug_mode",
            "looptime", "motor_kv", "motor_poles", "vbatref", "currentSensor", "acc_lpf_hz", "anti_gravity_gain",
            "throttle_boost", "tpa_rate", "tpa_breakpoint", "motor_idle", "dshot_bidir", "simplified_master_multiplier",
            "dyn_notch_min_hz", "dyn_notch_max_hz", "dyn_notch_count", "rpm_filter_harmonics", "gyro_lpf1_static_hz",
            "dterm_lpf1_static_hz", "blackbox_high_resolution"]
    out = {}
    for k in keys:
        if k in log.header:
            v = log.header[k]
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    for k in ["rollPID", "pitchPID", "yawPID", "levelPID"]:
        if k in log.header:
            out[k] = log.header[k]
    return out


def analyze(log: BlackboxLog, cfg: AnalysisConfig | None = None) -> dict:
    cfg = cfg or AnalysisConfig()
    sig = to_signals(log)
    settings = settings_of_interest(log)

    # decode quality
    total = log.stats.frames.get("I", 0) + log.stats.frames.get("P", 0)
    lost = log.stats.invalid_main
    decode = {
        "main_frames": total, "dropped_frames": lost, "corrupt_frames": log.stats.corrupt,
        "loss_pct": 100.0 * lost / max(total + lost, 1),
        "log_rate_hz": float(sig.fs), "duration_s": float(sig.t[-1]) if sig.n else 0.0,
    }

    # modes
    modes_present = sorted({name for name, bit in BOX_BITS.items() if np.any((sig.mode_bits >> bit) & 1)})

    # airborne + altitude
    calib = thrust_calibration(sig)
    c_used = calib["c"] if calib.get("ok") else cfg.thrust_c
    if c_used is None and cfg.mass_kg and cfg.kt_g_per_rpm2:
        c_used = 4.0 * cfg.kt_g_per_rpm2 / (cfg.mass_kg * 1000.0)
    calib["c_used"] = c_used
    calib["c_source"] = ("this log" if calib.get("ok") else
                         "shared from other logs" if cfg.thrust_c else
                         "mass and prop data" if c_used else "none")
    air, air_info = detect_airborne(sig, c_used)
    bf_alt = betaflight_altitude_replica(sig, settings.get("altitude_lpf", 300), settings.get("altitude_d_lpf", 100),
                                         armed=sig.has_mode("ARM") if sig.mode_bits.any() else None)
    fused = fuse_altitude(sig, airborne=air)
    vz = fused.get("vz_log", np.zeros(sig.n))
    hover = steady_hover_mask(sig, air, vz)

    airborne_s = float(air.sum() / sig.fs)

    hov = hover_throttle(sig, hover, cfg.mincheck)

    bat = battery_stats(sig, air)
    thr_chk = thrust_coefficient_check(sig, hover, cfg.mass_kg, cfg.kt_g_per_rpm2)
    if bat.get("power_air_w") and cfg.mass_kg and hov:
        gpw = cfg.mass_kg * 1000.0 / max(bat["power_air_w"], 1e-3)
        bat["grams_per_watt_hover"] = gpw

    cg = cg_from_thrust(sig, hover, cfg.wheelbase_m)
    if c_used and cfg.mass_kg:
        thr_chk["kt_from_accel_g_per_rpm2"] = c_used * cfg.mass_kg * 1000.0 / 4.0

    hold_manual = hold_quality(sig.t, fused.get("alt_log", np.zeros(sig.n)), vz, hover, sig.fs) if fused else {}
    ah = althold_segments(sig, bf_alt, settings) if bf_alt else []
    for s in ah:
        a, b = s["idx"]
        s["hold"] = hold_quality(sig.t[a:b], fused["alt_log"][a:b], vz[a:b], np.ones(b - a, bool), sig.fs)

    # baro behaviour
    baro_info = {}
    if sig.baro is not None and fused:
        res = (sig.baro - fused["z0"]) - fused["alt_log"]
        baro_info["update_hz"] = baro_update_rate(sig)
        baro_info["noise_std_air_m"] = float(np.std(res[air])) if air.any() else None
        first_air = int(np.argmax(air)) if air.any() else sig.n
        pre = np.arange(sig.n) < first_air
        ground = pre & (sig.motor.mean(axis=1) > 0.2)
        idle = pre & (sig.motor.mean(axis=1) <= 0.12)
        if air.any():
            spin = np.where((np.arange(sig.n) < first_air) & (sig.motor.mean(axis=1) > 0.12))[0]
            if len(spin):
                w = slice(spin[0], min(first_air + int(1.5 * sig.fs), sig.n))
                dip = sig.baro[w] - fused["z0"] - fused["alt_log"][w]
                k = int(np.argmin(dip))
                baro_info["takeoff_dip_m"] = float(dip[k])
                baro_info["takeoff_dip_t"] = float(sig.t[w][k])
        if ground.sum() > sig.fs and idle.sum() > sig.fs:
            shift = float(np.median(sig.baro[ground]) - np.median(sig.baro[idle]))
            baro_info["ground_spinup_min_m"] = float(np.min(sig.baro[ground]) - np.median(sig.baro[idle]))
            baro_info["ground_spinup_shift_m"] = shift
    noise = noise_summary(sig, hover if hover.any() else air)
    peaks = spectral_peaks(sig, hover if hover.sum() > 2048 else air)
    noise["peaks"] = peaks
    for p in peaks:
            break
    mnoise = motor_noise(sig, hover if hover.any() else air)
    track = tracking(sig, air)
    steps = {}
    for ax, name in enumerate(["roll", "pitch", "yaw"]):
        sr = step_response(sig.setpoint[air, ax], sig.gyro[air, ax], sig.fs, sig.throttle[air]) \
            if air.sum() > sig.fs * 2 else {}
        if sr:
            steps[name] = sr
    spec_mask = air if air.sum() > sig.fs else np.ones(sig.n, bool)
    specs = {}
    for label, arr in (("gyro_prefilt", sig.gyro_raw), ("gyro", sig.gyro), ("dterm", sig.pid["D"])):
        specs[label] = [throttle_spectrogram(arr[spec_mask, k], sig.throttle[spec_mask], sig.fs) for k in range(3)]

    sat = float(np.mean(np.any(sig.motor[air] > 0.99, axis=1)) * 100) if air.any() else 0.0

    events = []
    t0 = log.main["time"][0] if len(log.main["time"]) else 0
    for ev in log.events:
        e = {"name": ev["name"], "t": (ev.get("time", t0) - t0) / 1e6}
        if ev["name"] == "DISARM":
            e["reason"] = DISARM_REASONS.get(ev.get("reason"), str(ev.get("reason")))
        if ev["name"] == "FLIGHT_MODE":
            e["modes"] = [n for n, b in BOX_BITS.items() if (ev["flags"] >> b) & 1]
        events.append(e)


    result = {
        "file_index": log.index,
        "firmware": log.firmware,
        "board": log.header.get("Board information", ""),
        "settings": settings,
        "decode": decode,
        "modes_present": modes_present,
        "events": events,
        "airborne_s": airborne_s,
        "thrust_calibration": {k: v for k, v in calib.items()},
        "airborne_method": air_info.get("method"),
        "hover_s": float(hover.sum() / sig.fs),
        "hover": hov,
        "thrust_check": thr_chk,
        "battery": bat,
        "cg": cg,
        "hold_manual": hold_manual,
        "althold": [{k: v for k, v in s.items() if k not in ("target", "alt", "idx")} for s in ah],
        "baro": baro_info,
        "noise": noise,
        "tracking": track,
        "step_response": {k: {kk: vv for kk, vv in v.items() if kk in ("n_windows", "peak", "t50_ms", "settle")}
                          for k, v in steps.items()},
        "debug_mode": sig.debug_mode,
        "motor_saturation_pct": sat,
        "motor_noise": mnoise,
        # arrays for plotting (not serialised)
        "_sig": sig, "_air": air, "_hover": hover, "_bf_alt": bf_alt, "_fused": fused,
        "_althold": ah, "_steps": steps, "_specs": specs,
    }
    result["checks"] = checks_table(result)
    return result


def jsonable(result: dict) -> dict:
    """Strip arrays and private keys so the result can be written as JSON."""
    def conv(v):
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            return None
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v
    return conv(result)


def analyze_many(logs: list[BlackboxLog], cfg: AnalysisConfig | None = None) -> list[dict]:
    """Analyse several logs of the same aircraft, sharing the thrust calibration.

    Logs where the craft clearly flew give c (acc_z = c * rpm^2); its median is then used
    for logs that only contain ground runs, so those are not mistaken for flight.
    """
    cfg = cfg or AnalysisConfig()
    cs = []
    for lg in logs:
        cal = thrust_calibration(to_signals(lg))
        if cal.get("ok"):
            cs.append(cal["c"])
    shared = float(np.median(cs)) if cs else cfg.thrust_c
    out = []
    for lg in logs:
        c2 = AnalysisConfig(**{**cfg.__dict__, "thrust_c": shared})
        out.append(analyze(lg, c2))
    return out
