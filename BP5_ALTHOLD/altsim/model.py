"""Physical sub-models and their default parameters.

Defaults for the motor, prop and baro were identified from the user's BP5 logs
(LOG00090, LOG00092; Betaflight 2025.12.2, 900 g, RS2205 2300KV, HQ 5x4.5x3, 4S) with
`python -m altsim calibrate`. Values that could not come from the logs are marked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665
GRAM_TO_N = G / 1000.0


@dataclass
class MotorParams:
    # steady state: rpm + c*rpm^2 = kv_eff * (dshot_fraction * V)   (back-EMF plus prop load)
    kv_eff: float = 2271.0          # identified (nominal KV 2300)
    load_c: float = 3.035e-5        # identified
    tau_s: float = 0.040            # first-order spin-up/down time constant, identified (rpm vs command)
    output_low: int = 158           # Betaflight motorOutput low (DShot value at motor_idle)
    output_high: int = 2047

    def rpm_ss(self, out01: float, v: float) -> float:
        """Steady-state rpm for Betaflight motor output 0..1 (0 = idle) at battery voltage v."""
        dshot = (self.output_low + out01 * (self.output_high - self.output_low)) / 2047.0
        x = max(dshot * v, 0.0)
        c = self.load_c
        return (-1.0 + math.sqrt(1.0 + 4.0 * c * self.kv_eff * x)) / (2.0 * c)

    def out_for_rpm(self, rpm: float, v: float) -> float:
        x = (rpm + self.load_c * rpm * rpm) / self.kv_eff
        dshot = x / v
        return (dshot * 2047.0 - self.output_low) / (self.output_high - self.output_low)


@dataclass
class PropParams:
    kt_g_per_rpm2: float = 1.65e-6       # identified: body-z accel vs rpm^2 at 900 g (prop-bench prior 1.55e-6)
    power_w_per_rpm3: float = 2.47e-11   # electrical power per motor; from a 5x4.5x3 bench test (not the user's motor)
    yaw_torque_ratio: float = 0.016      # Q/T in metres (typical 5" tri-blade; estimate)

    def thrust_n(self, rpm: float) -> float:
        return self.kt_g_per_rpm2 * rpm * rpm * GRAM_TO_N

    def power_w(self, rpm: float) -> float:
        return self.power_w_per_rpm3 * rpm ** 3


# LiPo open-circuit voltage per cell vs state of charge (typical curve)
_SOC = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
_OCV = np.array([3.27, 3.61, 3.69, 3.73, 3.77, 3.79, 3.82, 3.87, 3.92, 3.98, 4.06, 4.20])


@dataclass
class BatteryParams:
    cells: int = 4
    capacity_mah: float = 1550.0
    r_internal_ohm: float = 0.04    # from LOG00090 sag with the power model (logged current is not trustworthy)
    soc_start: float = 0.95         # 16.52 V at rest in LOG00090 -> ~4.13 V/cell
    usable_soc: float = 0.2         # stop flight-time estimates at 20 % left

    def ocv(self, soc: float) -> float:
        return self.cells * float(np.interp(soc, _SOC, _OCV))

    def terminal(self, soc: float, current: float) -> float:
        return self.ocv(soc) - current * self.r_internal_ohm


@dataclass
class BaroParams:
    """Barometer as Betaflight sees it.

    noise and update rate: hover residuals in LOG00090/92 (robust std 0.17-0.26 m, ~14 Hz).
    Rotor effects, fitted by eye to the take-off of LOG00090 and LOG00092 (both show the same):
      on the ground with thrust: overpressure, reads LOW by up to ~3.3 m at 80 % thrust
      first ~2.5 m of climb: reads HIGH by ~2-3 m, fading with height
    error = -ground_m * TW * exp(-h/0.05) + wash_m * TW / (1 + (h/wash_h)^2) * (1 - exp(-h/0.05))
    These are empirical and specific to where the baro sits on this FC.
    """
    rate_hz: float = 13.0
    noise_m: float = 0.21
    ground_m: float = 4.0
    wash_m: float = 2.8
    wash_h_m: float = 1.6
    enable_rotor_effects: bool = True

    def bias(self, h: float, tw: float) -> float:
        if not self.enable_rotor_effects:
            return 0.0
        h = max(h, 0.0)
        near = math.exp(-h / 0.05)
        return -self.ground_m * tw * near + self.wash_m * tw / (1.0 + (h / self.wash_h_m) ** 2) * (1.0 - near)


@dataclass
class AeroParams:
    drag_lin_xy: float = 0.15     # N per m/s (estimate)
    drag_lin_z: float = 0.25      # N per m/s, includes rotor inflow damping (estimate)
    drag_quad: float = 0.012      # N per (m/s)^2 (estimate)
    rot_damp: float = 0.0008      # N m per rad/s (estimate)


@dataclass
class Geometry:
    wheelbase_m: float = 0.225    # NOT measured: typical 5" X frame; replace with the BP5 value
    rotor_z_m: float = 0.015


@dataclass
class BetaflightParams:
    """Settings that matter for ALTHOLD, defaults taken from the user's log header."""
    ap_hover_throttle: float = 1550
    ap_throttle_min: float = 1100
    ap_throttle_max: float = 1700
    ap_altitude_p: float = 15
    ap_altitude_i: float = 15
    ap_altitude_d: float = 15
    ap_altitude_f: float = 15
    alt_hold_deadband: float = 20
    alt_hold_climb_rate: float = 50
    altitude_lpf: float = 300
    altitude_d_lpf: float = 100
    mincheck: float = 1050          # not in the log header: Betaflight default
    motor_idle: float = 550         # 5.5 %
    roll_pid: tuple = (40, 72, 27)
    pitch_pid: tuple = (42, 75, 30)
    yaw_pid: tuple = (40, 72, 0)
    level_p: float = 50
    angle_limit: float = 60
    tpa_rate: float = 65
    tpa_breakpoint: float = 1350
    dterm_lpf_hz: float = 75
    gyro_lpf_hz: float = 300
    pidsum_limit: float = 500
    pidsum_limit_yaw: float = 400
    iterm_windup: float = 80


@dataclass
class SimParams:
    motor: MotorParams = field(default_factory=MotorParams)
    prop: PropParams = field(default_factory=PropParams)
    battery: BatteryParams = field(default_factory=BatteryParams)
    baro: BaroParams = field(default_factory=BaroParams)
    aero: AeroParams = field(default_factory=AeroParams)
    geom: Geometry = field(default_factory=Geometry)
    bf: BetaflightParams = field(default_factory=BetaflightParams)
    dt: float = 0.001
    seed: int = 1


# ----------------------------------------------------------------------------------------
# static trim: what each motor must do to hover with a given mass/CG
# ----------------------------------------------------------------------------------------
def hover_trim(mp, sp: SimParams, soc: float | None = None, extra_w: float = 0.0) -> dict:
    """Solve the 4 motor thrusts for hover (sum = weight; roll, pitch and yaw moments = 0 about the CG)."""
    from .components import motor_positions
    pos = motor_positions(sp.geom.wheelbase_m, sp.geom.rotor_z_m) - mp.cg
    k = sp.prop.yaw_torque_ratio
    spin = np.array([-1.0, 1.0, 1.0, -1.0])  # yaw reaction sign per motor (matches Betaflight's yaw mixer)
    A = np.vstack([np.ones(4), pos[:, 1], -pos[:, 0], spin * k])
    b = np.array([mp.mass * G, 0.0, 0.0, 0.0])
    T = np.linalg.solve(A, b)
    rpm = np.sqrt(np.clip(T, 0, None) / (sp.prop.kt_g_per_rpm2 * GRAM_TO_N))
    soc = sp.battery.soc_start if soc is None else soc
    p_elec = float(np.sum(sp.prop.power_w(rpm))) + mp.avionics_w + extra_w
    v = sp.battery.ocv(soc)
    for _ in range(20):
        i = p_elec / v
        v = sp.battery.terminal(soc, i)
    out = np.array([sp.motor.out_for_rpm(r, v) for r in rpm])
    rpm_max = sp.motor.rpm_ss(1.0, v)
    t_max = 4 * sp.prop.thrust_n(rpm_max)
    # ALTHOLD: throttle 0..1 = (newThrottle - mincheck) / (2000 - mincheck); the mixer adds the
    # roll/pitch/yaw split on top of the mean output.
    hover_thr = float(np.mean(out))
    ap = sp.bf.mincheck + (2000 - sp.bf.mincheck) * hover_thr
    return {
        "thrust_n": T, "rpm": rpm, "out": out, "voltage": v, "current": p_elec / v, "power_w": p_elec,
        "hover_throttle": hover_thr, "max_out": float(out.max()), "headroom": float(1.0 - out.max()),
        "tw_max": float(t_max / (mp.mass * G)), "rpm_max": float(rpm_max),
        "ap_hover_throttle": float(ap),
    }


def flight_time_estimate(mp, sp: SimParams, dt_s: float = 1.0) -> dict:
    """Hover-only endurance by stepping the battery model (no wind, no manoeuvres)."""
    soc = sp.battery.soc_start
    t = 0.0
    cap_as = sp.battery.capacity_mah * 3.6
    v_end = None
    while soc > sp.battery.usable_soc and t < 3600:
        tr = hover_trim(mp, sp, soc)
        if tr["max_out"] > 0.98:
            break
        soc -= tr["current"] * dt_s / cap_as
        t += dt_s
        v_end = tr["voltage"]
    return {"hover_minutes": t / 60.0, "v_end": v_end, "soc_end": soc}
