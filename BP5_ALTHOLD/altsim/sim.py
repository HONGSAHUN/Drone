"""6-DOF quadrotor with a Betaflight 2025.12 ALTHOLD replica in the loop.

What is modelled
  * rigid body with the CG and inertia of the actual part layout (components.py)
  * four motors: first-order rpm lag to a voltage-dependent steady state, thrust = kT rpm^2,
    yaw reaction torque, thrust acting at the motor positions (so a CG offset creates a moment)
  * LiPo battery: OCV(SoC) - I R, current from prop power + avionics load
  * barometer: update rate, noise, rotor overpressure/wash near the ground (fitted to the logs)
  * Betaflight: baro-only altitude estimator (position.c), ALTHOLD target logic
    (alt_hold_multirotor.c), altitude PID with its scaling, I relax, D boost, tilt compensation
    and throttle limits (autopilot_multirotor.c), angle mode, rate PID with Betaflight term
    scaling, TPA on D, legacy QUADX mixer with airmode
What is not
  * attitude estimation error, gyro noise and filters beyond one PT1, feedforward, RPM filter,
    blade flapping, propwash on attitude, ESC desync. Attitude is controlled well enough here
    that these do not change the altitude results much; treat absolute attitude numbers loosely.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .components import MassProps, motor_positions
from .model import G, GRAM_TO_N, SimParams

PTERM_SCALE = 0.032029
ITERM_SCALE = 0.244381
DTERM_SCALE = 0.000529
ALT_P_SCALE, ALT_I_SCALE, ALT_D_SCALE, ALT_F_SCALE = 0.01, 0.003, 0.01, 0.01
MIX = ((-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (1.0, -1.0, -1.0))  # roll, pitch, yaw per motor
SPIN = (-1.0, 1.0, 1.0, -1.0)


def _pt1k(f, dt):
    w = 2 * math.pi * f * dt
    return w / (w + 1)


def _pt2k(f, dt):
    corr = 1.0 / math.sqrt(2 ** 0.5 - 1.0)
    return _pt1k(f * corr, dt)


@dataclass
class Inputs:
    """Pilot commands at one instant. Sticks in Betaflight rcCommand units."""
    throttle: float = 1000.0           # 1000..2000
    roll_deg: float = 0.0              # angle-mode target, + = right
    pitch_deg: float = 0.0             # + = nose down (forward)
    yaw_rate: float = 0.0              # deg/s
    althold: bool = False


@dataclass
class Disturbance:
    wind: tuple = (0.0, 0.0, 0.0)      # earth-frame air velocity, m/s (z up)
    extra_mass_kg: float = 0.0


@dataclass
class SimResult:
    t: np.ndarray
    data: dict
    meta: dict = field(default_factory=dict)


class Simulator:
    def __init__(self, mp: MassProps, sp: SimParams):
        self.mp = mp
        self.sp = sp
        self.rng = random.Random(sp.seed)
        self.motor_pos = motor_positions(sp.geom.wheelbase_m, sp.geom.rotor_z_m) - mp.cg
        J = mp.inertia
        self.J = J
        self.Jinv = np.linalg.inv(J)

    # ------------------------------------------------------------------
    def run(self, duration: float, pilot: Callable[[float, dict], Inputs],
            disturb: Callable[[float], Disturbance] | None = None, record_hz: float = 200.0,
            start_height: float = 0.0, start_rpm: float | None = None, seed: int | None = None) -> SimResult:
        sp, mp = self.sp, self.mp
        if seed is not None:
            self.rng = random.Random(seed)
        bf, mo, pr, ba, br, ae = sp.bf, sp.motor, sp.prop, sp.battery, sp.baro, sp.aero
        dt = sp.dt
        n = int(round(duration / dt))
        rng = self.rng
        m0 = mp.mass
        Jxx, Jyy, Jzz = mp.inertia[0, 0], mp.inertia[1, 1], mp.inertia[2, 2]
        Jxy, Jxz, Jyz = mp.inertia[0, 1], mp.inertia[0, 2], mp.inertia[1, 2]
        Ji = self.Jinv
        mpos = [tuple(p) for p in self.motor_pos]
        kt = pr.kt_g_per_rpm2 * GRAM_TO_N
        kq = pr.yaw_torque_ratio
        pw = pr.power_w_per_rpm3
        cap_as = ba.capacity_mah * 3.6

        # ---- state
        x = y = 0.0
        z = start_height
        vx = vy = vz = 0.0
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        p = q = r = 0.0
        soc = ba.soc_start
        vbat = ba.ocv(soc)
        if start_rpm is None:
            start_rpm = mo.rpm_ss(0.0, vbat)
        rpm = [start_rpm] * 4
        on_ground = start_height <= 0.0

        # ---- FC state
        gyro_f = [0.0, 0.0, 0.0]
        gyro_prev = [0.0, 0.0, 0.0]
        dterm_f = [0.0, 0.0, 0.0]
        iterm = [0.0, 0.0, 0.0]
        kg = _pt1k(bf.gyro_lpf_hz, dt)
        kd = _pt1k(bf.dterm_lpf_hz, dt)
        gains = [bf.roll_pid, bf.pitch_pid, bf.yaw_pid]
        angle_gain = bf.level_p / 10.0
        tpa_bp = (bf.tpa_breakpoint - 1000) / 1000.0
        tpa_rate = bf.tpa_rate / 100.0
        alt_dt = 0.01
        alt_every = max(int(round(alt_dt / dt)), 1)
        k_alt = _pt2k(bf.altitude_lpf / 100.0, alt_dt)
        k_der = _pt2k(bf.altitude_d_lpf / 100.0, alt_dt)
        a1 = a2 = d1 = d2 = 0.0
        alt_prev = 0.0
        alt_est = 0.0
        vario = 0.0
        baro_every = max(int(round(1.0 / (br.rate_hz * dt))), 1)
        baro_offset_raw = 50.0 + rng.uniform(-5, 5)        # absolute baro altitude of the field (arbitrary)
        baro_raw = baro_offset_raw + z
        baro_zero = baro_raw                                # zeroed at arming (t = 0)
        ah_active = False
        ah_target = 0.0
        ah_i = 0.0
        ah_tv = 0.0
        ap_thr = 0.0
        hover_thr = bf.ap_hover_throttle
        dead = bf.alt_hold_deadband / 100.0
        max_vel = bf.alt_hold_climb_rate * 10.0          # cm/s
        ap_kp, ap_ki = bf.ap_altitude_p * ALT_P_SCALE, bf.ap_altitude_i * ALT_I_SCALE
        ap_kd, ap_kf = bf.ap_altitude_d * ALT_D_SCALE, bf.ap_altitude_f * ALT_F_SCALE
        minchk = max(bf.mincheck, 1000.0)
        alt_dbg = {"P": 0.0, "I": 0.0, "D": 0.0, "F": 0.0}
        out = [0.0] * 4
        tw = 0.0

        rec_every = max(int(round(1.0 / (record_hz * dt))), 1)
        nrec = n // rec_every + 1
        keys = ["z", "vz", "x", "vx", "target", "alt_est", "vario", "baro", "throttle", "ap_P", "ap_I", "ap_D", "ap_F",
                "out1", "out2", "out3", "out4", "rpm_mean", "vbat", "current", "soc", "roll", "pitch", "tilt",
                "althold", "rc_throttle", "tw"]
        rec = {k: np.zeros(nrec) for k in keys}
        tr = np.zeros(nrec)
        ri = 0
        sat_count = 0
        sat_steps = 0
        current = 0.0
        last_dist = Disturbance()
        dist_every = max(int(round(0.01 / dt)), 1)
        strike_t = None

        for step in range(n):
            t = step * dt
            # rotation matrix body->earth
            r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qw * qz); r02 = 2 * (qx * qz + qw * qy)
            r10 = 2 * (qx * qy + qw * qz); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qw * qx)
            r20 = 2 * (qx * qz - qw * qy); r21 = 2 * (qy * qz + qw * qx); r22 = 1 - 2 * (qx * qx + qy * qy)

            if step % dist_every == 0 and disturb is not None:
                last_dist = disturb(t)
            m = m0 + last_dist.extra_mass_kg

            # ---------------- pilot + Betaflight -------------------
            state = {"t": t, "z": z, "vz": vz, "x": x, "vx": vx, "alt_est": alt_est, "althold": ah_active}
            inp = pilot(t, state)

            # barometer sampling
            if step % baro_every == 0:
                h_ground = max(z, 0.0)
                baro_raw = baro_offset_raw + z + br.bias(h_ground, tw) + rng.gauss(0.0, br.noise_m)

            # altitude task + ALTHOLD at 100 Hz
            if step % alt_every == 0:
                zc = (baro_raw - baro_zero) * 100.0
                a1 += k_alt * (zc - a1)
                a2 += k_alt * (a1 - a2)
                der = (a2 - alt_prev) / alt_dt
                alt_prev = a2
                d1 += k_der * (der - d1)
                d2 += k_der * (d1 - d2)
                alt_est, vario = a2, d2      # cm, cm/s
                if inp.althold and not ah_active:
                    ah_active = True
                    ah_i = 0.0
                    ah_target = alt_est
                    ah_tv = 0.0
                elif not inp.althold:
                    ah_active = False
                if ah_active:
                    # altHoldUpdateTargetAltitude
                    f = 0.0
                    if dead > 0 and inp.throttle > 1050:
                        lo = hover_thr - dead * (hover_thr - 1000)
                        hi = hover_thr + dead * (2000 - hover_thr)
                        if inp.throttle < lo:
                            f = (inp.throttle - 1000) / (lo - 1000) - 1.0
                        elif inp.throttle > hi:
                            f = (inp.throttle - hi) / (2000 - hi)
                    ah_tv = f * max_vel
                    if abs(alt_est - ah_target) < max_vel * 1.0:
                        ah_target += ah_tv * alt_dt
                    # altitudeControl
                    err = ah_target - alt_est
                    P = err * ap_kp
                    relax = 1.0 if abs(err) < 200.0 else 0.1
                    ah_i = min(max(ah_i + err * ap_ki * relax * alt_dt, -200.0), 200.0)
                    av = abs(vario)
                    dboost = (3.0 * (av / 500.0) - 2.0) / (av / 500.0) if av > 500.0 else 1.0
                    D = vario * dboost * ap_kd
                    F = ah_tv * ap_kf
                    off = P + ah_i - D + F + (hover_thr - 1000)
                    off *= 1.0 / max(r22, 0.5)
                    nt = min(max(1000 + off, bf.ap_throttle_min), bf.ap_throttle_max)
                    ap_thr = min(max((nt - minchk) / (2000 - minchk), 0.0), 1.0)
                    alt_dbg = {"P": P, "I": ah_i, "D": -D, "F": F}

            thr = ap_thr if ah_active else min(max((inp.throttle - 1000) / 1000.0, 0.0), 1.0)
            if strike_t is not None:
                thr = 0.0

            # attitude (angle mode -> rate PID)
            roll = math.degrees(math.atan2(r21, r22))
            pitch = math.degrees(math.atan2(-r20, r22))
            lim = bf.angle_limit
            sp_rate = (angle_gain * (min(max(inp.roll_deg, -lim), lim) - roll),
                       angle_gain * (min(max(inp.pitch_deg, -lim), lim) - pitch),
                       inp.yaw_rate)
            gyro = (math.degrees(p), math.degrees(q), math.degrees(r))
            tpa = 1.0 - tpa_rate * (thr - tpa_bp) / (1.0 - tpa_bp) if thr > tpa_bp else 1.0
            pid = [0.0, 0.0, 0.0]
            airborne_ctl = ((not on_ground) or thr > 0.15) and strike_t is None
            for ax in range(3):
                g = gyro_f[ax] + kg * (gyro[ax] - gyro_f[ax])
                gyro_f[ax] = g
                e = sp_rate[ax] - g
                Pp, Ii, Dd = gains[ax]
                pterm = Pp * PTERM_SCALE * e
                if airborne_ctl:
                    iterm[ax] = min(max(iterm[ax] + Ii * ITERM_SCALE * e * dt, -400.0), 400.0)
                else:
                    iterm[ax] = 0.0
                draw = -(g - gyro_prev[ax]) / dt * Dd * DTERM_SCALE * tpa
                gyro_prev[ax] = g
                dterm_f[ax] += kd * (draw - dterm_f[ax])
                lim_s = bf.pidsum_limit if ax < 2 else bf.pidsum_limit_yaw
                pid[ax] = min(max(pterm + iterm[ax] + dterm_f[ax], -lim_s), lim_s) / 1000.0
            # legacy mixer with airmode
            mix = [MIX[i][0] * pid[0] + MIX[i][1] * pid[1] + MIX[i][2] * pid[2] for i in range(4)]
            mmax, mmin = max(mix), min(mix)
            rng_m = mmax - mmin
            if rng_m > 1.0:
                mix = [v / rng_m for v in mix]
                mmax, mmin = max(mix), min(mix)
            thr_m = min(max(thr, -mmin), 1.0 - mmax)
            sat = False
            for i in range(4):
                o = thr_m + mix[i]
                if o >= 0.999:
                    sat = True
                out[i] = min(max(o, 0.0), 1.0)
            if not airborne_ctl:
                out = [0.0] * 4
            if sat:
                sat_count += 1
            sat_steps += 1

            # ---------------- plant -------------------------------
            Tsum = 0.0
            tx = ty = tz = 0.0
            pwr = mp.avionics_w
            for i in range(4):
                rss = mo.rpm_ss(out[i], vbat)
                rpm[i] += (rss - rpm[i]) * dt / mo.tau_s
                Ti = kt * rpm[i] * rpm[i]
                Tsum += Ti
                px_, py_, _ = mpos[i]
                tx += py_ * Ti
                ty += -px_ * Ti
                tz += SPIN[i] * kq * Ti
                pwr += pw * rpm[i] ** 3
            # moment from the z offset of the thrust line is zero (thrust || body z)
            current = pwr / max(vbat, 1.0)
            soc -= current * dt / cap_as
            vbat = ba.terminal(soc, current)
            tw = Tsum / (m * G)

            # forces in earth frame
            wx, wy, wz = last_dist.wind
            ax_rel, ay_rel, az_rel = vx - wx, vy - wy, vz - wz
            sp_rel = math.sqrt(ax_rel * ax_rel + ay_rel * ay_rel + az_rel * az_rel)
            fx = r02 * Tsum - ae.drag_lin_xy * ax_rel - ae.drag_quad * sp_rel * ax_rel
            fy = r12 * Tsum - ae.drag_lin_xy * ay_rel - ae.drag_quad * sp_rel * ay_rel
            fz = r22 * Tsum - ae.drag_lin_z * az_rel - ae.drag_quad * sp_rel * az_rel - m * G
            if on_ground and fz <= 0.0:
                vx = vy = vz = 0.0
                p = q = r = 0.0
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
                z = 0.0
            else:
                on_ground = False
                vx += fx / m * dt; vy += fy / m * dt; vz += fz / m * dt
                x += vx * dt; y += vy * dt; z += vz * dt
                if z <= 0.0 and vz < 0.0:
                    if ah_active and vz < -0.3 and strike_t is None:
                        strike_t = t          # hit the ground under ALTHOLD: treat as a crash, disarm
                    z = 0.0; vz = 0.0; vx *= 0.5; vy *= 0.5
                    on_ground = True
                # rotational: J w_dot = tau - w x (J w)
                tx -= ae.rot_damp * p; ty -= ae.rot_damp * q; tz -= ae.rot_damp * r
                hx = Jxx * p + Jxy * q + Jxz * r
                hy = Jxy * p + Jyy * q + Jyz * r
                hz = Jxz * p + Jyz * q + Jzz * r
                cx = tx - (q * hz - r * hy)
                cy = ty - (r * hx - p * hz)
                cz = tz - (p * hy - q * hx)
                p += (Ji[0, 0] * cx + Ji[0, 1] * cy + Ji[0, 2] * cz) * dt
                q += (Ji[1, 0] * cx + Ji[1, 1] * cy + Ji[1, 2] * cz) * dt
                r += (Ji[2, 0] * cx + Ji[2, 1] * cy + Ji[2, 2] * cz) * dt
                # quaternion integration
                dqw = 0.5 * (-qx * p - qy * q - qz * r)
                dqx = 0.5 * (qw * p + qy * r - qz * q)
                dqy = 0.5 * (qw * q - qx * r + qz * p)
                dqz = 0.5 * (qw * r + qx * q - qy * p)
                qw += dqw * dt; qx += dqx * dt; qy += dqy * dt; qz += dqz * dt
                nq = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw *= nq; qx *= nq; qy *= nq; qz *= nq

            if step % rec_every == 0 and ri < nrec:
                tr[ri] = t
                vals = (z, vz, x, vx, ah_target / 100.0 if ah_active else np.nan, alt_est / 100.0, vario / 100.0,
                        baro_raw - baro_zero, thr, alt_dbg["P"], alt_dbg["I"], alt_dbg["D"], alt_dbg["F"],
                        out[0], out[1], out[2], out[3], sum(rpm) / 4.0, vbat, current, soc, roll, pitch,
                        math.degrees(math.acos(min(max(r22, -1.0), 1.0))), 1.0 if ah_active else 0.0,
                        inp.throttle, tw)
                for k, v in zip(keys, vals):
                    rec[k][ri] = v
                ri += 1
        rec = {k: v[:ri] for k, v in rec.items()}
        return SimResult(t=tr[:ri], data=rec, meta={"saturation_pct": 100.0 * sat_count / max(sat_steps, 1),
                                                    "ground_strike_t": strike_t})
