"""Parts, presets and mass properties.

Frame convention (same as Betaflight): x forward, y LEFT, z up, origin at the centre of the
motor X on the frame plate. Positions and sizes are in millimetres in configs, metres inside.

Every part is a solid box (or a point mass when size is 0). The inertia of a box about its own
centre is m/12 (b^2 + c^2); the parallel-axis theorem moves it to the common CG.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Part:
    name: str
    mass_kg: float
    size_m: tuple[float, float, float] = (0.0, 0.0, 0.0)   # box edge lengths x, y, z
    pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)    # centre position
    note: str = ""
    power_w: float = 0.0                                   # electrical load drawn from the flight battery

    def inertia_own(self) -> np.ndarray:
        a, b, c = self.size_m
        m = self.mass_kg
        return np.diag([m * (b * b + c * c) / 12.0, m * (a * a + c * c) / 12.0, m * (a * a + b * b) / 12.0])


# Presets. Masses marked "measured" come from the user or a public source; others are estimates
# to be replaced with a kitchen-scale reading. size_mm, pos_mm can be overridden per use.
PRESETS: dict[str, dict] = {
    # --- BP5 airframe split so its 700 g (user measured, no battery) sits in sensible places
    "bp5_motor": {"mass_g": 34.0, "size_mm": (28, 28, 30), "note": "RS2205 2300KV + HQ 5x4.5x3 prop (estimate)"},
    "bp5_body": {"mass_g": 700.0 - 4 * 34.0, "size_mm": (150, 90, 45), "pos_mm": (0, 0, 10),
                 "note": "frame, FC/ESC stack, wiring, VTX etc. = 700 g measured airframe minus 4 motors"},
    # --- batteries
    "battery_4s_1550": {"mass_g": 200.0, "size_mm": (75, 35, 37), "pos_mm": (0, 0, 45),
                        "note": "UCELL 4S 1550 mAh 150C (900 g - 700 g, user measured)"},
    # --- vision / compute stack (user measured the whole set at 400 g)
    "realsense_d455": {"mass_g": 103.0, "size_mm": (26, 124, 29), "pos_mm": (95, 0, 0), "power_w": 3.0,
                       "note": "Intel RealSense D455, 124x26x29 mm, ~103 g (RealSense forum scale reading)"},
    "rpi5_cooler": {"mass_g": 55.0, "size_mm": (85, 56, 20), "pos_mm": (0, 0, -35), "power_w": 7.0,
                    "note": "Raspberry Pi 5 + active cooler (estimate)"},
    "hailo8_hat": {"mass_g": 30.0, "size_mm": (65, 56, 12), "pos_mm": (0, 0, -50), "power_w": 2.5,
                   "note": "Hailo-8 M.2 HAT (estimate)"},
    "vision_mount_cables": {"mass_g": 212.0, "size_mm": (120, 80, 40), "pos_mm": (30, 0, -30),
                            "note": "printed mount, USB cable, BEC, screws: remainder so the set totals 400 g"},
    # --- generic shapes for quick what-ifs
    "point_mass": {"mass_g": 100.0, "size_mm": (0, 0, 0)},
    "box": {"mass_g": 100.0, "size_mm": (50, 50, 20)},
}


def make_part(spec: dict) -> Part:
    """spec: {preset?, name?, mass_g?, size_mm?, pos_mm?, power_w?, note?}"""
    base = dict(PRESETS.get(spec.get("preset", ""), {}))
    base.update({k: v for k, v in spec.items() if k != "preset"})
    if "mass_g" not in base:
        raise ValueError(f"part {spec} needs mass_g or a known preset")
    size = tuple(float(v) / 1000.0 for v in base.get("size_mm", (0, 0, 0)))
    pos = tuple(float(v) / 1000.0 for v in base.get("pos_mm", (0, 0, 0)))
    return Part(name=base.get("name", spec.get("preset", "part")), mass_kg=float(base["mass_g"]) / 1000.0,
                size_m=size, pos_m=pos, note=base.get("note", ""), power_w=float(base.get("power_w", 0.0)))


def motor_positions(wheelbase_m: float, rotor_z_m: float = 0.015) -> np.ndarray:
    """Betaflight QUADX order: 1 rear-right, 2 front-right, 3 rear-left, 4 front-left (x fwd, y left)."""
    a = wheelbase_m / (2.0 * np.sqrt(2.0))
    return np.array([[-a, -a, rotor_z_m], [a, -a, rotor_z_m], [-a, a, rotor_z_m], [a, a, rotor_z_m]])


def airframe_parts(wheelbase_m: float, rotor_z_m: float = 0.015) -> list[Part]:
    parts = [make_part({"preset": "bp5_body", "name": "BP5 body"})]
    for i, p in enumerate(motor_positions(wheelbase_m, rotor_z_m)):
        parts.append(make_part({"preset": "bp5_motor", "name": f"motor {i+1}",
                                "pos_mm": tuple(p * 1000 - np.array([0, 0, 15]))}))
    return parts


@dataclass
class MassProps:
    mass: float
    cg: np.ndarray            # m
    inertia: np.ndarray       # 3x3 about CG, kg m^2
    avionics_w: float
    parts: list[Part] = field(default_factory=list)


def mass_properties(parts: list[Part]) -> MassProps:
    m = sum(p.mass_kg for p in parts)
    cg = sum(p.mass_kg * np.array(p.pos_m) for p in parts) / m
    J = np.zeros((3, 3))
    for p in parts:
        r = np.array(p.pos_m) - cg
        J += p.inertia_own() + p.mass_kg * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    return MassProps(mass=m, cg=cg, inertia=J, avionics_w=sum(p.power_w for p in parts), parts=list(parts))
