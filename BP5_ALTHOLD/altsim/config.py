"""Study files: a base aircraft and variants that add, move or remove parts and change settings.

TOML (Python 3.11+) or JSON. See examples/bp5_payload_study.toml for every option.

    [study]
    title = "..."
    scenarios = ["engage_centre", "downdraft"]      # optional, default: all

    [base]
    airframe = "bp5"                                 # 700 g BP5 split into body + 4 motors
    parts = [ { preset = "battery_4s_1550", pos_mm = [0, 0, 45] } ]
    [base.geometry]   wheelbase_m = 0.225
    [base.betaflight] ap_hover_throttle = 1550
    [base.motor] / [base.prop] / [base.battery] / [base.baro] / [base.aero]   any field of model.py

    [[variant]]
    name = "RealSense front"
    add = [ { preset = "realsense_d455", pos_mm = [95, 0, 0] } ]
    remove = ["battery_4s_1550"]      # by part name
    move = { battery_4s_1550 = [0, 0, -40] }
    betaflight = { ap_hover_throttle = "auto" }   # "auto" = value that matches this layout's hover
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .components import Part, airframe_parts, make_part, mass_properties
from .model import SimParams, hover_trim

SECTIONS = {"motor": "motor", "prop": "prop", "battery": "battery", "baro": "baro", "aero": "aero",
            "geometry": "geom", "betaflight": "bf"}


@dataclass
class Variant:
    name: str
    parts: list[Part]
    params: SimParams
    note: str = ""
    auto_hover: bool = False


def _load_file(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib  # type: ignore
        except ModuleNotFoundError as e:
            raise SystemExit("TOML needs Python 3.11+ or `pip install tomli`; or use a .json study file") from e
    return tomllib.loads(text)


def _apply_params(sp: SimParams, overrides: dict) -> tuple[SimParams, bool]:
    sp = copy.deepcopy(sp)
    auto = False
    for sec, attr in SECTIONS.items():
        if sec not in overrides:
            continue
        obj = getattr(sp, attr)
        valid = {f.name for f in fields(obj)}
        vals = {}
        for k, v in overrides[sec].items():
            if k not in valid:
                raise SystemExit(f"unknown setting [{sec}] {k}; valid: {sorted(valid)}")
            if sec == "betaflight" and k == "ap_hover_throttle" and v == "auto":
                auto = True
                continue
            if isinstance(getattr(obj, k), tuple):
                v = tuple(v)
            vals[k] = v
        setattr(sp, attr, replace(obj, **vals))
    return sp, auto


def _part_list(base_cfg: dict, sp: SimParams) -> list[Part]:
    parts: list[Part] = []
    if base_cfg.get("airframe", "bp5") == "bp5":
        parts += airframe_parts(sp.geom.wheelbase_m, sp.geom.rotor_z_m)
    for spec in base_cfg.get("parts", []):
        parts.append(make_part(spec))
    return parts


def apply_calibration(sp: SimParams, cal: dict) -> SimParams:
    """Take identified values from `python -m altsim calibrate` output."""
    m = cal.get("motor", {})
    sp = replace(sp, motor=replace(sp.motor, **{k: m[k] for k in ("kv_eff", "load_c", "tau_s") if k in m}))
    if "prop" in cal and "kt_g_per_rpm2" in cal["prop"]:
        sp = replace(sp, prop=replace(sp.prop, kt_g_per_rpm2=cal["prop"]["kt_g_per_rpm2"]))
    b = cal.get("baro", {})
    upd = {k: b[k] for k in ("rate_hz", "noise_m") if b.get(k)}
    if upd:
        sp = replace(sp, baro=replace(sp.baro, **upd))
    r = cal.get("battery", {}).get("r_internal_ohm_upper_bound")
    if r:
        sp = replace(sp, battery=replace(sp.battery, r_internal_ohm=0.85 * r))
    return sp


def load_study(path: str | Path) -> tuple[dict, list[Variant]]:
    cfg = _load_file(path)
    study = cfg.get("study", {})
    base = cfg.get("base", {})
    sp_start = SimParams()
    calib_file = study.get("calibration")
    if calib_file:
        cpath = Path(calib_file)
        if not cpath.is_absolute():
            cpath = Path(path).parent / cpath
        sp_start = apply_calibration(sp_start, json.loads(cpath.read_text(encoding="utf-8")))
    sp0, auto0 = _apply_params(sp_start, base)
    base_parts = _part_list(base, sp0)
    variants: list[Variant] = []
    if study.get("include_base", True):
        variants.append(Variant(base.get("name", "base"), base_parts, sp0, base.get("note", ""), auto0))
    for v in cfg.get("variant", []):
        sp, auto = _apply_params(sp0, v)
        auto = auto or (auto0 and "ap_hover_throttle" not in v.get("betaflight", {}))
        parts = [copy.deepcopy(p) for p in base_parts]
        if "geometry" in v:   # motors move with the wheelbase
            parts = [p for p in parts if not p.name.startswith("motor ")]
            parts = airframe_parts(sp.geom.wheelbase_m, sp.geom.rotor_z_m)[1:] + parts
        for name in v.get("remove", []):
            before = len(parts)
            parts = [p for p in parts if p.name != name]
            if len(parts) == before:
                raise SystemExit(f"variant {v.get('name')}: no part named {name!r} to remove")
        for name, pos in v.get("move", {}).items():
            hit = [p for p in parts if p.name == name]
            if not hit:
                raise SystemExit(f"variant {v.get('name')}: no part named {name!r} to move")
            for p in hit:
                p.pos_m = tuple(float(c) / 1000.0 for c in pos)
        for spec in v.get("add", []):
            parts.append(make_part(spec))
        variants.append(Variant(v.get("name", f"variant {len(variants)}"), parts, sp, v.get("note", ""), auto))
    # resolve "auto" hover throttle per layout
    for var in variants:
        if var.auto_hover:
            mp = mass_properties(var.parts)
            tr = hover_trim(mp, var.params)
            var.params = replace(var.params, bf=replace(var.params.bf, ap_hover_throttle=round(tr["ap_hover_throttle"])))
    return study, variants
