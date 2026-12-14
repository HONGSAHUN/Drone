"""Pure-Python decoder for Betaflight blackbox logs (.BFL / .BBL / .TXT).

Written from the published format used by Betaflight's blackbox.c and the
reference decoder in betaflight/blackbox-tools (parser.c, decoders.c).
No compiled helpers are needed, so it runs the same on macOS, Linux and Windows.

Checked against Betaflight 2025.12.2 logs (data version 2).

Usage
-----
    from bblog.decoder import read_logs
    logs = read_logs("LOG00090.BFL")        # one file can hold several logs
    log = logs[0]
    log.main["time"], log.main["gyroADC[0]"]   # numpy arrays
    log.slow, log.events, log.header
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LOG_START_MARKER = b"H Product:Blackbox flight data recorder by Nicholas Sherlock"

# Predictors
PRED_ZERO, PRED_PREVIOUS, PRED_STRAIGHT_LINE, PRED_AVERAGE_2 = 0, 1, 2, 3
PRED_MINTHROTTLE, PRED_MOTOR_0, PRED_INC, PRED_HOME_COORD = 4, 5, 6, 7
PRED_1500, PRED_VBATREF, PRED_LAST_MAIN_FRAME_TIME, PRED_MINMOTOR = 8, 9, 10, 11
PRED_HOME_COORD_1 = 256  # internal: second half of a home-coordinate pair

# Encodings
ENC_SIGNED_VB, ENC_UNSIGNED_VB, ENC_NEG_14BIT = 0, 1, 3
ENC_TAG8_8SVB, ENC_TAG2_3S32, ENC_TAG8_4S16, ENC_NULL = 6, 7, 8, 9
ENC_TAG2_3SVARIABLE = 10

# Events
EVENT_SYNC_BEEP, EVENT_INFLIGHT_ADJUSTMENT, EVENT_LOGGING_RESUME = 0, 13, 14
EVENT_DISARM, EVENT_FLIGHTMODE, EVENT_LOG_END = 15, 30, 255

MAX_FRAME_LENGTH = 256
MAX_TIME_JUMP_US = 10 * 1_000_000
MAX_ITERATION_JUMP = 500 * 10
FRAME_MARKERS = frozenset(b"IPEGHS")

EVENT_NAMES = {
    EVENT_SYNC_BEEP: "SYNC_BEEP",
    EVENT_INFLIGHT_ADJUSTMENT: "INFLIGHT_ADJUSTMENT",
    EVENT_LOGGING_RESUME: "LOGGING_RESUME",
    EVENT_DISARM: "DISARM",
    EVENT_FLIGHTMODE: "FLIGHT_MODE",
    EVENT_LOG_END: "LOG_END",
}


class _Truncated(Exception):
    """Raised when a frame runs past the end of the data."""


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def _sign_extend(v: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (v & (sign - 1)) - (v & sign)


@dataclass
class FrameDef:
    names: list[str] = field(default_factory=list)
    signed: list[int] = field(default_factory=list)
    predictor: list[int] = field(default_factory=list)
    encoding: list[int] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.names)


@dataclass
class DecodeStats:
    frames: dict = field(default_factory=dict)  # marker -> valid count
    corrupt: int = 0
    invalid_main: int = 0  # main frames dropped while resynchronising
    bytes_total: int = 0


@dataclass
class BlackboxLog:
    """One decoded log. `main` holds every valid I/P frame as numpy columns."""

    index: int
    header: dict
    main: dict
    slow: dict          # columns + "time" (us, time of the preceding main frame)
    gps: dict
    events: list
    stats: DecodeStats
    frame_type: np.ndarray  # b"I" or b"P" for each main row

    # ---- convenience -------------------------------------------------
    @property
    def firmware(self) -> str:
        return self.header.get("Firmware revision", "?")

    def header_int(self, key: str, default=None):
        v = self.header.get(key)
        if v is None:
            return default
        try:
            return int(str(v).split(",")[0])
        except ValueError:
            return default

    def header_ints(self, key: str) -> list[int]:
        v = self.header.get(key)
        if v is None:
            return []
        return [int(x) for x in str(v).split(",") if x.strip().lstrip("-").isdigit()]

    @property
    def time_s(self) -> np.ndarray:
        t = self.main["time"].astype(np.float64)
        return (t - t[0]) * 1e-6 if len(t) else t

    def __repr__(self) -> str:  # pragma: no cover
        n = len(self.main.get("time", []))
        dur = self.time_s[-1] if n else 0.0
        return f"<BlackboxLog #{self.index} {self.firmware} frames={n} duration={dur:.1f}s>"


class _Parser:
    def __init__(self, data: bytes, index: int):
        self.data = data
        self.end = len(data)
        self.pos = 0
        self.index = index
        self.header: dict[str, str] = {}
        self.defs: dict[str, FrameDef] = {}
        self.data_version = 2
        self.i_interval = 32
        self.p_num, self.p_denom = 1, 1
        self.vbatref = 0
        self.minthrottle = 1150
        self.motor_low = 48
        self.motor0_index = -1

        self.main_rows: list[list[int]] = []
        self.main_types: list[int] = []
        self.slow_rows: list[tuple[int, list[int]]] = []
        self.gps_rows: list[list[int]] = []
        self.events: list[dict] = []
        self.stats = DecodeStats()

        # history
        self.prev: list[int] | None = None
        self.prev2: list[int] | None = None
        self.main_valid = False
        self.last_iter = -1
        self.last_time = -1
        self.time_rollover = 0
        self.gps_home = [0, 0, 0]
        self.gps_home_valid = False
        self.last_slow: list[int] = []
        self.last_gps: list[int] = []

    # ---------------- low level readers --------------------------------
    def _byte(self) -> int:
        if self.pos >= self.end:
            raise _Truncated
        b = self.data[self.pos]
        self.pos += 1
        return b

    def _uvb(self) -> int:
        data, pos, end = self.data, self.pos, self.end
        result = 0
        shift = 0
        for _ in range(5):
            if pos >= end:
                self.pos = pos
                raise _Truncated
            c = data[pos]
            pos += 1
            result |= (c & 0x7F) << shift
            if c < 0x80:
                self.pos = pos
                return result & 0xFFFFFFFF
            shift += 7
        self.pos = pos
        return 0  # >5 bytes: corrupt; blackbox-tools returns 0 as well

    def _svb(self) -> int:
        u = self._uvb()
        return (u >> 1) ^ -(u & 1)

    def _tag8_4s16(self) -> list[int]:
        selector = self._byte()
        vals = [0, 0, 0, 0]
        nibble = 0
        buf = 0
        for i in range(4):
            sel = selector & 3
            if sel == 1:  # 4 bit
                if nibble == 0:
                    buf = self._byte()
                    vals[i] = _sign_extend(buf >> 4, 4)
                    nibble = 1
                else:
                    vals[i] = _sign_extend(buf & 0x0F, 4)
                    nibble = 0
            elif sel == 2:  # 8 bit
                if nibble == 0:
                    vals[i] = _sign_extend(self._byte(), 8)
                else:
                    c1 = (buf << 4) & 0xFF
                    buf = self._byte()
                    c1 |= buf >> 4
                    vals[i] = _sign_extend(c1, 8)
            elif sel == 3:  # 16 bit
                if nibble == 0:
                    c1 = self._byte()
                    c2 = self._byte()
                    vals[i] = _sign_extend((c1 << 8) | c2, 16)
                else:
                    c1 = self._byte()
                    c2 = self._byte()
                    vals[i] = _sign_extend(((buf << 12) | (c1 << 4) | (c2 >> 4)) & 0xFFFF, 16)
                    buf = c2
            selector >>= 2
        return vals

    def _tag2_3s32(self) -> list[int]:
        lead = self._byte()
        top = lead >> 6
        if top == 0:
            return [_sign_extend((lead >> 4) & 3, 2), _sign_extend((lead >> 2) & 3, 2), _sign_extend(lead & 3, 2)]
        if top == 1:
            v0 = _sign_extend(lead & 0x0F, 4)
            b = self._byte()
            return [v0, _sign_extend(b >> 4, 4), _sign_extend(b & 0x0F, 4)]
        if top == 2:
            v0 = _sign_extend(lead & 0x3F, 6)
            v1 = _sign_extend(self._byte() & 0x3F, 6)
            v2 = _sign_extend(self._byte() & 0x3F, 6)
            return [v0, v1, v2]
        vals = [0, 0, 0]
        for i in range(3):
            size = lead & 3
            if size == 0:
                vals[i] = _sign_extend(self._byte(), 8)
            elif size == 1:
                b1, b2 = self._byte(), self._byte()
                vals[i] = _sign_extend(b1 | (b2 << 8), 16)
            elif size == 2:
                b1, b2, b3 = self._byte(), self._byte(), self._byte()
                vals[i] = _sign_extend(b1 | (b2 << 8) | (b3 << 16), 24)
            else:
                b1, b2, b3, b4 = self._byte(), self._byte(), self._byte(), self._byte()
                vals[i] = _s32(b1 | (b2 << 8) | (b3 << 16) | (b4 << 24))
            lead >>= 2
        return vals

    def _tag8_8svb(self, count: int) -> list[int]:
        if count == 1:
            return [self._svb()]
        header = self._byte()
        vals = [0] * 8
        for i in range(8):
            if header & 1:
                vals[i] = self._svb()
            header >>= 1
        return vals

    # ---------------- header ------------------------------------------
    def parse_header(self) -> None:
        data = self.data
        while self.pos < self.end and data[self.pos:self.pos + 2] == b"H ":
            nl = data.find(b"\n", self.pos)
            if nl < 0:
                nl = self.end
            line = data[self.pos + 2:nl].decode("latin-1").rstrip("\r")
            self.pos = nl + 1
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            self.header[key] = value
            m = re.match(r"Field (\w) (name|signed|predictor|encoding)$", key)
            if m:
                fd = self.defs.setdefault(m.group(1), FrameDef())
                if m.group(2) == "name":
                    fd.names = value.split(",")
                else:
                    ints = [int(x) for x in value.split(",") if x != ""]
                    setattr(fd, m.group(2), ints)
            elif key == "Data version":
                self.data_version = int(value)
            elif key == "I interval":
                self.i_interval = max(1, int(value))
            elif key == "P interval":
                if "/" in value:
                    a, b = value.split("/")
                    self.p_num, self.p_denom = int(a), int(b)
                else:
                    # Betaflight >= 4.x writes the plain interval N, meaning one P frame every N loops.
                    n = int(value)
                    self.p_num, self.p_denom = (1, n) if n > 0 else (1, 1)
            elif key == "vbatref":
                self.vbatref = int(value)
            elif key == "minthrottle":
                self.minthrottle = int(value)
            elif key == "motorOutput":
                self.motor_low = int(value.split(",")[0])

        # The P frame shares names/signedness with the I frame
        if "P" in self.defs and "I" in self.defs:
            self.defs["P"].names = self.defs["I"].names
            self.defs["P"].signed = self.defs["I"].signed
        if "I" not in self.defs or not self.defs["I"].names:
            raise ValueError("log has no main field definitions")
        if "motor[0]" in self.defs["I"].names:
            self.motor0_index = self.defs["I"].names.index("motor[0]")
        g = self.defs.get("G")
        if g:
            for i in range(1, len(g.predictor)):
                if g.predictor[i - 1] == PRED_HOME_COORD and g.predictor[i] == PRED_HOME_COORD:
                    g.predictor[i] = PRED_HOME_COORD_1
        for fd in self.defs.values():
            n = len(fd.names)
            for attr in ("signed", "predictor", "encoding"):
                v = getattr(fd, attr)
                if len(v) < n:
                    setattr(fd, attr, v + [0] * (n - len(v)))

    # ---------------- frame decoding -----------------------------------
    def _predict(self, i, pred, value, cur, prev, prev2):
        if pred == PRED_ZERO:
            return value
        if pred == PRED_PREVIOUS:
            return value + prev[i] if prev is not None else value
        if pred == PRED_STRAIGHT_LINE:
            return value + 2 * prev[i] - prev2[i] if prev is not None else value
        if pred == PRED_AVERAGE_2:
            # C integer division truncates toward zero
            if prev is None:
                return value
            s = prev[i] + prev2[i]
            return value + (int(s / 2) if s < 0 else s // 2)
        if pred == PRED_MOTOR_0:
            return value + cur[self.motor0_index]
        if pred == PRED_MINMOTOR:
            return value + self.motor_low
        if pred == PRED_VBATREF:
            return value + self.vbatref
        if pred == PRED_MINTHROTTLE:
            return value + self.minthrottle
        if pred == PRED_1500:
            return value + 1500
        if pred == PRED_HOME_COORD:
            return value + self.gps_home[0]
        if pred == PRED_HOME_COORD_1:
            return value + self.gps_home[1]
        if pred == PRED_LAST_MAIN_FRAME_TIME:
            return value + self.prev_main_time if self.prev_main_time is not None else value
        raise ValueError(f"unsupported predictor {pred}")

    def _parse_fields(self, fd: FrameDef, prev, prev2, skipped: int) -> list[int]:
        n = fd.count
        cur = [0] * n
        pred, enc, signed = fd.predictor, fd.encoding, fd.signed
        i = 0
        while i < n:
            p = pred[i]
            if p == PRED_INC:
                cur[i] = skipped + 1 + (prev[i] if prev is not None else 0)
                i += 1
                continue
            e = enc[i]
            if e == ENC_TAG8_4S16:
                vals = self._tag8_4s16() if self.data_version >= 2 else self._tag8_4s16_v1()
                for j in range(4):
                    if i >= n:
                        break
                    cur[i] = self._predict(i, pred[i], vals[j], cur, prev, prev2)
                    i += 1
                continue
            if e == ENC_TAG2_3S32:
                vals = self._tag2_3s32()
                for j in range(3):
                    if i >= n:
                        break
                    cur[i] = self._predict(i, pred[i], vals[j], cur, prev, prev2)
                    i += 1
                continue
            if e == ENC_TAG8_8SVB:
                j = i + 1
                while j < i + 8 and j < n and enc[j] == ENC_TAG8_8SVB:
                    j += 1
                cnt = j - i
                vals = self._tag8_8svb(cnt)
                for k in range(cnt):
                    cur[i] = self._predict(i, pred[i], vals[k], cur, prev, prev2)
                    i += 1
                continue
            if e == ENC_SIGNED_VB:
                v = self._svb()
            elif e == ENC_UNSIGNED_VB:
                v = self._uvb()
            elif e == ENC_NEG_14BIT:
                v = -_sign_extend(self._uvb() & 0x3FFF, 14)
            elif e == ENC_NULL:
                v = 0
            else:
                raise ValueError(f"unsupported encoding {e}")
            v = self._predict(i, p, v, cur, prev, prev2)
            v = _s32(v) if signed[i] else (v & 0xFFFFFFFF)
            cur[i] = v
            i += 1
        return cur

    def _tag8_4s16_v1(self) -> list[int]:  # pragma: no cover - data version 1 only
        selector = self._byte()
        vals = [0, 0, 0, 0]
        for i in range(4):
            sel = selector & 3
            if sel == 1:
                vals[i] = _sign_extend(self._byte() & 0x0F, 4)  # simplified
            elif sel == 2:
                vals[i] = _sign_extend(self._byte(), 8)
            elif sel == 3:
                c1, c2 = self._byte(), self._byte()
                vals[i] = _sign_extend((c1 << 8) | c2, 16)
            selector >>= 2
        return vals

    def _should_have_frame(self, idx: int) -> bool:
        return (idx % self.i_interval + self.p_num - 1) % self.p_denom < self.p_num

    def _skipped_frames(self) -> int:
        if self.last_iter < 0:
            return 0
        count = 0
        idx = self.last_iter + 1
        while not self._should_have_frame(idx) and count < 10000:
            count += 1
            idx += 1
        return count

    def _apply_rollover(self, t: int) -> int:
        if self.last_time >= 0:
            lt = self.last_time & 0xFFFFFFFF
            tt = t & 0xFFFFFFFF
            if tt < lt and ((tt - lt) & 0xFFFFFFFF) < MAX_TIME_JUMP_US:
                self.time_rollover += 0x100000000
        return (t & 0xFFFFFFFF) + self.time_rollover

    def _values_plausible(self, row) -> bool:
        it, t = row[0], row[1]
        return (self.last_iter <= it < self.last_iter + MAX_ITERATION_JUMP
                and self.last_time <= t < self.last_time + MAX_TIME_JUMP_US)

    # ---------------- main loop -----------------------------------------
    def parse_data(self) -> None:
        data, end = self.data, self.end
        fdI, fdP = self.defs["I"], self.defs.get("P")
        fdS, fdG, fdH = self.defs.get("S"), self.defs.get("G"), self.defs.get("H")
        self.prev_main_time = None
        while self.pos < end:
            marker = data[self.pos]
            if marker not in FRAME_MARKERS:
                self.pos += 1
                self.main_valid = False
                continue
            frame_start = self.pos
            self.pos += 1
            kind = chr(marker)
            try:
                result = self._decode_one(kind, fdI, fdP, fdS, fdG, fdH)
                truncated = False
            except _Truncated:
                result, truncated = None, True
            except (ValueError, IndexError):
                result, truncated = None, True
            size = self.pos - frame_start
            nxt_ok = self.pos >= end and not truncated or (self.pos < end and data[self.pos] in FRAME_MARKERS)
            if truncated or size > MAX_FRAME_LENGTH + 1 or not nxt_ok:
                # corrupt: restart the search one byte after this frame's marker
                self.stats.corrupt += 1
                self.main_valid = False
                self.prev = self.prev2 = None
                self.pos = frame_start + 1
                if kind == "E" and result == "END":
                    break
                continue
            if result == "END":
                self._complete(kind, None)
                break
            self._complete(kind, result)

    def _decode_one(self, kind, fdI, fdP, fdS, fdG, fdH):
        if kind == "I":
            return self._parse_fields(fdI, self.prev, None, 0)
        if kind == "P":
            if fdP is None:
                raise ValueError("P frame without definition")
            skipped = self._skipped_frames()
            self._last_skipped = skipped
            return self._parse_fields(fdP, self.prev, self.prev2, skipped)
        if kind == "S":
            if fdS is None:
                raise ValueError
            return self._parse_fields(fdS, None, None, 0)
        if kind == "G":
            if fdG is None:
                raise ValueError
            return self._parse_fields(fdG, None, None, 0)
        if kind == "H":
            if fdH is None:
                raise ValueError
            return self._parse_fields(fdH, None, None, 0)
        if kind == "E":
            return self._parse_event()
        raise ValueError

    def _parse_event(self):
        etype = self._byte()
        ev = {"type": etype, "name": EVENT_NAMES.get(etype, f"EVENT_{etype}")}
        if etype == EVENT_SYNC_BEEP:
            ev["time"] = self._uvb() + self.time_rollover
        elif etype == EVENT_INFLIGHT_ADJUSTMENT:
            fn = self._byte()
            ev["function"] = fn
            if fn > 127:
                raw = bytes(self._byte() for _ in range(4))
                ev["value"] = float(np.frombuffer(raw, "<f4")[0])
            else:
                ev["value"] = self._svb()
        elif etype == EVENT_LOGGING_RESUME:
            ev["iteration"] = self._uvb()
            ev["time"] = self._uvb() + self.time_rollover
        elif etype == EVENT_DISARM:
            ev["reason"] = self._uvb()
        elif etype == EVENT_FLIGHTMODE:
            ev["flags"] = self._uvb()
            ev["last_flags"] = self._uvb()
        elif etype == EVENT_LOG_END:
            msg = bytes(self._byte() for _ in range(11))
            if msg == b"End of log\x00":
                return "END"
            raise ValueError("bogus end marker")
        else:
            raise ValueError("unknown event")
        return ev

    def _complete(self, kind, row):
        st = self.stats.frames
        if kind == "I":
            row[1] = self._apply_rollover(row[1])
            if self.last_iter >= 0 and not self._values_plausible(row):
                self.main_valid = False
                self.prev = self.prev2 = None
                self.stats.invalid_main += 1
                return
            self.main_valid = True
            self.last_iter, self.last_time = row[0], row[1]
            self.main_rows.append(row)
            self.main_types.append(73)
            self.prev = self.prev2 = row
            self.prev_main_time = row[1]
            st["I"] = st.get("I", 0) + 1
        elif kind == "P":
            if not self.main_valid:
                self.stats.invalid_main += 1
                return
            row[1] = self._apply_rollover(row[1])
            if not self._values_plausible(row):
                self.main_valid = False
                self.prev = self.prev2 = None
                self.stats.invalid_main += 1
                return
            self.last_iter, self.last_time = row[0], row[1]
            self.main_rows.append(row)
            self.main_types.append(80)
            self.prev2, self.prev = self.prev, row
            self.prev_main_time = row[1]
            st["P"] = st.get("P", 0) + 1
        elif kind == "S":
            self.last_slow = row
            self.slow_rows.append((self.last_time, row))
            st["S"] = st.get("S", 0) + 1
        elif kind == "H":
            self.gps_home = row + [0] * (3 - len(row))
            self.gps_home_valid = True
            st["H"] = st.get("H", 0) + 1
        elif kind == "G":
            names = self.defs["G"].names
            if "time" in names:
                k = names.index("time")
                row[k] = self._apply_rollover(row[k]) if self.last_time >= 0 else row[k]
            self.gps_rows.append(row)
            st["G"] = st.get("G", 0) + 1
        elif kind == "E":
            if row is None:
                self.events.append({"type": EVENT_LOG_END, "name": "LOG_END", "time": self.last_time})
            else:
                if row["type"] == EVENT_LOGGING_RESUME:
                    self.last_iter = row["iteration"]
                    self.last_time = row["time"]
                row.setdefault("time", self.last_time)
                self.events.append(row)
            st["E"] = st.get("E", 0) + 1

    def build(self) -> BlackboxLog:
        names = self.defs["I"].names
        if self.main_rows:
            arr = np.asarray(self.main_rows, dtype=np.int64)
        else:
            arr = np.zeros((0, len(names)), dtype=np.int64)
        main = {n: arr[:, k] for k, n in enumerate(names)}
        slow = {}
        if self.slow_rows and "S" in self.defs:
            sn = self.defs["S"].names
            sarr = np.asarray([r for _, r in self.slow_rows], dtype=np.int64)
            slow = {n: sarr[:, k] for k, n in enumerate(sn)}
            slow["time"] = np.asarray([t for t, _ in self.slow_rows], dtype=np.int64)
        gps = {}
        if self.gps_rows and "G" in self.defs:
            gn = self.defs["G"].names
            garr = np.asarray(self.gps_rows, dtype=np.int64)
            gps = {n: garr[:, k] for k, n in enumerate(gn)}
        self.stats.bytes_total = self.end
        return BlackboxLog(
            index=self.index, header=self.header, main=main, slow=slow, gps=gps,
            events=self.events, stats=self.stats,
            frame_type=np.asarray(self.main_types, dtype=np.uint8),
        )


def split_logs(raw: bytes) -> list[bytes]:
    """A flash dump or SD file may contain several logs back to back."""
    starts = [m.start() for m in re.finditer(re.escape(LOG_START_MARKER), raw)]
    return [raw[s:(starts[k + 1] if k + 1 < len(starts) else len(raw))] for k, s in enumerate(starts)]


def read_logs(path: str | Path) -> list[BlackboxLog]:
    raw = Path(path).read_bytes()
    out = []
    for k, chunk in enumerate(split_logs(raw)):
        p = _Parser(chunk, k)
        try:
            p.parse_header()
        except ValueError:
            continue
        p.parse_data()
        out.append(p.build())
    return out
