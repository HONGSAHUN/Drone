"""Decoder tests: bit-level readers against hand-encoded bytes, and consistency on real logs."""
import glob
import os

import numpy as np
import pytest

from bblog import decoder as D


def enc_uvb(v):
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def enc_svb(v):
    return enc_uvb(((v << 1) ^ (v >> 31)) & 0xFFFFFFFF)


def parser_on(data: bytes):
    p = D._Parser(data, 0)
    return p


@pytest.mark.parametrize("v", [0, 1, 127, 128, 300, 16383, 16384, 2**31 - 1, 2**32 - 1])
def test_unsigned_vb(v):
    p = parser_on(enc_uvb(v))
    assert p._uvb() == v


@pytest.mark.parametrize("v", [0, 1, -1, 63, -64, 1000, -1000, 2**30, -(2**30)])
def test_signed_vb(v):
    p = parser_on(enc_svb(v))
    assert p._svb() == v


def test_tag8_4s16_mixed_widths():
    # selector: field0 = 4 bit (1), field1 = 8 bit (2), field2 = zero (0), field3 = 16 bit (3)
    # nibble layout: field0 high nibble of byte A, field1 spans low nibble of A + high nibble of B,
    # field3 16 bit starting at low nibble of B
    vals = [-3, 100, 0, -1234]
    sel = 1 | (2 << 2) | (0 << 4) | (3 << 6)
    a = ((vals[0] & 0xF) << 4) | ((vals[1] & 0xFF) >> 4)
    b = ((vals[1] & 0x0F) << 4) | (((vals[3] & 0xFFFF) >> 12) & 0xF)
    c = ((vals[3] & 0xFFFF) >> 4) & 0xFF
    d = ((vals[3] & 0xF) << 4)
    p = parser_on(bytes([sel, a, b, c, d]))
    assert p._tag8_4s16() == vals


def test_tag2_3s32_small_and_large():
    p = parser_on(bytes([0b00_01_11_10]))  # 2-bit fields 1, -1, -2
    assert p._tag2_3s32() == [1, -1, -2]
    # 8/16/24 bit: lead 0b11 then sizes (8, 16, 24) in the low bits
    lead = 0xC0 | (0 << 0) | (1 << 2) | (2 << 4)
    data = bytes([lead, 0xFE, 0x34, 0x12, 0x01, 0x00, 0x80])
    p = parser_on(data)
    assert p._tag2_3s32() == [-2, 0x1234, -(1 << 23) + 1]


def test_tag8_8svb_header_bits():
    body = enc_svb(5) + enc_svb(-7)
    p = parser_on(bytes([0b00000101]) + body)
    assert p._tag8_8svb(3)[:3] == [5, 0, -7]


LOGS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "sample_logs", "*.BFL")))


@pytest.mark.skipif(not LOGS, reason="no sample logs")
@pytest.mark.parametrize("path", LOGS)
def test_real_log_consistency(path):
    for lg in D.read_logs(path):
        it = lg.main["loopIteration"]
        t = lg.main["time"]
        assert np.all(np.diff(it) > 0)
        assert np.all(np.diff(t) > 0)
        # every I frame must continue smoothly from the preceding P frame (P decoding errors accumulate)
        idx = np.where(lg.frame_type == 73)[0][1:]
        for name in ("vbatLatest", "motor[0]", "time"):
            v = lg.main[name].astype(float)
            d_all = np.abs(np.diff(v))
            d_i = np.abs(v[idx] - v[idx - 1])
            assert np.percentile(d_i, 95) <= np.percentile(d_all, 99.5) + 1
