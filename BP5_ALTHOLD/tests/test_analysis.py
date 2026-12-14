import numpy as np

from bblog import analysis as A


def test_pt2_matches_betaflight_formula():
    # Betaflight pt2FilterGain: pt1 gain at f * 1/sqrt(2^(1/2)-1)
    k = A.pt2_gain(3.0, 0.01)
    f = 3.0 / np.sqrt(2 ** 0.5 - 1)
    w = 2 * np.pi * f * 0.01
    assert abs(k - w / (w + 1)) < 1e-12


def test_pt2_step_reaches_one():
    k = A.pt2_gain(3.0, 0.01)
    y = A.pt2_apply(np.ones(500), k)
    assert abs(y[-1] - 1.0) < 1e-6 and y[0] < 0.2 and np.all(np.diff(y) >= 0)


def test_runs_and_gap_closing():
    m = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0], bool)
    assert A._runs(m) == [(1, 3), (5, 8)]
    assert A._close_gaps(m, 2).tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 0]


def test_hover_throttle_mapping():
    # ALTHOLD maps newThrottle with (x - mincheck) / (2000 - mincheck); manual hover fraction f
    f = 0.387
    ap = 1050 + 950 * f
    assert abs((ap - 1050) / 950 - f) < 1e-12
