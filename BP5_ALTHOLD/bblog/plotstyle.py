"""Matplotlib style shared by both reports; picks a Korean-capable font that is installed."""
import matplotlib
from matplotlib import font_manager

CANDIDATES = ["Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR",
              "NanumGothic", "Noto Sans CJK JP", "Noto Sans CJK SC"]


def font_families():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [c for c in CANDIDATES if c in have] + ["DejaVu Sans"]


STYLE = {
    "font.family": font_families(), "axes.unicode_minus": False,
    "figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8, "legend.frameon": False,
}


def apply():
    matplotlib.rcParams.update(STYLE)
