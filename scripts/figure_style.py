"""The look shared by the README figures (scripts/make_figures.py, scripts/make_gif.py).

Every figure is drawn twice, once per GitHub theme: <name>.png on white and <name>_dark.png on
GitHub's dark canvas. The README picks one with <picture> and prefers-color-scheme.

Colors are checked for color-blind separation and contrast against both backgrounds:
    blue    the model with real CAN input (the subject of every chart)
    orange  a second model shown next to it (comma2k19: + CAN history)
    gray    everything else (no CAN, wrong CAN), de-emphasized
    ramp    one blue hue, light -> dark, for ordered steps (the scale-up)
Values are printed next to every bar, so no color has to be read alone.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet about missing fallback fonts

SANS = ["Inter", "Ubuntu Sans", "Open Sans", "DejaVu Sans"]
MONO = ["JetBrains Mono", "Ubuntu Sans Mono", "DejaVu Sans Mono"]


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str  # page background (GitHub's)
    card: str  # raised surface: answer cards, chips
    border: str  # hairline around cards
    ink: str  # primary text
    ink2: str  # secondary text: subtitles, axis ticks, notes
    grid: str
    axis: str  # baseline
    blue: str
    orange: str
    gray: str
    ramp: tuple[str, str, str]  # ordered steps, first = earliest
    good: str  # status: right answer (always with a check mark)
    bad: str  # status: wrong answer (always with a cross)
    suffix: str  # file name suffix

    @property
    def scrim(self) -> str:
        return "#0d1117"  # dark glass behind text on photos, both themes


LIGHT = Theme("light", surface="#ffffff", card="#f6f8fa", border="#d1d9e0", ink="#1f2328", ink2="#59636e",
              grid="#eaeef2", axis="#c8d1da", blue="#257de0", orange="#f47230", gray="#c3cbd4",
              ramp=("#84b9f3", "#257de0", "#0f4a96"), good="#1a7f37", bad="#d1242f", suffix="")
DARK = Theme("dark", surface="#0d1117", card="#151b23", border="#2a313c", ink="#f0f6fc", ink2="#9198a1",
             grid="#1d232b", axis="#3d444d", blue="#338ced", orange="#e76624", gray="#4a525d",
             ramp=("#1b64be", "#338ced", "#9dc8f7"), good="#3fb950", bad="#f85149", suffix="_dark")
THEMES = (LIGHT, DARK)


def use(t: Theme) -> None:
    """Matplotlib defaults for one theme."""
    plt.rcParams.update({
        "font.family": SANS, "font.monospace": MONO, "font.size": 10,
        "text.color": t.ink, "axes.labelcolor": t.ink2, "axes.edgecolor": t.axis, "axes.facecolor": t.surface,
        "figure.facecolor": t.surface, "savefig.facecolor": t.surface, "xtick.color": t.ink2, "ytick.color": t.ink2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": t.grid, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6,
        "ytick.major.pad": 8, "legend.frameon": False, "legend.fontsize": 9, "lines.solid_capstyle": "round",
    })


def save(fig, out: Path, t: Theme, dpi: int = 200) -> Path:
    """Write <out stem><theme suffix><out suffix>: PNG for charts, JPEG (quality 90) for photo-heavy figures."""
    path = out.with_name(f"{out.stem}{t.suffix}{out.suffix}")
    extra = {"pil_kwargs": {"quality": 90, "optimize": True}} if out.suffix == ".jpg" else {}
    fig.savefig(path, dpi=dpi, facecolor=t.surface, **extra)
    plt.close(fig)
    return path


def heading(fig, t: Theme, title: str, subtitle: str = "", x: float = 0.0, y: float = 1.0) -> None:
    """Title (semibold) and subtitle (secondary ink), top left, in figure coordinates."""
    fig.text(x, y, title, fontsize=14, fontweight="semibold", color=t.ink, va="top")
    if subtitle:
        fig.text(x, y - 0.075, subtitle, fontsize=10, color=t.ink2, va="top")


def panel_title(ax, t: Theme, title: str, subtitle: str = "") -> None:
    ax.text(0, 1.13 if subtitle else 1.05, title, transform=ax.transAxes, fontsize=11, fontweight="semibold",
            color=t.ink, va="bottom")
    if subtitle:
        ax.text(0, 1.04, subtitle, transform=ax.transAxes, fontsize=9, color=t.ink2, va="bottom")


# ---------------------------------------------------------------------------- marks
def _px(ax) -> tuple[float, float]:
    """Data units per pixel along x and y (the axes position and limits must be final)."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return 1 / abs(x1 - x0), 1 / abs(y1 - y0)


def _rounded_end(x0, x1, yc, half, rx, ry, n=10):
    """Polygon of a bar from x0 to x1 (x1 > x0), half-thickness `half`, with the x1 end rounded."""
    import math

    rx, ry = min(rx, x1 - x0), min(ry, half)
    pts = [(x0, yc - half), (x1 - rx, yc - half)]
    for k in range(n + 1):  # lower corner
        a = -math.pi / 2 + k * (math.pi / 2) / n
        pts.append((x1 - rx + rx * math.cos(a), yc - half + ry + ry * math.sin(a)))
    for k in range(n + 1):  # upper corner
        a = k * (math.pi / 2) / n
        pts.append((x1 - rx + rx * math.cos(a), yc + half - ry + ry * math.sin(a)))
    pts.append((x0, yc + half))
    return pts


def hbar(ax, y: float, value: float, thick_px: float, color: str, radius_px: float = 5, x0: float = 0.0):
    """A horizontal bar: square at the baseline, rounded data end, `thick_px` pixels thick."""
    dx, dy = _px(ax)
    if value <= x0:
        return
    pts = _rounded_end(x0, value, y, thick_px * dy / 2, radius_px * dx, radius_px * dy)
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=3))


def vbar(ax, x: float, value: float, thick_px: float, color: str, radius_px: float = 5):
    """A vertical bar: square at the baseline (0), rounded top, `thick_px` pixels wide."""
    dx, dy = _px(ax)
    if value <= 0:
        return
    pts = _rounded_end(0, value, x, thick_px * dx / 2, radius_px * dy, radius_px * dx)
    ax.add_patch(Polygon([(px, py) for py, px in pts], closed=True, fc=color, ec="none", zorder=3))


def ref_line(ax, t: Theme, x: float, y0: float, y1: float, label: str | None = None, vertical: bool = True):
    """A dashed reference (e.g. majority baseline) in secondary ink, with its name and number."""
    if vertical:
        ax.plot([x, x], [y0, y1], color=t.ink2, lw=1.3, ls=(0, (4, 3)), zorder=4, solid_capstyle="butt")
        if label:
            ax.text(x, y1, label, color=t.ink2, fontsize=8, ha="center", va="bottom")
    else:
        ax.plot([y0, y1], [x, x], color=t.ink2, lw=1.3, ls=(0, (4, 3)), zorder=4)


# ---------------------------------------------------------------------------- photos and cards
def rounded_image(ax, im, radius: float = 0.035) -> None:
    """Show a PIL image filling the axes, with rounded corners."""
    ax.imshow(im, aspect="auto", interpolation="lanczos")
    ax.set_axis_off()
    bbox = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    aspect = (bbox.width * fw) / (bbox.height * fh)
    clip = FancyBboxPatch((0, 0), 1, 1, boxstyle=f"round,pad=0,rounding_size={radius}", transform=ax.transAxes,
                          mutation_aspect=aspect, fc="none", ec="none")
    ax.add_patch(clip)
    for artist in ax.get_images():
        artist.set_clip_path(clip)


def chip(ax, t: Theme, x: float, y: float, text: str, fc: str | None = None, color: str = "white",
         ha: str = "left", va: str = "top", mono: bool = False, size: float = 8.5, alpha: float = 0.72) -> None:
    """A small rounded label on a photo (axes coordinates)."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, color=color, ha=ha, va=va,
            family=MONO if mono else SANS, fontweight="medium",
            bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.7", fc=fc or t.scrim, alpha=alpha if fc is None else 0.95,
                      lw=0))


def card(ax, t: Theme, x: float, y: float, w: float, h: float, fc: str | None = None, ec: str | None = None,
         radius: float = 0.02) -> None:
    """A raised rounded card in axes coordinates (the axes should be 0..1 both ways, axis off)."""
    bbox = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    aspect = (bbox.width * fw) / (bbox.height * fh)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                mutation_aspect=aspect, fc=fc or t.card, ec=ec or t.border, lw=0.8,
                                transform=ax.transAxes, zorder=1))


def verdict(ax, t: Theme, x: float, y: float, ok: bool, size: float = 8.5) -> None:
    """A status pill: check mark and 'right' in green, or cross and 'wrong' in red (never color alone)."""
    color = t.good if ok else t.bad
    ax.text(x, y, ("✓ right" if ok else "✗ wrong"), transform=ax.transAxes, fontsize=size, color=color,
            fontweight="semibold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=t.surface, ec=color, lw=1.0), zorder=5)


def plain_axes(fig, rect) -> plt.Axes:
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return ax
