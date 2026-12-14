"""Make the README figures: a synthetic NIRCam-like mosaic of two visits, its region map before and after the sliver
merge, and the region areas.

Run from the repository root (needs matplotlib):

    python docs/make_figures.py

Writes docs/figures/regionmap_overview.png and docs/figures/regionmap_slivers.png. The exposures are synthetic: two
modules of 132 x 132 arcsec with a 44 arcsec gap (NIRCam long wavelength), visit A at position angle 0 with four
dithers, visit B at 30 degrees with three.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from shapely.geometry import Polygon

from regionmap import RegionMap

log = logging.getLogger("make_figures")

RA0, DEC0 = 34.40, -5.20                      # field center, degrees
SIDE, GAP = 132.0, 44.0                       # module size and gap, arcsec
VISITS = {                                    # name: (position angle deg, center offset arcsec, dithers arcsec)
    "A": (0.0, (0.0, 0.0), [(0, 0), (5, 3), (10, -2), (25, 6)]),
    "B": (30.0, (60.0, 40.0), [(0, 0), (4, -3), (8, 2)]),
}
BLUE, ORANGE = "#257de0", "#f47230"           # categorical slots 1 and 2 (validated: CVD dE 26.6)
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT, MUTED, GRAY = "#191919", "#666666", "#8c8c8c"
OUT = Path(__file__).parent / "figures"


def exposure_footprints() -> tuple[dict[tuple[str, str], Polygon], dict[tuple[str, str], str]]:
    """Footprints in degrees, keyed (exposure, module), and the visit of each."""
    cosd = np.cos(np.radians(DEC0))
    fps, visit = {}, {}
    for name, (pa, (cx, cy), dithers) in VISITS.items():
        rot = np.radians(pa)
        r = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        for i, (dx, dy) in enumerate(dithers):
            for module, mx in (("A", -(SIDE + GAP) / 2), ("B", (SIDE + GAP) / 2)):
                half = SIDE / 2
                corners = np.array([[mx - half, -half], [mx + half, -half], [mx + half, half], [mx - half, half]])
                xy = (corners + [dx, dy]) @ r.T + [cx, cy]                      # arcsec, x east
                key = (f"visit{name}_dither{i + 1}", module)
                fps[key] = Polygon(np.column_stack([RA0 + xy[:, 0] / 3600 / cosd, DEC0 + xy[:, 1] / 3600]))
                visit[key] = name
    return fps, visit


def to_arcsec(geom):
    """Degrees to arcsec offsets from the field center (x = dRA cos(dec), east positive)."""
    cosd = np.cos(np.radians(DEC0))
    return shapely.transform(geom, lambda c: np.column_stack([(c[:, 0] - RA0) * cosd * 3600, (c[:, 1] - DEC0) * 3600]))


def area_arcsec2(rmap: RegionMap) -> np.ndarray:
    return np.array([to_arcsec(g).area for g in rmap.regions.geometry])


def style(ax, title: str) -> None:
    ax.set_aspect("equal")
    ax.invert_xaxis()                                                       # east to the left
    ax.set_xlabel("ΔRA cos δ (arcsec)", color=MUTED)
    ax.set_ylabel("ΔDec (arcsec)", color=MUTED)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#cccccc")


def draw_regions(ax, rmap: RegionMap, cmap, norm, lw: float = 0.4, small: float | None = None) -> None:
    """Regions filled by their number of exposures; with `small`, regions below that area (arcsec^2) outlined."""
    import geopandas as gpd

    n = np.array([len(f) for f in rmap.regions["frame_list"]])
    gdf = gpd.GeoDataFrame({"n": n}, geometry=[to_arcsec(g) for g in rmap.regions.geometry])
    gdf.plot(column="n", ax=ax, cmap=cmap, norm=norm, edgecolor="white", linewidth=lw)
    if small is not None:
        area = np.array([g.area for g in gdf.geometry])
        gdf[area < small].boundary.plot(ax=ax, color=ORANGE, linewidth=1.2)


def densest_window(rmap: RegionMap, size: float, small: float) -> tuple[float, float]:
    """Lower-left corner (arcsec) of the size x size window that holds the most region centroids below `small`."""
    c = np.array([[g.centroid.x, g.centroid.y] for g in map(to_arcsec, rmap.regions.geometry) if g.area < small])
    best = max(c, key=lambda p: int(np.sum(np.all(np.abs(c - p) <= size / 2, axis=1))))
    return best[0] - size / 2, best[1] - size / 2


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(exist_ok=True)
    fps, visit = exposure_footprints()
    raw = RegionMap.from_footprints(fps, area_factor=0.0, name="no merge")        # every distinct overlap
    merged = RegionMap.from_footprints(fps, name="merged")                         # slivers < 100 arcsec^2 merged
    a_raw, a_merged = area_arcsec2(raw), area_arcsec2(merged)
    log.info("%d exposures; %d regions without the merge (%d below 100 arcsec^2), %d after it", len(fps),
             len(raw.regions),
             int((a_raw < 100).sum()), len(merged.regions))

    n_max = max(len(f) for f in raw.regions["frame_list"])
    cmap = ListedColormap(SEQUENTIAL[:n_max])
    norm = BoundaryNorm(np.arange(0.5, n_max + 1.5), n_max)

    # Figure 1: exposures -> distinct overlaps -> region map
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax = axes[0]
    for key, fp in fps.items():
        x, y = to_arcsec(fp).exterior.xy
        a = visit[key] == "A"
        ax.plot(x, y, color=BLUE if a else ORANGE, lw=1.0, ls="-" if a else "--")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.5, label="visit A: PA 0°, 4 dithers"),
                       Line2D([], [], color=ORANGE, lw=1.5, ls="--", label="visit B: PA 30°, 3 dithers")],
              loc="upper right", fontsize=8, frameon=False, labelcolor=TEXT)
    style(ax, f"1. Exposure footprints ({len(fps)} = 7 exposures x 2 modules)")
    draw_regions(axes[1], raw, cmap, norm, lw=0.3, small=100.0)
    style(axes[1], f"2. Every distinct exposure set: {len(raw.regions)} regions")
    axes[1].legend(handles=[Line2D([], [], color=ORANGE, lw=1.5, label=f"{int((a_raw < 100).sum())} regions "
                                   "below 100 arcsec²")], loc="upper right", fontsize=8, frameon=False, labelcolor=TEXT)
    draw_regions(axes[2], merged, cmap, norm)
    style(axes[2], f"3. Slivers < 100 arcsec² merged: {len(merged.regions)} regions")
    lim_x, lim_y = axes[0].get_xlim(), axes[0].get_ylim()
    for ax in axes[1:]:
        ax.set_xlim(lim_x)
        ax.set_ylim(lim_y)
    zoom = (*densest_window(raw, 50.0, 100.0), 50.0, 50.0)                 # x0, y0, w, h of figure 2
    axes[1].add_patch(Rectangle(zoom[:2], zoom[2], zoom[3], fill=False, ec=TEXT, lw=1.0))
    axes[1].annotate("zoom", (zoom[0], zoom[1] + zoom[3]), xytext=(0, 3), textcoords="offset points",
                     fontsize=8, color=TEXT, ha="right")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[1:], shrink=0.8, ticks=range(1, n_max + 1))
    cb.set_label("exposures in the region", color=MUTED)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    fig.savefig(OUT / "regionmap_overview.png", dpi=130, facecolor="white")
    plt.close(fig)

    # Figure 2: a zoom on the dither slivers before and after the merge, and the region areas
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, rmap, title in ((axes[0], raw, "Zoom, without the merge"), (axes[1], merged, "Zoom, with the merge")):
        draw_regions(ax, rmap, cmap, norm, lw=0.8, small=100.0)
        style(ax, title)
        ax.set_xlim(zoom[0] + zoom[2], zoom[0])
        ax.set_ylim(zoom[1], zoom[1] + zoom[3])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:2], shrink=0.8, ticks=range(1, n_max + 1))
    cb.set_label("exposures in the region", color=MUTED)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax = axes[2]
    lo, hi = min(a_raw.min(), a_merged.min()) / 1.5, max(a_raw.max(), a_merged.max()) * 1.5
    bins = np.logspace(np.log10(lo), np.log10(hi), 30)
    ax.hist(a_raw, bins, histtype="step", color=GRAY, lw=2, ls="--", label=f"without the merge ({len(a_raw)} regions)")
    ax.hist(a_merged, bins, histtype="step", color=BLUE, lw=2, label=f"with the merge ({len(a_merged)})")
    ax.axvline(100, color=MUTED, lw=1, ls=":")
    ax.annotate("area_min = 100 arcsec²", (100, ax.get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("region area (arcsec²)", color=MUTED)
    ax.set_ylabel("regions", color=MUTED)
    ax.set_title("Region areas", color=TEXT, fontsize=11, loc="left")
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, labelcolor=TEXT, loc="upper left")
    fig.savefig(OUT / "regionmap_slivers.png", dpi=130, facecolor="white")
    plt.close(fig)
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
