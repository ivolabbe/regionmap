"""RegionMap geometry: regions from footprints, slivers, PA grouping, overlay, lookup, files.

The geometry tests were ported from mophongo (tests/test_psf_map.py and
tests/test_review_psfmap-cli.py at a4b8ac2), where PSFRegionMap held this code.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import ClassVar

import geopandas as gpd
import numpy as np
import pytest
import shapely.geometry as sgeom
from astropy.io import fits
from astropy.wcs import WCS
from shapely import union_all
from shapely.affinity import rotate, translate

from regionmap import RegionMap

ARCSEC = 1.0 / 3600
base = sgeom.box(0, 0, 1, 1)


def test_lookup():
    regmap = RegionMap.from_footprints({"A": base, "B": translate(base, 0.5, 0.5)}, crs=None)
    key = regmap.lookup_key(0.1, 0.1)
    assert key is not None
    frames = regmap.regions.query("key == @key").frame_list.iloc[0]
    assert frames == ("A",)


def test_lookup_off_the_map_gives_the_nearest_region_or_none():
    regmap = RegionMap.from_footprints({"A": base, "B": translate(base, 0.5, 0.5)}, crs=None)
    assert regmap.lookup_key(-0.1, 0.1) == regmap.lookup_key(0.1, 0.1)
    assert regmap.lookup_key(-0.1, 0.1, nearest=False) is None


def _make_wcs(pa):
    w = WCS(naxis=2)
    scale = 1.0 / 3600
    theta = np.deg2rad(pa)
    w.wcs.cd = np.array(
        [
            [scale * np.cos(theta), -scale * np.sin(theta)],
            [scale * np.sin(theta), scale * np.cos(theta)],
        ]
    )
    return w


def test_pa_coarsening():
    fp = {"A": base, "B": translate(base, 1.1, 0), "C": translate(base, 0, 1.1)}
    wcs = {"A": _make_wcs(0.1), "B": _make_wcs(0.2), "C": _make_wcs(90.0)}
    regmap = RegionMap.from_footprints(fp, wcs=wcs, pa_tol=1.0, crs=None)
    assert regmap.lookup_key(0.5, 0.5) == regmap.lookup_key(1.6, 0.5)
    assert regmap.lookup_key(0.5, 1.6) != regmap.lookup_key(0.5, 0.5)


def _dithered_strips(n: int = 4, step: float = 0.5, width: float = 60.0) -> dict:
    """n footprints of width x width arcsec, each shifted by `step` arcsec in x: n - 1 slivers of step x width
    arcsec (30 arcsec^2) on each side of the region that all frames cover."""
    box = sgeom.box(0, 0, width * ARCSEC, width * ARCSEC)
    return {f"F{i}": translate(box, i * step * ARCSEC, 0) for i in range(n)}


def test_merge_slivers_leaves_no_region_below_area_min():
    """Slivers next to slivers: a single merge pass moves a sliver into another sliver, which stays small. Every
    region that touches another one must end at or above area_min (100 arcsec^2 by default)."""
    regmap = RegionMap.from_footprints(_dithered_strips(), crs=None)
    areas = regmap.regions.geometry.area.to_numpy() / ARCSEC**2
    assert (areas >= 100.0).all(), f"regions below area_min (arcsec^2): {sorted(areas[areas < 100.0])}"
    assert len(regmap.regions) == 1


def test_merged_region_keeps_frames_of_the_region_it_joins():
    """A 30 arcsec^2 overlap sliver between two large single-frame regions joins one of them; the result carries
    that region's frames, not the sliver's."""
    box = sgeom.box(0, 0, 60 * ARCSEC, 60 * ARCSEC)
    regmap = RegionMap.from_footprints({"a": box, "b": translate(box, 59.5 * ARCSEC, 0)}, crs=None)
    assert len(regmap.regions) == 2
    assert sorted(regmap.regions.frame_list) == [("a",), ("b",)]


def test_regions_cover_the_union_of_the_footprints():
    """Intersections of rotated footprints return GeometryCollections (polygons plus stray lines); their polygons
    must become regions. The regions may overlap by a few 0.1% (floating point in the sequential intersections),
    so their union is compared."""
    rng = np.random.default_rng(3)
    fps = {}
    for k in range(12):
        b = rotate(sgeom.box(0, 0, 63 * ARCSEC, 63 * ARCSEC), 30 + rng.normal(0, 0.3), origin=(0, 0))
        fps[f"e{k}"] = translate(b, 34.4 + rng.uniform(0, 20) * ARCSEC, -5.1 + rng.uniform(0, 20) * ARCSEC)
    for area_factor in (0.0, 100.0):
        regmap = RegionMap.from_footprints(fps, area_factor=area_factor, crs=None)
        union = union_all([regmap._preprocess(p) for p in fps.values()]).area
        assert union_all(list(regmap.regions.geometry)).area == pytest.approx(union, rel=1e-3)


def _sequential_frames(fps: dict, regmap: RegionMap) -> list[tuple[sgeom.Polygon, tuple]]:
    """Reference: the sequential overlay that from_footprints used up to 0.1.0 (each new footprint intersected
    with every piece so far), without the sliver merge."""
    regions: list[tuple[sgeom.Polygon, set]] = []
    for fid, poly in fps.items():
        poly = regmap._preprocess(poly)
        new = []
        for geom, frames in regions:
            if geom.intersects(poly):
                inter = geom.intersection(poly)
                if not inter.is_empty and inter.area > 0:
                    new.append((inter, frames | {fid}))
                diff = geom.difference(poly)
                if not diff.is_empty and diff.area > 0:
                    new.append((diff, frames))
                poly = poly.difference(geom)
            else:
                new.append((geom, frames))
        if not poly.is_empty and poly.area > 0:
            new.append((poly, {fid}))
        regions = new
    return [(g, tuple(sorted(f))) for g, f in regions]


def _dithered_field(n: int, seed: int = 5) -> dict:
    """n footprints of 63 x 63 arcsec at PA 30 +- 0.3 deg, scattered over a 5 x 5 arcmin field (about 4 deep)."""
    rng = np.random.default_rng(seed)
    fps = {}
    for k in range(n):
        b = rotate(sgeom.box(0, 0, 63 * ARCSEC, 63 * ARCSEC), 30 + rng.normal(0, 0.3), origin=(0, 0))
        fps[f"e{k:03d}"] = translate(b, 34.4 + rng.uniform(0, 300) * ARCSEC, -5.1 + rng.uniform(0, 300) * ARCSEC)
    return fps


def test_faces_give_the_frame_sets_of_the_sequential_overlay():
    """Without the sliver merge, every point has the same exposure set as in the sequential overlay, except within
    half a snap-grid diagonal of an edge: the noding rounds edge crossings to the 0.5 arcsec grid (here 0.8% of
    the points, all within 0.33 arcsec of an edge)."""
    fps = _dithered_field(60)
    regmap = RegionMap.from_footprints(fps, area_factor=0.0, crs=None)
    ref = _sequential_frames(fps, regmap)
    edges = union_all([regmap._preprocess(p).boundary for p in fps.values()])
    rng = np.random.default_rng(1)
    x0, y0, x1, y1 = union_all([g for g, _ in ref]).bounds
    pts = [sgeom.Point(x, y) for x, y in zip(rng.uniform(x0, x1, 4000), rng.uniform(y0, y1, 4000), strict=True)]
    n, off = 0, []
    for p in pts:
        a = [f for g, f in ref if g.contains(p)]
        key = regmap.lookup_key(p.x, p.y, nearest=False)
        if len(a) != 1 or key is None:
            continue
        n += 1
        if a[0] != regmap.regions.loc[regmap.regions["key"] == key, "frame_list"].iloc[0]:
            off.append(p.distance(edges) / ARCSEC)
    assert n > 2000
    assert len(off) / n < 0.02
    assert max(off, default=0.0) <= 0.5 * np.sqrt(2) * regmap.snap_tol / ARCSEC


def test_build_time_grows_slowly_with_the_number_of_footprints():
    """3x the footprints: the sequential overlay took 51x longer (1.1 -> 57 s on an M-series laptop, ~n^3.6), the
    noded faces 9x (0.3 -> 3.2 s, ~n^2). The ratio does not depend on the machine; the 30 s ceiling is loose."""
    import time

    dt = []
    for n in (150, 450):
        t = time.perf_counter()
        regmap = RegionMap.from_footprints(_dithered_field(n), crs=None)
        dt.append(time.perf_counter() - t)
    assert dt[1] / dt[0] < 20.0, f"build times {dt}"
    assert dt[1] < 30.0
    assert len(regmap.regions) > 100


def test_keys_run_from_zero():
    regmap = RegionMap.from_footprints(_dithered_strips(n=3, step=20.0), crs=None)
    assert sorted(regmap.regions["key"].unique()) == list(range(regmap.regions["key"].nunique()))


# ---------------------------------------------------------------------------
# overlay
# ---------------------------------------------------------------------------
RA, DEC = 150.0, 2.0


def _two_region_map(ra0: float = RA, name: str = "map") -> RegionMap:
    """East and west halves of a 2 x 2 degree field at ``(ra0, DEC)``."""
    halves = [sgeom.box(ra0, DEC - 1, ra0 + 1, DEC + 1), sgeom.box(ra0 - 1, DEC - 1, ra0, DEC + 1)]
    gdf = gpd.GeoDataFrame({"key": [0, 1]}, geometry=halves, crs="EPSG:4326")
    return RegionMap(gdf, name=name)


def test_overlay_with_disjoint_map_says_the_inputs_do_not_overlap():
    with pytest.raises(ValueError, match="do not overlap"):
        _two_region_map(RA, name="hi").overlay_with(_two_region_map(RA + 10.0, name="lo"))


def test_overlay_with_disjoint_polygon_says_the_inputs_do_not_overlap():
    with pytest.raises(ValueError, match="do not overlap"):
        _two_region_map(RA).overlay_with(sgeom.box(RA + 10.0, DEC - 1, RA + 11.0, DEC + 1))


def test_overlay_with_polygon_returns_the_intersections():
    out = _two_region_map(RA).overlay_with(sgeom.box(RA - 0.5, DEC - 0.5, RA + 0.5, DEC + 0.5))
    assert len(out.regions) == 2
    assert list(out.regions["key_1"]) == [0, 1]
    assert out.regions.crs == "EPSG:4326"


def test_overlay_of_two_maps_records_both_parent_keys():
    a = _two_region_map(RA, name="a")
    b = RegionMap(gpd.GeoDataFrame({"key": [0, 1]}, geometry=[sgeom.box(RA - 1, DEC, RA + 1, DEC + 1),
                                                           sgeom.box(RA - 1, DEC - 1, RA + 1, DEC)],
                                   crs="EPSG:4326"), name="b")
    out = a.overlay_with(b)
    assert len(out.regions) == 4
    assert sorted(zip(out.regions["key_1"], out.regions["key_2"])) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert out.name == "a overlay with b"


def test_overlay_rejects_other_types():
    with pytest.raises(TypeError):
        _two_region_map().overlay_with("not a map")


# ---------------------------------------------------------------------------
# grouping by position angle and detector mix
# ---------------------------------------------------------------------------
def _hdr(crval1: float, pa: float, exptime: float) -> fits.Header:
    """A frame header with a CD matrix, as the rows of a ``*_wcs.csv`` table carry it."""
    cd = _make_wcs(pa).wcs.cd
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = crval1, 0.0
    h["CRPIX1"], h["CRPIX2"] = 1.0, 1.0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = cd[0, 0], cd[0, 1], cd[1, 0], cd[1, 1]
    h["EXPTIME"] = exptime
    return h


def test_group_by_pa_merges_regions_of_one_pa_and_detector_mix():
    """Two frames at one PA side by side, a third at another PA overlapping both: the single-PA regions with the
    same detector profile merge, the mixed-PA overlaps stay separate."""
    names = ["jw1_nrcalong_rate.fits", "jw2_nrcalong_rate.fits", "jw3_nrcalong_rate.fits"]
    fp = {names[0]: sgeom.box(0, 0, 1, 1), names[1]: sgeom.box(1, 0, 2, 1), names[2]: sgeom.box(0.5, 0.5, 1.5, 1.5)}
    hdrs = {names[0]: _hdr(0.5, 0.0, 100.0), names[1]: _hdr(1.5, 0.0, 100.0), names[2]: _hdr(1.0, 45.0, 100.0)}
    regmap = RegionMap.from_footprints(fp, crs=None, buffer_tol=0.0, area_factor=0.0, name="m")
    grouped = regmap.group_by_pa(1.0, hdrs)
    assert grouped.name == "m by PA"
    assert len(grouped.regions) < len(regmap.regions)
    single = grouped.regions[grouped.regions["pa_detector_profile"].apply(lambda p: len(p[0]) == 1)]
    assert set(single["key"]) == {grouped.lookup_key(0.2, 0.2), grouped.lookup_key(1.2, 1.2)}
    assert grouped.lookup_key(0.2, 0.2) == grouped.lookup_key(1.8, 0.2)  # same PA, same detector mix
    assert grouped.lookup_key(0.7, 0.7) != grouped.lookup_key(0.2, 0.2)   # PA 0 and 45 overlap


def test_parse_detector_from_key():
    assert RegionMap._parse_detector_from_key("jw1_nrcalong_rate.fits") == "NRCALONG"
    assert RegionMap._parse_detector_from_key("jw1_mirimage_rate.fits") == "MIRIMAGE"
    assert RegionMap._parse_detector_from_key("something.fits") == "UNKNOWN"


# ---------------------------------------------------------------------------
# files and pickling
# ---------------------------------------------------------------------------
def test_to_file_and_from_geojson_round_trip(tmp_path):
    regmap = RegionMap.from_footprints(_dithered_strips(n=3, step=20.0), name="strips")
    regmap.to_file(tmp_path / "strips.geojson")
    back = RegionMap.from_geojson(tmp_path / "strips.geojson")
    assert back.name == "strips"
    assert list(back.regions["key"]) == list(regmap.regions["key"])
    assert all(a.equals_exact(b, 1e-12) for a, b in zip(back.regions.geometry, regmap.regions.geometry))
    assert back.lookup_key(30 * ARCSEC, 30 * ARCSEC) == regmap.lookup_key(30 * ARCSEC, 30 * ARCSEC)


def test_to_file_writes_epsg4326_for_a_map_without_crs(tmp_path):
    regmap = RegionMap.from_footprints({"A": base}, crs=None)
    regmap.to_file(tmp_path / "m.geojson")
    assert gpd.read_file(tmp_path / "m.geojson").crs == "EPSG:4326"


def test_pickle_round_trip_rebuilds_the_index():
    regmap = RegionMap.from_footprints({"A": base, "B": translate(base, 0.5, 0.5)}, crs=None)
    back = pickle.loads(pickle.dumps(regmap))
    assert back.lookup_key(0.1, 0.1) == regmap.lookup_key(0.1, 0.1)
    assert back.lookup_key(1.4, 1.4) == regmap.lookup_key(1.4, 1.4)


# ---------------------------------------------------------------------------
# subclasses: key column and derived-map arguments
# ---------------------------------------------------------------------------
@dataclass
class _StampMap(RegionMap):
    key_column: ClassVar[str] = "psf_key"
    pscale: float = 1.0

    def _derived_kwargs(self) -> dict:
        return {"pscale": self.pscale}


def test_subclass_names_the_key_column_and_keeps_its_arguments():
    m = _StampMap.from_footprints({"A": base, "B": translate(base, 0.5, 0.5)}, crs="EPSG:4326")
    assert "psf_key" in m.regions and "key" not in m.regions
    m.pscale = 0.04
    out = m.overlay_with(sgeom.box(0.2, 0.2, 1.2, 1.2))
    assert isinstance(out, _StampMap) and out.pscale == 0.04
    assert "psf_key_1" in out.regions
    # an overlay of a subclass map with a plain map reads each map's own key column
    plain = RegionMap.from_footprints({"A": base}, crs="EPSG:4326")
    both = m.overlay_with(plain)
    assert {"psf_key_1", "psf_key_2"} <= set(both.regions.columns)
