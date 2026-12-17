"""Region maps: tile the sky by the set of exposures that cover it.

A :class:`RegionMap` is a table of polygons (a ``geopandas.GeoDataFrame`` in
degrees), one integer key per region, and a spatial index that returns the key
at a sky position. Regions come from exposure footprints: every distinct set of
overlapping frames becomes one region, slivers below an area limit are merged
into their neighbors, and regions can be coarsened by position angle and
detector mix. Anything that varies with the exposure set (a PSF, a noise
model) can then be stored once per key and looked up per position.

The geometry moved here from ``mophongo.psf_map.PSFRegionMap`` (mophongo
a4b8ac2), which now subclasses :class:`RegionMap` and keeps the PSF stamps.
"""

from __future__ import annotations

import heapq
import logging
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Hashable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from astropy.wcs import WCS
from shapely import prepared
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

if TYPE_CHECKING:
    from astropy.io import fits

warnings.filterwarnings(
    "ignore",
    message="Geometry is in a geographic CRS.*distance",
    category=UserWarning,
    module=r"regionmap\.regionmap",
)

logger = logging.getLogger(__name__)


@dataclass
class RegionMap:
    """Lookup table that maps a sky position to a region key.

    Parameters (all degree units; factory defaults are 0.2″)
    ----------------------------------------------------------------
    snap_tol     snap grid for Shapely ``set_precision``.
    buffer_tol   ±buffer used to seal <2·buffer_tol gaps.
    area_factor  area_min = area_factor × buffer_tol.

    The integer key of each region is in the column named by ``key_column``
    (``"key"``; a subclass may name it otherwise). :meth:`overlay_with` records
    the parent keys as ``<key_column>_1`` and ``<key_column>_2``.
    """

    key_column: ClassVar[str] = "key"

    regions: gpd.GeoDataFrame
    snap_tol: float = 0.2 / 3600
    buffer_tol: float = 1.0 / 3600
    area_factor: float = 200.0
    name: str | None = None
    tree: STRtree = field(init=False, repr=False)
    footprints: Mapping[Hashable, Polygon] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    # orientation helper
    # ------------------------------------------------------------------
    @staticmethod
    def _pa_class(wcs: WCS, tol: float) -> int:
        """Return orientation bucket index for ``wcs`` with width ``tol`` degrees."""
        pa = (np.rad2deg(np.arctan2(wcs.wcs.cd[0, 1], wcs.wcs.cd[0, 0])) + 360.0) % 360.0
        if tol <= 0:
            return int(round(pa))  # effectively unique per degree
        return int(np.round(pa / tol))

    @staticmethod
    def _parse_detector_from_key(key: str) -> str:
        """
        Parse detector name from a FITS filename or key.
        Supports NIRCam (_nrcalong_rate.fits), MIRI (_mirimage_rate.fits), and JWST convention.
        """
        key = key.lower()
        match = re.search(r'_nrc([ab]\w+)_rate\.fits', key)
        if match:
            return f'NRC{match.group(1).upper()}'
        match = re.search(r'_mirimage_rate\.fits', key)
        if match:
            return 'MIRIMAGE'
        match = re.search(r'_([a-z0-9]+)_rate\.fits', key)
        if match:
            return match.group(1).upper()
        return 'UNKNOWN'

    # ───────────── private derived constants ──────────────
    def __post_init__(self) -> None:
        self._area_min = self.area_factor * self.buffer_tol
        self._rebuild_spatial_index()

    def _rebuild_spatial_index(self) -> None:
        """Rebuild geometry lookup caches after replacing ``regions``."""
        self._geoms     = list(self.regions.geometry)          # keep a plain list for STRtree
        self.tree       = STRtree(self._geoms)

        self._prepared  = [prepared.prep(g) for g in self._geoms]

        self._keys      = self.regions[self.key_column].to_numpy()

    # ----------------------------------------------------------------
    #  Make deepcopy / pickle work
    # ----------------------------------------------------------------
    def __getstate__(self):
        """
        Return a picklable representation of the object.

        We drop the STRtree (and anything else that can’t be pickled)
        and rebuild it in __setstate__.
        """
        state = self.__dict__.copy()
        # STRtree and prepared geometries are not picklable; __setstate__
        # rebuilds all three from ``regions``.
        state["tree"] = None
        state["_prepared"] = None
        state["_geoms"] = None
        return state

    def __setstate__(self, state):
        """
        Restore the object and rebuild the spatial index.
        """
        self.__dict__.update(state)
        if self.tree is None and hasattr(self, "regions"):
            self._rebuild_spatial_index()

    def _derived_kwargs(self) -> dict:
        """Constructor arguments a map derived from this one inherits (beyond the tolerances).

        A subclass that carries more than geometry (a pixel scale, say) adds it here.
        """
        return {}

    # =================================================================
    # public factories
    # =================================================================
    @classmethod
    def from_footprints(
        cls,
        footprints: Mapping[Hashable, Polygon],
        *,
        crs: str | None = "EPSG:4326",
        snap_tol: float = 0.5 / 3600,
        buffer_tol: float = 1.0 / 3600,
        area_factor: float = 100.0,
        wcs: Mapping[Hashable, WCS] | None = None,
        pa_tol: float = 0.0,
        name: str | None = None,
    ) -> "RegionMap":
        """
        Build a region map from ``(frame_id → footprint polygon)``.

        The footprint edges are noded once and polygonized into faces, and
        each face is labeled by the footprints that cover it (:meth:`_faces`);
        every distinct set of overlapping frames becomes one region, stored
        with a ``frame_list`` column and an integer key (column
        ``key_column``). Keys are renumbered to run consecutively from 0.

        Parameters
        ----------
        footprints : Mapping[Hashable, Polygon]
            Mapping of frame identifier to footprint polygon, in degrees.
        crs : str, optional
            Coordinate reference system assigned to the regions
            GeoDataFrame. Default ``"EPSG:4326"``.
        snap_tol, buffer_tol, area_factor : float, optional
            Geometry-cleanup tolerances, in degrees; see the class docstring.
            Note the factory defaults (``snap_tol=0.5/3600``,
            ``area_factor=100.0``) differ from the dataclass defaults, and
            the sliver-area threshold here is
            ``area_factor * buffer_tol**2``.
        wcs : Mapping[Hashable, WCS], optional
            Optional mapping of frame identifier to its ``WCS``, used only
            for orientation bucketing.
        pa_tol : float, optional
            Tolerance in degrees for grouping frames by position angle. With
            ``pa_tol > 0`` and ``wcs`` given, frames are tagged with a PA
            class and regions are keyed by their set of PA classes rather
            than the exact frame set, which coarsens the map. ``0`` (default)
            disables orientation coarsening.
        name : str, optional
            Label for the resulting map.
        """
        self = cls.__new__(cls)
        self.snap_tol = snap_tol
        self.buffer_tol = buffer_tol
        self.area_factor = area_factor
        self._area_min = area_factor * buffer_tol**2
        self.footprints = dict(footprints)  # Save original footprints
        self.name = name
        key_col = cls.key_column

        pa_class = None
        if wcs is not None and pa_tol > 0:
            pa_class = {fid: cls._pa_class(wcs[fid], pa_tol) for fid in footprints}

        ids = list(footprints)
        polys = np.array([self._preprocess(footprints[fid]) for fid in ids], dtype=object)
        tokens = [(pa_class[fid], fid) if pa_class is not None else fid for fid in ids]
        regions = self._faces(polys, tokens)

        records = []
        for geom, frames in regions:
            if pa_class is not None:
                pa_list = tuple(sorted({p for p, _ in frames}))
                fid_list = tuple(sorted(f for _, f in frames))
            else:
                pa_list = ()
                fid_list = tuple(sorted(frames))

            # one record per polygon: intersections and differences also return MultiPolygons and
            # GeometryCollections (polygons plus stray lines or points), whose polygons must not be lost
            for part in shapely.get_parts(shapely.get_parts(geom)):
                if part.geom_type == "Polygon" and part.area > 0:
                    records.append({
                        "geometry": part,
                        "frame_list": fid_list,
                        "pa_list": pa_list,
                    })

        gdf = gpd.GeoDataFrame(records, crs=crs)
        group_col = "pa_list" if pa_class is not None else "frame_list"
        gdf[key_col] = gdf.groupby(group_col).ngroup()

        self.regions = self._merge_slivers(gdf).reset_index(drop=True)

        # Remove non-polygon geometries
        self.regions = self.regions[self.regions.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)

        # Renumber the keys to be consecutive starting from 0
        unique_keys = sorted(self.regions[key_col].unique())
        key_mapping = {old_key: new_key for new_key, old_key in enumerate(unique_keys)}
        self.regions[key_col] = self.regions[key_col].map(key_mapping)

        self._rebuild_spatial_index()
        return self

    @classmethod
    def from_wcs_csv(
        cls,
        csv_file: str | os.PathLike,
        *,
        mosaic: str | os.PathLike | None = None,
        **kwargs,
    ) -> "RegionMap":
        """Build a region map from a per-exposure WCS table (``*_wcs.csv``).

        Reads the table with :func:`regionmap.read_wcs_csv` and passes the
        exposure footprints to :meth:`from_footprints`, with the exposure WCS
        (used when ``pa_tol > 0``) and the table's file name as ``name``
        unless given.

        Args:
            csv_file: The per-exposure WCS table.
            mosaic: Optional mosaic FITS file: the map is then clipped to its
                footprint with :meth:`overlay_with`, which keeps the exposure
                map's key as ``<key_column>_1``.
            **kwargs: Passed to :meth:`from_footprints`.

        Returns:
            The region map.
        """
        from .wcs_csv import mosaic_footprint, read_wcs_csv

        exposures = read_wcs_csv(csv_file)
        kwargs.setdefault("wcs", exposures.wcs)
        kwargs.setdefault("name", Path(csv_file).stem)
        rmap = cls.from_footprints(exposures.footprints, **kwargs)
        if mosaic is not None:
            rmap = rmap.overlay_with(mosaic_footprint(mosaic))
        return rmap

    @classmethod
    def from_geojson(cls, geojson_path, **kwargs):
        """
        Create a region map from a file written by :meth:`to_file`.

        The map's ``name`` is set to the file's base name. Tolerances and
        ``footprints`` come back as constructor defaults unless passed again
        via ``kwargs``.

        Parameters
        ----------
        geojson_path : str or Path
            Path to the GeoJSON file.
        kwargs : dict
            Additional arguments for the constructor.
        """
        geojson_path = str(geojson_path)
        regions_gdf = gpd.read_file(geojson_path)
        base_name = os.path.splitext(os.path.basename(geojson_path))[0]
        return cls(regions=regions_gdf, name=base_name, **kwargs)

    # =================================================================
    # public grouping methods
    # =================================================================
    def group_by_pa(
        self,
        pa_tol: float,
        hdrs: Mapping[Hashable, fits.Header],
        crs: str | None = "EPSG:4326",
    ) -> "RegionMap":
        """
        Merge regions where all contributing frames share the same PA class AND
        detector exposure time profile (relative contributions).
        """
        key_col = self.key_column

        # Create WCS and extract info from headers
        pa_class = {}
        detector_class = {}
        exposure_times = {}

        for fid, hdr in hdrs.items():
            wcs = WCS(hdr, relax=True)
            pa_class[fid] = self._pa_class(wcs, pa_tol)
            detector_class[fid] = self._parse_detector_from_key(str(fid))
            exposure_times[fid] = hdr.get('EXPTIME', 0.0)

        def get_detector_exposure_profile(frame_list):
            """
            Calculate RELATIVE exposure time contribution per detector for a region.
            Returns a frozenset of (detector, relative_exposure_fraction) tuples.
            """
            detector_exposures = defaultdict(float)

            # Sum absolute exposure times per detector
            for fid in frame_list:
                detector = detector_class[fid]
                exp_time = exposure_times[fid]
                detector_exposures[detector] += exp_time

            # Calculate total exposure time across all detectors
            total_exp_time = sum(detector_exposures.values())

            # Convert to relative fractions (rounded for comparison stability)
            if total_exp_time > 0:
                relative_exposures = {
                    detector: round(exp_time / total_exp_time, 6)  # Round to 6 decimal places
                    for detector, exp_time in detector_exposures.items()
                }
            else:
                relative_exposures = {detector: 0.0 for detector in detector_exposures}

            # Return as frozenset for hashability and set comparison
            return frozenset(relative_exposures.items())

        # For each region, get the (PA, detector_exposure_profile) combination
        regions = self.regions.copy()
        regions["pa_detector_profile"] = regions["frame_list"].apply(
            lambda fl: (
                tuple(sorted({pa_class[fid] for fid in fl})),  # PA classes
                get_detector_exposure_profile(fl)  # Relative detector exposure profile
            )
        )

        # Only dissolve regions where PA is homogeneous
        def can_merge(profile):
            pa_classes, det_exp_profile = profile
            return len(pa_classes) == 1  # Homogeneous PA

        homogeneous = regions[regions["pa_detector_profile"].apply(can_merge)].copy()
        inhomogeneous = regions[~regions["pa_detector_profile"].apply(can_merge)].copy()

        # Dissolve homogeneous regions by (PA, relative_detector_exposure_profile)
        if not homogeneous.empty:
            homogeneous["merge_key"] = homogeneous["pa_detector_profile"]
            homogeneous[key_col] = homogeneous.groupby("merge_key").ngroup()
            dissolved = homogeneous.dissolve(by="merge_key", as_index=False, aggfunc="first")
        else:
            dissolved = gpd.GeoDataFrame(geometry=[], crs=self.regions.crs)

        # Keep inhomogeneous regions separate with unique keys
        if not inhomogeneous.empty:
            start_key = dissolved[key_col].max() + 1 if not dissolved.empty else 0
            inhomogeneous[key_col] = range(start_key, start_key + len(inhomogeneous))
            inhomogeneous["merge_key"] = inhomogeneous["pa_detector_profile"]

        # Combine dissolved and inhomogeneous regions
        if not dissolved.empty and not inhomogeneous.empty:
            final = pd.concat([dissolved, inhomogeneous], ignore_index=True)
        elif not dissolved.empty:
            final = dissolved
        elif not inhomogeneous.empty:
            final = inhomogeneous
        else:
            final = gpd.GeoDataFrame(geometry=[], crs=self.regions.crs)

        # Renumber the keys to be consecutive starting from 0
        if not final.empty:
            unique_keys = sorted(final[key_col].unique())
            key_mapping = {old_key: new_key for new_key, old_key in enumerate(unique_keys)}
            final[key_col] = final[key_col].map(key_mapping)
            final = final[final.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)

        new_map = type(self)(
            regions=final.reset_index(drop=True),
            snap_tol=self.snap_tol,
            buffer_tol=self.buffer_tol,
            area_factor=self.area_factor,
            footprints=self.footprints,
            name = (self.name or '') + ' by PA',
            **self._derived_kwargs(),
        )
        new_map._rebuild_spatial_index()
        return new_map

    # =================================================================
    # public overlay methods
    # =================================================================
    def overlay_with(self, other) -> "RegionMap":
        """
        Compute the overlay (intersection) of this map with another region map
        or a single Polygon. Returns a new map whose regions are the spatial
        intersections of the input maps, recording the parent keys as
        ``<key_column>_1``/``<key_column>_2`` (``_1`` only for a Polygon).
        Whatever a subclass stores per key does not carry over.
        """
        key_col = self.key_column
        overlays = []
        if isinstance(other, RegionMap):
            # Overlay with another region map
            for i, reg1 in self.regions.iterrows():
                for j, reg2 in other.regions.iterrows():
                    intersection = reg1.geometry.intersection(reg2.geometry)
                    if not intersection.is_empty:
                        overlays.append({
                            "geometry": intersection,
                            f"{key_col}_1": reg1[key_col],
                            f"{key_col}_2": reg2[other.key_column],
                        })
        elif isinstance(other, Polygon):
            # Overlay with a single Polygon
            for i, reg1 in self.regions.iterrows():
                intersection = reg1.geometry.intersection(other)
                if not intersection.is_empty:
                    overlays.append({
                        "geometry": intersection,
                        f"{key_col}_1": reg1[key_col],
                    })
        else:
            raise TypeError("overlay_with: 'other' must be a RegionMap or a shapely Polygon.")
        if not overlays:
            other_name = other.name if isinstance(other, RegionMap) else "the polygon"
            raise ValueError(
                f"overlay_with: {self.name!r} and {other_name!r} do not overlap; check "
                "that the footprints (or the hi-res and lo-res mosaics) cover the same sky"
            )

        # Build GeoDataFrame. Carry the source CRS: these polygons are the sky
        # footprints of the map they came from, and a frame built without one
        # writes a GeoJSON with no projection -- which pyogrio warns about, and
        # which `from_geojson` then reads back as CRS-less.
        overlay_gdf = gpd.GeoDataFrame(overlays, crs=getattr(self.regions, "crs", None))
        overlay_gdf = overlay_gdf[overlay_gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
        overlay_gdf[key_col] = overlay_gdf.index  # Assign new unique keys

        new_map = type(self)(
            regions=overlay_gdf,
            snap_tol=self.snap_tol,
            buffer_tol=self.buffer_tol,
            area_factor=self.area_factor,
            footprints=None,
            name = f"{self.name}" + (f" overlay with {other.name}" if isinstance(other, RegionMap) else ""),
            **self._derived_kwargs(),
        )
        new_map._rebuild_spatial_index()
        return new_map

    # =================================================================
    # private helpers (operate on *self.* tolerances)
    # =================================================================
    def _faces(self, polys: np.ndarray, tokens: list[Hashable]) -> list[tuple[Polygon, set[Hashable]]]:
        """Faces of the footprint arrangement, each with the tokens of the footprints that cover it.

        All footprint edges are noded once (the union of the boundaries, on the snap grid) and polygonized; each
        face gets the footprints that contain a point inside it (spatial index). Faces that no footprint covers
        (holes between footprints) are dropped.

        This replaced a sequential overlay (every new footprint intersected with every piece so far), whose cost
        grew as about n^4 with the number of footprints: PFAC F184 from 800 footprints, 154 s, here 1.9 s; all
        1944 footprints, about 3 h, here 13 s.
        """
        noded = shapely.union_all(shapely.boundary(polys), grid_size=self.snap_tol or None)
        faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
        faces = faces[shapely.area(faces) > 0]
        face_i, poly_i = STRtree(polys).query(shapely.point_on_surface(faces), predicate="intersects")
        members: dict[int, set[Hashable]] = defaultdict(set)
        for f, p in zip(face_i, poly_i, strict=True):
            members[int(f)].add(tokens[p])
        return [(faces[f], members[f]) for f in sorted(members)]

    def _preprocess(self, poly: Polygon) -> Polygon:
        """±buffer then snap to grid."""
        if self.buffer_tol:
            poly = poly.buffer(+self.buffer_tol, join_style="mitre")
            poly = poly.buffer(-self.buffer_tol, join_style="mitre")
        return shapely.set_precision(poly, self.snap_tol)

    def _merge_slivers(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Merge every part smaller than self._area_min into the touching part with which it shares the longest
        edge, smallest first, repeated until no small part has a neighbor left. A merged part keeps the attributes
        (key, frame_list) of the part it joins. Then dissolve by key.

        Slivers often border slivers only (dithered exposures leave strips of a few arcsec next to each other), so
        a single pass would move a sliver into another sliver and leave the result small.
        """
        if gdf.empty:
            return gdf

        gdf = gdf.reset_index(drop=True)
        parts = list(gdf.geometry)
        rtree = STRtree(parts)
        geom = {i: g for i, g in enumerate(parts) if g is not None and not g.is_empty}
        owner = np.arange(len(parts))                      # part i now belongs to part owner[i]

        def find(i: int) -> int:
            while owner[i] != i:
                owner[i] = owner[owner[i]]
                i = owner[i]
            return i

        heap = [(g.area, i) for i, g in geom.items() if g.area < self._area_min]
        heapq.heapify(heap)
        while heap:
            area, i = heapq.heappop(heap)
            if i not in geom or geom[i].area != area:          # merged away, or grown since it was queued
                continue
            poly = geom[i]
            nbrs = {find(int(j)) for j in rtree.query(poly)} - {i}
            nbrs = [j for j in nbrs if j in geom and poly.touches(geom[j])]
            if not nbrs:
                continue
            nbr = max(nbrs, key=lambda j: poly.boundary.intersection(geom[j]).length)
            merged = geom[nbr].union(poly)
            if merged.geom_type == "GeometryCollection":         # a union can add stray lines: keep its polygons
                merged = shapely.union_all([g for g in shapely.get_parts(merged) if g.geom_type == "Polygon"])
            geom[nbr] = merged
            owner[i] = nbr
            del geom[i]
            if geom[nbr].area < self._area_min:
                heapq.heappush(heap, (geom[nbr].area, nbr))

        keep = sorted(geom)
        gdf = gdf.loc[keep].copy()
        gdf["geometry"] = [geom[i] for i in keep]
        result = gdf.dissolve(by=self.key_column, as_index=False, aggfunc="first")
        # Remove non-polygon geometries
        result = result[result.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
        return result

    def plot(self, column: str | None = None, ax=None, edgecolor="k", cmap="tab20", **kwargs):
        """
        Plot the regions colored by ``column`` (default: the key), inverting the x-axis.
        If ax is None, creates a new figure and axis.
        Returns (fig, ax).
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        self.regions.plot(column=column or self.key_column, ax=ax, edgecolor=edgecolor, cmap=cmap, **kwargs)
        ax.set_title(self.name or "Regions")
        ax.invert_xaxis()
        return fig, ax

    # -------------------------------------------------------------------
    # fast lookup
    # -------------------------------------------------------------------
    def lookup_key(self, ra: float, dec: float, nearest: bool = True) -> int | None:
        """
        Return the key of the region containing (ra, dec) in deg, or of the nearest one if `nearest` is True.
        Runs in O(log N) for both hit & miss.
        """
        pt = Point(ra, dec)

        # ---------- exact hit (typ. 1–3 candidates) --------------------
        for idx in self.tree.query(pt):                     # fast candidate search
            if self._prepared[idx].contains(pt):            # prepared geometry ⇒ µs
                return int(self._keys[idx])

        # ---------- fallback: nearest ----------------------------------
        if nearest and len(self._geoms):
            try:
                idx = self.tree.nearest(pt)                 # shapely ≥2.0
            except AttributeError:                          # older shapely / pygeos
                # GeoPandas >=0.10 has the same via spatial index
                idx = self.regions.sindex.nearest(pt)[1][0]
            return int(self._keys[idx])

        return None

    # -------------------------------------------------------------------
    # file output
    # -------------------------------------------------------------------
    def _regions_for_file(self) -> gpd.GeoDataFrame:
        """The regions as :meth:`to_file` writes them: in EPSG:4326 when they carry no CRS."""
        # The polygons are sky footprints in degrees, so a map that reached here
        # without a CRS -- one built by an operation that dropped it -- is written
        # as EPSG:4326 rather than as a projectionless file that pyogrio warns
        # about and no other tool can place.
        regions = self.regions
        if getattr(regions, "crs", None) is None:
            regions = regions.set_crs("EPSG:4326", allow_override=True)
        return regions

    def to_file(self, filename, driver="GeoJSON"):
        """
        Save the regions table with all its columns, using any ``geopandas`` driver.

        :meth:`from_geojson` reverses it, but only ``regions`` round-trips;
        tolerances and ``footprints`` are not stored, and tuple-valued columns
        such as ``frame_list`` come back as their string repr.
        """
        self._regions_for_file().to_file(filename, driver=driver)
