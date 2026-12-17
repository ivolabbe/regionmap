# regionmap

Region maps from exposure footprints. A mosaic drizzled from many exposures
has a different set of contributing exposures in each part of the sky. A
region map tiles the mosaic into regions with one exposure set each, so that
anything that depends on that set (a PSF, a noise model, a depth) can be
computed once per region and looked up per position.

The package does three things:

1. **Write the per-exposure WCS table** (`*_wcs.csv`) from reduced images.
2. **Read the table** into WCS objects and sky footprints.
3. **Build the region map** from the footprints: overlaps, sliver merging,
   grouping by position angle, overlay with other maps or a mosaic footprint,
   fast lookup, and file I/O.

It was extracted from [mophongo](https://github.com/ivolabbe/mophongo), where
the PSF region maps of the template-fitting photometry are built on it.

## Install

```bash
pip install git+https://github.com/ivolabbe/regionmap.git
```

Requires Python 3.11 or later, numpy, pandas, astropy, shapely 2 and
geopandas 1. `matplotlib` is needed only for `RegionMap.plot`.

## Quick start

```python
from regionmap import RegionMap

rmap = RegionMap.from_wcs_csv("uds-f444w_wcs.csv", mosaic="uds-f444w_drz_sci.fits")
key = rmap.lookup_key(34.40, -5.20)       # region at a sky position (degrees)
rmap.regions                               # GeoDataFrame: geometry, key, frame_list, ...
rmap.to_file("uds-f444w_regions.geojson")
```

`from_wcs_csv` reads the table, builds one region per distinct set of
overlapping exposures, and, with `mosaic`, clips the map to the mosaic
footprint. The region key is in the column `key`. After the clip the key of
the exposure map is kept as `key_1`.

## What a region map looks like

![Exposure footprints, every distinct exposure set, and the region map after the sliver merge](docs/figures/regionmap_overview.png)

Two synthetic visits of a NIRCam-like camera (two 132 arcsec modules with a 44 arcsec gap): visit A at position
angle 0 with four dithers, visit B at 30 degrees with three. (1) The 14 exposure footprints. (2) Every distinct set of
overlapping exposures is a region: 104 regions, 49 of them below 100 arcsec² (orange outlines), mostly strips of a few
arcsec that the dithers leave along the module edges. (3) After the sliver merge (`area_factor=100`, 100 arcsec²) 56
regions remain. The fill is the number of exposures in a region.

![Zoom on the dither slivers before and after the merge, and the region areas](docs/figures/regionmap_slivers.png)

Left and middle: the window marked "zoom" in panel 2, without and with the merge. A sliver joins the touching region
with which it shares the longest edge, smallest first, until none is left below the limit. Right: region areas without
and with the merge.

`python docs/make_figures.py` makes both figures (needs matplotlib).

## The per-exposure WCS table

One row per exposure, in the format grizli writes next to its mosaics:

| column | content |
|---|---|
| `file`, `ext` | exposure file name and the extension of its science array; `(file, ext)` is the exposure key |
| `exptime` | exposure time in s |
| `crpix1` ... `cd2_2`, `ctype1`, `ctype2`, `cunit1`, `cunit2` | the FITS WCS keywords |
| `a_order`, `a_i_j`, `b_order`, `b_i_j`, `sipcrpx1`, `sipcrpx2` | SIP distortion terms; empty for a linear WCS |
| `naxis1`, `naxis2` | detector size, which sets the footprint |
| `mjd-avg`, `date-beg`, ... | observation dates |

Column names are FITS keywords in lower case. Empty cells are left out of the
header of their row.

### Write it

Choose the route by what you have:

```python
from regionmap import write_wcs_csv, reconstruct_wcs, reconstruct_wcs_from_hdrtab

# 1. Local stage-2 files (cal or rate), one row per file:
write_wcs_csv("data/*/F770W/stage2/*_cal.fits", out_csv="uds-f770w_wcs.csv")

# 2. A drizzled mosaic whose COMMENT cards list its exposures: the headers
#    are read from MAST.
write_wcs_csv("uds-f770w_drz_sci.fits")

# 3. Rebuild a grizli-style table for a mosaic from public archive headers,
#    fetched in byte ranges from the MAST S3 bucket (source="s3", default) or
#    MAST (source="mast"), in parallel. Without out_csv it writes
#    <stem>_wcs.recon.csv next to the mosaic.
reconstruct_wcs("uds-f770w_drz_sci.fits", out_csv="uds-f770w_wcs.csv")

# 4. A JWST pipeline mosaic (_i2d) with a HDRTAB extension: the linear WCS
#    comes from the HDRTAB, the SIP terms from the archive where it serves
#    them. A frame the archive refuses borrows the SIP terms of the frame
#    nearest in time with the same detector, filter and subarray.
#    fetch_sip=False writes the linear WCS alone, with no network access.
reconstruct_wcs_from_hdrtab("field_i2d.fits", out_csv="field_wcs.csv")
```

Route 2 reads the headers with your MAST token if the environment variable
`MAST_TOKEN` is set, so it also works for proprietary data.

### Read it

```python
from regionmap import read_wcs_csv

exp = read_wcs_csv("uds-f770w_wcs.csv")
exp.keys            # [(file, ext), ...] in table order
exp.wcs[key]        # astropy WCS
exp.footprints[key] # shapely Polygon in degrees
exp.headers[key]    # the row as a FITS header
```

## Region maps

`RegionMap.from_footprints(footprints)` takes a mapping from exposure key to
footprint polygon (degrees). All footprint edges are noded once on the
`snap_tol` grid and polygonized into faces; each face gets the exposures whose
footprints contain a point inside it, and every distinct set of overlapping
exposures becomes a region, with its exposures in `frame_list`. The build time
grows about as n^2 with the number of footprints (5,436 Roman WFI detector
footprints in under 3 minutes). Then:

- **Geometry cleanup.** Footprints are buffered out and in by `buffer_tol`
  (seals gaps narrower than twice that) and snapped to a grid of `snap_tol`.
- **Slivers.** A region smaller than `area_factor * buffer_tol**2` merges into
  the touching region with which it shares the longest edge, smallest first,
  until no small region has a neighbor left. Dithers leave strips of a few
  arcsec next to each other, so one pass is not enough.
- **Position angle.** With `wcs` and `pa_tol > 0`, regions are keyed by their
  set of position-angle classes instead of the exact exposure set.
  `group_by_pa(pa_tol, headers)` merges regions with one position angle and
  the same relative exposure time per detector.
- **Overlay.** `overlay_with(other)` intersects two maps (or a map and a
  polygon) and records the parent keys as `key_1` and `key_2`.
- **Lookup.** `lookup_key(ra, dec)` returns the key of the region that
  contains the position, or of the nearest region (`nearest=False` returns
  `None` off the map). It uses an STR-tree and prepared geometries.
- **Files.** `to_file` writes the regions table with all its columns (GeoJSON
  by default, any geopandas driver); `from_geojson` reads it back. Tolerances
  and footprints are not stored.

### Subclasses

A subclass can store data per region. It names its key column with the class
attribute `key_column`, and passes its own constructor arguments to the maps
that `overlay_with` and `group_by_pa` derive by overriding `_derived_kwargs`:

```python
from dataclasses import dataclass
from typing import ClassVar
import numpy as np
from regionmap import RegionMap

@dataclass
class PSFMap(RegionMap):
    key_column: ClassVar[str] = "psf_key"
    psfs: np.ndarray | None = None   # one stamp per key
    pscale: float = 1.0

    def _derived_kwargs(self) -> dict:
        return {"pscale": self.pscale}
```

mophongo's `PSFRegionMap` is built this way.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests use synthetic frames and stub the archive, so they need no network.

## License

MIT. See `LICENSE`.
