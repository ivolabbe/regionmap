# Changelog

## Unreleased

- README: figures of a synthetic two-visit mosaic (footprints, every distinct exposure set, the map
  after the sliver merge, region areas), made by `docs/make_figures.py`.

## 0.1.0 (2026-12-14)

First release, extracted from mophongo (commit a4b8ac2):

- `RegionMap`: the geometry of `mophongo.psf_map.PSFRegionMap` (regions from
  footprints, sliver merging, position-angle grouping, overlay, lookup, file
  I/O, plotting). The key column is named by the class attribute `key_column`
  (`"key"`); subclasses pass constructor arguments to derived maps through
  `_derived_kwargs`.
- `read_wcs_csv` returns an `Exposures` named tuple (keys, WCS, footprints,
  headers); `RegionMap.from_wcs_csv` builds a map from a table, optionally
  clipped to a mosaic footprint (`mosaic_footprint`).
- `regionmap.wcs_csv`: the table writers `write_wcs_csv`, `reconstruct_wcs`
  and `reconstruct_wcs_from_hdrtab`, moved unchanged from `mophongo.utils`.
