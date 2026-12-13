"""The per-exposure WCS table (``*_wcs.csv``): read it, and write it from reduced images.

One row per exposure (``file``, ``ext``, exposure time, the FITS WCS keywords
with SIP terms, observation dates), as grizli writes it next to a drizzled
mosaic. :func:`read_wcs_csv` turns the table into WCS objects and sky
footprints, the input of :meth:`regionmap.RegionMap.from_footprints`.

Three ways to write the table when it is missing:

- :func:`write_wcs_csv`: from local stage-2 files (a glob), or from the exposure
  names in a mosaic's COMMENT cards with the headers read from MAST.
- :func:`reconstruct_wcs`: the exposures listed by a mosaic (or a file list),
  headers fetched in byte ranges from the public MAST S3 bucket or MAST.
- :func:`reconstruct_wcs_from_hdrtab`: from the HDRTAB extension of a JWST
  pipeline mosaic (``_i2d``), with SIP terms fetched from the archive where it
  serves them.

The writers moved here unchanged from ``mophongo.utils`` (mophongo a4b8ac2).
"""

from __future__ import annotations

import csv
import glob
import io as _io
import logging
import os
import re
import time as _time
import urllib.request as _urlreq
from concurrent.futures import ThreadPoolExecutor as _TPE
from concurrent.futures import as_completed as _as_completed
from pathlib import Path
from typing import Any as _Any
from typing import NamedTuple

import numpy as np
import pandas as _pd
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from shapely.geometry import Polygon

log = logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------
class Exposures(NamedTuple):
    """The exposures of a ``*_wcs.csv`` table, keyed by ``(file, ext)`` in table order."""

    keys: list[tuple[str, int]]
    wcs: dict[tuple[str, int], WCS]
    footprints: dict[tuple[str, int], Polygon]
    headers: dict[tuple[str, int], fits.Header]


def read_wcs_csv(csv_file: str | os.PathLike) -> Exposures:
    """Read a per-exposure WCS table into WCS objects and sky footprints.

    Each row becomes a FITS header of its non-empty columns (empty cells, such
    as SIP terms a linear WCS lacks, are left out), a ``WCS`` built from it, and
    the footprint polygon of that WCS in degrees.

    Args:
        csv_file: Path of the table.

    Returns:
        The exposures, keyed by ``(file, ext)``.

    Raises:
        FileNotFoundError: If the table does not exist.
    """
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"CSV file {csv_file} not found")
    tab = Table.read(str(csv_file), format="csv")
    keys = []
    wcs_dict = {}
    footprints = {}
    headers = {}
    for row in tab:
        key = (row["file"], row["ext"])
        hdr = fits.Header()
        for col in tab.colnames:
            val = row[col]
            if val is np.ma.masked or getattr(val, "masked", False):
                continue  # an empty cell
            hdr[col] = val
        wcs = WCS(hdr, relax=True)
        keys.append(key)
        headers[key] = hdr
        wcs_dict[key] = wcs
        footprints[key] = Polygon(wcs.calc_footprint())
    return Exposures(keys, wcs_dict, footprints, headers)


def mosaic_footprint(mosaic: str | os.PathLike, ext: int | str = 0) -> Polygon:
    """The sky footprint of a mosaic, from the WCS of its header ``ext``, in degrees."""
    return Polygon(WCS(fits.getheader(mosaic, ext)).calc_footprint())


# ---------------------------------------------------------------------------
# Writing the table (moved from mophongo.utils)
# ---------------------------------------------------------------------------
# --- CSV schema (note: no 'xposure' column; we map header XPOSURE/EXPTIME/EFFEXPTM -> exptime) ---
FIELDS = [
    "file",
    "ext",
    "exptime",
    "wcsaxes",
    "crpix1",
    "crpix2",
    "cd1_1",
    "cd1_2",
    "cd2_1",
    "cd2_2",
    "cdelt1",
    "cdelt2",
    "cunit1",
    "cunit2",
    "ctype1",
    "ctype2",
    "crval1",
    "crval2",
    "lonpole",
    "latpole",
    "wcsname",
    "mjdref",
    "date-beg",
    "mjd-beg",
    "date-avg",
    "mjd-avg",
    "date-end",
    "mjd-end",
    "telapse",
    "obsgeo-x",
    "obsgeo-y",
    "obsgeo-z",
    "radesys",
    "velosys",
    "a_order",
    "a_0_2",
    "a_0_3",
    "a_0_4",
    "a_0_5",
    "a_1_1",
    "a_1_2",
    "a_1_3",
    "a_1_4",
    "a_2_0",
    "a_2_1",
    "a_2_2",
    "a_2_3",
    "a_3_0",
    "a_3_1",
    "a_3_2",
    "a_4_0",
    "a_4_1",
    "a_5_0",
    "b_order",
    "b_0_2",
    "b_0_3",
    "b_0_4",
    "b_0_5",
    "b_1_1",
    "b_1_2",
    "b_1_3",
    "b_1_4",
    "b_2_0",
    "b_2_1",
    "b_2_2",
    "b_2_3",
    "b_3_0",
    "b_3_1",
    "b_3_2",
    "b_4_0",
    "b_4_1",
    "b_5_0",
    "naxis",
    "naxis1",
    "naxis2",
    "sipcrpx1",
    "sipcrpx2",
]

SIP_A_KEYS = ["A_ORDER"] + [
    f"A_{i}_{j}"
    for (i, j) in [
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 0),
        (4, 1),
        (5, 0),
    ]
]
SIP_B_KEYS = ["B_ORDER"] + [
    f"B_{i}_{j}"
    for (i, j) in [
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 0),
        (4, 1),
        (5, 0),
    ]
]

MAST_TOKEN = os.environ.get("MAST_TOKEN")  # optional for proprietary
FSSPEC_HEADERS = {"Authorization": f"token {MAST_TOKEN}"} if MAST_TOKEN else {}


def mast_url_for_filename(filename: str) -> str:
    return f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{filename}"


# dataset prefix + detector
JW_DATASET_RE = re.compile(r"(jw\d{11}_[0-9]{5}_[0-9]{5})_([a-z0-9]+)", re.IGNORECASE | re.DOTALL)


def extract_dataset_from_comments(hdr: fits.Header):
    """Robustly gather COMMENT text (cards can be split/continued)."""
    comments = []
    for card in hdr.cards:
        if card.keyword == "COMMENT" and card.value is not None:
            comments.append(str(card.value))
    blob = " ".join(comments)  # join; breaks across cards are common
    pairs = JW_DATASET_RE.findall(blob)
    out, seen = [], set()
    for ds, det in pairs:
        key = (ds.lower(), det.lower())
        if key not in seen:
            seen.add(key)
            out.append(ds + "_" + det + "_rate.fits")
    return out


def cd_from_header(h):
    if all(k in h for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")):
        return h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"]
    if all(k in h for k in ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2")):
        return (
            h["CDELT1"] * h["PC1_1"],
            h["CDELT1"] * h["PC1_2"],
            h["CDELT2"] * h["PC2_1"],
            h["CDELT2"] * h["PC2_2"],
        )
    return (None, None, None, None)


def mjdref_from_header(h):
    if "MJDREF" in h:
        return h["MJDREF"]
    a, b = h.get("MJDREFI", 0.0), h.get("MJDREFF", 0.0)
    try:
        return float(a) + float(b)
    except Exception:
        return None


def pick_exptime(h):
    # Map header exposure keywords into single CSV 'exptime'
    for k in ("XPOSURE", "EXPTIME", "EFFEXPTM"):
        if k in h:
            return h[k]
    return None


def open_remote_sci_header(url: str):
    """Open remote FITS; return (header, ext_index). Try 'SCI' else [1]."""
    with fits.open(
        url, use_fsspec=True, fsspec_kwargs={"headers": FSSPEC_HEADERS} if FSSPEC_HEADERS else {}
    ) as hdul:
        try:
            hdr = hdul["SCI"].header
            return hdr, hdul.index_of("SCI")
        except Exception:
            hdr = hdul[1].header
            return hdr, 1


def row_from_header(filename: str, ext: int, h: fits.Header):
    cd11, cd12, cd21, cd22 = cd_from_header(h)
    g = lambda k: h.get(k)
    row = {
        "file": filename,
        "ext": ext,
        "exptime": pick_exptime(h),
        "wcsaxes": g("WCSAXES"),
        "crpix1": g("CRPIX1"),
        "crpix2": g("CRPIX2"),
        "cd1_1": cd11,
        "cd1_2": cd12,
        "cd2_1": cd21,
        "cd2_2": cd22,
        "cdelt1": g("CDELT1"),
        "cdelt2": g("CDELT2"),
        "cunit1": g("CUNIT1"),
        "cunit2": g("CUNIT2"),
        "ctype1": g("CTYPE1"),
        "ctype2": g("CTYPE2"),
        "crval1": g("CRVAL1"),
        "crval2": g("CRVAL2"),
        "lonpole": g("LONPOLE"),
        "latpole": g("LATPOLE"),
        "wcsname": g("WCSNAME"),
        "mjdref": mjdref_from_header(h),
        "date-beg": g("DATE-BEG"),
        "mjd-beg": g("MJD-BEG"),
        "date-avg": g("DATE-AVG"),
        "mjd-avg": g("MJD-AVG"),
        "date-end": g("DATE-END"),
        "mjd-end": g("MJD-END"),
        "telapse": g("TELAPSE"),
        "obsgeo-x": g("OBSGEO-X"),
        "obsgeo-y": g("OBSGEO-Y"),
        "obsgeo-z": g("OBSGEO-Z"),
        "radesys": g("RADESYS"),
        "velosys": g("VELOSYS"),
        "naxis": g("NAXIS"),
        "naxis1": g("NAXIS1"),
        "naxis2": g("NAXIS2"),
        "sipcrpx1": g("SIPCRPX1"),
        "sipcrpx2": g("SIPCRPX2"),
    }
    for k in SIP_A_KEYS:
        row[k.lower()] = g(k)
    for k in SIP_B_KEYS:
        row[k.lower()] = g(k)
    for f in FIELDS:
        row.setdefault(f, None)
    return row


def output_csv_path(mosaic_path: Path) -> Path:
    base = mosaic_path.stem
    for suf in ("_drz_wht", "_drz_sci", "_i2d", "_wht", "_sci"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    return mosaic_path.with_name(f"{base}_wcs.csv")


# write_wcs_csv_from_mosaic('uds-sbkgsub-v2.0-80mas-f770w_drz_wht.fits')
# write_wcs_csv_from_mosaic('data/*/F770W/stage2/*cal.fits', out_csv='uds-v2.0_f770_wcs.csv')
def write_wcs_csv(mosaic_or_glob: Path | str, out_csv: str | None = None):
    if any(ch in str(mosaic_or_glob) for ch in "*?["):
        files = sorted(glob.glob(str(mosaic_or_glob)))
        if not files:
            raise RuntimeError(f"Glob matched zero files: {mosaic_or_glob}")  # minimal guard
        files = [(Path(f).name, f) for f in files]
        base_for_csv = Path(files[0][1])  # <-- needed for output name
    else:
        hdr0 = fits.getheader(mosaic_or_glob, ext=0)  # PRIMARY only
        files = extract_dataset_from_comments(hdr0)
        if not files:
            raise RuntimeError("No JWST dataset references found in PRIMARY COMMENT cards.")
        files = [(f, mast_url_for_filename(f)) for f in files]
        base_for_csv = Path(mosaic_or_glob)

    rows = []
    for file_name, path_or_url in files:
        try:
            hdr, ext = open_remote_sci_header(path_or_url)  # SCI else [1]
        except Exception as e:
            log.warning(f"could not open rate header for {path_or_url}: {e}")
            continue
        rows.append(row_from_header(file_name, ext, hdr))

    if not rows:
        raise RuntimeError(f"No frame header could be read for {mosaic_or_glob}; no CSV written.")
    out_csv_path = Path(out_csv) if out_csv else output_csv_path(base_for_csv)
    with out_csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    log.info(f"Wrote {len(rows)} rows -> {out_csv_path}")
    return out_csv_path, len(rows)


# Online: parse mosaic → fetch headers from MAST
# write_wcs_csv_from_mosaic("uds-sbkgsub-v2.0-80mas-f770w_drz_wht.fits")

# Offline: glob local CAL/RATE files; override output name
# write_wcs_csv_from_mosaic("data/*/F770W/stage2/*cal.fits", out_csv="uds-v2.0_f770_wcs.csv")


# ===========================================================================
# Grizli _wcs.csv reconstruction from public MAST _cal.fits headers
# ===========================================================================
# Used by :class:`mophongo.psf.DrizzlePSF` (via ``read_wcs_csv``) when the
# companion ``<stem>_wcs.csv`` is missing. Reads only the FITS primary
# header byte range from S3/MAST per frame; no full-file downloads.



# jw<program 5><observation 3><visit 3>_<visit group 2><parallel sequence 1><activity 2>_<exposure 5>_<detector>.
# The activity is base 36 (``0210h`` = group 02, sequence 1, activity 0h), so it may hold a letter.
_RECON_STEM_RE = re.compile(r"(jw\d{11}_\d{3}[0-9a-z]{2}_\d{5}_[a-z]+\d*)")
_RECON_MOSAIC_SUFFIX_RE = re.compile(r"_dr[cz]_sci(_extrabkg)?\.fits$")

RECON_COLS: tuple[str, ...] = (
    "file,ext,exptime,wcsaxes,crpix1,crpix2,cd1_1,cd1_2,cd2_1,cd2_2,"
    "cdelt1,cdelt2,cunit1,cunit2,ctype1,ctype2,crval1,crval2,lonpole,latpole,"
    "wcsname,mjdref,date-beg,mjd-beg,date-avg,mjd-avg,date-end,mjd-end,"
    "xposure,telapse,obsgeo-x,obsgeo-y,obsgeo-z,radesys,velosys,"
    "a_order,a_0_2,a_0_3,a_0_4,a_0_5,a_1_1,a_1_2,a_1_3,a_1_4,"
    "a_2_0,a_2_1,a_2_2,a_2_3,a_3_0,a_3_1,a_3_2,a_4_0,a_4_1,a_5_0,"
    "b_order,b_0_2,b_0_3,b_0_4,b_0_5,b_1_1,b_1_2,b_1_3,b_1_4,"
    "b_2_0,b_2_1,b_2_2,b_2_3,b_3_0,b_3_1,b_3_2,b_4_0,b_4_1,b_5_0,"
    "naxis,naxis1,naxis2,sipcrpx1,sipcrpx2"
).split(",")

_RECON_PRIMARY_ALIASES = {
    "exptime": "EFFEXPTM",
    "mjd-beg": "EXPSTART",
    "mjd-avg": "EXPMID",
    "mjd-end": "EXPEND",
}

# NIRCam grizli convention: subtract one frame from start/mid (reset frame).
# MIRI files use a different readout convention; do NOT shift.
_NIRCAM_DETECTORS = {
    f"nrc{ab}{n}" for ab in "ab" for n in ["1", "2", "3", "4", "long"]
}


def canonical_stem(file_name: str) -> str:
    """Return canonical MAST stem (without ``_cal.fits``/``_rate.fits``).

    Grizli stores intermediate names such as
    ``jw{...}_mirimage_masked_sbkgsub_tweak_cal.fits``; this maps to
    ``jw{...}_mirimage`` so it can be turned into a MAST URL.
    """
    m = _RECON_STEM_RE.search(file_name)
    if not m:
        raise ValueError(f"cannot parse canonical stem from {file_name!r}")
    return m.group(1)


def recon_detector(file_name: str) -> str:
    """Return detector token (e.g. ``nrca5``, ``mirimage``)."""
    return canonical_stem(file_name).rsplit("_", 1)[-1]


def s3_url(file_name: str) -> str:
    """Public MAST S3 cal-file URL for any grizli intermediate name."""
    stem = canonical_stem(file_name)
    full = stem.split("_", 1)[0]
    prog = full[:7]
    return (
        f"https://stpubdata.s3.amazonaws.com/jwst/public/{prog}/{full}/"
        f"{stem}_cal.fits"
    )


def mast_url(file_name: str) -> str:
    """Public MAST download URL for any grizli intermediate name."""
    stem = canonical_stem(file_name)
    return (
        "https://mast.stsci.edu/api/v0.1/Download/file"
        f"?uri=mast:JWST/product/{stem}_cal.fits"
    )


def _recon_list_flt(mosaic: Path) -> list[str]:
    h = fits.getheader(str(mosaic))
    return [h[k] for k in h if k.startswith("FLT") and k[3:].isdigit()]


def _recon_list_from_csv(csv_path: Path) -> list[str]:
    return _pd.read_csv(csv_path, usecols=["file"])["file"].tolist()


def _recon_list_from_comments(mosaic: Path) -> list[str]:
    """Parse 'Files used to create mosaic:' COMMENT block (MIRI mosaics).

    Filenames wrap across two COMMENT cards with no separator; cards are
    concatenated and split on ``.fits`` to recover each path.
    """
    h = fits.getheader(str(mosaic))
    if "COMMENT" not in h:
        return []
    lines = [str(c) for c in h["COMMENT"]]
    start = None
    for i, ln in enumerate(lines):
        if "Files used to create mosaic" in ln:
            start = i + 1
            break
    if start is None:
        return []
    joined = "".join(lines[start:])
    parts = joined.split(".fits")
    out: list[str] = []
    for chunk in parts[:-1]:
        path = chunk.strip().split()[-1] + ".fits"
        out.append(Path(path).name)
    return out


def _recon_list_inputs(
    mosaic: Path,
    companion_csv: Path | None,
    filelist: Path | None,
) -> list[str]:
    if filelist is not None:
        return [
            ln.strip() for ln in filelist.read_text().splitlines() if ln.strip()
        ]
    flt = _recon_list_flt(mosaic)
    if flt:
        logger.info(
            "using FLT* keys from mosaic header (%d entries)", len(flt)
        )
        return flt
    com = _recon_list_from_comments(mosaic)
    if com:
        logger.info(
            "using 'Files used' COMMENT block (%d entries)", len(com)
        )
        return com
    if companion_csv and companion_csv.exists():
        names = _recon_list_from_csv(companion_csv)
        logger.info(
            "mosaic has no FLT* keys; using `file` column of %s (%d entries)",
            companion_csv.name, len(names),
        )
        return names
    raise RuntimeError(
        f"no FLT* keys or 'Files used' COMMENT block in {mosaic.name} "
        f"and no companion csv {companion_csv}; pass filelist= explicitly"
    )


def _recon_header_to_row(
    orig_name: str, pri: fits.Header, sci: fits.Header
) -> dict[str, _Any]:
    row: dict[str, _Any] = dict.fromkeys(RECON_COLS)
    row["file"] = orig_name
    row["ext"] = 1
    wcs = WCS(sci)
    for key in RECON_COLS:
        if key in ("file", "ext", "sipcrpx1", "sipcrpx2"):
            continue
        k = key.upper()
        v = sci.get(k)
        if v is None:
            v = pri.get(k)
        if v is not None:
            row[key] = v
    for csv_key, pri_key in _RECON_PRIMARY_ALIASES.items():
        v = pri.get(pri_key)
        if v is not None:
            row[csv_key] = v
    if all(row.get(k) is None for k in ("cd1_1", "cd1_2", "cd2_1", "cd2_2")):
        cd = wcs.pixel_scale_matrix
        row["cd1_1"] = cd[0, 0]
        row["cd1_2"] = cd[0, 1]
        row["cd2_1"] = cd[1, 0]
        row["cd2_2"] = cd[1, 1]
    if recon_detector(orig_name) in _NIRCAM_DETECTORS:
        tframe = pri.get("TFRAME")
        if tframe is not None:
            dt = tframe / 86400.0
            if row.get("mjd-beg") is not None:
                row["mjd-beg"] = row["mjd-beg"] - dt
            if row.get("mjd-avg") is not None:
                row["mjd-avg"] = row["mjd-avg"] - dt / 2.0
    row["sipcrpx1"] = sci.get("CRPIX1")
    row["sipcrpx2"] = sci.get("CRPIX2")
    return row


def _recon_range(
    orig_name: str, url: str, header_bytes: int = 300_000,
) -> dict[str, _Any]:
    req = _urlreq.Request(
        url, headers={"Range": f"bytes=0-{header_bytes - 1}"}
    )
    with _urlreq.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    with fits.open(
        _io.BytesIO(payload), lazy_load_hdus=True, ignore_missing_end=True
    ) as hdul:
        return _recon_header_to_row(orig_name, hdul[0].header, hdul["SCI"].header)


def reconstruct_row(orig_name: str, source: str = "s3") -> dict[str, _Any]:
    """Reconstruct one CSV row from public ``_cal.fits`` header range.

    Parameters
    ----------
    orig_name
        Grizli intermediate filename (canonicalized internally).
    source
        ``"s3"`` (anonymous, fast) or ``"mast"`` (CDN URL).
    """
    url = s3_url(orig_name) if source == "s3" else mast_url(orig_name)
    return _recon_range(orig_name, url)


def _recon_many(
    names: list[str], workers: int, source: str = "s3",
) -> tuple[list[dict[str, _Any]], list[tuple[str, str]]]:
    rows: dict[str, dict[str, _Any]] = {}
    fails: list[tuple[str, str]] = []
    with _TPE(max_workers=workers) as ex:
        fut_map = {ex.submit(reconstruct_row, n, source): n for n in names}
        done = 0
        total = len(names)
        for fut in _as_completed(fut_map):
            n = fut_map[fut]
            done += 1
            try:
                rows[n] = fut.result()
            except Exception as e:
                fails.append((n, str(e)))
                logger.error("fail %s: %s", n, e)
            if done % 25 == 0 or done == total:
                logger.info("fetched %d/%d", done, total)
    return [rows[n] for n in names if n in rows], fails


def reconstruct_wcs_default_paths(mosaic: Path) -> tuple[Path, Path]:
    """Return ``(<stem>_wcs.recon.csv, <stem>_wcs.csv)`` next to *mosaic*."""
    stem = _RECON_MOSAIC_SUFFIX_RE.sub("", mosaic.name)
    base = mosaic.parent
    return base / f"{stem}_wcs.recon.csv", base / f"{stem}_wcs.csv"


def reconstruct_wcs(
    mosaic: str | Path,
    *,
    out_csv: str | Path | None = None,
    source: str = "s3",
    workers: int = 32,
    filelist: str | Path | None = None,
    limit: int = 0,
    companion_csv: str | Path | None = None,
) -> _pd.DataFrame:
    """Reconstruct grizli ``_wcs.csv`` for *mosaic* and write it to disk.

    Parameters
    ----------
    mosaic
        Drizzled mosaic FITS path.
    out_csv
        Output CSV path. Default ``<stem>_wcs.recon.csv`` next to *mosaic*.
    source
        Header range source: ``"s3"`` (default) or ``"mast"``.
    workers
        Parallel header fetches.
    filelist
        Optional text file with one input filename per line.
    limit
        If >0, reconstruct only the first *limit* inputs (debugging).
    companion_csv
        Fallback file-list source if mosaic has no FLT*/COMMENT block.

    Returns
    -------
    pandas.DataFrame
        Reconstructed CSV contents (also written to *out_csv*).
    """
    mosaic = Path(mosaic)
    if not mosaic.exists():
        raise FileNotFoundError(f"mosaic not found: {mosaic}")

    default_out, default_actual = reconstruct_wcs_default_paths(mosaic)
    out_csv = Path(out_csv) if out_csv else default_out
    if companion_csv is not None:
        fallback: Path | None = Path(companion_csv)
    elif default_actual.exists():
        fallback = default_actual
    else:
        fallback = None

    names = _recon_list_inputs(
        mosaic, fallback, Path(filelist) if filelist else None
    )
    if limit and limit > 0:
        names = names[:limit]
        logger.info("limited to first %d", len(names))

    t0 = _time.time()
    rows, fails = _recon_many(names, workers=workers, source=source)
    logger.info(
        "done in %.1f s  (rows=%d  fails=%d)",
        _time.time() - t0, len(rows), len(fails),
    )
    # A header-only table would be reused by every later run (read_wcs_csv
    # reconstructs only a missing file), so write nothing when no fetch worked.
    if fails and not rows:
        raise RuntimeError(
            f"header fetch failed for all {len(fails)} frames of {mosaic.name} "
            f"(first: {fails[0][0]}: {fails[0][1]}); no CSV written to {out_csv}"
        )

    df = _pd.DataFrame(rows, columns=list(RECON_COLS))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info(
        "wrote %s  (%d rows, %d cols)", out_csv, len(df), len(df.columns)
    )
    return df


# ===========================================================================
# _wcs.csv from the HDRTAB of a JWST-pipeline resampled mosaic (i2d)
# ===========================================================================
# A mosaic made by the STScI pipeline's resample step carries an HDRTAB
# extension with one row of header keywords per input exposure. That is the
# mosaic's own record of what went into it, and unlike a grizli mosaic it
# needs no FLT* keys or companion csv to list the frames. What it lacks is the
# SIP distortion: the blend table keeps CRPIX/CRVAL/CD and drops A_*/B_*.

#: csv column -> HDRTAB column, for the terms the HDRTAB does carry. The time
#: and exposure aliases follow ``_RECON_PRIMARY_ALIASES`` so both routes fill
#: a row the same way.
_HDRTAB_COLS: dict[str, str] = {
    "exptime": "EFFEXPTM", "wcsaxes": "WCSAXES",
    "crpix1": "CRPIX1", "crpix2": "CRPIX2",
    "cd1_1": "CD1_1", "cd1_2": "CD1_2", "cd2_1": "CD2_1", "cd2_2": "CD2_2",
    "cunit1": "CUNIT1", "cunit2": "CUNIT2",
    "crval1": "CRVAL1", "crval2": "CRVAL2",
    "date-beg": "DATE-BEG", "mjd-beg": "EXPSTART", "mjd-avg": "EXPMID",
    "date-end": "DATE-END", "mjd-end": "EXPEND",
    "xposure": "XPOSURE", "telapse": "TELAPSE",
    "obsgeo-x": "OBSGEO-X", "obsgeo-y": "OBSGEO-Y", "obsgeo-z": "OBSGEO-Z",
    "radesys": "RADESYS", "naxis1": "SUBSIZE1", "naxis2": "SUBSIZE2",
    "sipcrpx1": "CRPIX1", "sipcrpx2": "CRPIX2",
}
_SIP_COLS: tuple[str, ...] = tuple(
    c for c in RECON_COLS if c.startswith(("a_", "b_"))
)
#: Terms compared between the HDRTAB and an archive header of the same frame.
_LINEAR_COLS = ("crpix1", "crpix2", "crval1", "crval2",
                "cd1_1", "cd1_2", "cd2_1", "cd2_2")


def hdrtab_wcs_rows(mosaic: str | Path) -> tuple[list[dict[str, _Any]], list[tuple]]:
    """Linear-WCS csv rows from the HDRTAB of a JWST-pipeline mosaic.

    Args:
        mosaic: Resampled mosaic (``_i2d``-style FITS) with an ``HDRTAB``
            extension.

    Returns:
        ``(rows, groups)``. ``rows`` holds one dict per input exposure in the
        ``RECON_COLS`` layout, with a plain ``TAN`` projection and no SIP
        terms. ``groups`` holds, per row, the ``(detector, filter, subarray)``
        the frame was taken with: frames that share it share a distortion
        solution.
    """
    tab = Table.read(str(mosaic), hdu="HDRTAB")
    missing = [c for c in set(_HDRTAB_COLS.values()) | {"FILENAME"}
               if c not in tab.colnames]
    if missing:
        raise KeyError(f"HDRTAB of {Path(mosaic).name} lacks {sorted(missing)}")

    def clean(value: _Any) -> _Any:
        if isinstance(value, (bytes, str)):
            return (value.decode() if isinstance(value, bytes) else value).strip()
        return value.item() if hasattr(value, "item") else value

    rows: list[dict[str, _Any]] = []
    groups: list[tuple] = []
    for rec in tab:
        row: dict[str, _Any] = dict.fromkeys(RECON_COLS)
        row["file"] = clean(rec["FILENAME"])
        row["ext"] = 1
        row["naxis"] = 2
        for key, col in _HDRTAB_COLS.items():
            row[key] = clean(rec[col])
        row["ctype1"], row["ctype2"] = "RA---TAN", "DEC--TAN"
        rows.append(row)
        groups.append(tuple(
            clean(rec[c]) if c in tab.colnames else None
            for c in ("DETECTOR", "FILTER", "SUBARRAY")
        ))
    return rows, groups


def _linear_terms_differ(a: dict[str, _Any], b: dict[str, _Any]) -> bool:
    """Whether two rows of one frame disagree on pointing, scale or roll.

    Tolerances are 1 mas on the reference point and 1e-5 of the pixel scale on
    the CD matrix: far below anything a drizzled PSF can see, far above the
    rounding between two serializations of the same header.
    """
    for key in _LINEAR_COLS:
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            return True
        tol = 1e-3 if key.startswith("crpix") else 3e-7 if key.startswith("crval") else 3e-10
        if abs(float(va) - float(vb)) > tol:
            return True
    return False


def reconstruct_wcs_from_hdrtab(
    mosaic: str | Path,
    *,
    out_csv: str | Path | None = None,
    source: str = "s3",
    workers: int = 32,
    fetch_sip: bool = True,
) -> _pd.DataFrame:
    """Write a grizli-style ``_wcs.csv`` for a JWST-pipeline mosaic.

    The frame list and each frame's reference point, CD matrix, exposure time
    and dates come from the mosaic's ``HDRTAB``. The SIP distortion terms,
    which the HDRTAB does not keep, come from the public archive header of the
    same exposure (:func:`reconstruct_row`). A frame the archive will not
    serve, typically one still in its exclusive-access period, borrows the SIP
    terms of the frame nearest in time that shares its detector, filter and
    subarray: SIP is defined in detector pixels about ``CRPIX``, so it follows
    the distortion reference file and not the pointing.

    Where the archive header and the HDRTAB disagree on the linear terms the
    HDRTAB wins, since it describes the frames as they were drizzled.

    Args:
        mosaic: Resampled mosaic with an ``HDRTAB`` extension.
        out_csv: Output path. Default ``<stem>_wcs.csv`` next to *mosaic*.
        source: Archive for the SIP terms, ``"s3"`` or ``"mast"``.
        workers: Parallel header fetches.
        fetch_sip: When False, write the linear WCS alone and touch no network.

    Returns:
        The csv contents, one row per exposure, in ``RECON_COLS`` order.
    """
    mosaic = Path(mosaic)
    rows, groups = hdrtab_wcs_rows(mosaic)
    names = [r["file"] for r in rows]
    fetched: dict[str, dict[str, _Any]] = {}
    if fetch_sip:
        got, _ = _recon_many(names, workers=workers, source=source)
        fetched = {r["file"]: r for r in got}

    own = borrowed = linear_only = relinearized = 0
    out: list[dict[str, _Any]] = []
    for row, group in zip(rows, groups):
        archive = fetched.get(row["file"])
        if archive is not None:
            own += 1
            if _linear_terms_differ(archive, row):
                relinearized += 1
                archive = {**archive, **{k: row[k] for k in _LINEAR_COLS}}
            out.append(archive)
            continue
        donors = [
            (abs(float(fetched[n]["mjd-avg"]) - float(row["mjd-avg"])), n)
            for n, g in zip(names, groups) if n in fetched and g == group
        ]
        if not donors:
            linear_only += 1
            out.append(row)
            continue
        donor = fetched[min(donors)[1]]
        borrowed += 1
        out.append({**row, **{k: donor[k] for k in _SIP_COLS},
                    "ctype1": donor["ctype1"], "ctype2": donor["ctype2"]})

    logger.info(
        "%s: %d frame(s); SIP from the archive for %d, borrowed for %d, "
        "none for %d", mosaic.name, len(out), own, borrowed, linear_only,
    )
    if relinearized:
        logger.warning(
            "%d frame(s): archive header and HDRTAB disagree on the linear "
            "WCS; kept the HDRTAB terms", relinearized,
        )
    if linear_only:
        logger.warning(
            "%d frame(s) have no SIP terms: drizzled PSFs there ignore the "
            "detector distortion", linear_only,
        )

    out_csv = Path(out_csv) if out_csv else output_csv_path(mosaic)
    df = _pd.DataFrame(out, columns=list(RECON_COLS))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("wrote %s  (%d rows)", out_csv, len(df))
    return df


