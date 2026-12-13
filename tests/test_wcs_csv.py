"""The per-exposure WCS table: read it, write it from frames, rebuild it from an archive or an i2d HDRTAB.

No network: archive fetches are replaced by stubs. The write_wcs_csv (F010),
reconstruct_wcs (F187) and HDRTAB tests moved here from mophongo
(tests/test_review_utils.py and tests/test_wcs_hdrtab.py at a4b8ac2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from regionmap import RegionMap, mosaic_footprint, read_wcs_csv, wcs_csv


# ---------------------------------------------------------------------------
# read_wcs_csv and RegionMap.from_wcs_csv
# ---------------------------------------------------------------------------
def _frames(tmp_path: Path, crval1: list[float]) -> str:
    """Stage-2-like frames, 0.1 deg on a side, along RA; return their glob."""
    for i, ra in enumerate(crval1):
        hdr = fits.Header()
        hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
        hdr["CRPIX1"], hdr["CRPIX2"] = 50.5, 50.5
        hdr["CRVAL1"], hdr["CRVAL2"] = ra, -5.0
        hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -1e-3, 0.0, 0.0, 1e-3
        hdr["XPOSURE"] = 100.0 * (i + 1)
        sci = fits.ImageHDU(np.zeros((100, 100), dtype=np.float32), header=hdr, name="SCI")
        fits.HDUList([fits.PrimaryHDU(), sci]).writeto(tmp_path / f"jw0123400100{i}_02101_00001_nrcalong_cal.fits")
    return str(tmp_path / "*_cal.fits")


def test_read_wcs_csv_gives_wcs_footprints_and_headers(tmp_path):
    out = tmp_path / "field_wcs.csv"
    wcs_csv.write_wcs_csv(_frames(tmp_path, [34.40, 34.45]), out_csv=str(out))
    exp = read_wcs_csv(out)
    assert len(exp.keys) == 2 and exp.keys[0][1] == 1  # (file, SCI extension)
    for key, ra in zip(exp.keys, [34.40, 34.45]):
        c = exp.footprints[key].centroid
        assert c.x == pytest.approx(ra, abs=1e-3) and c.y == pytest.approx(-5.0, abs=1e-3)
        assert exp.footprints[key].area == pytest.approx(0.1 * 0.1 * np.cos(np.deg2rad(5.0)), rel=0.02)
        assert exp.headers[key]["exptime"] in (100.0, 200.0)
        # empty cells (the SIP terms of a linear WCS) are left out of the header
        assert "a_order" not in exp.headers[key]
        assert exp.wcs[key].sip is None


def test_read_wcs_csv_missing_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_wcs_csv(tmp_path / "missing_wcs.csv")


def test_region_map_from_frames_through_the_table(tmp_path):
    """Frames -> write_wcs_csv -> RegionMap.from_wcs_csv: two overlapping frames give three regions, and the
    overlap lists both."""
    out = tmp_path / "field_wcs.csv"
    wcs_csv.write_wcs_csv(_frames(tmp_path, [34.40, 34.45]), out_csv=str(out))
    rmap = RegionMap.from_wcs_csv(out)
    assert rmap.name == "field_wcs" and len(rmap.regions) == 3
    exp = read_wcs_csv(out)
    key = rmap.lookup_key(34.425, -5.0, nearest=False)
    frames = rmap.regions.loc[rmap.regions["key"] == key, "frame_list"].iloc[0]
    assert set(frames) == set(exp.keys)


def test_from_wcs_csv_clips_to_the_mosaic(tmp_path):
    out = tmp_path / "field_wcs.csv"
    wcs_csv.write_wcs_csv(_frames(tmp_path, [34.40, 34.45]), out_csv=str(out))
    hdr = fits.Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRPIX1"], hdr["CRPIX2"] = 25.5, 25.5
    hdr["CRVAL1"], hdr["CRVAL2"] = 34.40, -5.0
    hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -1e-3, 0.0, 0.0, 1e-3
    fits.PrimaryHDU(np.zeros((50, 50), np.float32), header=hdr).writeto(tmp_path / "mosaic.fits")
    rmap = RegionMap.from_wcs_csv(out, mosaic=tmp_path / "mosaic.fits")
    assert "key_1" in rmap.regions
    # the regions keep the snap grid of the map (snap_tol, 0.5"), so the clipped edges move by up to one step
    mosaic = mosaic_footprint(tmp_path / "mosaic.fits")
    assert np.allclose(rmap.regions.total_bounds, mosaic.bounds, atol=rmap.snap_tol)
    assert rmap.regions.union_all().area == pytest.approx(mosaic.area, rel=0.01)


# ---------------------------------------------------------------------------
# F010: write_wcs_csv
# ---------------------------------------------------------------------------


def _write_frame(path: Path, crval1: float) -> None:
    """Write a small stage-2-like frame with a SCI extension carrying a WCS."""
    hdr = fits.Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRPIX1"], hdr["CRPIX2"] = 4.5, 4.5
    hdr["CRVAL1"], hdr["CRVAL2"] = crval1, -5.0
    hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -1e-5, 0.0, 0.0, 1e-5
    hdr["XPOSURE"] = 100.0
    sci = fits.ImageHDU(np.zeros((8, 8), dtype=np.float32), header=hdr, name="SCI")
    fits.HDUList([fits.PrimaryHDU(), sci]).writeto(path)


def test_write_wcs_csv_writes_one_row_per_frame(tmp_path: Path) -> None:
    """F010: write_wcs_csv reads every frame header instead of skipping the loop."""
    for i in range(3):
        _write_frame(tmp_path / f"jw0123400100{i}_02101_00001_mirimage_cal.fits", 34.4 + 0.001 * i)
    out_csv = tmp_path / "frames_wcs.csv"
    path, nrows = wcs_csv.write_wcs_csv(str(tmp_path / "*_cal.fits"), out_csv=str(out_csv))
    assert Path(path) == out_csv
    assert nrows == 3
    lines = out_csv.read_text().splitlines()
    assert len(lines) == 4
    header = lines[0].split(",")
    crval1 = [float(ln.split(",")[header.index("crval1")]) for ln in lines[1:]]
    np.testing.assert_allclose(crval1, [34.4, 34.401, 34.402])


def test_write_wcs_csv_raises_and_keeps_existing_csv_when_no_header_is_read(
    tmp_path: Path,
) -> None:
    """F010: if no frame can be read, raise instead of writing a header-only table."""
    for i in range(2):
        (tmp_path / f"bad{i}_cal.fits").write_text("not a fits file")
    out_csv = tmp_path / "frames_wcs.csv"
    out_csv.write_text("existing table\n")
    with pytest.raises(RuntimeError):
        wcs_csv.write_wcs_csv(str(tmp_path / "bad*_cal.fits"), out_csv=str(out_csv))
    assert out_csv.read_text() == "existing table\n"


# ---------------------------------------------------------------------------
# F187: reconstruct_wcs
# ---------------------------------------------------------------------------


def _mosaic_and_filelist(tmp_path: Path, n: int) -> tuple[Path, Path]:
    mosaic = tmp_path / "field-f770w_drz_sci.fits"
    fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32)).writeto(mosaic)
    filelist = tmp_path / "frames.txt"
    filelist.write_text(
        "\n".join(f"jw0123400100{i}_02101_00001_mirimage_rate.fits" for i in range(n)) + "\n"
    )
    return mosaic, filelist


def test_reconstruct_wcs_writes_no_table_when_every_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F187: no header-only _wcs.csv is left behind when no frame header can be fetched.

    DrizzlePSF.read_wcs_csv reconstructs only a missing table, so an empty one
    written by a node without network access would be reused by every later run.
    """
    mosaic, filelist = _mosaic_and_filelist(tmp_path, 3)

    def refuse(orig_name: str, source: str = "s3") -> dict:
        raise OSError("no network")

    monkeypatch.setattr(wcs_csv, "reconstruct_row", refuse)
    out_csv = tmp_path / "field-f770w_wcs.csv"
    with pytest.raises(RuntimeError, match="3"):
        wcs_csv.reconstruct_wcs(mosaic, out_csv=out_csv, filelist=filelist, workers=2)
    assert not out_csv.exists()


def test_reconstruct_wcs_partial_fetch_still_writes_fetched_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F187 control: a partial fetch keeps its current behavior (rows written, no raise)."""
    mosaic, filelist = _mosaic_and_filelist(tmp_path, 3)

    def some(orig_name: str, source: str = "s3") -> dict:
        if orig_name.startswith("jw01234001000"):
            raise OSError("refused")
        return {"file": orig_name, "ext": 1}

    monkeypatch.setattr(wcs_csv, "reconstruct_row", some)
    out_csv = tmp_path / "field-f770w_wcs.csv"
    df = wcs_csv.reconstruct_wcs(mosaic, out_csv=out_csv, filelist=filelist, workers=2)
    assert len(df) == 2
    assert out_csv.exists()



# ---------------------------------------------------------------------------
# _wcs.csv from the HDRTAB of a JWST-pipeline mosaic
# ---------------------------------------------------------------------------

PIX = 0.11 / 3600.0  # MIRI imager scale, deg
NAMES = [
    "jw01111001001_02101_00001_mirimage_cal.fits",
    "jw01111001001_02101_00002_mirimage_cal.fits",
    "jw02222001001_02101_00001_mirimage_cal.fits",  # refused by the archive
]
CRVAL = [(3.58, -30.40), (3.59, -30.39), (3.60, -30.38)]
MJD = [60000.2, 60000.4, 60900.0]


def _i2d(path: Path) -> Path:
    """A mosaic with an HDRTAB and nothing else that the reader needs."""
    n = len(NAMES)
    tab = Table({
        "FILENAME": NAMES,
        "DETECTOR": ["MIRIMAGE"] * n, "FILTER": ["F770W"] * n,
        "SUBARRAY": ["FULL"] * n,
        "EFFEXPTM": [500.0, 500.0, 6000.0], "XPOSURE": [500.0, 500.0, 6000.0],
        "TELAPSE": [500.0, 500.0, 6000.0],
        "EXPSTART": [m - 0.01 for m in MJD], "EXPMID": MJD,
        "EXPEND": [m + 0.01 for m in MJD],
        "DATE-BEG": ["2023-02-25T04:00:00"] * n,
        "DATE-END": ["2023-02-25T05:00:00"] * n,
        "WCSAXES": [2] * n, "RADESYS": ["ICRS"] * n,
        "CUNIT1": ["deg"] * n, "CUNIT2": ["deg"] * n,
        "CRPIX1": [693.5] * n, "CRPIX2": [512.5] * n,
        "CRVAL1": [c[0] for c in CRVAL], "CRVAL2": [c[1] for c in CRVAL],
        "CD1_1": [-PIX] * n, "CD1_2": [0.0] * n,
        "CD2_1": [0.0] * n, "CD2_2": [PIX] * n,
        "OBSGEO-X": [1.0e8] * n, "OBSGEO-Y": [2.0e8] * n, "OBSGEO-Z": [3.0e8] * n,
        "SUBSIZE1": [1032] * n, "SUBSIZE2": [1024] * n,
    })
    hdul = fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(np.zeros((4, 4), np.float32), name="SCI"),
        fits.table_to_hdu(tab),
    ])
    hdul[2].name = "HDRTAB"
    hdul.writeto(path)
    return path


def _archive(shift_first: float = 0.0):
    """Stub for ``_recon_many``: SIP for the first two frames, none for the third."""
    def fetch(names, workers, source="s3"):
        rows = []
        for i, name in enumerate(names[:2]):
            row = dict.fromkeys(wcs_csv.RECON_COLS)
            row.update(
                file=name, ext=1, exptime=500.0, naxis=2, naxis1=1032, naxis2=1024,
                crpix1=693.5, crpix2=512.5, crval1=CRVAL[i][0], crval2=CRVAL[i][1],
                cd1_1=-PIX, cd1_2=0.0, cd2_1=0.0, cd2_2=PIX,
                ctype1="RA---TAN-SIP", ctype2="DEC--TAN-SIP",
                a_order=2, b_order=2, a_2_0=1e-6 * (i + 1), b_0_2=2e-6 * (i + 1),
            )
            row["mjd-avg"] = MJD[i]
            rows.append(row)
        rows[0]["crval1"] += shift_first
        return rows, [(names[2], "HTTP Error 404: Not Found")]
    return fetch


def test_hdrtab_rows_are_linear(tmp_path):
    rows, groups = wcs_csv.hdrtab_wcs_rows(_i2d(tmp_path / "mosaic_i2d.fits"))
    assert [r["file"] for r in rows] == NAMES
    assert groups == [("MIRIMAGE", "F770W", "FULL")] * 3
    assert rows[2]["exptime"] == 6000.0 and rows[2]["mjd-avg"] == MJD[2]
    assert rows[0]["ctype1"] == "RA---TAN" and rows[0]["a_order"] is None
    assert (rows[1]["naxis1"], rows[1]["naxis2"]) == (1032, 1024)


def test_refused_frame_borrows_sip_from_nearest_in_time(tmp_path, monkeypatch):
    monkeypatch.setattr(wcs_csv, "_recon_many", _archive())
    out = tmp_path / "mosaic_wcs.csv"
    df = wcs_csv.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), out_csv=out
    )
    assert list(df.columns) == list(wcs_csv.RECON_COLS) and len(df) == 3
    refused = df.iloc[2]
    # its own pointing, the SIP of frame 2 (MJD 60000.4 is nearer than 60000.2)
    assert (refused["crval1"], refused["crval2"]) == CRVAL[2]
    assert refused["a_2_0"] == pytest.approx(2e-6)
    assert refused["ctype1"] == "RA---TAN-SIP"

    keys, wcs, footprints, _ = read_wcs_csv(out)
    assert len(keys) == 3 and wcs[keys[2]].sip is not None
    ra, dec = footprints[keys[2]].centroid.coords[0]
    assert abs(ra - CRVAL[2][0]) < 0.01 and abs(dec - CRVAL[2][1]) < 0.01


def test_hdrtab_linear_terms_win_over_a_moved_archive_header(tmp_path, monkeypatch):
    monkeypatch.setattr(wcs_csv, "_recon_many", _archive(shift_first=1e-4))
    df = wcs_csv.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), out_csv=tmp_path / "w.csv"
    )
    assert df.iloc[0]["crval1"] == CRVAL[0][0]
    assert df.iloc[0]["a_2_0"] == pytest.approx(1e-6)


def test_no_fetch_writes_linear_wcs(tmp_path):
    df = wcs_csv.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), fetch_sip=False
    )
    assert (tmp_path / "mosaic_wcs.csv").exists()
    assert df["a_order"].isna().all() and set(df["ctype1"]) == {"RA---TAN"}


@pytest.mark.parametrize("name, stem", [
    ("jw01111001001_02101_00001_mirimage_cal.fits", "jw01111001001_02101_00001_mirimage"),
    # base-36 activity id, SMILES intermediate name (UNCOVERed MIRI v0.2/v0.3, PID 6123 F2550W)
    ("jw06123005001_0210h_00002_mirimage_masked_sbkgsub_tweak_a3001_crf.fits", "jw06123005001_0210h_00002_mirimage"),
    ("jw02561001002_06101_00001_nrcalong_cal.fits", "jw02561001002_06101_00001_nrcalong"),
])
def test_canonical_stem_accepts_base36_activity(name, stem):
    assert wcs_csv.canonical_stem(name) == stem
