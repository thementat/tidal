"""
GRIB2 writer for tidal u/v current fields using the low-level eccodes API.

Encoding choices
----------------
* Discipline 10 / Category 1 / Parameter 2 (UOGRD) and 3 (VOGRD) per GRIB2
  code table 4.2-10-1.
* Regular lat/lon grid (gridType = regular_ll).
* Latitude scan N→S (jScansPositively = 0), longitude scan W→E — the most
  common GRIB2 convention and what Expedition expects.
* 16-bit simple packing (grid_simple, bitsPerValue = 16).
* Land / undefined points use FILL_VALUE (9999.0) without a bitmap so that
  routing software can apply its own threshold filter.

eccodes sample templates
------------------------
codes_grib_new_from_samples() needs ECCODES_SAMPLES_PATH set.  setup_eccodes()
probes common Debian/Ubuntu install locations and sets the env var if missing.
The function is called once at app startup from main.py.
"""
from __future__ import annotations

import io
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import eccodes
import numpy as np

logger = logging.getLogger(__name__)

FILL_VALUE = 9999.0

# Preferred sample template names, tried in order
_SAMPLE_CANDIDATES = [
    "regular_ll_sfc_grib2",
    "regular_ll_pl_grib2",
    "GRIB2",
]

# GRIB2 ocean current parameter encoding (discipline 10, category 1)
_PARAM_UOGRD = 2   # u-component (eastward) of ocean current
_PARAM_VOGRD = 3   # v-component (northward) of ocean current


# ---------------------------------------------------------------------------
# One-time setup
# ---------------------------------------------------------------------------

def setup_eccodes() -> str:
    """
    Ensure ECCODES_SAMPLES_PATH is set so that codes_grib_new_from_samples()
    can find template files.  Returns the sample name that will be used.

    Probes common paths from the Debian libeccodes-dev package installation
    and from the Python eccodes wheel before giving up.
    """
    if not os.environ.get("ECCODES_SAMPLES_PATH"):
        search_paths = [
            "/usr/share/eccodes/samples",
            "/usr/local/share/eccodes/samples",
        ]
        # Also try the path relative to the eccodes Python package
        try:
            pkg_dir = Path(eccodes.__file__).parent
            search_paths += [
                str(pkg_dir / "samples"),
                str(pkg_dir.parent / "share" / "eccodes" / "samples"),
            ]
        except Exception:
            pass

        for p in search_paths:
            if Path(p).is_dir():
                os.environ["ECCODES_SAMPLES_PATH"] = p
                logger.info("Set ECCODES_SAMPLES_PATH = %s", p)
                break

    # Verify we can actually open a sample
    sample_name = _find_working_sample()
    logger.info("Using GRIB2 sample template: %s", sample_name)
    return sample_name


def _find_working_sample() -> str:
    """Return the first sample name that eccodes can open successfully."""
    for name in _SAMPLE_CANDIDATES:
        try:
            sid = eccodes.codes_grib_new_from_samples(name)
            eccodes.codes_release(sid)
            return name
        except Exception:
            continue
    raise RuntimeError(
        "No usable GRIB2 sample template found.  Tried: "
        f"{_SAMPLE_CANDIDATES}.  "
        "Set ECCODES_SAMPLES_PATH to the directory containing "
        "regular_ll_sfc_grib2.tmpl (typically /usr/share/eccodes/samples)."
    )


# ---------------------------------------------------------------------------
# GRIB2 message builder
# ---------------------------------------------------------------------------

def _new_message(
    sample_name: str,
    param_number: int,
    lats: np.ndarray,      # 1-D, ascending  (n_lats,)
    lons: np.ndarray,      # 1-D, ascending  (n_lons,)
    values_ns: np.ndarray, # 2-D (n_lats, n_lons), N→S row order, flattened below
    ref_time: datetime,
    step_hours: int,
) -> int:
    """
    Create and populate a single GRIB2 message.  Returns the eccodes handle
    (caller must call codes_release after writing).

    values_ns is expected in north-to-south, west-to-east order (the standard
    GRIB2 scanning convention).
    """
    sid = eccodes.codes_grib_new_from_samples(sample_name)

    # ---- Edition and oceanographic discipline ----
    eccodes.codes_set(sid, "edition",    2)
    eccodes.codes_set(sid, "discipline", 10)   # Oceanographic products

    # ---- Parameter identity ----
    eccodes.codes_set(sid, "parameterCategory", 1)            # Currents
    eccodes.codes_set(sid, "parameterNumber",   param_number) # 2=U, 3=V

    # ---- Grid geometry ----
    n_lons = len(lons)
    n_lats = len(lats)
    lat_n  = float(lats[-1])   # northernmost latitude (first row in N→S scan)
    lat_s  = float(lats[0])    # southernmost latitude
    lon_w  = float(lons[0])
    lon_e  = float(lons[-1])
    dlon   = float(lons[1] - lons[0])
    dlat   = float(lats[1] - lats[0])

    eccodes.codes_set(sid, "gridType", "regular_ll")
    eccodes.codes_set(sid, "Ni",  n_lons)
    eccodes.codes_set(sid, "Nj",  n_lats)
    eccodes.codes_set(sid, "latitudeOfFirstGridPointInDegrees",  lat_n)
    eccodes.codes_set(sid, "latitudeOfLastGridPointInDegrees",   lat_s)
    eccodes.codes_set(sid, "longitudeOfFirstGridPointInDegrees", lon_w)
    eccodes.codes_set(sid, "longitudeOfLastGridPointInDegrees",  lon_e)
    eccodes.codes_set(sid, "iDirectionIncrementInDegrees", dlon)
    eccodes.codes_set(sid, "jDirectionIncrementInDegrees", dlat)
    # jScansPositively=0 → N→S latitude ordering (standard GRIB2 convention)
    eccodes.codes_set(sid, "jScansPositively", 0)
    eccodes.codes_set(sid, "iScansNegatively", 0)

    # ---- Reference time ----
    ref_utc = ref_time.replace(tzinfo=timezone.utc) if ref_time.tzinfo is None else ref_time
    eccodes.codes_set(sid, "dataDate", int(ref_utc.strftime("%Y%m%d")))
    eccodes.codes_set(sid, "dataTime", int(ref_utc.strftime("%H%M")))
    eccodes.codes_set(sid, "indicatorOfUnitOfTimeRange", 1)  # hours

    # ---- Forecast step ----
    # stepRange is a string; for multi-day forecasts it remains a simple integer
    eccodes.codes_set(sid, "stepRange", str(step_hours))

    # ---- Vertical level: sea surface ----
    eccodes.codes_set(sid, "typeOfLevel", "meanSea")
    eccodes.codes_set(sid, "level",        0)

    # ---- Packing: 16-bit simple ----
    eccodes.codes_set(sid, "packingType", "grid_simple")
    eccodes.codes_set(sid, "bitsPerValue", 16)

    # ---- Data values ----
    # values_ns rows run N→S; flatten row-major to match W→E, N→S scan order
    flat = values_ns.ravel().astype(np.float64)
    eccodes.codes_set_values(sid, flat)

    return sid


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def write_tidal_grib2(
    u_vel: np.ndarray,          # (n_times, n_lats, n_lons)  m/s, lats ascending
    v_vel: np.ndarray,          # (n_times, n_lats, n_lons)  m/s
    lats:  np.ndarray,          # 1-D ascending (n_lats,)
    lons:  np.ndarray,          # 1-D ascending (n_lons,)
    times: list[datetime],      # UTC datetime per time step
    ref_time: datetime,         # reference time for step calculation
    sample_name: str,
) -> bytes:
    """
    Encode tidal u/v fields as GRIB2 and return the raw bytes.

    One u-message and one v-message are written per timestep, in chronological
    order.  The lat axis of the input arrays is south-to-north (ascending);
    this function flips rows to produce the north-to-south order GRIB2 expects.

    Returns
    -------
    bytes : raw GRIB2 file content, ready to stream or write to disk.
    """
    ref_utc = ref_time.replace(tzinfo=timezone.utc) if ref_time.tzinfo is None else ref_time

    # Pre-flip latitude axis: GRIB2 rows run N→S; our arrays are S→N
    # lats_desc and the flipped arrays are used for all messages
    lats_desc = lats[::-1]                    # descending (n_lats,)

    buf = io.BytesIO()

    for t_idx, t in enumerate(times):
        t_utc = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        step_hours = int(round((t_utc - ref_utc).total_seconds() / 3600.0))

        # Flip latitude axis: row 0 = northernmost
        u_ns = u_vel[t_idx, ::-1, :]   # (n_lats, n_lons)
        v_ns = v_vel[t_idx, ::-1, :]

        for param_num, values_ns in ((_PARAM_UOGRD, u_ns), (_PARAM_VOGRD, v_ns)):
            sid = _new_message(
                sample_name  = sample_name,
                param_number = param_num,
                lats         = lats_desc,
                lons         = lons,
                values_ns    = values_ns,
                ref_time     = ref_utc,
                step_hours   = step_hours,
            )
            try:
                eccodes.codes_write(sid, buf)
            finally:
                eccodes.codes_release(sid)

    logger.info(
        "GRIB2 encoded: %d timesteps × 2 parameters = %d messages, %.1f KB",
        len(times), len(times) * 2, buf.tell() / 1024.0,
    )
    return buf.getvalue()
