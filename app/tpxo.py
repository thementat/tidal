"""
TPXO9 tidal current synthesis via pyTMD v3.

Key design notes
----------------
* pyTMD v3 uses lowercase keyword names (directory, model, type, standard).
  The v2 API used DIRECTORY, MODEL, TYPE, etc. — do not mix them.
* The model name for the netCDF ATLAS format is 'TPXO9-atlas-v5' (no '-nc'
  suffix in the pyTMD model registry).
* compute.tide_currents() accepts TYPE='drift', where x, y, delta_time must
  all be the same length.  For a spatial grid × time series we tile the
  spatial coordinates: for timestep k, indices [k*N_pts : (k+1)*N_pts] carry
  all spatial points at time k.
* pyTMD ATLAS/OTIS models store barotropic transport (m²/s).  We divide by
  TPXO9 model depth to obtain depth-averaged velocity (m/s).
* Land points (depth < MIN_DEPTH_M or NaN from pyTMD) are written as
  FILL_VALUE (9999.0) in both the returned arrays and the GRIB2 output.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pyTMD
import pyTMD.compute
from scipy.interpolate import RegularGridInterpolator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (override via environment variables if needed)
# ---------------------------------------------------------------------------
TPXO9_DIR   = Path(os.environ.get("TPXO9_DIR", "/data/tpxo9"))
MODEL_NAME  = "TPXO9-atlas-v5"
FILL_VALUE  = 9999.0
MIN_DEPTH_M = 1.0   # metres; shallower points treated as land

# Default constituent set for TPXO9-atlas-v5
_ALL_CONSTITUENTS = [
    "m2", "s2", "n2", "k2", "k1", "o1", "p1", "q1",
    "mm", "mf", "m4", "mn4", "ms4", "2n2", "s1",
]

# J2000.0 epoch used for delta_time in pyTMD compute functions
_J2000 = datetime(2000, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_available_constituents() -> list[str]:
    """
    Return the subset of TPXO9 constituents whose u-component files are
    present in TPXO9_DIR.  Falls back to the full default list if the
    directory layout cannot be determined.
    """
    found = []
    for c in _ALL_CONSTITUENTS:
        # TPXO9-atlas-v5-nc naming convention: u_{c}_tpxo9_atlas_30_v5.nc
        if list(TPXO9_DIR.glob(f"u_{c}_tpxo9*.nc")):
            found.append(c)

    if not found:
        logger.warning(
            "Could not detect constituent files in %s using pattern "
            "u_{c}_tpxo9*.nc — returning default constituent list.",
            TPXO9_DIR,
        )
        return list(_ALL_CONSTITUENTS)

    logger.info("Detected %d constituents in %s: %s", len(found), TPXO9_DIR, found)
    return found


def find_grid_file() -> Path | None:
    """Return the TPXO9 grid NetCDF file, or None if not found."""
    candidates = sorted(TPXO9_DIR.glob("grid_tpxo9*.nc"))
    return candidates[0] if candidates else None


def load_model_depth(lon_out: np.ndarray, lat_out: np.ndarray) -> np.ndarray:
    """
    Load TPXO9 water depth and interpolate (nearest-neighbour) to the
    output grid.

    Parameters
    ----------
    lon_out : 1-D array, shape (n_lons,)
    lat_out : 1-D array, shape (n_lats,), monotonically increasing

    Returns
    -------
    depth : ndarray, shape (n_lats, n_lons)
        Water depth in metres.  Land / undefined points are 0.0.
    """
    grid_path = find_grid_file()
    if grid_path is None:
        raise FileNotFoundError(
            f"No TPXO9 grid file (grid_tpxo9*.nc) found in {TPXO9_DIR}. "
            "Ensure the model data is mounted at the correct path."
        )

    logger.info("Loading TPXO9 depth grid from %s", grid_path)
    with nc.Dataset(grid_path, "r") as ds:
        # TPXO9-atlas z-node coordinates; may be 1-D or 2-D depending on version
        lon_z = np.asarray(ds.variables["lon_z"][:])
        lat_z = np.asarray(ds.variables["lat_z"][:])
        hz    = np.asarray(ds.variables["hz"][:])   # (n_lat, n_lon) depth in m

    # Collapse to 1-D if 2-D coordinates are present
    if lon_z.ndim == 2:
        lon_z = lon_z[0, :]
    if lat_z.ndim == 2:
        lat_z = lat_z[:, 0]

    # RegularGridInterpolator requires strictly increasing axes
    lat_sort = np.argsort(lat_z)
    lon_sort = np.argsort(lon_z)
    lat_z = lat_z[lat_sort]
    lon_z = lon_z[lon_sort]
    hz    = hz[np.ix_(lat_sort, lon_sort)]

    interp = RegularGridInterpolator(
        (lat_z, lon_z), hz,
        method="nearest",
        bounds_error=False,
        fill_value=0.0,
    )

    lon_2d, lat_2d = np.meshgrid(lon_out, lat_out)
    return interp((lat_2d, lon_2d))   # (n_lats, n_lons)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_j2000_days(times: list[datetime]) -> np.ndarray:
    """Convert a list of UTC datetimes to days since J2000.0."""
    result = np.empty(len(times))
    for i, t in enumerate(times):
        t_utc = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        result[i] = (t_utc - _J2000).total_seconds() / 86400.0
    return result


def _extract_from_datatree(dt_result, key: str) -> np.ndarray:
    """
    Extract a flat 1-D numpy array from a pyTMD v3 xr.DataTree result node.

    pyTMD v3 wraps output in xr.DataTree.  The node at key ('u' or 'v')
    holds a single-variable Dataset.  We pull the first data variable,
    mask fill values, and flatten to 1-D.
    """
    import xarray as xr

    node = dt_result[key]

    # Access the Dataset at this DataTree node
    if hasattr(node, "ds"):
        ds = node.ds                     # xarray >= 2023.x DataTree API
    elif hasattr(node, "to_dataset"):
        ds = node.to_dataset()
    else:
        ds = node

    if isinstance(ds, xr.Dataset):
        var_name = list(ds.data_vars)[0]
        arr = ds[var_name].values
    elif isinstance(ds, xr.DataArray):
        arr = ds.values
    else:
        arr = np.asarray(ds)

    # Replace masked/fill values with NaN for uniform downstream handling
    if hasattr(arr, "filled"):          # numpy MaskedArray
        arr = arr.filled(np.nan)

    return arr.ravel().astype(np.float64)


# ---------------------------------------------------------------------------
# Main synthesis function
# ---------------------------------------------------------------------------

def synthesize_tidal_currents(
    lon_out: np.ndarray,        # 1-D (n_lons,)  monotonically increasing
    lat_out: np.ndarray,        # 1-D (n_lats,)  monotonically increasing
    times: list[datetime],      # UTC datetimes
    constituents: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize barotropic tidal currents on a regular grid using pyTMD v3.

    Steps
    -----
    1. Tile (x, y, t) into the flat drift-observation array pyTMD expects.
    2. Call pyTMD.compute.tide_currents() with spatial cropping enabled.
    3. Extract transport arrays (m²/s) from the returned DataTree.
    4. Load TPXO9 model depth and divide to get velocity (m/s).
    5. Apply land/shallow mask → FILL_VALUE.

    Parameters
    ----------
    lon_out : 1-D float array  (n_lons,)
    lat_out : 1-D float array  (n_lats,)
    times   : list of UTC datetime objects
    constituents : list of constituent name strings, or None for all available

    Returns
    -------
    u_vel : ndarray (n_times, n_lats, n_lons)  east  velocity, m/s
    v_vel : ndarray (n_times, n_lats, n_lons)  north velocity, m/s
    Land / undefined points carry FILL_VALUE (9999.0).
    """
    n_lats   = len(lat_out)
    n_lons   = len(lon_out)
    n_points = n_lats * n_lons
    n_times  = len(times)

    logger.info(
        "Synthesizing tidal currents: %d × %d grid (%d points) × %d timesteps",
        n_lats, n_lons, n_points, n_times,
    )

    # --- Build flat spatial coordinate arrays ---
    lon_2d, lat_2d = np.meshgrid(lon_out, lat_out)
    x_flat = lon_2d.ravel()     # (n_points,)
    y_flat = lat_2d.ravel()     # (n_points,)

    # --- Convert times to days since J2000.0 ---
    delta_times = _to_j2000_days(times)  # (n_times,)

    # --- Tile for TYPE='drift': each observation is one (x, y, t) triplet ---
    # After tiling:
    #   x_tiled[k*n_points : (k+1)*n_points] == x_flat   (all spatial pts)
    #   t_tiled[k*n_points : (k+1)*n_points] == delta_times[k]   (time k)
    x_tiled = np.tile(x_flat, n_times)           # (n_points * n_times,)
    y_tiled = np.tile(y_flat, n_times)
    t_tiled = np.repeat(delta_times, n_points)   # (n_times * n_points,)

    # --- Build pyTMD keyword arguments ---
    compute_kwargs: dict = dict(
        directory=str(TPXO9_DIR),
        model=MODEL_NAME,
        epoch=(2000, 1, 1, 0, 0, 0),
        type="drift",
        standard="UTC",
        method="linear",
        extrapolate=False,
        # Crop the model domain to the request bounding box + 1° buffer to
        # avoid loading and interpolating the full global TPXO9 grid.
        crop=True,
        bounds=[
            float(lon_out[0])  - 1.0,
            float(lat_out[0])  - 1.0,
            float(lon_out[-1]) + 1.0,
            float(lat_out[-1]) + 1.0,
        ],
    )
    if constituents:
        compute_kwargs["constituents"] = [c.lower() for c in constituents]

    # --- Call pyTMD ---
    logger.info("Calling pyTMD.compute.tide_currents (model=%s, %d observations)",
                MODEL_NAME, len(x_tiled))
    try:
        result = pyTMD.compute.tide_currents(x_tiled, y_tiled, t_tiled,
                                             **compute_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"pyTMD tidal synthesis failed: {exc}.  "
            f"Check that TPXO9 files are present at {TPXO9_DIR} and that "
            f"the model name '{MODEL_NAME}' is correct for your pyTMD version."
        ) from exc

    # --- Extract transport arrays from DataTree ---
    try:
        u_raw = _extract_from_datatree(result, "u")   # (n_points * n_times,)
        v_raw = _extract_from_datatree(result, "v")
    except Exception as exc:
        raise RuntimeError(
            f"Could not extract u/v from pyTMD DataTree result: {exc}. "
            "The pyTMD v3 DataTree structure may have changed — inspect "
            "result.children to find the correct node names."
        ) from exc

    # Reshape: (n_times, n_points)
    u_transport = u_raw.reshape(n_times, n_points)
    v_transport = v_raw.reshape(n_times, n_points)

    # --- Load TPXO9 depth grid and convert transport → velocity ---
    # pyTMD ATLAS/OTIS models store barotropic transport U, V (m²/s).
    # Depth-averaged velocity = transport / model_depth  (m/s).
    # NOTE: if a future pyTMD version already divides by depth internally,
    # the values will be too small here.  Check by comparing peak flood
    # speeds against known reference values (~1–2 m/s in narrow channels).
    depth       = load_model_depth(lon_out, lat_out)   # (n_lats, n_lons)
    depth_flat  = depth.ravel()                        # (n_points,)
    land_mask   = (depth_flat < MIN_DEPTH_M) | ~np.isfinite(depth_flat)
    safe_depth  = np.where(land_mask, 1.0, depth_flat) # avoid /0

    # Combined mask: land points OR NaN from pyTMD (outside model domain)
    nan_u = ~np.isfinite(u_transport)   # (n_times, n_points)
    nan_v = ~np.isfinite(v_transport)
    bad   = land_mask[np.newaxis, :] | nan_u | nan_v

    u_vel_flat = np.where(bad, FILL_VALUE, u_transport / safe_depth[np.newaxis, :])
    v_vel_flat = np.where(bad, FILL_VALUE, v_transport / safe_depth[np.newaxis, :])

    # Reshape to (n_times, n_lats, n_lons)
    u_vel = u_vel_flat.reshape(n_times, n_lats, n_lons)
    v_vel = v_vel_flat.reshape(n_times, n_lats, n_lons)

    n_land = int(land_mask.sum())
    logger.info(
        "Synthesis complete. Land/undefined points: %d / %d (%.1f%%)",
        n_land, n_points, 100.0 * n_land / n_points,
    )
    return u_vel, v_vel
