"""
FastAPI application — TPXO9 tidal current GRIB2 generator.

Endpoints
---------
GET  /health   — liveness check, model info, available constituents
POST /generate — synthesize tidal currents and return a GRIB2 file

Startup
-------
setup_eccodes() finds and sets ECCODES_SAMPLES_PATH before the first
request is served.  pyTMD version and constituent availability are
logged at startup so they appear in container logs.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from .grib_writer import setup_eccodes, write_tidal_grib2
from .models import GenerateRequest, HealthResponse
from .tpxo import (
    TPXO9_DIR,
    find_grid_file,
    get_available_constituents,
    synthesize_tidal_currents,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------
app = FastAPI(
    title="TPXO9 Tidal Current GRIB2 Generator",
    description=(
        "Synthesizes depth-averaged tidal currents from TPXO9-atlas-v5 "
        "and returns them as a GRIB2 file compatible with Expedition "
        "and similar marine navigation software."
    ),
    version="1.0.0",
)

# Module-level state populated at startup
_grib_sample: str = ""
_constituents: list[str] = []


@app.on_event("startup")
def _startup() -> None:
    global _grib_sample, _constituents

    import pyTMD
    logger.info("pyTMD version: %s", getattr(pyTMD, "__version__", "unknown"))
    logger.info("TPXO9 data directory: %s", TPXO9_DIR)

    # Verify ecCodes C library
    import eccodes
    logger.info("ecCodes C library version: %s", eccodes.codes_get_api_version())

    # Locate GRIB2 sample templates
    _grib_sample = setup_eccodes()

    # Scan for available TPXO9 constituents
    _constituents = get_available_constituents()
    logger.info("Available constituents (%d): %s", len(_constituents), _constituents)

    grid = find_grid_file()
    if grid is None:
        logger.warning(
            "TPXO9 grid file not found in %s — depth conversion will fail at "
            "request time.  Ensure grid_tpxo9*.nc is mounted.",
            TPXO9_DIR,
        )
    else:
        logger.info("TPXO9 grid file: %s", grid)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service status and model information."""
    import pyTMD

    return HealthResponse(
        status="ok",
        pytmd_version=getattr(pyTMD, "__version__", "unknown"),
        model="TPXO9-atlas-v5",
        available_constituents=_constituents,
        grid_file_found=find_grid_file() is not None,
    )


# ---------------------------------------------------------------------------
# /generate
# ---------------------------------------------------------------------------

@app.post("/generate")
def generate(req: GenerateRequest) -> Response:
    """
    Synthesize tidal currents and return a GRIB2 file.

    The response body is raw GRIB2 bytes (application/octet-stream).
    """
    t_wall_start = time.perf_counter()

    # ---- Normalise times to UTC ----
    ref_time = (
        req.time_start.replace(tzinfo=timezone.utc)
        if req.time_start.tzinfo is None
        else req.time_start.astimezone(timezone.utc)
    )
    end_time = (
        req.time_end.replace(tzinfo=timezone.utc)
        if req.time_end.tzinfo is None
        else req.time_end.astimezone(timezone.utc)
    )
    step = timedelta(hours=req.time_step_hours)

    times: list[datetime] = []
    t = ref_time
    while t <= end_time:
        times.append(t)
        t += step

    if not times:
        raise HTTPException(status_code=422, detail="No time steps generated — check time_start, time_end, and time_step_hours.")

    # ---- Build output grid ----
    lons = np.arange(req.lon_min, req.lon_max + req.resolution * 0.5, req.resolution)
    lats = np.arange(req.lat_min, req.lat_max + req.resolution * 0.5, req.resolution)
    n_lons, n_lats, n_times = len(lons), len(lats), len(times)

    logger.info(
        "Request: lon [%.3f, %.3f] lat [%.3f, %.3f]  res %.3f°  "
        "%d×%d grid  %d timesteps  constituents=%s",
        req.lon_min, req.lon_max, req.lat_min, req.lat_max,
        req.resolution, n_lons, n_lats, n_times,
        req.constituents or "all",
    )
    logger.info(
        "Estimated observations: %d points × %d steps = %d",
        n_lons * n_lats, n_times, n_lons * n_lats * n_times,
    )

    # ---- Resolve constituent list ----
    constituents = req.constituents if req.constituents else None  # None → all available

    # ---- Synthesize ----
    try:
        u_vel, v_vel = synthesize_tidal_currents(lons, lats, times, constituents)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected synthesis error")
        raise HTTPException(status_code=500, detail=f"Synthesis error: {exc}")

    # ---- Write GRIB2 ----
    try:
        grib_bytes = write_tidal_grib2(
            u_vel      = u_vel,
            v_vel      = v_vel,
            lats       = lats,
            lons       = lons,
            times      = times,
            ref_time   = ref_time,
            sample_name= _grib_sample,
        )
    except Exception as exc:
        logger.exception("GRIB2 encoding error")
        raise HTTPException(status_code=500, detail=f"GRIB2 encoding error: {exc}")

    elapsed = time.perf_counter() - t_wall_start
    logger.info(
        "Request complete in %.1f s — GRIB2 size: %.1f KB",
        elapsed, len(grib_bytes) / 1024.0,
    )

    return Response(
        content=grib_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": 'attachment; filename="tidal_currents.grb2"',
            "X-Grid-Size":    f"{n_lons}x{n_lats}",
            "X-Time-Steps":   str(n_times),
            "X-Elapsed-Sec":  f"{elapsed:.1f}",
        },
    )
