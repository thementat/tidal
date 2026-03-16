"""
Pydantic request/response models for the GRIB2 tidal current generator.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from pydantic import BaseModel, Field, model_validator

# Hard limits enforced at the API boundary
_MAX_BOX_DEG   = 10.0   # degrees per side
_MAX_DAYS      = 60
_MIN_RES_DEG   = 0.02   # ~2 km
_MAX_RES_DEG   = 1.0

# TPXO9-atlas-v5 constituent names (used for validation)
TPXO9_CONSTITUENTS = frozenset({
    "m2", "s2", "n2", "k2", "k1", "o1", "p1", "q1",
    "mm", "mf", "m4", "mn4", "ms4", "2n2", "s1",
})


class GenerateRequest(BaseModel):
    """POST /generate request body."""

    lat_min: Annotated[float, Field(ge=-90.0, le=90.0)]
    lat_max: Annotated[float, Field(ge=-90.0, le=90.0)]
    lon_min: Annotated[float, Field(ge=-180.0, le=180.0)]
    lon_max: Annotated[float, Field(ge=-180.0, le=180.0)]

    resolution: Annotated[float, Field(ge=_MIN_RES_DEG, le=_MAX_RES_DEG,
                                       description="Grid spacing in degrees")]

    time_start: datetime
    time_end:   datetime
    time_step_hours: Annotated[int, Field(ge=1, le=24)]

    constituents: list[str] | None = Field(
        default=None,
        description="Subset of TPXO9 constituents to use; omit for all available.",
    )

    @model_validator(mode="after")
    def _validate_bounds_and_range(self) -> "GenerateRequest":
        if self.lat_max <= self.lat_min:
            raise ValueError("lat_max must be greater than lat_min")
        if self.lon_max <= self.lon_min:
            raise ValueError("lon_max must be greater than lon_min")

        dlat = self.lat_max - self.lat_min
        dlon = self.lon_max - self.lon_min
        if dlat > _MAX_BOX_DEG:
            raise ValueError(f"Latitude span {dlat:.2f}° exceeds maximum {_MAX_BOX_DEG}°")
        if dlon > _MAX_BOX_DEG:
            raise ValueError(f"Longitude span {dlon:.2f}° exceeds maximum {_MAX_BOX_DEG}°")

        # Normalise tz-naive datetimes to UTC
        ts = self.time_start.replace(tzinfo=timezone.utc) if self.time_start.tzinfo is None else self.time_start
        te = self.time_end.replace(tzinfo=timezone.utc)   if self.time_end.tzinfo is None   else self.time_end

        if te <= ts:
            raise ValueError("time_end must be after time_start")

        days = (te - ts).total_seconds() / 86400.0
        if days > _MAX_DAYS:
            raise ValueError(f"Time range {days:.1f} days exceeds maximum {_MAX_DAYS} days")

        if self.constituents is not None:
            unknown = [c for c in self.constituents if c.lower() not in TPXO9_CONSTITUENTS]
            if unknown:
                raise ValueError(
                    f"Unknown constituent(s): {unknown}. "
                    f"Valid names: {sorted(TPXO9_CONSTITUENTS)}"
                )

        return self


class HealthResponse(BaseModel):
    status: str
    pytmd_version: str
    model: str
    available_constituents: list[str]
    grid_file_found: bool
