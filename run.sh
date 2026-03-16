#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Startup script for the TPXO9 tidal current GRIB2 service.
# Run inside the Docker container:
#   docker run --rm -p 8000:8000 \
#       -v /local/tpxo9:/data/tpxo9:ro \
#       -v /local/output:/output \
#       <image> /workspace/run.sh
# ---------------------------------------------------------------------------
set -euo pipefail

# ---- ecCodes samples path ----
# libeccodes-dev on Debian bookworm installs templates here.
# codes_grib_new_from_samples() needs this directory to exist.
# The Python eccodes wheel sometimes bundles its own samples; we prefer the
# system path because it is more complete.
SYSTEM_SAMPLES="/usr/share/eccodes/samples"
if [ -d "${SYSTEM_SAMPLES}" ]; then
    export ECCODES_SAMPLES_PATH="${SYSTEM_SAMPLES}"
    echo "[run.sh] ECCODES_SAMPLES_PATH=${ECCODES_SAMPLES_PATH}"
else
    echo "[run.sh] WARNING: ${SYSTEM_SAMPLES} not found — " \
         "eccodes will fall back to its compiled-in default path."
fi

# ---- TPXO9 data directory (override with -e TPXO9_DIR=/path) ----
export TPXO9_DIR="${TPXO9_DIR:-/data/tpxo9}"
echo "[run.sh] TPXO9_DIR=${TPXO9_DIR}"

# ---- Verify pyTMD is importable ----
python -c "import pyTMD; print('[run.sh] pyTMD', getattr(pyTMD, '__version__', '?'))"

# ---- Verify ecCodes Python binding ----
python -c "import eccodes; print('[run.sh] ecCodes C lib', eccodes.codes_get_api_version())"

# ---- Start uvicorn ----
echo "[run.sh] Starting uvicorn on 0.0.0.0:8000"
exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --log-level info
