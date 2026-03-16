# Base image: Python 3.11 slim on Debian Bookworm — lean foundation with
# access to a recent apt package set including libeccodes and libnetcdf.
FROM python:3.11-slim-bookworm

# Install OS-level dependencies before any Python packages that link against them:
#   build-essential   — C compiler toolchain for native extension builds
#   libeccodes-dev    — ecCodes C library; required by the Python eccodes wrapper
#                       and must be present before cfgrib/eccodes are pip-installed
#   libnetcdf-dev     — NetCDF4 C library; Debian bookworm builds this with
#                       libcurl-backed OPeNDAP/DAP2 support enabled, so xarray
#                       can open remote OPeNDAP URLs via the netCDF4 backend
#   libhdf5-dev       — HDF5 C library; netCDF4 uses HDF5 as its on-disk format
#   libcurl4-openssl-dev — cURL with TLS; used by libnetcdf for OPeNDAP over HTTPS
#   ca-certificates   — TLS trust anchors for HTTPS requests to the ERDDAP server
#   pkg-config        — helps native extension builds locate C library headers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libeccodes-dev \
    libnetcdf-dev \
    libhdf5-dev \
    libcurl4-openssl-dev \
    ca-certificates \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

# Set the default working directory for all subsequent build steps and for
# processes started inside the running container.
WORKDIR /workspace

# Install Python dependencies from the pinned requirements file.
# Order matters: numpy/scipy land first (utide depends on them), then eccodes
# (links against the C library installed above), then cfgrib (depends on eccodes).
# pip resolves this automatically from the single file; the C library is already
# present so the eccodes wheel will link correctly.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Smoke-test: verify the ecCodes C library is reachable through the Python wrapper.
# Fails the build immediately if the shared library linkage is broken, rather than
# surfacing the error at container run time.
RUN python -c "import eccodes; print('ecCodes C library version:', eccodes.codes_get_api_version())"

# Expose port 8888 for optional JupyterLab interactive sessions.
# Start Jupyter with: docker run -p 8888:8888 <image> jupyter lab --ip=0.0.0.0 --no-browser
EXPOSE 8888

# Default to an interactive shell so the container works both as a script runner
# (override CMD, e.g. docker run <image> python analyse.py) and as an
# interactive session.  JupyterLab requires an explicit CMD override as above.
CMD ["bash"]
