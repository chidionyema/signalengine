# =============================================================================
# Signal Engine — Multi-stage Dockerfile
# =============================================================================
# Stage 1 (deps)   : install all dependencies including dev tools
# Stage 2 (build)  : sync + verify without reinstalling
# Stage 3 (runtime): minimal production image, dev tools stripped
#
# Build args:
#   UV_VERSION   : pin uv version  (default: 0.5.11)
#   PYTHON_VERSION: Python version (default: 3.12)
#
# Usage:
#   # Local build
#   docker build --build-arg PYTHON_VERSION=3.12 -t signal-engine:latest .
#
#   # GitHub Container Registry
#   docker build -t ghcr.io/your-org/signal-engine:latest .
#   docker push ghcr.io/your-org/signal-engine:latest
#
#   # Run
#   docker run --env-file .env signal-engine:latest
# =============================================================================

# -----------------------------------------------------------------------
# Stage 1: Dependencies
# -----------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:0.5.11 AS deps

WORKDIR /app

# Copy dependency manifests
COPY pyproject.toml uv.lock ./

# Install all dependencies (including dev for lint/type checks in CI).
# --frozen: do not change lock file.
# --no-install-project: treat /app as a library root, not a package.
RUN uv sync --frozen --no-install-project

# -----------------------------------------------------------------------
# Stage 2: Build verification
# -----------------------------------------------------------------------
FROM deps AS build

WORKDIR /app

# Copy the full project
COPY . .

# Sync with dev tools for ruff/mypy in CI.  In production use the runtime stage.
RUN uv sync --frozen

# Run lint + typecheck as a fast smoke test of the build.
# Exit code 0 = build is valid; non-zero = fix before pushing.
RUN uv run ruff check signal_engine/
RUN uv run mypy signal_engine/

# -----------------------------------------------------------------------
# Stage 3: Runtime (production)
# -----------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

# Prevent Python from writing .pyc files or using __pycache__
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install only the runtime dependencies via uv (no dev tools).
# This gives us pip's convenience with uv's speed.
COPY --from=deps /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy the application code and config
COPY --from=build /app/signal_engine /app/signal_engine
COPY --from=build /app/config.yaml /app/config.yaml

# Data store directory — must be a named volume in docker-compose
VOLUME ["/app/data_store"]

# Default entrypoint: run the paper loop.
# Override with: docker run ... signal-engine:latest python -m signal_engine.scheduler.run_basket
ENTRYPOINT ["python", "-m", "signal_engine.scheduler.run_paper"]

# -----------------------------------------------------------------------
# Optional: development / debug stage (activated with --target debug)
# -----------------------------------------------------------------------
FROM runtime AS debug
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl vim less \
    && rm -rf /var/lib/apt/lists/*
CMD ["bash"]
