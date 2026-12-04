# Base image pinned by tag and by digest (multi-architecture index).
FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app
RUN useradd --create-home --uid 10001 engine && chown engine /app

# Dependencies before source, so edits do not trigger a reinstall. NumPy is the
# only runtime dependency; requirements.txt supplies its exact version.
COPY requirements.txt .
RUN pip install --no-deps --only-binary=:all: -c requirements.txt numpy

# Optional: docker build --target test -t bond-pricing-tests . && docker run --rm bond-pricing-tests
FROM base AS test
RUN pip install --no-deps --only-binary=:all: -r requirements.txt && pip check
COPY --chown=engine src/ src/
COPY --chown=engine tests/ tests/
USER engine
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]

# Default target: the engine alone, running end to end on the sample data.
FROM base AS runtime
COPY --chown=engine src/ src/
USER engine
CMD ["python", "-m", "src.cli", "demo"]
