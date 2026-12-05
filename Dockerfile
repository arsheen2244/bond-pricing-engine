# Pinned by digest: python:3.12-slim-bookworm (multi-arch index digest)
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HYPOTHESIS_PROFILE=ci

WORKDIR /app
COPY requirements.lock .
# --require-hashes: every artifact is verified against requirements.lock
RUN pip install --require-hashes --no-deps -r requirements.lock

RUN useradd --create-home --uid 10001 app && chown app:app /app
COPY --chown=app:app pyproject.toml Makefile ./
COPY --chown=app:app src ./src
COPY --chown=app:app tests ./tests
COPY --chown=app:app data ./data
USER app
RUN python -c "import yubi_bond, numpy; print('ok', numpy.__version__)"

EXPOSE 8000
# API + UI: docker run -p 8000:8000 <image> python -m yubi_bond api --host 0.0.0.0
# Same as `make run`: sample -> both engines -> parity -> determinism -> benchmarks -> results/
CMD ["python", "-m", "yubi_bond", "run"]
