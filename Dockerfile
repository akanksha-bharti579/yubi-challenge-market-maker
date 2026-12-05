# Reproducible image: pinned interpreter, fully pinned test deps (--no-deps), and a
# runtime that uses only the Python standard library.
FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-test.txt .
RUN pip install --no-deps -r requirements-test.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# Runs as root on purpose: results are written to a bind-mounted host folder,
# and a non-root uid that differs from the host user's would make that write
# fail ("permission denied") on the graders' machine. Nothing here listens on
# the network, and the runtime has no third-party code.
RUN mkdir -p /app/results

# Default: run the invariant tests, then the full evaluation, and write reports
# to /app/results (mount a volume there to keep them).
CMD ["sh", "-c", "python -m pytest -q && python -m yubimm run --out /app/results"]
