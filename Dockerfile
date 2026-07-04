# syntax=docker/dockerfile:1

FROM python:3.13-slim

# uv provides fast, reproducible installs from the committed uv.lock.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Install dependencies first (cached layer). `--frozen` enforces the lockfile;
# `--no-install-project` is implied because the project is non-packaged
# (tool.uv.package = false).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

# App source and static assets.
COPY src ./src
COPY public ./public
COPY .chainlit ./.chainlit

EXPOSE 8000

# --host 0.0.0.0 is required for the container to be reachable (Chainlit binds
# to localhost by default since 1.1.404).
CMD ["uv", "run", "chainlit", "run", "src/ui/app.py", "--host", "0.0.0.0", "--port", "8000"]
