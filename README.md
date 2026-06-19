# Agentic System Template

This is a template for agentic system projects in Python using `uv`.

## Development Environment (DevPod)

The project includes configuration for DevContainers/DevPods, which will install Docker, Docker Compose, and Tailscale.
During container initialization, GitHub SSH keys will be configured automatically.

## Manual Instructions

1. Connect to Tailscale (if you have an auth key):
   ```bash
   sudo tailscale up --authkey=$TAILSCALE_AUTHKEY --hostname=devpodtest
   ```

2. Create and configure your `.env` file:
   ```bash
   # If you are in the devcontainer and want to dump your environment variables:
   env > .env
   ```

2. Run the services with Docker Compose (only for FastAPI):
   ```bash
   make up
   # Or directly: docker compose up -d --build
   ```

3. To stop the services:
   ```bash
   make down
   ```

## Structure

- `src/app.py`: Simple FastAPI application.
- `src/main.py`: Entry point for agentic scripts.
- `tests/`: Tests using `pytest` and `pytest-asyncio`.
