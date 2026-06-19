FROM python:3.13-slim

WORKDIR /app
COPY . /app

# Install uv
RUN pip install uv

# Install system dependencies using uv
RUN uv pip install --system -e .

EXPOSE 8000
