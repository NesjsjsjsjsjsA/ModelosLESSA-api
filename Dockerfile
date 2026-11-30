FROM python:3.12-slim

# Librerías del sistema que necesitan OpenCV y MediaPipe
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# uv instala exactamente las versiones de uv.lock
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project
COPY lessa ./lessa

ENV PATH="/app/.venv/bin:$PATH"
WORKDIR /app/lessa/src
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

