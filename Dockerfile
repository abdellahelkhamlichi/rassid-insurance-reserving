FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY configs ./configs
COPY data/reference ./data/reference
COPY artifacts ./artifacts
ENV RASSID_HOME=/app PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba
RUN rassid download && useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
CMD ["rassid", "serve"]
