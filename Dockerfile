# syntax=docker/dockerfile:1
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MESHMIND_HOME=/data \
    MESHMIND_CONTAINER=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . \
 && useradd --create-home --uid 10001 mesh \
 && mkdir -p /data && chown mesh /data
COPY examples ./examples
USER mesh
VOLUME ["/data"]
EXPOSE 8765
# The API refuses any Host header that is not loopback, so the probe goes to 127.0.0.1 inside the container.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/v1/health')"
# 0.0.0.0 is allowed only because MESHMIND_CONTAINER=1. Publish the port on 127.0.0.1 only (see compose.yaml).
CMD ["meshmind", "serve", "--host", "0.0.0.0", "--port", "8765"]
