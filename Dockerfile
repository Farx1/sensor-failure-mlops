FROM python:3.11-slim AS build
WORKDIR /src
COPY requirements.txt .
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src src
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps .

FROM python:3.11-slim
# Immutable image: one registry version baked in (python scripts/export_model.py N first).
ARG MODEL_VERSION
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=build /opt/venv /opt/venv
COPY build/model-v${MODEL_VERSION} /app/model
ENV PATH=/opt/venv/bin:$PATH MODEL_URI=/app/model PYTHONUNBUFFERED=1
WORKDIR /app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "sensor_failure.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
