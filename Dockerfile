FROM python:3.12-slim AS builder
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml ./
COPY app ./app
COPY mcp_servers ./mcp_servers
RUN pip install --no-cache-dir . uvicorn

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=10000
USER appuser
CMD ["sh", "-c", "exec uvicorn app.api.main:app --host 0.0.0.0 --port \"$PORT\" --workers 1"]
