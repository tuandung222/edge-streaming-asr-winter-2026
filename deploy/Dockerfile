FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.X.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra production

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health')"

CMD ["uv", "run", "--no-sync", "edge-asr", "serve", "--host", "0.0.0.0", "--port", "8765", "--backend", "sherpa", "--model", "gipformer1.5-68m-vi-streaming-int8", "--models-dir", "/models"]
