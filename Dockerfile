# Build the isolated directory created by python -m backend.export_space.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    EDUDESK_VARIANT=A4 \
    EDUDESK_PUBLIC=1 \
    EDUDESK_RUNTIME_DIR=/mnt/workspace/edudesk \
    HOME=/app/runtime

WORKDIR /app
COPY requirements.lock ./
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
RUN PIP_DEFAULT_TIMEOUT=90 python -m pip install --no-cache-dir --disable-pip-version-check --no-deps -r requirements.lock \
    && python -m pip check \
    && install -d -o 1000 -g 1000 -m 0700 /app/runtime

COPY backend/ ./backend/
COPY frontend/dist/ ./frontend/dist/
COPY artifacts/knowledge/ ./artifacts/knowledge/

USER 1000:1000
# Offline build smoke test. Do not load provider settings or call models.
RUN test -w /app/runtime && test -f frontend/dist/index.html \
    && python -c "from backend.app.main import app, configured_variant, load_current, KNOWLEDGE_ROOT; assert configured_variant() == 'A4' and app.openapi_url is None; load_current(KNOWLEDGE_ROOT)"

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--no-access-log"]
