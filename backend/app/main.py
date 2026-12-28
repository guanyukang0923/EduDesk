"""服务存活与本地配置检查。探针不调用模型或其他外部服务。"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response

from .config import ENV_FILE, ConfigurationError, load_settings

logger = logging.getLogger(__name__)


def create_app(*, env_file: Path | None = ENV_FILE) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.settings = load_settings(env_file)
        except ConfigurationError as exc:
            logger.warning("%s", exc)
            app.state.settings = None
        yield

    app = FastAPI(title="EduDesk", lifespan=lifespan)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readiness(response: Response) -> dict[str, str]:
        if getattr(app.state, "settings", None) is None:
            response.status_code = 503
            return {"status": "not_ready"}
        return {"status": "ready"}

    return app


app = create_app()
