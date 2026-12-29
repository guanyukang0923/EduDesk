"""启动时一次性加载知识快照。探针不调用模型或其他外部服务。"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response

from .config import ENV_FILE, KNOWLEDGE_ROOT, ConfigurationError, load_settings
from .knowledge.chunking import PIPELINE, VECTOR_REVISION
from .knowledge.schemas import KnowledgeError
from .knowledge.store import load_current

logger = logging.getLogger(__name__)


def create_app(
    *, env_file: Path | None = ENV_FILE, knowledge_root: Path = KNOWLEDGE_ROOT
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.snapshot = None
        try:
            settings = load_settings(env_file)
            app.state.settings = settings
            snapshot = load_current(
                knowledge_root,
                model=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
            )
            if (
                snapshot.manifest.vector_revision != VECTOR_REVISION
                or snapshot.manifest.pipeline != PIPELINE
            ):
                raise KnowledgeError("索引版本与服务不匹配，请重建")
            app.state.snapshot = snapshot
        except ConfigurationError as exc:
            logger.warning("%s", exc)
            app.state.settings = None
        except KnowledgeError:
            logger.warning("知识库未就绪，请检查发布包、模型配置与版本")
        yield

    app = FastAPI(title="EduDesk", lifespan=lifespan)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readiness(response: Response) -> dict[str, str]:
        if getattr(app.state, "snapshot", None) is None:
            response.status_code = 503
            return {"status": "not_ready"}
        return {"status": "ready"}

    return app


app = create_app()
