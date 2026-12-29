"""启动时一次性加载知识快照。探针不调用模型或其他外部服务。"""

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles

from .api import PUBLIC_QUESTION_LIMIT, Limits, invalid_request, router
from .config import ENV_FILE, KNOWLEDGE_ROOT, ConfigurationError, Settings, load_settings
from .knowledge.chunking import PIPELINE, VECTOR_REVISION
from .knowledge.schemas import KnowledgeError
from .knowledge.store import load_current
from .models import ModelClient
from .quota import DemoQuota
from .schemas import Variant

logger = logging.getLogger(__name__)


def create_app(
    *,
    env_file: Path | None = ENV_FILE,
    knowledge_root: Path = KNOWLEDGE_ROOT,
    trace_path: Path | None = None,
    variant: Variant = "A1",
    client_factory: Callable[[Settings], ModelClient] = ModelClient,
) -> FastAPI:
    public = os.environ.get("EDUDESK_PUBLIC") == "1"
    runtime = Path(os.environ.get("EDUDESK_RUNTIME_DIR") or ENV_FILE.parent / "runtime")
    trace_path = trace_path or runtime / "traces.sqlite3"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.snapshot = None
        app.state.client = None
        app.state.trace_path = trace_path
        app.state.variant = variant
        app.state.limits = Limits(concurrency=2, per_minute=10) if public else Limits()
        app.state.quota = DemoQuota.from_env(trace_path.parent) if public else None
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
            if app.state.quota:
                app.state.quota.initialize()
            app.state.client = client_factory(settings)
            app.state.snapshot = snapshot
        except ConfigurationError as exc:
            logger.warning("%s", exc)
            app.state.settings = None
        except KnowledgeError:
            logger.warning("知识库未就绪，请检查发布包、模型配置与版本")
        except (OSError, sqlite3.Error):
            logger.warning("运行目录不可写，请检查持久卷与 SQLite 权限")
        try:
            yield
        finally:
            if app.state.client:
                await app.state.client.close()

    app = FastAPI(
        title="EduDesk", lifespan=lifespan, openapi_url=None if public else "/openapi.json"
    )

    app.include_router(router)
    app.add_exception_handler(RequestValidationError, invalid_request)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readiness(response: Response) -> dict[str, str | int]:
        limits = {"question_limit": PUBLIC_QUESTION_LIMIT} if public else {}
        if getattr(app.state, "snapshot", None) is None:
            response.status_code = 503
            return {"status": "not_ready", **limits}
        return {"status": "ready", **limits}

    # 编译前仍可独立运行 API。路由在静态目录之前注册，不暴露项目根目录。
    dist = ENV_FILE.parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="workbench")
    return app


# 默认保留 A1 对照。仅服务启动者可选择实验版本，客户端不能指定。
def configured_variant() -> Variant:
    requested = os.environ.get("EDUDESK_VARIANT")
    if requested == "A2":
        return "A2"
    if requested == "A4" and os.environ.get("EDUDESK_PUBLIC") != "1":
        return "A4"
    return "A1"


app = create_app(variant=configured_variant())
