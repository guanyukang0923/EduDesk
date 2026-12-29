"""发布目录仅含公开演示运行文件。使用临时前端、离线向量和模拟配置。"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from backend import export_space
from backend.app.knowledge.build import build
from backend.app.knowledge.schemas import KnowledgeError, file_hash
from backend.app.knowledge.store import load_current
from backend.export_space import DIST, KB, ROOT, export


@pytest.fixture
async def project(tmp_path, mock_embedder, anyio_backend):
    root = tmp_path / "source"
    for path in [
        Path("Dockerfile"),
        Path(".dockerignore"),
        Path("requirements.lock"),
        *export_space._backend_files(),
    ]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, root / path)
    dist = root / DIST
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<script src="/assets/a-b.js"></script><link href="/assets/c_d.css">'
    )
    (dist / "assets/a-b.js").write_text("console.log(1)")
    (dist / "assets/c_d.css").touch()
    mock_embedder.settings.embedding_model = "qwen3.7-text-embedding"
    mock_embedder.settings.embedding_dimensions = 1024
    await build(ROOT / "knowledge", root / KB, mock_embedder)
    return root


def test_clean_reproducible_public_package(project, tmp_path):
    version = load_current(project / KB).manifest.kb_version
    for name in (
        ".git/config",
        ".env",
        "runtime/traces.sqlite3",
        "evals/set.jsonl",
        "backend/app/secret.py",
        "frontend/dist/.env",
        "frontend/dist/assets/old.js",
        "frontend/dist/assets/a-b.js.map",
        "artifacts/knowledge/kb-old/manifest.json",
        f"artifacts/knowledge/{version}/backup.json",
    ):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("never-publish")
    package = tmp_path / "space"
    assert export(package, root=project) == version
    assert load_current(package / KB).manifest.kb_version == version
    assert {path.name for path in (package / KB).iterdir()} == {"current.json", version}
    files = [p.relative_to(package) for p in package.rglob("*") if p.is_file()]
    assert all(b"never-publish" not in (package / name).read_bytes() for name in files)
    rules = (package / ".dockerignore").read_text().splitlines()
    assert {p[1:] for p in rules if p.startswith("!")} == {
        str(p) for p in files if p.name != ".dockerignore"
    }
    deps = (package / "requirements.lock").read_text()
    assert "httpx2==" in deps and "pytest==" not in deps and "ruff==" not in deps
    dockerfile = (package / "Dockerfile").read_text()
    assert "EDUDESK_VARIANT=A4" in dockerfile and "EDUDESK_PUBLIC=1" in dockerfile
    with pytest.raises(FileExistsError):
        export(package, root=project)

    # 仅向临时进程传入测试参数。禁止继承本机模型配置或搜索本仓库源码。
    subprocess.run(
        [
            sys.executable,
            "-BEs",
            "-c",
            """
from fastapi.testclient import TestClient
from backend.app.main import app
with TestClient(app) as client:
    assert app.state.variant == "A4" and app.state.quota.limit == 100
    assert client.get("/readyz").json() == {"status": "ready", "question_limit": 300}
    assert client.get("/readyz").status_code == client.get("/").status_code == 200
    assert client.get("/assets/a-b.js").text == "console.log(1)"
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/artifacts/knowledge/current.json").status_code == 404
""",
        ],
        env={
            "EDUDESK_PUBLIC": "1",
            "EDUDESK_VARIANT": "A4",
            "DASHSCOPE_API_KEY": "test-only",
            "LLM_MODEL": "test-only",
            "LLM_BASE_URL": "https://example.invalid/v1",
        },
        cwd=package,
        check=True,
    )
    second = tmp_path / "second"
    export(second, root=project)
    assert {name: file_hash(package / name) for name in files} == {
        p.relative_to(second): file_hash(p) for p in second.rglob("*") if p.is_file()
    }


def test_real_knowledge_must_not_be_exported(project, tmp_path):
    version = load_current(project / KB).manifest.kb_version
    package = project / KB / version
    path = package / "sections.jsonl"
    rows = path.read_text().splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), "simulated": False})
    path.write_text("\n".join(rows) + "\n")
    manifest = json.loads((package / "manifest.json").read_bytes())
    manifest["files"][path.name] = file_hash(path)
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(KnowledgeError, match="模拟"):
        export(tmp_path / "space", root=project)
    assert not (tmp_path / "space").exists()


def test_link_or_token_in_allowed_file_aborts_without_publishing(project, tmp_path):
    script = project / DIST / "assets/a-b.js"
    sentinel = "sk-" + "x" * 32
    script.write_text(sentinel)
    with pytest.raises(ValueError, match="凭据") as error:
        export(tmp_path / "space", root=project)
    assert sentinel not in str(error.value)
    script.unlink()
    script.symlink_to(project / "requirements.lock")
    with pytest.raises(ValueError, match="符号链接"):
        export(tmp_path / "space", root=project)
    assert not (tmp_path / "space").exists()
