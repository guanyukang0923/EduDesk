"""从工作树导出独立的创空间构建目录。仅复制运行文件，不读取 .env 或请求模型。"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .app.config import Settings
from .app.knowledge.chunking import PIPELINE, VECTOR_REVISION
from .app.knowledge.schemas import KnowledgeError
from .app.knowledge.store import load_current

ROOT = Path(__file__).resolve().parents[1]
DIST = Path("frontend/dist")
KB = Path("artifacts/knowledge")
DEV_PACKAGES = {"iniconfig", "packaging", "pluggy", "pygments", "pytest", "ruff"}
SECRET = re.compile(
    rb"(?:sk|ms)-[a-zA-Z0-9_-]{20,}|(?:ghp_|github_pat_)[a-zA-Z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def _read(root: Path, path: Path) -> bytes:
    if any((root / part).is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"不能发布符号链接：{path}")
    data = (root / path).read_bytes()
    if SECRET.search(data):
        raise ValueError(f"检测到疑似凭据，请人工检查：{path}")
    return data


def _backend_files() -> list[Path]:
    # 取 Git 已跟踪的文件名，读取工作树中的内容，不复制仓库或本地调试脚本。
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "backend/__init__.py", "backend/app"], cwd=ROOT
    )
    return [
        Path(name)
        for name in tracked.decode().split("\0")
        if re.fullmatch(r"backend/(?:__init__\.py|app/(?:\w+/)*\w+\.py|app/prompts/\w+\.md)", name)
    ]


def _frontend_files(root: Path) -> list[Path]:
    index = DIST / "index.html"
    urls = re.findall(r'(?:href|src)="([^"]+)"', _read(root, index).decode())
    if not any(url.endswith(".js") for url in urls) or not all(
        re.fullmatch(r"/(?:mark\.svg|assets/[a-zA-Z0-9_-]+\.(?:js|css))", url) for url in urls
    ):
        raise ValueError("前端入口引用不符合预期，请检查构建产物与导出规则")
    return [index, *(DIST / url[1:] for url in urls)]


def _runtime_lock(root: Path) -> bytes:
    lines = _read(root, Path("requirements.lock")).decode().splitlines()
    if not lines or not all(re.fullmatch(r"[\w.-]+==[\w.+-]+", line) for line in lines):
        raise ValueError("运行依赖必须为固定版本")
    return "".join(
        line + "\n" for line in lines if line.split("==")[0].lower() not in DEV_PACKAGES
    ).encode()


def export(output: Path, *, root: Path = ROOT) -> str:
    if output.exists() or output.is_symlink():
        raise FileExistsError("目标已存在，请指定新的导出目录")
    snapshot = load_current(
        root / KB,
        model=Settings.model_fields["embedding_model"].default,
        dimensions=Settings.model_fields["embedding_dimensions"].default,
    )
    manifest = snapshot.manifest
    if manifest.pipeline != PIPELINE or manifest.vector_revision != VECTOR_REVISION:
        raise KnowledgeError("知识包与当前索引代码不匹配")
    if not all(s.simulated and "simulated" in s.model_fields_set for s in snapshot.sections):
        raise KnowledgeError("公开演示仅可导出明确标注为模拟的知识")
    version = manifest.kb_version
    paths = [
        Path("Dockerfile"),
        *_backend_files(),
        *_frontend_files(root),
        *(KB / version / name for name in ("manifest.json", *manifest.files)),
    ]
    generated = {
        Path("requirements.lock"): _runtime_lock(root),
        KB / "current.json": json.dumps({"kb_version": version}).encode(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        package = Path(temp) / "space"
        for path in [*paths, *generated]:
            target = package / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(generated[path] if path in generated else _read(root, path))
        allow = "".join(f"!{p.as_posix()}\n" for p in sorted([*paths, *generated]))
        (package / ".dockerignore").write_bytes(_read(root, Path(".dockerignore")) + allow.encode())
        if load_current(package / KB).manifest != manifest:
            raise KnowledgeError("知识包在导出期间发生变化")
        # 子进程仅使用发布目录和已安装依赖。缺少模块或提示词时在上传前中止。
        subprocess.run(
            [
                sys.executable,
                "-BEs",
                "-c",
                "from backend.app.main import app, configured_variant; "
                "assert configured_variant() == 'A4' and app.openapi_url is None",
            ],
            env={"EDUDESK_PUBLIC": "1", "EDUDESK_VARIANT": "A4"},
            cwd=package,
            check=True,
        )
        package.rename(output)
    return version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/space")
    parser.add_argument("--build-frontend", action="store_true", help="用本地依赖重新编译前端")
    args = parser.parse_args()
    if args.build_frontend:
        subprocess.run(["npm", "--offline", "run", "build"], cwd=ROOT / "frontend", check=True)
    version = export(args.output)
    print(f"已导出 {version} 至 {args.output}")


if __name__ == "__main__":
    main()
