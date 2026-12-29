"""知识库检查、复核、发布与重载。只有 --publish --live 可以调用向量服务。"""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from .app.config import KNOWLEDGE_ROOT, KNOWLEDGE_SOURCE, ConfigurationError, load_settings
from .app.knowledge.build import BATCH_SIZE, DEFAULT_LIMIT, build, prepare, read_sections
from .app.knowledge.facts import approve_facts
from .app.knowledge.schemas import KnowledgeError
from .app.knowledge.store import load_current
from .app.models import ModelClient, ModelError


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=KNOWLEDGE_SOURCE)
    parser.add_argument("--root", type=Path, default=KNOWLEDGE_ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="只读检查来源、向量复用计划和输入规模")
    mode.add_argument("--publish", action="store_true", help="验证后切换到新包")
    mode.add_argument(
        "--review", nargs="+", metavar="SECTION", help="确认列出的章节已经人工复核，更新 CSV"
    )
    mode.add_argument("--verify", action="store_true", help="只读重载当前包，无需密钥")
    parser.add_argument(
        "--confirm-removed",
        nargs="+",
        metavar="FACT",
        help="确认被撤下、迁移或原文未变却改写的事实编号",
    )
    parser.add_argument("--live", action="store_true", help="允许真实向量化，会计费")
    parser.add_argument(
        "--max-input-bytes", type=int, default=DEFAULT_LIMIT, help="本次新输入的 UTF-8 字节上限"
    )
    args = parser.parse_args()
    if args.live and not args.publish:
        parser.error("--live 只能和 --publish 一起使用")
    if args.confirm_removed and not (args.publish or args.check):
        parser.error("--confirm-removed 仅适用于检查和发布")
    return args


async def run(args: argparse.Namespace) -> dict:
    if args.review:
        approve_facts(args.source / "facts.csv", read_sections(args.source), set(args.review))
        return {"reviewed": args.review}
    if args.verify:
        snapshot = load_current(args.root)
        return {
            "kb_version": snapshot.manifest.kb_version,
            "shape": snapshot.vectors.shape,
            "facts": len(snapshot.facts),
            "calls": 0,
        }

    settings = load_settings()
    removed = set(args.confirm_removed or ())
    if args.check:
        plan = prepare(
            args.source,
            args.root,
            settings.embedding_model,
            settings.embedding_dimensions,
            confirm_removed=removed,
        )
        return {
            "documents": len(plan.manifest.doc_versions),
            "sections": len(plan.sections),
            "chunks": len(plan.chunks),
            "facts": len(plan.facts),
            "removed": plan.removed,
            "new_vectors": len(plan.missing),
            "input_bytes": plan.input_bytes,
            "planned_calls": (len(plan.missing) + BATCH_SIZE - 1) // BATCH_SIZE,
            "within_limit": plan.input_bytes <= args.max_input_bytes,
            "image_only": [s.section_id for s in plan.sections if s.image_only],
            "simulated_only": all(s.simulated for s in plan.sections),
        }
    client = ModelClient(settings)
    try:
        report = await build(
            args.source,
            args.root,
            client,
            confirm_removed=removed,
            max_input_bytes=args.max_input_bytes if args.live else 0,
        )
        return asdict(report)
    finally:
        await client.close()


def main() -> int:
    try:
        result = asyncio.run(run(arguments()))
    except (ConfigurationError, KnowledgeError, ModelError) as exc:
        print(exc)
        return 1
    except (OSError, ValueError):
        print("知识源、配置或文件系统异常，请检查输入。")
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
