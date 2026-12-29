"""三篇模拟手册的离线切分对照。可额外实测全库向量。只检查原文，不评判回答。"""

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from .app.config import ConfigurationError, load_settings
from .app.knowledge.chunking import VECTOR_REVISION, platforms, tokenize
from .app.knowledge.schemas import KnowledgeError, file_hash
from .app.knowledge.store import Snapshot, load_current
from .app.models import ModelClient, ModelError

PROJECT = Path(__file__).resolve().parents[1]
ARTICLES = ("articles/audio.md", "articles/lessons.md", "articles/plans.md")
WIDTH, OVERLAP, BUDGET = 450, 50, 1500


@dataclass(frozen=True)
class Case:
    question: str
    required: tuple[str, ...]
    distractors: tuple[str, ...]


CASES = (
    Case(
        "谁能在网页管理端删除单个课节，怎么删，误删能恢复吗？",
        (
            "仅机构管理员可删除尚未开始的课节",
            "在「更多」中选择「删除」",
            "已删除的课节不能直接恢复",
        ),
        ("批量删除", "待删除清单"),
    ),
    Case(
        "Windows 11 麦克风是灰色，别人听不见我，如何排查、授权和复测？",
        ("重新连接耳麦", "允许桌面应用访问你的麦克风", "请对方试听"),
        ("苹果菜单", "音量合成器"),
    ),
    Case(
        "Mac 上麦克风灰色，别人听不见我，怎么检查设备、系统权限和复测？",
        ("重新连接耳麦", "允许「云课台」访问", "请对方试听"),
        ("允许桌面应用访问你的麦克风", "音量合成器"),
    ),
    Case(
        "专业版支持分组讨论吗？老师能随机分组吗？",
        ("专业版支持分组讨论", "让系统随机分组"),
        ("课堂投票", "自动回到主教室"),
    ),
    Case(
        "排课预览显示教师冲突该怎么处理，勾选冲突行还能提交吗？",
        ("教师冲突", "改到空闲时段后重新检查", "就不能提交这一批课节"),
        ("仅此课节", "确认删除"),
    ),
)


def fixed_windows(snapshot: Snapshot):
    """从同版 Markdown 去掉文首元数据，保留标题、FAQ 问句和文内换行。"""
    for name in ARTICLES:
        path = PROJECT / "knowledge" / name
        if snapshot.manifest.sources.get(name) != file_hash(path):
            raise KnowledgeError(f"快照与本地手册 {name} 不一致")
        body = path.read_text(encoding="utf-8-sig").split("\n---\n", 1)[1].strip()
        for start in range(0, len(body), WIDTH - OVERLAP):
            text = body[start : start + WIDTH]
            yield f"{path.stem}@{start}", text, text
            if start + WIDTH >= len(body):
                break


def compare(snapshot: Snapshot) -> None:
    terms = snapshot.manifest.terms
    selected = {s.section_id for s in snapshot.sections if s.source_file in ARTICLES}
    fixed = list(fixed_windows(snapshot))
    structured = [
        (c.chunk_id, c.retrieval_text, c.original_text)
        for c in snapshot.chunks
        if c.section_id in selected
    ]
    # 手册改版后，旧短语失效不能算作检索失败或干扰消失。
    source = "\n".join(
        line for s in snapshot.sections if s.section_id in selected for line in s.lines
    )
    for case in CASES:
        for phrase in case.required + case.distractors:
            if phrase not in source:
                raise KnowledgeError(f"当前原文缺少评测短语，请复核用例「{phrase}」")
    print(f"{snapshot.manifest.kb_version} · BM25 Top1 · 同分取文档顺序靠前者")
    # 第四组是看到第三组误召回后的定向回归。只排除标题明确限定到另一平台的条目。
    applicable = {s.section_id: platforms(" ".join(s.heading_path)) for s in snapshot.sections}
    for title, rows, expand, filter_platform in (
        (f"固定 {WIDTH} 字符，重叠 {OVERLAP}", fixed, False, False),
        ("按结构切分", structured, False, False),
        (f"按结构切分并展开，预算 {BUDGET} 字符", structured, True, False),
        ("按结构切分、排除明确冲突的平台并展开（定向回归）", structured, True, True),
    ):
        print(f"\n{title}（{len(rows)} 个候选）")
        index = BM25Okapi([tokenize(search_text, terms) for _, search_text, _ in rows])
        covered = noisy = total = 0
        for case in CASES:
            scores = index.get_scores(tokenize(case.question, terms))
            if filter_platform and (wanted := platforms(case.question)):
                for i, (key, _, _) in enumerate(rows):
                    available = applicable[snapshot.original(key).section_id]
                    if available and wanted.isdisjoint(available):
                        scores[i] = float("-inf")
            key, _, text = rows[scores.argmax()]
            complete = True
            if expand:
                context = snapshot.expand(key, budget=BUDGET)
                text = "\n".join(p.text for p in context.parts)
                complete = context.complete
            missing = [s for s in case.required if s not in text]
            extra = [s for s in case.distractors if s in text]
            covered += complete and not missing
            noisy += bool(extra)
            total += len(text)
            print(f"  {case.question} → {key}（{len(text)} 字符）")
            if not complete:
                print("    展开不完整，不计入完整题数")
            print(f"    缺失 {', '.join(missing) or '无'}  干扰 {', '.join(extra) or '无'}")
        count = len(CASES)
        print(
            f"必要证据完整 {covered}/{count}  混入指定干扰 {noisy}/{count}  "
            f"平均上下文 {total / count:.1f} 字符"
        )


async def check_vectors(snapshot: Snapshot) -> None:
    """在当前整个向量矩阵上检查五道固定模拟题，单独汇报，避免与三篇手册的 BM25 对照混算。"""
    settings = load_settings()
    manifest = snapshot.manifest
    if (
        settings.embedding_model != manifest.embedding_model
        or settings.embedding_dimensions != manifest.dimensions
        or manifest.vector_revision != VECTOR_REVISION
    ):
        raise KnowledgeError("向量配置不匹配，未发送")
    client = ModelClient(settings)
    try:
        result = await client.embed([case.question for case in CASES])
    finally:
        await client.close()
    print(f"全库向量 Top1，输入 {result.input_tokens} Token，请求耗时 {result.elapsed_ms} ms")
    covered = 0
    for case, query in zip(CASES, result.data, strict=True):
        scores = snapshot.vectors @ query
        index = int(scores.argmax())
        key = snapshot.chunks[index].chunk_id
        context = snapshot.expand(key, budget=BUDGET)
        text = "\n".join(p.text for p in context.parts)
        ok = context.complete and all(term in text for term in case.required)
        covered += ok
        print(f"  {case.question} → {key}  {scores[index]:.4f}  必要证据完整 {ok}")
    print(f"全库向量首条展开后必要证据完整 {covered}/{len(CASES)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=PROJECT / "artifacts/knowledge")
    parser.add_argument(
        "--live-vectors", action="store_true", help="额外向量化五道固定问题，会计费"
    )
    args = parser.parse_args()
    try:
        snapshot = load_current(args.root)
        compare(snapshot)
        if args.live_vectors:
            asyncio.run(check_vectors(snapshot))
    except (ConfigurationError, ModelError, KnowledgeError, OSError) as exc:
        parser.error(str(exc))
