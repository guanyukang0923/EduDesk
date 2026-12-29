"""仅回放第二轮模拟题的措辞校验，不运行服务、检索、模型或真实数据查询。"""

import json
import re
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from backend.app.rag import drafting
from backend.app.rag.evidence import _plain
from backend.app.schemas import DraftPlan

ROOT = Path(__file__).parent


def faithful(texts, original):
    # 固定第二轮口径，不使用后续增加的从句礼貌词变换。
    return drafting._edit_issue(texts, original, polite=False) is None


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def inspect_case(answer, sample, *, verify=False):
    """只计算有草稿的行。自动补齐的上下文不计回退，跨行共引只计一条草稿。"""
    plan = DraftPlan(choices=sample["choices"])
    sources = {s["id"]: _plain(s["original"]) for s in answer["sources"]}
    parts = {p["target"]: p for p in answer["parts"]}
    rejected = set()
    targets = set()
    for choice in plan.choices:
        groups = defaultdict(list)
        for i, claim in enumerate(choice.claims):
            for ref in claim.refs:
                groups[ref].append((i, claim))
        for ref, proposals in groups.items():
            texts = [p.text for _, p in proposals]
            multi = any(len(p.refs) != 1 for _, p in proposals)
            failed = multi or not faithful(texts, sources[ref])
            if failed:
                targets.add(choice.target)
                rejected.update((choice.target, i) for i, _ in proposals)
            if verify:
                actual = [c for c in parts[choice.target]["claims"] if ref in c["refs"]]
                assert [c["text"] for c in actual] == ([sources[ref]] if failed else texts)
                if failed:
                    assert all(c["mode"] == "original" for c in actual)
    if verify:
        assert len(targets) == answer["fallback_count"]
    return len(targets), len(rejected)


def replay(answers, samples, *, verify=False):
    cases = []
    targets = claims = 0
    for sample in samples:
        case = sample["case"]
        t, c = inspect_case(answers[case], sample, verify=verify)
        if t:
            cases.append(case)
        targets += t
        claims += c
    print(f"回退题号 {cases}，子问 {targets}，草稿 {claims}")


def probes(answers):
    # 两条额外构造的对照输入，不计入实际样本。只截一句，观察是否丢弃重要分支。
    preview = _plain(next(s["original"] for s in answers[4]["sources"] if s["line"] == 40))
    return_rule = _plain(answers[17]["sources"][0]["original"])
    for name, source, idx in [("预览结论", preview, -1), ("仅保留在线分支", return_rule, 0)]:
        sentence = drafting._sentences(source)[idx]
        print(name, "接受" if faithful([sentence], source) else "回退")


def main():
    answers = {r["case"]: r for r in rows("answers.jsonl") if r["variant"] == "A1"}
    samples = rows("drafts.jsonl")
    assert sorted(s["case"] for s in samples) == sorted(
        i for i, r in answers.items() if r["fallback"]
    )
    print("当前校验")
    replay(answers, samples, verify=True)
    probes(answers)
    print("仅关闭保护行必须保留全部句子的约束")
    with patch.object(drafting, "_PROTECTED", re.compile(r"(?!)")):
        replay(answers, samples)
        probes(answers)
    print("仅允许逗号后在“先”前补一个“请”")
    normal = drafting._normal
    with patch.object(drafting, "_normal", lambda s: normal(s).replace(",请先", ",先")):
        replay(answers, samples)
        probes(answers)


if __name__ == "__main__":
    main()
