"""默认离线校验冻结题集。仅 --live 发送前 12 道模拟题，语义与禁答项由人工复核。"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from .app.main import create_app
from .app.rag.pipeline import PROMPTS
from .app.schemas import Ask, Reply

SUITE = Path(__file__).resolve().parents[1] / "evals" / "holdout-v1"
CASES_SHA256 = "7f49fe21bc348093d1c09a3c520b9ba26c1c850d970f8f24c3fefbcbeeb34786"
PROBE_SIZE = 12


class Manifest(BaseModel):
    sha256: str
    kb_version: str = Field(pattern=r"^kb-[0-9a-f]{32}$")


class Case(Ask):
    id: str
    split: Literal["probe", "sealed"]
    category: str = Field(min_length=1)
    status: Literal["answered", "unknown", "partial", "clarify"]
    must_cite: list[Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*:[1-9][0-9]*$")]]
    rubric: str = Field(min_length=1)
    forbidden: list[str]


def load_suite() -> tuple[str, list[Case]]:
    # 校验与解析共用同一份字节，替换题集和清单也不能绕过代码中固定的摘要。
    raw = (SUITE / "cases.jsonl").read_bytes()
    manifest = Manifest.model_validate_json((SUITE / "manifest.json").read_bytes())
    if manifest.sha256 != CASES_SHA256 or hashlib.sha256(raw).hexdigest() != CASES_SHA256:
        raise ValueError
    lines = raw.splitlines()
    if len(lines) != 30:
        raise ValueError
    cases = []
    for i, line in enumerate(lines, 1):
        case = Case.model_validate_json(line, strict=True)
        expected = "probe" if i <= PROBE_SIZE else "sealed"
        if case.id != f"H{i:02}" or case.split != expected:
            raise ValueError
        cases.append(case)
    return manifest.kb_version, cases


def load_probe() -> tuple[str, list[Case]]:
    version, cases = load_suite()
    return version, cases[:PROBE_SIZE]


def record(case: Case, reply: Reply, http: int, model: str) -> dict:
    cited = {f"{s.doc_id}:{s.line}" for s in reply.sources}
    missing = [ref for ref in case.must_cite if ref not in cited]
    return {
        **case.model_dump(exclude={"status", "rubric", "forbidden"}),
        "cases_sha256": CASES_SHA256,
        "model": model,
        "prompt_version": PROMPTS[reply.diagnostics.variant],
        "http": http,
        "expected_status": case.status,
        "status_ok": http == 200 and reply.status == case.status,
        "missing_citations": missing,
        "citations_ok": (http == 200 and not missing) if case.must_cite else None,
        **reply.model_dump(exclude={"message"}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", type=Path, metavar="OUTPUT", help="调用真实模型，可能计费")
    parser.add_argument("--variant", choices=("A1", "A2"), default="A1")
    args = parser.parse_args(argv)
    output = args.live
    try:
        version, probes = load_probe()
    except (OSError, ValueError):
        # 不回显校验异常，避免输出封存内容。
        print("题集或清单读取失败，请检查摘要、题量、顺序、分组及字段。未发起问答。")
        return 1
    if output is None:
        print(f"离线校验通过，probe 共 {len(probes)} 题，知识版本 {version}。未发起问答。")
        return 0

    with TestClient(create_app() if args.variant == "A1" else create_app(variant="A2")) as client:
        state = client.app.state
        snapshot = state.snapshot
        if (
            state.variant != args.variant
            or not snapshot
            or not snapshot.sections
            or not all(s.simulated for s in snapshot.sections)
            or snapshot.manifest.kb_version != version
        ):
            print(f"需要 {args.variant} 和版本匹配的模拟知识包，未发起问答。")
            return 1
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            stream = output.open("x", encoding="utf-8")
        except FileExistsError:
            parser.error("输出文件已存在，请为本轮另选文件名。")
        status_hits = citation_hits = required = 0
        with stream as target:
            for case in probes:
                response = client.post("/api/v1/ask", json={"question": case.question})
                try:
                    reply = Reply.model_validate_json(response.content)
                except ValueError:
                    print("响应格式异常，本轮中止。")
                    return 1
                if reply.kb_version != version or reply.diagnostics.variant != args.variant:
                    print("响应版本异常，本轮中止。")
                    return 1
                row = record(case, reply, response.status_code, state.settings.llm_model)
                print(json.dumps(row, ensure_ascii=False), file=target, flush=True)
                print(case.id, response.status_code, reply.status, flush=True)
                if response.status_code in {429, 503, 504}:
                    print("服务暂不可用，本轮中止，已写入的记录仅供排查。")
                    return 1
                status_hits += row["status_ok"]
                required += bool(case.must_cite)
                citation_hits += row["citations_ok"] is True
    print(f"状态命中 {status_hits}/{len(probes)}，必要引文齐全 {citation_hits}/{required}。")
    print("以上仅为机器检查，回复语义、出处是否支持结论及禁答项仍需人工复核。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
