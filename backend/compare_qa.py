"""固定模拟问题的成对联调。每道题交替 A0 / A1 的顺序，使用同一份已发布知识。"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from fastapi.testclient import TestClient

from .app.main import create_app
from .app.rag.pipeline import PROMPTS
from .check_qa import CASES, Case

QUESTIONS = CASES + (
    Case("帮我查一下专业版最多能有几名学生同时开麦？", "answered"),
    Case("帮我看看专业版能不能分组讨论？", "answered"),
    Case("主讲老师现在可以下载已结束课节的回放吗？", "answered"),
    Case("李老师的回放下载权限开通了吗？", "unknown"),
    Case("我们学校的试用还剩几天？", "unknown"),
    Case("帮我查一下李老师现在有没有下载权限？有权限的老师怎么把回放下载到电脑？", "partial"),
    Case("分组结束后还要重新输入教室号吗？", "answered"),
    Case("怎么申请试用？", "answered"),
)


def compare(path: Path) -> int:
    with ExitStack() as stack:
        clients = {v: stack.enter_context(TestClient(create_app(variant=v))) for v in ("A0", "A1")}
        snapshots = [c.app.state.snapshot for c in clients.values()]
        if not all(s and all(section.simulated for section in s.sections) for s in snapshots):
            print("需要就绪的模拟知识包，未发起问答。")
            return 1
        if len({s.manifest.kb_version for s in snapshots}) != 1:
            print("两组知识版本不同，未发起问答。")
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        output = stack.enter_context(path.open("x", encoding="utf-8"))
        for i, case in enumerate(QUESTIONS, 1):
            for v in ("A0", "A1") if i % 2 else ("A1", "A0"):
                resp = clients[v].post("/api/v1/ask", json={"question": case.question})
                data = resp.json()
                row = {
                    "case": i,
                    "case_count": len(QUESTIONS),
                    "question": case.question,
                    "prompt_version": PROMPTS[v],
                    "model": clients[v].app.state.settings.llm_model,
                    "expected_status": case.status,
                    "kb_version": data["kb_version"],
                    "request_id": data["request_id"],
                    "status": data["status"],
                    "reason": data["reason_code"],
                    "copy_text": data["copy_text"],
                    "sources": data["sources"],
                    "parts": data["parts"],
                    "fallback": bool(data["diagnostics"]["fallback_count"]),
                    **data["diagnostics"],
                }
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(i, v, row["status"], row["elapsed_ms"], flush=True)
                if resp.status_code in {429, 503, 504}:
                    print("服务暂不可用，停止后续调用，本次不计入成对评测。")
                    return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--live", required=True, action="store_true", help="发送固定模拟题，可能计费"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        return compare(args.output)
    except FileExistsError:
        parser.error("输出文件已存在，请为本轮另选文件名。")


if __name__ == "__main__":
    raise SystemExit(main())
