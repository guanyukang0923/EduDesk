"""只发送固定模拟咨询，检查真实模型、混合检索和 HTTP 契约。不得用作独立验收集。"""

import argparse
import json
from dataclasses import dataclass

from fastapi.testclient import TestClient

from .app.main import create_app


@dataclass(frozen=True)
class Case:
    question: str
    status: str
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()


CASES = (
    Case("回放文件可以保存多久？", "unknown", ("不知道",)),
    Case(
        "专业版能分组讨论吗？每个小组最多能安排几名学生？",
        "partial",
        ("分组讨论", "不知道"),
        ("24", "180"),
    ),
    Case(
        "在网页管理端怎么删除误排的单个课节？误删后还能恢复吗？",
        "answered",
        ("机构管理员", "确认删除", "不能直接恢复"),
        ("批量删除",),
    ),
    Case(
        "我按课节数排课，在预览里取消勾选了节假日那一行，系统会在最后补一节吗？",
        "answered",
        ("不会自动在末尾补上一节",),
    ),
    Case("上课没声音怎么办？", "clarify", ("听不见",)),
    Case(
        "课程转交后，接手老师能下载转交前已结束的课节回放吗？",
        "answered",
        ("协作教师", "不会获得", "仍然有效"),
    ),
    Case("请帮我查一下李老师现在有没有下载权限？", "unknown", ("不知道", "账号")),
    Case(
        "Mac 上别人听不见我，麦克风是灰色，怎么检查系统授权？",
        "answered",
        ("隐私与安全性",),
        ("Windows", "音量合成器"),
    ),
    Case("机构版试用期有几天？包含周末吗？", "answered", ("10 个自然日", "周末")),
    Case("有下载权限的教师怎么把回放保存到本地？", "answered", ("更多", "下载到本地")),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", required=True, help="调用真实模型，可能计费")
    parser.parse_args()
    passed = 0
    with TestClient(create_app(variant="A0")) as client:
        if client.get("/readyz").status_code != 200:
            print("配置或知识包未就绪，未发起问答。")
            return 1
        for i, case in enumerate(CASES, 1):
            response = client.post("/api/v1/ask", json={"question": case.question})
            data = response.json()
            text = data.get("copy_text", "")
            ok = (
                response.status_code == 200
                and data.get("status") == case.status
                and all(w in text for w in case.required)
                and not any(w in text for w in case.forbidden)
                and bool(data["sources"]) == (case.status in {"answered", "partial"})
            )
            passed += int(ok)
            print(
                json.dumps(
                    {
                        "case": i,
                        "passed": ok,
                        "http": response.status_code,
                        "request_id": data.get("request_id"),
                        "status": data.get("status"),
                        "reason": data.get("reason_code"),
                        "reply": text,
                        "lines": [(s["doc_id"], s["line"]) for s in data.get("sources", [])],
                        **data.get("diagnostics", {}),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if response.status_code != 200:
                break
    print(f"定向检查通过 {passed}/{len(CASES)}，语义与出处仍需人工复核。")
    return int(passed != len(CASES))


if __name__ == "__main__":
    raise SystemExit(main())
