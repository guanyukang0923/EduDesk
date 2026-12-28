"""显式执行的模型连通性检查。只提交固定的模拟短文本，不读取客户记录。"""

import argparse
import asyncio
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.config import ConfigurationError, load_settings
from backend.app.models import ModelClient, ModelError

# 直接摘自两篇模拟手册，均为没有 facts 标注的操作段落。
PASSAGES = {
    "TR-01": "机构管理员在网页管理端打开「课程管理」，选择要转交的课程，点击「转交课程」。",
    "RP-01": "有下载权限的教师可在回放播放页选择「更多」中的「下载到本地」。",
}
QUESTION = "老师有权限，想把课程回放下载到本地，入口在哪？"


class ProbeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "unknown"]
    answer: str = Field(min_length=1)
    sources: list[str]


async def check_embedding(client: ModelClient) -> None:
    # 同一模型和向量空间。把两个片段和一个查询放在一次请求里，限制验证成本。
    result = await client.embed([*PASSAGES.values(), QUESTION])
    documents, query = result.data[:-1], result.data[-1]
    scores = documents @ query
    top = list(PASSAGES)[int(scores.argmax())]
    print(
        json.dumps(
            {
                "probe": "embedding",
                "elapsed_ms": result.elapsed_ms,
                "tokens": result.input_tokens,
                "shape": result.data.shape,
                "scores": {k: round(float(s), 5) for k, s in zip(PASSAGES, scores, strict=True)},
                "first": top,
            }
        )
    )
    if top != "RP-01" or scores[0] == scores[1]:
        raise ModelError("unexpected_ranking")


async def check_chat(client: ModelClient) -> None:
    instruction = (
        "只依据给定原文作答。返回三个字段：status、answer、sources。"
        "资料足够时 status 为 answered，answer 用一句中文保留原文中的操作名称，"
        "sources 为依据的原文编号数组。无法回答时 status 为 unknown，"
        "answer 只填“不知道”，sources 为空数组。\n"
        + "\n".join(f"{key} {value}" for key, value in PASSAGES.items())
    )
    for question, expected in [(QUESTION, "answered"), ("回放文件可以保存几天？", "unknown")]:
        result = await client.generate_json(instruction, question, ProbeAnswer, max_tokens=160)
        answer = result.data
        print(
            json.dumps(
                {
                    "probe": expected,
                    "elapsed_ms": result.elapsed_ms,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "status": answer.status,
                }
            )
        )
        if expected == "answered":
            valid = answer.sources == ["RP-01"] and all(
                term in answer.answer for term in ("更多", "下载到本地")
            )
        else:
            valid = not answer.sources and answer.answer.strip("。 ") == "不知道"
        if answer.status != expected or not valid:
            raise ModelError(f"unexpected_{expected}_result")


async def run(target: str) -> int:
    client = ModelClient(load_settings())
    failed = False
    try:
        for name, check in (("chat", check_chat), ("embedding", check_embedding)):
            if target in ("all", name):
                try:
                    await check(client)
                except ModelError as exc:
                    print(f"{name}: {exc}")
                    failed = True
    finally:
        await client.close()
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        choices=("chat", "embedding", "all"),
        required=True,
        help="调用实际接口，会消耗额度或产生费用",
    )
    args = parser.parse_args()
    try:
        return asyncio.run(run(args.live))
    except ConfigurationError as exc:
        print(exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
