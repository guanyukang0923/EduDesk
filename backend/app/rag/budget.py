"""A2 只在能完成整轮时启动补查。模型调用串行，短查询在一次向量请求内批处理。"""

from dataclasses import dataclass, field
from time import perf_counter

from ..models import ModelError, ModelResult
from ..schemas import Diagnostics


@dataclass(frozen=True)
class Budget:
    deadline: float = field(default_factory=lambda: perf_counter() + 12)
    # 仅限制追查开销。首轮用量已经过大，或上游没有报告用量时停止追加生成。
    max_tokens: int = 12288
    final_output: int = 1024

    def remaining(self, minimum: float = 0.1) -> float:
        left = self.deadline - perf_counter()
        if left < minimum:
            raise ModelError("timeout")
        return left

    def check_generation(self, stats: Diagnostics, payload: str, instruction: str) -> None:
        self.remaining(1.5)
        # UTF-8 字节数是保守的分词成本估值，另为消息格式保留余量。
        estimated = len((payload + instruction).encode()) + 128 + self.final_output
        if (
            stats.generation_calls >= 2
            or stats.input_tokens is None
            or stats.output_tokens is None
            or stats.input_tokens + stats.output_tokens + estimated > self.max_tokens
        ):
            raise ModelError("budget_exhausted")


def _sum(previous: int | None, value: int | None, count: int) -> int | None:
    if count == 1:
        return value
    return None if previous is None or value is None else previous + value


def count_generation(stats: Diagnostics, result: ModelResult) -> None:
    stats.input_tokens = _sum(stats.input_tokens, result.input_tokens, stats.generation_calls)
    stats.output_tokens = _sum(stats.output_tokens, result.output_tokens, stats.generation_calls)
    stats.generation_ms = (stats.generation_ms or 0) + result.elapsed_ms


def count_embedding(stats: Diagnostics, result: ModelResult) -> None:
    stats.embedding_ms = (stats.embedding_ms or 0) + result.elapsed_ms
    stats.embedding_tokens = _sum(
        stats.embedding_tokens, result.input_tokens, stats.embedding_calls
    )
