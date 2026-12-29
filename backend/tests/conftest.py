"""所有索引测试使用本地确定性向量，不接触开发者配置。"""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.models import ModelResult


class FakeEmbedder:
    def __init__(self):
        self.settings = SimpleNamespace(embedding_model="test-vector", embedding_dimensions=3)
        self.calls = []

    async def embed(self, texts):
        self.calls.append(texts)
        rows = [
            np.random.default_rng(sum(text.encode())).normal(
                size=self.settings.embedding_dimensions
            )
            for text in texts
        ]
        matrix = np.asarray(rows, dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return ModelResult(matrix, 1, len(texts))


@pytest.fixture
def mock_embedder():
    return FakeEmbedder()


@pytest.fixture
def anyio_backend():
    return "asyncio"
