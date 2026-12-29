"""校验命令的离线默认行为。"""

import sys
from pathlib import Path

import pytest

from backend import build_knowledge, compare_chunks
from backend.app.knowledge.build import build
from backend.app.knowledge.chunking import platforms
from backend.app.knowledge.store import load_current

SOURCE = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.mark.parametrize(
    "flags", [[], ["--p", "--l"], ["--check", "--live"], ["--publish", "--verify"]]
)
def test_cli_disallows_implicit_billing(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["build_knowledge", *flags])
    with pytest.raises(SystemExit) as error:
        build_knowledge.arguments()
    assert error.value.code == 2


def test_publish_without_live_never_sends(monkeypatch, tmp_path, capsys, mock_embedder):
    class Client:
        settings = mock_embedder.settings

        def __init__(self, settings):
            pass

        async def embed(self, texts):
            pytest.fail("未明确打开真实调用")

        async def close(self):
            pass

    monkeypatch.setattr(build_knowledge, "load_settings", lambda: mock_embedder.settings)
    monkeypatch.setattr(build_knowledge, "ModelClient", Client)
    monkeypatch.setattr(sys, "argv", ["build_knowledge", "--root", str(tmp_path), "--publish"])
    assert build_knowledge.main() == 1
    assert "未发送" in capsys.readouterr().out
    assert not (tmp_path / "current.json").exists()


def test_platform_evidence():
    assert platforms("电脑端怎么看") == set()
    assert platforms("苹果电脑的麦克风") == {"mac"}
    assert platforms("Mac 和 Windows 11 有区别吗") == {"windows", "mac"}
    assert platforms("MacOS 桌面版") == {"mac"}


@pytest.mark.anyio
async def test_fixed_regression_set_is_executable(tmp_path, mock_embedder, capsys):
    await build(SOURCE, tmp_path, mock_embedder)
    mock_embedder.calls.clear()
    compare_chunks.compare(load_current(tmp_path))
    output = capsys.readouterr().out
    assert output.count("平均上下文") == 4
    assert "必要证据完整 5/5  混入指定干扰 0/5" in output.split("定向回归")[-1]
    assert mock_embedder.calls == []
