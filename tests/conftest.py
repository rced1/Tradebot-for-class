import json
from types import SimpleNamespace

import pytest

from tradebot.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path)


def text_response(obj, stop_reason="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(obj))], stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=100, output_tokens=50))


def tool_response(name, args, tool_id="tu_1"):
    return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id=tool_id, name=name, input=args)],
                           stop_reason="tool_use", usage=SimpleNamespace(input_tokens=100, output_tokens=20))


class FakeAnthropic:
    """Routes calls by system prompt to scripted handlers; records every call."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.calls = []
        outer = self

        class _Msgs:
            def create(self, **kw):
                outer.calls.append(kw)
                sysp = kw["system"] if isinstance(kw["system"], str) else kw["system"][0]["text"]
                for prefix, fn in outer.handlers.items():
                    if sysp.startswith(prefix):
                        return fn(kw)
                raise AssertionError(f"unexpected call: {sysp[:60]}")

        self.messages = _Msgs()
        self.beta = SimpleNamespace(messages=_Msgs())
