"""Gemini token accounting: thinking tokens are part of output_tokens and reported separately (offline, no network)."""
from agr import llm


class _Resp:
    status_code = 200
    text = ""

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def _fake_post(captured, finish="STOP"):
    def post(url, params=None, json=None, timeout=None):
        captured["body"] = json
        return _Resp({"candidates": [{"finishReason": finish, "content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": '{"a": 1}'}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 300}})
    return post


def test_thinking_tokens_counted(monkeypatch):
    cap = {}
    monkeypatch.setattr(llm.requests, "post", _fake_post(cap))
    monkeypatch.setattr(llm, "_KEYS", ["k"])
    status, (text, tin, tout, think, finish) = llm._gemini("q", None, "m", True, 0.0, 500)
    assert status == "ok" and text == '{"a": 1}'
    assert (tin, tout, think, finish) == (100, 320, 300, "")
    assert "thinkingConfig" not in cap["body"]["generationConfig"] or llm.THINKING_LEVEL


def test_thinking_level_and_output_allowance(monkeypatch):
    cap = {}
    monkeypatch.setattr(llm.requests, "post", _fake_post(cap, finish="MAX_TOKENS"))
    monkeypatch.setattr(llm, "_KEYS", ["k"])
    monkeypatch.setattr(llm, "THINKING_LEVEL", "low")
    monkeypatch.setattr(llm, "MAX_OUT_EXTRA", 1000)
    status, (_, _, _, _, finish) = llm._gemini("q", None, "m", True, 0.0, 500)
    gc = cap["body"]["generationConfig"]
    assert gc["thinkingConfig"] == {"thinkingLevel": "low"} and gc["maxOutputTokens"] == 1500
    assert finish == "MAX_TOKENS"


def test_key_vars_restrict_the_pool(monkeypatch):
    monkeypatch.setenv("GEMINI_KEY_VARS", "gemini_api_key_paid")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid-key")
    monkeypatch.setenv("GEMINI_API_KEY2", "free-key")
    assert llm._gemini_keys() == ["paid-key"]
    monkeypatch.setenv("GEMINI_KEY_VARS", "NO_SUCH_VAR")
    import pytest
    with pytest.raises(RuntimeError):
        llm._gemini_keys()
