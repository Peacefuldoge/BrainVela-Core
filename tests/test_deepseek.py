"""Offline checks for the optional DeepSeek endpoint, using the real SDK request builder."""
import json

import httpx
import pytest

from eeg_agent.model import QwenModel


def test_deepseek_credentials_and_tool_calls(monkeypatch):
    monkeypatch.setenv("BRAINVELA_LLM_API_KEY", "local-only")
    monkeypatch.setenv("BRAINVELA_DEEPSEEK_API_KEY", "")
    url = "https://api.deepseek.com"
    with pytest.raises(ValueError, match="DEEPSEEK"):
        QwenModel(model="deepseek-flash", base_url=url)

    def send(self, request, **kwargs):
        assert str(request.url) == url + "/chat/completions"
        assert request.headers["authorization"] == "Bearer cloud-test"
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-flash"
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["tools"][0]["function"]["name"] == "inspect_eeg"
        call = {"id": "call_1", "type": "function",
                "function": {"name": "inspect_eeg", "arguments": "{}"}}
        return httpx.Response(200, request=request, json={
            "id": "test", "model": payload["model"], "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": "", "tool_calls": [call]}}],
        })

    monkeypatch.setenv("BRAINVELA_DEEPSEEK_API_KEY", "cloud-test")
    monkeypatch.setattr(httpx.Client, "send", send)
    model = QwenModel(model="deepseek-flash", base_url=url)
    reply = model.react([("user", "synthetic")], [
        {"type": "function", "function": {"name": "inspect_eeg", "parameters": {"type": "object"}}}
    ])
    assert reply.tool_calls[0]["name"] == "inspect_eeg"
    local = QwenModel(model="qwen4", base_url="http://127.0.0.1:8000/v1")
    assert local.chat.openai_api_key.get_secret_value() == "local-only"


def test_deepseek_stream_chat(tmp_path, monkeypatch):
    from eeg_agent import EEGSession

    def send(self, request, **kwargs):
        assert request.url.host == "api.deepseek.com"
        assert request.headers["authorization"] == "Bearer synthetic-key"
        body = json.loads(request.content)
        assert body["stream"] and body["model"] == "deepseek-v4-pro"
        chunks = [
            {"id": "s", "model": body["model"], "created": 1, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": "test"},
                          "finish_reason": "stop"}]}
        ]
        data = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, request=request, headers={"Content-Type": "text/event-stream"},
                              content=data.encode())

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.delenv("BRAINVELA_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("EEG_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-key")
    session = EEGSession(data_root=tmp_path, output_root=tmp_path / "out", model="deepseek-v4-pro",
                         base_url="https://api.deepseek.com")
    assert session.chat("synthetic") == "test"
