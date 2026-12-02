import json
from types import SimpleNamespace

import httpx
import pytest

from app.agent import SecondBrainAgent
from app.audio import transcribe_voice_note
from app.links import LinkFetchError, extract_first_url, fetch_webpage_text
from app.schemas import parse_whatsapp_payload
from tests.test_agent import FakeLLMClient
from tests.test_memory import make_test_store


def test_parse_whatsapp_audio_payload():
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.aud_1",
                        "from": "919876543210",
                        "timestamp": "1700000010",
                        "type": "audio",
                        "audio": {"id": "media_voice_42"},
                    }]
                }
            }]
        }]
    }
    parsed = parse_whatsapp_payload(payload)
    assert len(parsed) == 1
    assert parsed[0].msg_type == "audio"
    assert parsed[0].media_id == "media_voice_42"


@pytest.mark.asyncio
async def test_transcribe_voice_note_with_mock_groq():
    class FakeTranscriptions:
        async def create(self, **kwargs):
            assert kwargs["file"][0] == "voice_note.ogg"
            return SimpleNamespace(text="Viva on 28th Nov, printed report leke aana")

    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=FakeTranscriptions()))
    transcript = await transcribe_voice_note(
        audio_bytes=b"OggS-fake-audio",
        mime_type="audio/ogg; codecs=opus",
        groq_client=fake_client,
    )
    assert "Viva on 28th Nov" in transcript


@pytest.mark.asyncio
async def test_link_extraction_ssrf_guard_and_fetch():
    assert extract_first_url("Read this https://example.com/langgraph.") == "https://example.com/langgraph"
    assert extract_first_url("no links here") is None

    with pytest.raises(LinkFetchError):
        await fetch_webpage_text("http://127.0.0.1:8000/secret")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><head><title>LangGraph Guide</title><style>body{}</style></head>"
            "<body><h1>Agents</h1><p>Build stateful AI graphs.</p></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        title, body = await fetch_webpage_text("https://example.com/langgraph", http_client=mock_http)

    assert title == "LangGraph Guide"
    assert "Build stateful AI graphs." in body
    assert "body{}" not in body


@pytest.mark.asyncio
async def test_agent_voice_link_my_saves_and_feedback(tmp_path):
    store = make_test_store()
    feedback_file = tmp_path / "feedback.jsonl"

    class Phase2FakeLLM(FakeLLMClient):
        async def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
            if "summarize this saved webpage" in system_prompt.lower():
                return json.dumps({
                    "title": "LangGraph Agents Guide",
                    "summary": "A guide to building stateful AI workflows with LangGraph.",
                })
            return await super().complete(system_prompt, user_prompt, temperature)

    async def fake_link_fetcher(url: str):
        return "LangGraph Guide", "Build stateful AI workflows with LangGraph."

    agent = SecondBrainAgent(
        memory_store=store,
        llm_client=Phase2FakeLLM(),
        link_fetcher=fake_link_fetcher,
        feedback_path=str(feedback_file),
    )

    # 1. Voice note save
    voice_reply, _ = await agent.handle_message(
        user_id="u_phase2",
        msg_type="audio",
        text="Viva on 28th Nov, bring printed report",
    )
    assert voice_reply.startswith("Saved voice note:")

    # 2. Link save
    link_reply, _ = await agent.handle_message(
        user_id="u_phase2",
        msg_type="text",
        text="Check this out https://example.com/langgraph",
    )
    assert link_reply == "Saved link: LangGraph Agents Guide"

    # 3. my saves command
    list_reply, _ = await agent.handle_message(
        user_id="u_phase2",
        msg_type="text",
        text="my saves",
    )
    assert "LangGraph Agents Guide" in list_reply

    # 4. feedback command
    fb_reply, _ = await agent.handle_message(
        user_id="u_phase2",
        msg_type="text",
        text="feedback please add PDF support",
    )
    assert "Thanks for the feedback" in fb_reply
    logged = json.loads(feedback_file.read_text(encoding="utf-8").strip())
    assert logged["message"] == "please add PDF support"
    assert logged["user_id"] == "u_phase2"
