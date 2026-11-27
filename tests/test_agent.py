import json
import pytest

from app.agent import SecondBrainAgent
from tests.test_memory import make_test_store


class FakeLLMClient:
    """Deterministic fake LLM for offline LangGraph unit tests."""

    async def complete(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        if "intent router" in system_prompt.lower():
            lower = user_prompt.lower()
            if lower.startswith("forget ") or lower.startswith("delete "):
                return json.dumps(
                    {"intent": "delete", "time_range": "all", "search_query": user_prompt}
                )
            if "?" in lower or lower.startswith("what ") or lower.startswith("find "):
                return json.dumps(
                    {"intent": "search", "time_range": "all", "search_query": user_prompt}
                )
            return json.dumps(
                {"intent": "save", "time_range": "all", "search_query": user_prompt}
            )

        if "4-to-12 word title" in system_prompt.lower():
            return "Wi-Fi password for the flat"

        # Answer synthesis prompt
        return f"Found in your notes:\n{user_prompt.split('Saved memories:', 1)[-1].strip()}"


@pytest.mark.asyncio
async def test_agent_save_and_search_flow():
    store = make_test_store()
    agent = SecondBrainAgent(memory_store=store, llm_client=FakeLLMClient())

    save_reply, save_media = await agent.handle_message(
        user_id="919800000001",
        msg_type="text",
        text="Landlord sent wifi password Flat302@2026",
    )
    assert save_reply == "Saved: Wi-Fi password for the flat"
    assert save_media is None

    search_reply, _ = await agent.handle_message(
        user_id="919800000001",
        msg_type="text",
        text="What was the wifi password?",
    )
    assert "Flat302@2026" in search_reply


@pytest.mark.asyncio
async def test_agent_image_save_and_source_retrieval():
    store = make_test_store()
    agent = SecondBrainAgent(memory_store=store, llm_client=FakeLLMClient())

    reply, _ = await agent.handle_message(
        user_id="919800000002",
        msg_type="image",
        text="Hostel fee amount is Rs 45000 due on 10 Dec",
        image_summary="Hostel fee details screenshot",
        media_id="media_hostel_123",
    )
    assert reply == "Saved: Hostel fee details screenshot"

    search_reply, source_media = await agent.handle_message(
        user_id="919800000002",
        msg_type="text",
        text="Find the hostel fee details",
    )
    assert "45000" in search_reply
    assert source_media == "media_hostel_123"


@pytest.mark.asyncio
async def test_agent_delete_and_chat_routes():
    store = make_test_store()
    agent = SecondBrainAgent(memory_store=store, llm_client=FakeLLMClient())

    chat_reply, _ = await agent.handle_message(
        user_id="919800000003", msg_type="text", text="hi"
    )
    assert "WhatsApp Second Brain" in chat_reply

    await agent.handle_message(
        user_id="919800000003",
        msg_type="text",
        text="Wifi password is TempPass99",
    )
    del_reply, _ = await agent.handle_message(
        user_id="919800000003",
        msg_type="text",
        text="forget the wifi password",
    )
    assert del_reply.startswith("Deleted:")
    assert store.list_recent("919800000003") == []
