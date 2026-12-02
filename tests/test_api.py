from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import SecondBrainAgent
from app.main import app
from tests.test_agent import FakeLLMClient
from tests.test_memory import make_test_store

client = TestClient(app)


def test_web_chat_and_memory_crud():
    store = make_test_store()
    agent = SecondBrainAgent(memory_store=store, llm_client=FakeLLMClient())

    with (
        patch("app.main.get_memory_store", return_value=store),
        patch("app.main.get_agent", return_value=agent),
    ):
        save_resp = client.post(
            "/api/chat",
            json={"user_id": "web_siya", "message": "Wifi password is Flat302@2026"},
        )
        assert save_resp.status_code == 200
        body = save_resp.json()
        assert body["reply"] == "Saved: Wi-Fi password for the flat"
        assert len(body["memories"]) == 1
        mem_id = body["memories"][0]["id"]

        # List memories for web_siya vs another user (isolation)
        siya_list = client.get("/api/memories", params={"user_id": "web_siya"})
        other_list = client.get("/api/memories", params={"user_id": "web_other"})
        assert len(siya_list.json()) == 1
        assert other_list.json() == []

        # Search endpoint
        search_resp = client.get(
            "/api/memories", params={"user_id": "web_siya", "q": "wifi"}
        )
        assert len(search_resp.json()) == 1

        # Cross-user delete blocked
        bad_del = client.delete(
            f"/api/memories/{mem_id}", params={"user_id": "web_other"}
        )
        assert bad_del.status_code == 404

        # Owner delete succeeds
        ok_del = client.delete(
            f"/api/memories/{mem_id}", params={"user_id": "web_siya"}
        )
        assert ok_del.status_code == 200
        assert client.get("/api/memories", params={"user_id": "web_siya"}).json() == []
