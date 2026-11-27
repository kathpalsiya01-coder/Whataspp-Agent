from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, seen_message_ids

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_webhook_verification_success():
    response = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": settings.whatsapp_verify_token,
            "hub.challenge": "12345",
        },
    )
    assert response.status_code == 200
    assert response.text == "12345"


def test_webhook_verification_wrong_token():
    response = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "wrong_token",
            "hub.challenge": "12345",
        },
    )
    assert response.status_code == 403


def test_receive_text_message():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.text_1",
                        "from": "919876543210",
                        "timestamp": "1700000000",
                        "type": "text",
                        "text": {"body": "Wi-Fi password is hello123"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 1}
        mock_process.assert_awaited_once()


def test_receive_image_message_without_caption():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.img_1",
                        "from": "919876543210",
                        "timestamp": "1700000001",
                        "type": "image",
                        "image": {"id": "media_999"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 1}
        mock_process.assert_awaited_once()


def test_ignore_status_update():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "statuses": [{"id": "wamid.old", "status": "read"}]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 0}
        mock_process.assert_not_awaited()


def test_ignore_duplicate_message():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.dup_1",
                        "from": "919876543210",
                        "timestamp": "1700000002",
                        "type": "text",
                        "text": {"body": "Hello"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        first = client.post("/webhook", json=payload)
        second = client.post("/webhook", json=payload)
        assert first.json()["accepted"] == 1
        assert second.json()["accepted"] == 0
        assert mock_process.await_count == 1



def test_receive_text_message():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.text_1",
                        "from": "919876543210",
                        "timestamp": "1700000000",
                        "type": "text",
                        "text": {"body": "Wi-Fi password is hello123"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 1}
        mock_process.assert_awaited_once()


def test_receive_image_message_without_caption():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.img_1",
                        "from": "919876543210",
                        "timestamp": "1700000001",
                        "type": "image",
                        "image": {"id": "media_999"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 1}
        mock_process.assert_awaited_once()


def test_ignore_status_update():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "statuses": [{"id": "wamid.old", "status": "read"}]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        response = client.post("/webhook", json=payload)
        assert response.status_code == 200
        assert response.json() == {"status": "received", "accepted": 0}
        mock_process.assert_not_awaited()


def test_ignore_duplicate_message():
    seen_message_ids.clear()
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid.dup_1",
                        "from": "919876543210",
                        "timestamp": "1700000002",
                        "type": "text",
                        "text": {"body": "Hello"},
                    }]
                }
            }]
        }]
    }
    with patch("app.main.process_message", new_callable=AsyncMock) as mock_process:
        first = client.post("/webhook", json=payload)
        second = client.post("/webhook", json=payload)
        assert first.json()["accepted"] == 1
        assert second.json()["accepted"] == 0
        assert mock_process.await_count == 1