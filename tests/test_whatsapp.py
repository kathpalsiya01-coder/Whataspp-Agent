import httpx
import pytest

from app.whatsapp import WhatsAppClient


@pytest.mark.asyncio
async def test_send_text_message():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = request.content.decode("utf-8")
        return httpx.Response(200, json={"messages": [{"id": "wamid.out_1"}]})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as mock_http:
        wa = WhatsAppClient(
            access_token="test_token",
            phone_number_id="123456",
            api_version="v21.0",
            http_client=mock_http,
        )
        result = await wa.send_text_message(to="919876543210", body="Saved: Wi-Fi")

    assert result["messages"][0]["id"] == "wamid.out_1"
    assert captured["url"] == "https://graph.facebook.com/v21.0/123456/messages"
    assert captured["auth"] == "Bearer test_token"
    assert "Saved: Wi-Fi" in captured["body"]


@pytest.mark.asyncio
async def test_download_media_two_step():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graph.facebook.com" and request.url.path.endswith("/media_777"):
            return httpx.Response(
                200,
                json={
                    "url": "https://lookaside.fbsbx.com/download/media_777",
                    "mime_type": "image/png",
                },
            )
        if str(request.url) == "https://lookaside.fbsbx.com/download/media_777":
            assert request.headers.get("Authorization") == "Bearer test_token"
            return httpx.Response(200, content=b"\x89PNG\r\nfakeimagebytes")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as mock_http:
        wa = WhatsAppClient(
            access_token="test_token",
            phone_number_id="123456",
            http_client=mock_http,
        )
        data, mime_type = await wa.download_media("media_777")

    assert data == b"\x89PNG\r\nfakeimagebytes"
    assert mime_type == "image/png"
