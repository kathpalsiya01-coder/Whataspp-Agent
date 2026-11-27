import logging
from typing import Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

MAX_MEDIA_BYTES = 10 * 1024 * 1024  # 10 MB safety limit


class WhatsAppAPIError(Exception):
    """Raised when a WhatsApp Cloud API request fails."""


class WhatsAppClient:
    """Async client for Meta's WhatsApp Cloud API."""

    def __init__(
        self,
        access_token: Optional[str] = None,
        phone_number_id: Optional[str] = None,
        api_version: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.access_token = access_token or settings.whatsapp_access_token
        self.phone_number_id = phone_number_id or settings.whatsapp_phone_number_id
        self.api_version = api_version or settings.whatsapp_api_version
        self.base_url = f"https://graph.facebook.com/{self.api_version}"
        self._external_client = http_client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

    async def _post_message(self, payload: dict) -> dict:
        url = f"{self.base_url}/{self.phone_number_id}/messages"
        try:
            if self._external_client is not None:
                response = await self._external_client.post(
                    url, headers=self._headers(), json=payload
                )
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.post(
                        url, headers=self._headers(), json=payload
                    )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            logger.error("WhatsApp send message failed: %s", exc)
            raise WhatsAppAPIError(f"Failed to send WhatsApp message: {exc}") from exc

    async def send_text_message(self, to: str, body: str) -> dict:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": body[:4096]},
        }
        return await self._post_message(payload)

    async def send_image_message(
        self, to: str, media_id: str, caption: Optional[str] = None
    ) -> dict:
        image_obj: dict[str, str] = {"id": media_id}
        if caption:
            image_obj["caption"] = caption[:1024]
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "image",
            "image": image_obj,
        }
        return await self._post_message(payload)

    async def download_media(self, media_id: str) -> tuple[bytes, str]:
        """Two-step Meta media download: resolve temporary URL, then fetch bytes."""
        meta_url = f"{self.base_url}/{media_id}"
        auth_header = {"Authorization": f"Bearer {self.access_token}"}

        try:
            if self._external_client is not None:
                info_resp = await self._external_client.get(
                    meta_url, headers=auth_header
                )
                info_resp.raise_for_status()
                info = info_resp.json()
                download_url = info.get("url")
                mime_type = info.get("mime_type", "image/jpeg")
                if not download_url:
                    raise WhatsAppAPIError("Meta media response missing download URL.")

                media_resp = await self._external_client.get(
                    download_url, headers=auth_header
                )
                media_resp.raise_for_status()
                data = media_resp.content
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    info_resp = await client.get(meta_url, headers=auth_header)
                    info_resp.raise_for_status()
                    info = info_resp.json()
                    download_url = info.get("url")
                    mime_type = info.get("mime_type", "image/jpeg")
                    if not download_url:
                        raise WhatsAppAPIError(
                            "Meta media response missing download URL."
                        )

                    media_resp = await client.get(download_url, headers=auth_header)
                    media_resp.raise_for_status()
                    data = media_resp.content
        except httpx.HTTPError as exc:
            logger.error("WhatsApp media download failed for %s: %s", media_id, exc)
            raise WhatsAppAPIError(f"Failed to download media: {exc}") from exc

        if not data:
            raise WhatsAppAPIError("Downloaded media is empty.")
        if len(data) > MAX_MEDIA_BYTES:
            raise WhatsAppAPIError("Downloaded media exceeds 10 MB limit.")

        return data, mime_type
