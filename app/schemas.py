from typing import Literal, Optional

from pydantic import BaseModel

MessageType = Literal["text", "image", "audio", "link"]


class IncomingMessage(BaseModel):
    message_id: str
    user_id: str
    timestamp: str
    msg_type: Literal["text", "image", "audio"]
    text: Optional[str] = None
    media_id: Optional[str] = None


class MemoryItem(BaseModel):
    id: str
    user_id: str
    summary: str
    raw_content: str
    msg_type: MessageType = "text"
    created_at: str
    created_ts: int
    media_id: Optional[str] = None
    score: Optional[float] = None


def parse_whatsapp_payload(payload: dict) -> list[IncomingMessage]:
    messages: list[IncomingMessage] = []

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                msg_type = msg.get("type")
                message_id = msg.get("id")
                user_id = msg.get("from")
                timestamp = msg.get("timestamp", "")

                if not message_id or not user_id:
                    continue

                if msg_type == "text":
                    body = msg.get("text", {}).get("body", "")
                    if body:
                        messages.append(
                            IncomingMessage(
                                message_id=message_id,
                                user_id=user_id,
                                timestamp=timestamp,
                                msg_type="text",
                                text=body,
                            )
                        )
                elif msg_type == "image":
                    image_data = msg.get("image", {})
                    media_id = image_data.get("id")
                    if media_id:
                        messages.append(
                            IncomingMessage(
                                message_id=message_id,
                                user_id=user_id,
                                timestamp=timestamp,
                                msg_type="image",
                                text=image_data.get("caption"),
                                media_id=media_id,
                            )
                        )
                elif msg_type == "audio":
                    audio_data = msg.get("audio", {})
                    media_id = audio_data.get("id")
                    if media_id:
                        messages.append(
                            IncomingMessage(
                                message_id=message_id,
                                user_id=user_id,
                                timestamp=timestamp,
                                msg_type="audio",
                                media_id=media_id,
                            )
                        )

    return messages
