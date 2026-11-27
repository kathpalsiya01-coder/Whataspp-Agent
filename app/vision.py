import base64
import json
import logging
from typing import Optional

from groq import AsyncGroq

from app.config import settings

logger = logging.getLogger(__name__)

VISION_PROMPT = """You are helping a user save an image into their personal "Second Brain" memory.
Carefully read ALL visible text (printed or handwritten), numbers, passwords, dates, names, amounts, and key visual details in the image.

Return ONLY valid JSON with two keys:
- "summary": A short 4-to-12 word title describing what this image is (e.g., "Wi-Fi password for the flat", "Hostel fee receipt for Semester 5").
- "extracted_text": A clear, complete plain-text note containing every important piece of text, number, date, and visual context from the image so it can be searched later.
"""


class VisionError(Exception):
    """Raised when image understanding fails."""


async def extract_image_memory(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    caption: Optional[str] = None,
    groq_client: Optional[AsyncGroq] = None,
) -> tuple[str, str]:
    """Use Groq Vision to extract a short summary and searchable text from an image."""
    if not image_bytes:
        raise VisionError("Cannot analyze an empty image.")

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_image}"

    prompt = VISION_PROMPT
    if caption:
        prompt += f"\nUser caption attached to this image: {caption}\n"

    client = groq_client or AsyncGroq(api_key=settings.groq_api_key)

    try:
        response = await client.chat.completions.create(
            model=settings.groq_vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=800,
        )
        raw_text = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.error("Groq Vision call failed: %s", exc)
        raise VisionError(f"Vision model failed: {exc}") from exc

    summary, extracted_text = _parse_vision_json(raw_text, caption)
    return summary, extracted_text


def _parse_vision_json(raw_text: str, caption: Optional[str]) -> tuple[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    try:
        parsed = json.loads(cleaned)
        summary = str(parsed.get("summary", "")).strip()
        extracted = str(parsed.get("extracted_text", "")).strip()
        if summary and extracted:
            if caption and caption.lower() not in extracted.lower():
                extracted = f"{extracted}\nCaption: {caption}"
            return summary, extracted
    except (json.JSONDecodeError, AttributeError):
        pass

    fallback_summary = caption.strip()[:80] if caption else "Saved image note"
    fallback_content = raw_text if raw_text else fallback_summary
    if caption and caption.lower() not in fallback_content.lower():
        fallback_content = f"{fallback_content}\nCaption: {caption}"
    return fallback_summary, fallback_content
