import logging
from typing import Any, Optional

from groq import AsyncGroq

from app.config import settings

logger = logging.getLogger(__name__)

MIME_TO_EXT = {
    "audio/ogg": ".ogg",
    "audio/opus": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/wav": ".wav",
    "audio/webm": ".webm",
}


class AudioTranscriptionError(Exception):
    """Raised when voice-note transcription fails."""


async def transcribe_voice_note(
    audio_bytes: bytes,
    mime_type: str = "audio/ogg",
    groq_client: Optional[Any] = None,
) -> str:
    """Transcribe a voice note (English, Hindi, or Hinglish) via Groq Whisper."""
    if not audio_bytes:
        raise AudioTranscriptionError("Cannot transcribe empty audio.")

    base_mime = mime_type.split(";")[0].strip().lower()
    ext = MIME_TO_EXT.get(base_mime, ".ogg")
    filename = f"voice_note{ext}"

    client = groq_client or AsyncGroq(api_key=settings.groq_api_key)
    try:
        result = await client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=settings.groq_whisper_model,
            prompt="Personal voice note in English, Hindi, or Hinglish.",
            temperature=0.0,
        )
        transcript = (getattr(result, "text", None) or str(result)).strip()
    except Exception as exc:
        logger.error("Groq Whisper transcription failed: %s", exc)
        raise AudioTranscriptionError(f"Voice transcription failed: {exc}") from exc

    if not transcript:
        raise AudioTranscriptionError("No speech detected in the voice note.")
    return transcript
