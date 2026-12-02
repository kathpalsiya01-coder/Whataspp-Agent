import base64
from collections import OrderedDict
import logging
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.agent import SecondBrainAgent
from app.audio import AudioTranscriptionError, transcribe_voice_note
from app.config import settings
from app.memory import MemoryStore
from app.schemas import IncomingMessage, MemoryItem, parse_whatsapp_payload
from app.vision import VisionError, extract_image_memory
from app.whatsapp import WhatsAppAPIError, WhatsAppClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="WhatsApp Second Brain")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_SEEN_IDS = 1000
seen_message_ids: OrderedDict[str, None] = OrderedDict()

_memory_store: Optional[MemoryStore] = None
_agent: Optional[SecondBrainAgent] = None
_whatsapp_client: Optional[WhatsAppClient] = None


class WebChatRequest(BaseModel):
    user_id: str
    message: str


class WebImageUploadRequest(BaseModel):
    user_id: str
    image_base64: str
    mime_type: str = "image/jpeg"
    caption: Optional[str] = None


class WebAudioUploadRequest(BaseModel):
    user_id: str
    audio_base64: str
    mime_type: str = "audio/webm"


class WebChatResponse(BaseModel):
    reply: str
    memories: list[MemoryItem]


def get_whatsapp_client() -> WhatsAppClient:
    global _whatsapp_client
    if _whatsapp_client is None:
        _whatsapp_client = WhatsAppClient()
    return _whatsapp_client


def get_memory_store() -> MemoryStore:
    global _memory_store
    if _memory_store is None:
        _memory_store = MemoryStore()
    return _memory_store


def get_agent() -> SecondBrainAgent:
    global _agent
    if _agent is None:
        _agent = SecondBrainAgent(memory_store=get_memory_store())
    return _agent


def is_duplicate(message_id: str) -> bool:
    if message_id in seen_message_ids:
        return True
    seen_message_ids[message_id] = None
    if len(seen_message_ids) > MAX_SEEN_IDS:
        seen_message_ids.popitem(last=False)
    return False


async def process_message(message: IncomingMessage) -> None:
    logger.info(
        "Processing %s message from user=%s (id=%s)",
        message.msg_type,
        message.user_id,
        message.message_id,
    )
    wa = get_whatsapp_client()

    try:
        agent = get_agent()
        text_content = message.text or ""
        image_summary: Optional[str] = None

        if message.msg_type == "image" and message.media_id:
            try:
                image_bytes, mime_type = await wa.download_media(message.media_id)
                image_summary, text_content = await extract_image_memory(
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    caption=message.text,
                )
            except (WhatsAppAPIError, VisionError) as exc:
                logger.error("Image ingestion failed for id=%s: %s", message.message_id, exc)
                await wa.send_text_message(
                    to=message.user_id,
                    body="I couldn't read that image clearly. Could you try sending it again?",
                )
                return

        elif message.msg_type == "audio" and message.media_id:
            try:
                audio_bytes, mime_type = await wa.download_media(message.media_id)
                text_content = await transcribe_voice_note(
                    audio_bytes=audio_bytes,
                    mime_type=mime_type,
                )
            except (WhatsAppAPIError, AudioTranscriptionError) as exc:
                logger.error("Audio ingestion failed for id=%s: %s", message.message_id, exc)
                await wa.send_text_message(
                    to=message.user_id,
                    body="I couldn't hear that voice note clearly. Could you try sending it again?",
                )
                return

        reply_text, source_media_id = await agent.handle_message(
            user_id=message.user_id,
            msg_type=message.msg_type,
            text=text_content,
            image_summary=image_summary,
            media_id=message.media_id,
        )

        await wa.send_text_message(to=message.user_id, body=reply_text)
        if source_media_id:
            try:
                await wa.send_image_message(
                    to=message.user_id,
                    media_id=source_media_id,
                    caption="Original saved image",
                )
            except WhatsAppAPIError as exc:
                logger.warning("Could not resend source image %s: %s", source_media_id, exc)

    except Exception as exc:
        logger.exception("Unhandled error processing message id=%s: %s", message.message_id, exc)
        try:
            await wa.send_text_message(
                to=message.user_id,
                body="Sorry, I hit a temporary snag. Please try again in a moment.",
            )
        except WhatsAppAPIError:
            logger.error("Failed to send fallback error reply to user=%s", message.user_id)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/webhook")
async def verify_webhook(
    mode: str = Query(alias="hub.mode"),
    token: str = Query(alias="hub.verify_token"),
    challenge: str = Query(alias="hub.challenge"),
):
    if mode == "subscribe" and token == settings.whatsapp_verify_token:
        logger.info("WhatsApp webhook verified successfully.")
        return PlainTextResponse(content=challenge, status_code=200)

    logger.warning("WhatsApp webhook verification failed. Invalid token or mode.")
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    payload = await request.json()
    messages = parse_whatsapp_payload(payload)

    accepted = 0
    for msg in messages:
        if is_duplicate(msg.message_id):
            logger.info("Skipping duplicate message id=%s", msg.message_id)
            continue
        background_tasks.add_task(process_message, msg)
        accepted += 1

    return {"status": "received", "accepted": accepted}


# ---------------------------------------------------------------------------
# Web Dashboard & Playground REST API (consumed by Next.js frontend)
# ---------------------------------------------------------------------------


@app.post("/api/chat", response_model=WebChatResponse)
async def web_chat(req: WebChatRequest):
    user_id = req.user_id.strip()
    message = req.message.strip()
    if not user_id or not message:
        raise HTTPException(status_code=400, detail="user_id and message are required.")

    agent = get_agent()
    reply, _ = await agent.handle_message(
        user_id=user_id,
        msg_type="text",
        text=message,
    )
    memories = get_memory_store().list_recent(user_id=user_id, limit=50)
    return WebChatResponse(reply=reply, memories=memories)


@app.post("/api/upload-image", response_model=WebChatResponse)
async def web_upload_image(req: WebImageUploadRequest):
    user_id = req.user_id.strip()
    if not user_id or not req.image_base64:
        raise HTTPException(status_code=400, detail="user_id and image_base64 are required.")

    raw_b64 = req.image_base64.split(",", 1)[-1]
    try:
        image_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from exc

    try:
        image_summary, extracted_text = await extract_image_memory(
            image_bytes=image_bytes,
            mime_type=req.mime_type,
            caption=req.caption,
        )
    except VisionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    agent = get_agent()
    reply, _ = await agent.handle_message(
        user_id=user_id,
        msg_type="image",
        text=extracted_text,
        image_summary=image_summary,
    )
    memories = get_memory_store().list_recent(user_id=user_id, limit=50)
    return WebChatResponse(reply=reply, memories=memories)


@app.post("/api/upload-audio", response_model=WebChatResponse)
async def web_upload_audio(req: WebAudioUploadRequest):
    user_id = req.user_id.strip()
    if not user_id or not req.audio_base64:
        raise HTTPException(status_code=400, detail="user_id and audio_base64 are required.")

    raw_b64 = req.audio_base64.split(",", 1)[-1]
    try:
        audio_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data.") from exc

    try:
        transcript = await transcribe_voice_note(
            audio_bytes=audio_bytes,
            mime_type=req.mime_type,
        )
    except AudioTranscriptionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    agent = get_agent()
    reply, _ = await agent.handle_message(
        user_id=user_id,
        msg_type="audio",
        text=transcript,
    )
    memories = get_memory_store().list_recent(user_id=user_id, limit=50)
    return WebChatResponse(reply=reply, memories=memories)


@app.get("/api/memories", response_model=list[MemoryItem])
async def list_or_search_memories(
    user_id: str = Query(..., min_length=1),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
):
    store = get_memory_store()
    if q and q.strip():
        return store.search_memories(user_id=user_id.strip(), query=q.strip(), limit=limit)
    return store.list_recent(user_id=user_id.strip(), limit=limit)


@app.delete("/api/memories/{memory_id}")
async def delete_user_memory(memory_id: str, user_id: str = Query(..., min_length=1)):
    deleted = get_memory_store().delete_memory(
        user_id=user_id.strip(),
        memory_id=memory_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "deleted", "id": memory_id}
