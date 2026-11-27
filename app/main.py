from collections import OrderedDict
import logging
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.agent import SecondBrainAgent
from app.config import settings
from app.memory import MemoryStore
from app.schemas import IncomingMessage, parse_whatsapp_payload
from app.vision import VisionError, extract_image_memory
from app.whatsapp import WhatsAppAPIError, WhatsAppClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="WhatsApp Second Brain")

MAX_SEEN_IDS = 1000
seen_message_ids: OrderedDict[str, None] = OrderedDict()

_memory_store: Optional[MemoryStore] = None
_agent: Optional[SecondBrainAgent] = None
_whatsapp_client: Optional[WhatsAppClient] = None


def get_whatsapp_client() -> WhatsAppClient:
    global _whatsapp_client
    if _whatsapp_client is None:
        _whatsapp_client = WhatsAppClient()
    return _whatsapp_client


def get_agent() -> SecondBrainAgent:
    global _memory_store, _agent
    if _agent is None:
        _memory_store = MemoryStore()
        _agent = SecondBrainAgent(memory_store=_memory_store)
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