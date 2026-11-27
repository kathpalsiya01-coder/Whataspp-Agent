import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse

from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="WhatsApp Second Brain")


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