from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def save_feedback(
    user_id: str,
    message: str,
    log_path: Optional[str] = None,
) -> dict:
    """Append user feedback to a local JSONL file for product iteration."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id.strip(),
        "message": message.strip(),
    }
    target = Path(log_path or settings.feedback_log_path)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Logged feedback from user=%s", entry["user_id"])
    return entry
