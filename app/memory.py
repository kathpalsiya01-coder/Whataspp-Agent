from datetime import datetime, timezone
import logging
from typing import Any, Literal, Optional
from uuid import uuid4

import chromadb

from app.config import settings
from app.schemas import MemoryItem, MessageType

logger = logging.getLogger(__name__)


class MemoryStore:
    """Per-user isolated vector + metadata memory store backed by ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        client: Optional[Any] = None,
        embedding_function: Optional[Any] = None,
        collection_name: str = "second_brain_memories",
    ) -> None:
        self._client = client or chromadb.PersistentClient(
            path=persist_dir or settings.chroma_persist_dir,
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        collection_kwargs: dict[str, Any] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if embedding_function is not None:
            collection_kwargs["embedding_function"] = embedding_function

        self._collection = self._client.get_or_create_collection(**collection_kwargs)

    @staticmethod
    def _validate_user_id(user_id: str) -> str:
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise ValueError("user_id must be a non-empty string.")
        return cleaned

    @staticmethod
    def _build_where(user_id: str, since_ts: Optional[int] = None) -> dict[str, Any]:
        if since_ts is not None:
            return {
                "$and": [
                    {"user_id": user_id},
                    {"created_ts": {"$gte": int(since_ts)}},
                ]
            }
        return {"user_id": user_id}

    @staticmethod
    def _to_memory_item(
        item_id: str, metadata: dict[str, Any], score: Optional[float] = None
    ) -> MemoryItem:
        media_id = metadata.get("media_id") or None
        return MemoryItem(
            id=item_id,
            user_id=str(metadata["user_id"]),
            summary=str(metadata.get("summary", "")),
            raw_content=str(metadata.get("raw_content", "")),
            msg_type=metadata.get("msg_type", "text"),
            created_at=str(metadata.get("created_at", "")),
            created_ts=int(metadata.get("created_ts", 0)),
            media_id=media_id,
            score=score,
        )

    def save_memory(
        self,
        user_id: str,
        summary: str,
        raw_content: str,
        msg_type: MessageType = "text",
        media_id: Optional[str] = None,
        created_ts: Optional[int] = None,
    ) -> MemoryItem:
        uid = self._validate_user_id(user_id)
        ts = int(created_ts) if created_ts is not None else int(datetime.now(timezone.utc).timestamp())
        created_at = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        item_id = uuid4().hex

        document = f"{summary}\n{raw_content}".strip()
        metadata = {
            "user_id": uid,
            "summary": summary.strip(),
            "raw_content": raw_content.strip(),
            "msg_type": msg_type,
            "created_at": created_at,
            "created_ts": ts,
            "media_id": media_id or "",
        }

        self._collection.add(
            ids=[item_id],
            documents=[document],
            metadatas=[metadata],
        )
        logger.info("Saved %s memory id=%s for user=%s", msg_type, item_id, uid)
        return self._to_memory_item(item_id, metadata)

    def search_memories(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
        since_ts: Optional[int] = None,
    ) -> list[MemoryItem]:
        uid = self._validate_user_id(user_id)
        where = self._build_where(uid, since_ts=since_ts)

        existing = self._collection.get(where=where, include=[])
        user_count = len(existing.get("ids", []))
        if user_count == 0:
            return []

        n_results = min(limit, user_count)
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        items: list[MemoryItem] = []
        for item_id, meta, dist in zip(ids, metadatas, distances):
            if meta.get("user_id") != uid:
                continue
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            items.append(self._to_memory_item(item_id, meta, score=similarity))
        return items

    def list_recent(
        self,
        user_id: str,
        limit: int = 10,
        since_ts: Optional[int] = None,
    ) -> list[MemoryItem]:
        uid = self._validate_user_id(user_id)
        where = self._build_where(uid, since_ts=since_ts)
        results = self._collection.get(where=where, include=["metadatas"])

        ids = results.get("ids", [])
        metadatas = results.get("metadatas", [])
        items = [
            self._to_memory_item(item_id, meta)
            for item_id, meta in zip(ids, metadatas)
            if meta.get("user_id") == uid
        ]
        items.sort(key=lambda item: item.created_ts, reverse=True)
        return items[:limit]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """Delete a memory only if it belongs to user_id."""
        uid = self._validate_user_id(user_id)
        found = self._collection.get(ids=[memory_id], include=["metadatas"])
        ids = found.get("ids", [])
        metadatas = found.get("metadatas", [])
        if not ids or not metadatas:
            return False
        if metadatas[0].get("user_id") != uid:
            logger.warning(
                "Blocked cross-user delete attempt: user=%s tried to delete id=%s",
                uid,
                memory_id,
            )
            return False

        self._collection.delete(ids=[memory_id])
        logger.info("Deleted memory id=%s for user=%s", memory_id, uid)
        return True
