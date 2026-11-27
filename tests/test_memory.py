import hashlib
from uuid import uuid4

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.memory import MemoryStore


class DeterministicTestEmbedding(EmbeddingFunction):
    """Fast, offline 64-dim bag-of-words embedding for unit tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "deterministic_test_embedding"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            for word in text.lower().replace("-", " ").split():
                clean = "".join(ch for ch in word if ch.isalnum())
                if not clean:
                    continue
                idx = int(hashlib.md5(clean.encode("utf-8")).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def make_test_store() -> MemoryStore:
    client = chromadb.EphemeralClient(
        settings=chromadb.config.Settings(anonymized_telemetry=False)
    )
    return MemoryStore(
        client=client,
        embedding_function=DeterministicTestEmbedding(),
        collection_name=f"test_{uuid4().hex}",
    )


def test_save_and_search_memory():
    store = make_test_store()
    store.save_memory(
        user_id="user_a",
        summary="Wi-Fi password for the flat",
        raw_content="Landlord sent wifi password Flat302@2026",
    )
    store.save_memory(
        user_id="user_a",
        summary="Viva date",
        raw_content="Professor said viva is on 28th November",
    )

    results = store.search_memories(user_id="user_a", query="wifi password")
    assert len(results) >= 1
    assert "Flat302@2026" in results[0].raw_content


def test_strict_per_user_isolation():
    store = make_test_store()
    store.save_memory(
        user_id="user_a",
        summary="Private Wi-Fi password",
        raw_content="Secret wifi password is OnlyForUserA",
    )

    user_b_results = store.search_memories(user_id="user_b", query="wifi password")
    assert user_b_results == []


def test_list_recent_with_time_filter():
    store = make_test_store()
    store.save_memory(
        user_id="user_a",
        summary="Old note",
        raw_content="Saved a month ago",
        created_ts=1700000000,
    )
    store.save_memory(
        user_id="user_a",
        summary="New note",
        raw_content="Saved yesterday",
        created_ts=1705000000,
    )

    recent = store.list_recent(user_id="user_a", since_ts=1704000000)
    assert len(recent) == 1
    assert recent[0].summary == "New note"


def test_delete_memory_enforces_ownership():
    store = make_test_store()
    saved = store.save_memory(
        user_id="user_a",
        summary="API key note",
        raw_content="Temporary key 12345",
    )

    # User B must not be able to delete User A's memory
    assert store.delete_memory(user_id="user_b", memory_id=saved.id) is False
    assert len(store.list_recent(user_id="user_a")) == 1

    # User A can delete their own memory
    assert store.delete_memory(user_id="user_a", memory_id=saved.id) is True
    assert store.list_recent(user_id="user_a") == []
