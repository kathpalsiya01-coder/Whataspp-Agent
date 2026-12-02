from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any, Literal, Optional, TypedDict

from groq import AsyncGroq
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.feedback import save_feedback
from app.links import LinkFetchError, extract_first_url, fetch_webpage_text
from app.memory import MemoryStore
from app.schemas import MemoryItem, MessageType

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are the intent router for "WhatsApp Second Brain", a personal memory assistant.
Classify the user's message into ONE of these intents:
- "save": The user is sharing a fact, note, password, date, address, link, reminder detail, or forwarded message to remember later.
- "search": The user is asking a question to recall something they saved earlier (e.g., "wifi password?", "what did sir say about viva?", "what did I save yesterday?").
- "delete": The user explicitly asks to forget or delete a saved memory (e.g., "forget the wifi password", "delete hostel fee note").
- "list": The user asks to list their saved items (e.g., "my saves", "show all my notes").
- "chat": Greetings, thanks, or asking what the bot can do (e.g., "hi", "help", "thanks").

Also determine if the user is asking about a specific time range:
- "yesterday": last 48 hours
- "last_week": last 7 days
- "all": no time restriction

Return ONLY valid JSON:
{"intent": "save" | "search" | "delete" | "list" | "chat", "time_range": "yesterday" | "last_week" | "all", "search_query": "clean keywords or original message"}
"""

SUMMARY_SYSTEM_PROMPT = """Create a short, clean 4-to-12 word title for a saved personal note.
Examples:
- "Landlord said new wifi pass is Flat302@2026" -> "Wi-Fi password for the flat"
- "Prof Verma said viva is on 28th Nov, bring printed report" -> "Viva date on 28th Nov (bring printed report)"
Return ONLY the short title text, no quotes or extra explanation.
"""

LINK_SUMMARY_SYSTEM_PROMPT = """Summarize this saved webpage in 2 short, clear sentences so the user can find it later.
Return ONLY valid JSON:
{"title": "4-to-10 word title", "summary": "2 concise sentences summarizing the page."}
"""

ANSWER_SYSTEM_PROMPT = """You are "WhatsApp Second Brain", a friendly, concise personal memory assistant.
Answer the user's question using ONLY the saved memories provided below.
Rules:
1. Read the `Source:` text carefully—it is the user's own saved note verbatim (including passwords, codes, dates, numbers, and names). Always give the exact requested value directly in the first sentence.
2. Keep replies short and WhatsApp-friendly. Mention when it was saved and quote the original source so the user can double-check.
3. If none of the saved memories actually contain the answer, honestly say you couldn't find it in their saved notes. Never invent facts.
"""

HELP_TEXT = (
    "Hey! I'm your *WhatsApp Second Brain*.\n\n"
    "• *Save anything:* Forward text, screenshots, voice notes (English/Hindi/Hinglish), or links.\n"
    "• *Ask anytime:* Ask in normal words like _\"what was the Wi-Fi password?\"_ or _\"what did sir say about viva?\"_\n"
    "• *Commands:* Say _\"my saves\"_, _\"forget <item>\"_, or _\"feedback <your idea>\"_."
)


class AgentState(TypedDict, total=False):
    user_id: str
    msg_type: MessageType
    text: str
    image_summary: Optional[str]
    media_id: Optional[str]
    intent: Literal["save", "search", "delete", "list", "feedback", "chat"]
    time_range: Literal["yesterday", "last_week", "all"]
    search_query: str
    reply_text: str
    source_media_id: Optional[str]


class GroqLLMClient:
    """Thin async wrapper over Groq chat completions for easy testing & mocking."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self._client = AsyncGroq(api_key=api_key or settings.groq_api_key)
        self._model = model or settings.groq_chat_model

    async def complete(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=1024,
        )
        return (response.choices[0].message.content or "").strip()


class SecondBrainAgent:
    """LangGraph workflow routing messages across save, search, delete, list, feedback, and chat."""

    def __init__(
        self,
        memory_store: MemoryStore,
        llm_client: Optional[Any] = None,
        link_fetcher: Optional[Any] = None,
        feedback_path: Optional[str] = None,
    ) -> None:
        self.memory = memory_store
        self.llm = llm_client or GroqLLMClient()
        self.link_fetcher = link_fetcher or fetch_webpage_text
        self.feedback_path = feedback_path
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("route_intent", self._route_intent)
        workflow.add_node("save", self._save_node)
        workflow.add_node("search", self._search_node)
        workflow.add_node("delete", self._delete_node)
        workflow.add_node("list", self._list_node)
        workflow.add_node("feedback", self._feedback_node)
        workflow.add_node("chat", self._chat_node)

        workflow.add_edge(START, "route_intent")
        workflow.add_conditional_edges(
            "route_intent",
            self._select_route,
            {
                "save": "save",
                "search": "search",
                "delete": "delete",
                "list": "list",
                "feedback": "feedback",
                "chat": "chat",
            },
        )
        for node_name in ("save", "search", "delete", "list", "feedback", "chat"):
            workflow.add_edge(node_name, END)

        return workflow.compile()

    @staticmethod
    def _select_route(state: AgentState) -> str:
        return state.get("intent", "chat")

    @staticmethod
    def _since_ts(time_range: str) -> Optional[int]:
        now = datetime.now(timezone.utc)
        if time_range == "yesterday":
            return int((now - timedelta(hours=48)).timestamp())
        if time_range == "last_week":
            return int((now - timedelta(days=7)).timestamp())
        return None

    async def _route_intent(self, state: AgentState) -> AgentState:
        if state.get("msg_type") in {"image", "audio"}:
            return {"intent": "save", "time_range": "all", "search_query": ""}

        text = (state.get("text") or "").strip()
        lower = text.lower()

        if lower in {"hi", "hello", "hey", "help", "/help", "start"}:
            return {"intent": "chat", "time_range": "all", "search_query": text}
        if lower in {"my saves", "/saves", "list saves", "show my saves"}:
            return {"intent": "list", "time_range": "all", "search_query": ""}
        if lower == "feedback" or lower.startswith("feedback ") or lower.startswith("/feedback"):
            return {"intent": "feedback", "time_range": "all", "search_query": text}

        raw = await self.llm.complete(ROUTER_SYSTEM_PROMPT, text, temperature=0.0)
        parsed = self._parse_router_json(raw, fallback_query=text)
        return {
            "intent": parsed["intent"],
            "time_range": parsed["time_range"],
            "search_query": parsed["search_query"],
        }

    @staticmethod
    def _parse_router_json(raw: str, fallback_query: str) -> dict[str, str]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(
                line for line in cleaned.splitlines() if not line.strip().startswith("```")
            ).strip()
        try:
            data = json.loads(cleaned)
            intent = data.get("intent", "save")
            if intent not in {"save", "search", "delete", "list", "chat"}:
                intent = "save"
            time_range = data.get("time_range", "all")
            if time_range not in {"yesterday", "last_week", "all"}:
                time_range = "all"
            search_query = str(data.get("search_query") or fallback_query).strip()
            return {
                "intent": intent,
                "time_range": time_range,
                "search_query": search_query,
            }
        except (json.JSONDecodeError, AttributeError):
            fallback_intent = "search" if fallback_query.endswith("?") else "save"
            return {
                "intent": fallback_intent,
                "time_range": "all",
                "search_query": fallback_query,
            }

    async def _save_node(self, state: AgentState) -> AgentState:
        user_id = state["user_id"]
        msg_type: MessageType = state.get("msg_type", "text")
        raw_content = (state.get("text") or "").strip()
        media_id = state.get("media_id")

        # Auto-enrich forwarded URLs with page title + concise summary
        url = extract_first_url(raw_content) if msg_type == "text" else None
        if url:
            msg_type = "link"
            summary, enriched_content = await self._summarize_link(url, raw_content)
            self.memory.save_memory(
                user_id=user_id,
                summary=summary,
                raw_content=enriched_content,
                msg_type="link",
            )
            return {
                "reply_text": f"Saved link: {summary}",
                "source_media_id": None,
            }

        if msg_type == "image" and state.get("image_summary"):
            summary = state["image_summary"]
        else:
            summary = await self.llm.complete(
                SUMMARY_SYSTEM_PROMPT, raw_content, temperature=0.1
            )
            summary = summary.strip().strip('"').strip("'") or raw_content[:60]

        self.memory.save_memory(
            user_id=user_id,
            summary=summary,
            raw_content=raw_content,
            msg_type=msg_type,
            media_id=media_id,
        )
        prefix = "Saved voice note" if msg_type == "audio" else "Saved"
        return {
            "reply_text": f"{prefix}: {summary}",
            "source_media_id": None,
        }

    async def _summarize_link(self, url: str, original_text: str) -> tuple[str, str]:
        try:
            page_title, page_body = await self.link_fetcher(url)
            prompt = f"URL: {url}\nTitle: {page_title}\nContent:\n{page_body}"
            raw = await self.llm.complete(LINK_SUMMARY_SYSTEM_PROMPT, prompt, temperature=0.1)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = "\n".join(
                    line for line in cleaned.splitlines() if not line.strip().startswith("```")
                ).strip()
            parsed = json.loads(cleaned)
            title = str(parsed.get("title") or page_title or url).strip()
            page_summary = str(parsed.get("summary") or "").strip()
            enriched = f"{original_text}\nSummary: {page_summary}" if page_summary else original_text
            return title[:100], enriched
        except (LinkFetchError, json.JSONDecodeError, Exception) as exc:
            logger.warning("Falling back to raw link save for %s: %s", url, exc)
            return f"Saved link ({url[:50]})", original_text

    async def _search_node(self, state: AgentState) -> AgentState:
        user_id = state["user_id"]
        query = state.get("search_query") or state.get("text") or ""
        time_range = state.get("time_range", "all")
        since_ts = self._since_ts(time_range)

        if time_range != "all" and any(
            phrase in query.lower()
            for phrase in ("what did i save", "my saves", "recent", "saved yesterday", "saved last week")
        ):
            matches = self.memory.list_recent(user_id=user_id, limit=5, since_ts=since_ts)
        else:
            matches = self.memory.search_memories(
                user_id=user_id, query=query, limit=5, since_ts=since_ts
            )

        if not matches:
            return {
                "reply_text": "I couldn't find anything matching that in your saved notes yet.",
                "source_media_id": None,
            }

        context_block = self._format_memories_for_llm(matches)
        prompt = f"User question: {state.get('text', query)}\n\nSaved memories:\n{context_block}"
        answer = await self.llm.complete(ANSWER_SYSTEM_PROMPT, prompt, temperature=0.2)

        top_match = matches[0]
        source_media_id = top_match.media_id if top_match.msg_type == "image" else None
        return {
            "reply_text": answer,
            "source_media_id": source_media_id,
        }

    async def _delete_node(self, state: AgentState) -> AgentState:
        user_id = state["user_id"]
        query = state.get("search_query") or state.get("text") or ""
        matches = self.memory.search_memories(user_id=user_id, query=query, limit=1)
        if not matches:
            return {
                "reply_text": "I couldn't find any saved note matching that to delete.",
                "source_media_id": None,
            }

        target = matches[0]
        deleted = self.memory.delete_memory(user_id=user_id, memory_id=target.id)
        if deleted:
            return {
                "reply_text": f"Deleted: {target.summary}",
                "source_media_id": None,
            }
        return {
            "reply_text": "Couldn't delete that item. Please try again.",
            "source_media_id": None,
        }

    async def _list_node(self, state: AgentState) -> AgentState:
        items = self.memory.list_recent(user_id=state["user_id"], limit=5)
        if not items:
            return {
                "reply_text": "You haven't saved anything yet. Forward any note, photo, voice note, or link to start!",
                "source_media_id": None,
            }
        lines = ["Here are your latest saved items:"]
        for idx, item in enumerate(items, start=1):
            lines.append(f"{idx}. [{item.msg_type}] {item.summary} ({item.created_at})")
        return {
            "reply_text": "\n".join(lines),
            "source_media_id": None,
        }

    async def _feedback_node(self, state: AgentState) -> AgentState:
        raw = (state.get("text") or "").strip()
        lower = raw.lower()
        content = raw[9:].strip() if lower.startswith("/feedback") else raw[8:].strip()
        if not content:
            return {
                "reply_text": "Send `feedback <your suggestion or bug>` and I'll pass it straight to the developer!",
                "source_media_id": None,
            }
        save_feedback(
            user_id=state["user_id"],
            message=content,
            log_path=self.feedback_path,
        )
        return {
            "reply_text": "Thanks for the feedback! I've logged it so we can make Second Brain better.",
            "source_media_id": None,
        }

    async def _chat_node(self, state: AgentState) -> AgentState:
        return {
            "reply_text": HELP_TEXT,
            "source_media_id": None,
        }

    @staticmethod
    def _format_memories_for_llm(items: list[MemoryItem]) -> str:
        labels = {
            "text": "Text note",
            "image": "Image note",
            "audio": "Voice note",
            "link": "Saved link",
        }
        lines: list[str] = []
        for idx, item in enumerate(items, start=1):
            kind = labels.get(item.msg_type, "Note")
            lines.append(
                f"{idx}. [{kind} | Saved {item.created_at}] {item.summary}\n"
                f"   Source: {item.raw_content}"
            )
        return "\n".join(lines)

    async def handle_message(
        self,
        user_id: str,
        msg_type: MessageType,
        text: str,
        image_summary: Optional[str] = None,
        media_id: Optional[str] = None,
    ) -> tuple[str, Optional[str]]:
        result = await self.graph.ainvoke(
            {
                "user_id": user_id,
                "msg_type": msg_type,
                "text": text,
                "image_summary": image_summary,
                "media_id": media_id,
            }
        )
        return result.get("reply_text", HELP_TEXT), result.get("source_media_id")
