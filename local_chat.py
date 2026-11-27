"""Interactive terminal tester for WhatsApp Second Brain (no Meta/ngrok needed)."""

import asyncio

from app.agent import SecondBrainAgent
from app.memory import MemoryStore


async def main() -> None:
    store = MemoryStore()
    agent = SecondBrainAgent(memory_store=store)
    user_id = "local_test_user"

    print("WhatsApp Second Brain — Local Terminal Mode")
    print("Type anything to save or ask. Type 'exit' to quit.\n")

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in {"exit", "quit"}:
            break

        reply, _ = await agent.handle_message(
            user_id=user_id,
            msg_type="text",
            text=text,
        )
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    asyncio.run(main())
