# WhatsApp Second Brain (Phase 1 MVP)

A personal WhatsApp assistant where users forward text notes, screenshots, and photos, and later ask natural-language questions (*"what was the Wi-Fi password?"*, *"find the hostel fee screenshot"*) to retrieve answers with the original source—strictly isolated per user.

## Architecture

```text
WhatsApp User ──► Meta Cloud API ──► FastAPI (app/main.py)
                                        │  ├── GET /health
                                        │  ├── GET /webhook (verify handshake)
                                        │  └── POST /webhook (dedup + BackgroundTasks)
                                        ▼
                               app/schemas.py (parse Meta JSON -> IncomingMessage)
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼ (if image)                            ▼ (text or extracted image)
           app/whatsapp.py + app/vision.py            app/agent.py (LangGraph Router)
           (download media + Groq Vision OCR)         (save / search / delete / chat)
                                                            │
                                                            ▼
                                                      app/memory.py (ChromaDB)
                                                      (strict per-user isolation)
                                                            │
                                                            ▼
                                                      app/whatsapp.py
                                                      (reply text + original image)
```

## Project Structure

- `app/config.py` — Validated `.env` settings via `pydantic-settings`
- `app/schemas.py` — `IncomingMessage`, `MemoryItem`, and defensive Meta JSON parser
- `app/whatsapp.py` — Async Meta WhatsApp Cloud API client (send text/image + 2-step media download)
- `app/vision.py` — Groq Vision image OCR & summary extractor
- `app/memory.py` — ChromaDB vector store with strict `user_id` isolation & timestamp filtering
- `app/agent.py` — LangGraph workflow routing `save`, `search`, `delete`, and `chat`
- `app/main.py` — FastAPI webhook server with bounded duplicate protection & error fallback
- `local_chat.py` — Interactive terminal tester (test Groq + LangGraph + ChromaDB without Meta/ngrok)
- `tests/` — Automated `pytest` suite covering webhook, memory isolation, LangGraph agent, and WhatsApp client

## Running Locally

1. Activate your virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Run all tests:
   ```powershell
   python -m pytest -v
   ```
3. Try the brain immediately in your terminal (uses your real `GROQ_API_KEY` + local ChromaDB):
   ```powershell
   python local_chat.py
   ```
4. Start the webhook server:
   ```powershell
   python -m uvicorn app.main:app --reload
   ```

## Connecting Real WhatsApp (Meta Cloud API + ngrok)

1. Go to [developers.facebook.com](https://developers.facebook.com/) → **My Apps** → **Create App** → **Other** → **Business** → add the **WhatsApp** product.
2. In **WhatsApp → API Setup**, copy:
   - **Temporary access token** → put in `.env` as `WHATSAPP_ACCESS_TOKEN`
   - **Phone number ID** → put in `.env` as `WHATSAPP_PHONE_NUMBER_ID`
   - Add your personal WhatsApp number under **To** (Recipient phone numbers) and verify via OTP.
3. Start your FastAPI server on port `8000`, then expose it via ngrok:
   ```powershell
   ngrok http 8000
   ```
4. In Meta Dashboard → **WhatsApp → Configuration → Webhook**:
   - **Callback URL:** `https://<your-ngrok-id>.ngrok-free.app/webhook`
   - **Verify token:** same value as `WHATSAPP_VERIFY_TOKEN` in your `.env`
   - Click **Verify and save**, then subscribe to the **`messages`** webhook field!
5. Send a WhatsApp message to Meta's test number—your Second Brain is live!
