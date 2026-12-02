"use client";

import { useEffect, useRef, useState } from "react";
import {
  Brain,
  Image as ImageIcon,
  Lock,
  Mic,
  RefreshCw,
  Search,
  Send,
  Sparkles,
  Square,
  Trash2,
  User,
  X,
} from "lucide-react";
import {
  checkHealth,
  deleteMemory,
  fetchMemories,
  MemoryItem,
  sendChatMessage,
  uploadAudioMemory,
  uploadImageMemory,
} from "@/lib/api";

interface ChatBubble {
  id: string;
  sender: "user" | "bot";
  text: string;
  imagePreview?: string;
  time: string;
}

const PROFILES = [
  { id: "siya_demo", label: "Siya" },
  { id: "guest_demo", label: "Guest (Isolated)" },
];

const STARTER_PROMPTS = [
  "Landlord sent new wifi password Flat302@2026",
  "Professor said viva is on 28th Nov, bring printed report",
  "What was the wifi password?",
  "my saves",
];

function nowTime(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export default function HomePage() {
  const [userId, setUserId] = useState(PROFILES[0].id);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [messages, setMessages] = useState<ChatBubble[]>([
    {
      id: "welcome",
      sender: "bot",
      text: "Hey! I'm your WhatsApp Second Brain.\nForward any note or screenshot to save it, or ask me a question anytime.",
      time: nowTime(),
    },
  ]);
  const [input, setInput] = useState("");
  const [pendingImage, setPendingImage] = useState<{
    dataUrl: string;
    mimeType: string;
    name: string;
  } | null>(null);
  const [sending, setSending] = useState(false);
  const [recording, setRecording] = useState(false);

  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [loadingMemories, setLoadingMemories] = useState(false);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    checkHealth().then(setBackendOnline);
  }, []);

  useEffect(() => {
    loadMemories(userId, searchQuery);
  }, [userId]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function loadMemories(uid: string, query: string) {
    setLoadingMemories(true);
    try {
      const items = await fetchMemories(uid, query);
      setMemories(items);
      setBackendOnline(true);
    } catch {
      setBackendOnline(false);
    } finally {
      setLoadingMemories(false);
    }
  }

  async function handleSend(customText?: string) {
    const text = (customText ?? input).trim();
    if (!text && !pendingImage) return;
    if (sending) return;

    const imageToSend = pendingImage;
    setInput("");
    setPendingImage(null);
    setSending(true);

    const userBubble: ChatBubble = {
      id: `u-${Date.now()}`,
      sender: "user",
      text: text || (imageToSend ? `[Image: ${imageToSend.name}]` : ""),
      imagePreview: imageToSend?.dataUrl,
      time: nowTime(),
    };
    setMessages((prev) => [...prev, userBubble]);

    try {
      const res = imageToSend
        ? await uploadImageMemory(
            userId,
            imageToSend.dataUrl,
            imageToSend.mimeType,
            text || undefined
          )
        : await sendChatMessage(userId, text);

      setMessages((prev) => [
        ...prev,
        {
          id: `b-${Date.now()}`,
          sender: "bot",
          text: res.reply,
          time: nowTime(),
        },
      ]);
      setMemories(res.memories);
      setSearchQuery("");
      setBackendOnline(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Something went wrong.";
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          sender: "bot",
          text: `Error: ${msg}\nMake sure FastAPI is running on http://127.0.0.1:8000`,
          time: nowTime(),
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setPendingImage({
          dataUrl: reader.result,
          mimeType: file.type || "image/jpeg",
          name: file.name,
        });
      }
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  }

  async function toggleRecording() {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];

      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };

      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const mimeType = recorder.mimeType || "audio/webm";
        const blob = new Blob(audioChunksRef.current, { type: mimeType });
        const reader = new FileReader();
        reader.onload = async () => {
          if (typeof reader.result !== "string") return;
          setSending(true);
          setMessages((prev) => [
            ...prev,
            {
              id: `u-aud-${Date.now()}`,
              sender: "user",
              text: "[Voice note sent]",
              time: nowTime(),
            },
          ]);
          try {
            const res = await uploadAudioMemory(userId, reader.result, mimeType);
            setMessages((prev) => [
              ...prev,
              {
                id: `b-aud-${Date.now()}`,
                sender: "bot",
                text: res.reply,
                time: nowTime(),
              },
            ]);
            setMemories(res.memories);
          } catch (err) {
            const msg = err instanceof Error ? err.message : "Voice upload failed.";
            setMessages((prev) => [
              ...prev,
              {
                id: `err-aud-${Date.now()}`,
                sender: "bot",
                text: `Error: ${msg}`,
                time: nowTime(),
              },
            ]);
          } finally {
            setSending(false);
          }
        };
        reader.readAsDataURL(blob);
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-mic-${Date.now()}`,
          sender: "bot",
          text: "Microphone permission was denied. Allow mic access to record voice notes.",
          time: nowTime(),
        },
      ]);
    }
  }

  async function handleDelete(memoryId: string) {
    try {
      await deleteMemory(userId, memoryId);
      setMemories((prev) => prev.filter((m) => m.id !== memoryId));
    } catch {
      // Ignore transient UI error
    }
  }

  async function handleSearchSubmit(e: React.FormEvent) {
    e.preventDefault();
    await loadMemories(userId, searchQuery);
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#0b141a] text-[#e9edef]">
      {/* Top Navigation */}
      <header className="border-b border-[#222e35] bg-[#111b21] px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-full bg-[#00a884] flex items-center justify-center text-[#0b141a]">
            <Brain className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight">
              WhatsApp Second Brain
            </h1>
            <p className="text-xs text-[#8696a0]">
              Forward anything. Ask naturally. Strictly private per user.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {/* User Isolation Switcher */}
          <div className="flex items-center gap-1 rounded-full bg-[#202c33] p-1 text-xs">
            {PROFILES.map((p) => (
              <button
                key={p.id}
                onClick={() => {
                  setUserId(p.id);
                  setSearchQuery("");
                }}
                className={`flex items-center gap-1.5 rounded-full px-3 py-1 transition ${
                  userId === p.id
                    ? "bg-[#00a884] text-[#0b141a] font-medium"
                    : "text-[#aebac1] hover:text-white"
                }`}
              >
                <User className="h-3.5 w-3.5" />
                {p.label}
              </button>
            ))}
          </div>

          {/* Backend Health Pill */}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
              backendOnline === true
                ? "bg-emerald-500/15 text-emerald-400"
                : backendOnline === false
                ? "bg-rose-500/15 text-rose-400"
                : "bg-slate-500/15 text-slate-300"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                backendOnline === true
                  ? "bg-emerald-400"
                  : backendOnline === false
                  ? "bg-rose-400"
                  : "bg-slate-400"
              }`}
            />
            {backendOnline === true
              ? "FastAPI Live"
              : backendOnline === false
              ? "Backend Offline"
              : "Checking..."}
          </span>
        </div>
      </header>

      {/* Main 2-Column Workspace */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 max-w-7xl w-full mx-auto gap-4 p-4">
        {/* Left: WhatsApp-style Live Chat Playground */}
        <section className="lg:col-span-7 flex flex-col rounded-2xl border border-[#222e35] bg-[#111b21] overflow-hidden h-[calc(100vh-110px)] min-h-[540px]">
          <div className="px-4 py-3 border-b border-[#222e35] flex items-center justify-between bg-[#202c33]">
            <div className="flex items-center gap-2.5">
              <Sparkles className="h-4 w-4 text-[#00a884]" />
              <span className="text-sm font-medium">Live Chat Playground</span>
            </div>
            <span className="text-xs text-[#8696a0]">
              Active user: <code className="text-[#00a884]">{userId}</code>
            </span>
          </div>

          {/* Starter Chips */}
          <div className="px-4 py-2.5 border-b border-[#222e35] flex items-center gap-2 overflow-x-auto bg-[#111b21]">
            {STARTER_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                onClick={() => handleSend(prompt)}
                disabled={sending}
                className="shrink-0 text-xs rounded-full border border-[#2a3942] bg-[#202c33] hover:border-[#00a884] px-3 py-1.5 text-[#d1d7db] transition disabled:opacity-50"
              >
                {prompt}
              </button>
            ))}
          </div>

          {/* Messages Feed */}
          <div className="flex-1 overflow-y-auto p-4 space-y-3 bg-[#0b141a]">
            {messages.map((m) => (
              <div
                key={m.id}
                className={`flex ${
                  m.sender === "user" ? "justify-end" : "justify-start"
                }`}
              >
                <div
                  className={`max-w-[82%] rounded-xl px-3.5 py-2.5 text-sm shadow-sm whitespace-pre-wrap ${
                    m.sender === "user"
                      ? "bg-[#005c4b] text-[#e9edef] rounded-tr-none"
                      : "bg-[#202c33] text-[#e9edef] rounded-tl-none"
                  }`}
                >
                  {m.imagePreview && (
                    <img
                      src={m.imagePreview}
                      alt="Uploaded note"
                      className="mb-2 max-h-48 rounded-lg border border-white/10 object-contain"
                    />
                  )}
                  <p className="leading-relaxed">{m.text}</p>
                  <div className="mt-1 text-right text-[10px] text-[#aebac1]/80">
                    {m.time}
                  </div>
                </div>
              </div>
            ))}
            {sending && (
              <div className="flex justify-start">
                <div className="rounded-xl rounded-tl-none bg-[#202c33] px-4 py-2.5 text-xs text-[#8696a0]">
                  Thinking with Groq + ChromaDB...
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Pending Image Preview */}
          {pendingImage && (
            <div className="px-4 py-2 bg-[#182229] border-t border-[#222e35] flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <img
                  src={pendingImage.dataUrl}
                  alt="Preview"
                  className="h-10 w-10 rounded object-cover border border-[#2a3942]"
                />
                <span className="text-xs text-[#d1d7db] truncate max-w-[220px]">
                  {pendingImage.name}
                </span>
              </div>
              <button
                onClick={() => setPendingImage(null)}
                className="text-[#8696a0] hover:text-white p-1"
                aria-label="Remove image"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {/* Composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
            className="p-3 bg-[#202c33] border-t border-[#222e35] flex items-center gap-2"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="p-2.5 rounded-full text-[#8696a0] hover:text-white hover:bg-[#2a3942] transition"
              title="Upload screenshot or photo"
            >
              <ImageIcon className="h-5 w-5" />
            </button>
            <button
              type="button"
              onClick={toggleRecording}
              disabled={sending}
              className={`p-2.5 rounded-full transition ${
                recording
                  ? "bg-rose-500 text-white animate-pulse"
                  : "text-[#8696a0] hover:text-white hover:bg-[#2a3942]"
              }`}
              title={recording ? "Stop recording & transcribe" : "Record voice note"}
            >
              {recording ? (
                <Square className="h-4 w-4" />
              ) : (
                <Mic className="h-5 w-5" />
              )}
            </button>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                pendingImage
                  ? "Add an optional caption for this image..."
                  : "Send a note to save, or ask a question..."
              }
              className="flex-1 rounded-full bg-[#2a3942] px-4 py-2.5 text-sm text-[#e9edef] placeholder-[#8696a0] focus:outline-none focus:ring-1 focus:ring-[#00a884]"
            />
            <button
              type="submit"
              disabled={sending || (!input.trim() && !pendingImage)}
              className="p-2.5 rounded-full bg-[#00a884] text-[#0b141a] hover:bg-[#06cf9c] transition disabled:opacity-40"
              aria-label="Send"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </section>

        {/* Right: Private Memory Vault */}
        <section className="lg:col-span-5 flex flex-col rounded-2xl border border-[#222e35] bg-[#111b21] overflow-hidden h-[calc(100vh-110px)] min-h-[540px]">
          <div className="px-4 py-3 border-b border-[#222e35] bg-[#202c33] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Lock className="h-4 w-4 text-[#00a884]" />
              <h2 className="text-sm font-medium">Private Memory Vault</h2>
              <span className="rounded-full bg-[#00a884]/20 text-[#00a884] px-2 py-0.5 text-xs font-semibold">
                {memories.length}
              </span>
            </div>
            <button
              onClick={() => loadMemories(userId, searchQuery)}
              className="p-1.5 rounded-lg text-[#8696a0] hover:text-white hover:bg-[#2a3942] transition"
              title="Refresh memories"
            >
              <RefreshCw
                className={`h-4 w-4 ${loadingMemories ? "animate-spin" : ""}`}
              />
            </button>
          </div>

          {/* Semantic Search Bar */}
          <form
            onSubmit={handleSearchSubmit}
            className="p-3 border-b border-[#222e35] flex items-center gap-2"
          >
            <div className="relative flex-1">
              <Search className="h-4 w-4 text-[#8696a0] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Semantic search (e.g. wifi, viva)..."
                className="w-full rounded-lg bg-[#202c33] pl-9 pr-8 py-2 text-xs text-[#e9edef] placeholder-[#8696a0] focus:outline-none focus:ring-1 focus:ring-[#00a884]"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery("");
                    loadMemories(userId, "");
                  }}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#8696a0] hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            <button
              type="submit"
              className="rounded-lg bg-[#202c33] hover:bg-[#2a3942] px-3 py-2 text-xs font-medium text-[#e9edef] transition"
            >
              Search
            </button>
          </form>

          {/* Memory Cards */}
          <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
            {memories.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center px-6 text-[#8696a0]">
                <Brain className="h-10 w-10 mb-3 opacity-30" />
                <p className="text-sm font-medium text-[#d1d7db]">
                  No memories saved for {userId} yet
                </p>
                <p className="text-xs mt-1">
                  Send a note or upload a screenshot in the chat on the left—it
                  will appear here instantly.
                </p>
              </div>
            ) : (
              memories.map((item) => (
                <article
                  key={item.id}
                  className="rounded-xl border border-[#222e35] bg-[#182229] p-3.5 hover:border-[#2a3942] transition"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={`text-[10px] uppercase tracking-wider font-semibold px-2 py-0.5 rounded-full ${
                          item.msg_type === "image"
                            ? "bg-sky-500/15 text-sky-300"
                            : item.msg_type === "audio"
                            ? "bg-amber-500/15 text-amber-300"
                            : item.msg_type === "link"
                            ? "bg-violet-500/15 text-violet-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {item.msg_type}
                      </span>
                      <h3 className="text-sm font-semibold text-[#e9edef]">
                        {item.summary}
                      </h3>
                    </div>
                    <button
                      onClick={() => handleDelete(item.id)}
                      className="text-[#8696a0] hover:text-rose-400 p-1 rounded transition shrink-0"
                      title="Delete memory"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                  <p className="mt-2 text-xs text-[#aebac1] whitespace-pre-wrap leading-relaxed">
                    {item.raw_content}
                  </p>
                  <div className="mt-2.5 flex items-center justify-between text-[11px] text-[#8696a0]">
                    <span>Saved {item.created_at}</span>
                    {typeof item.score === "number" && (
                      <span className="text-[#00a884]">
                        Match: {Math.round(item.score * 100)}%
                      </span>
                    )}
                  </div>
                </article>
              ))
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
