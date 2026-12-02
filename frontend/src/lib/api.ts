const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface MemoryItem {
  id: string;
  user_id: string;
  summary: string;
  raw_content: string;
  msg_type: "text" | "image" | "audio" | "link";
  created_at: string;
  created_ts: number;
  media_id?: string | null;
  score?: number | null;
}

export interface ChatResponse {
  reply: string;
  memories: MemoryItem[];
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function sendChatMessage(
  userId: string,
  message: string
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: userId, message }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to reach Second Brain backend.");
  }
  return res.json();
}

export async function uploadImageMemory(
  userId: string,
  imageBase64: string,
  mimeType: string,
  caption?: string
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/upload-image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      image_base64: imageBase64,
      mime_type: mimeType,
      caption: caption || null,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Image upload failed.");
  }
  return res.json();
}

export async function uploadAudioMemory(
  userId: string,
  audioBase64: string,
  mimeType: string
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/upload-audio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      audio_base64: audioBase64,
      mime_type: mimeType,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Voice note upload failed.");
  }
  return res.json();
}

export async function fetchMemories(
  userId: string,
  query?: string
): Promise<MemoryItem[]> {
  const params = new URLSearchParams({ user_id: userId });
  if (query && query.trim()) {
    params.set("q", query.trim());
  }
  const res = await fetch(`${API_BASE}/api/memories?${params.toString()}`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error("Failed to load memories.");
  }
  return res.json();
}

export async function deleteMemory(
  userId: string,
  memoryId: string
): Promise<void> {
  const params = new URLSearchParams({ user_id: userId });
  const res = await fetch(
    `${API_BASE}/api/memories/${encodeURIComponent(memoryId)}?${params.toString()}`,
    { method: "DELETE" }
  );
  if (!res.ok) {
    throw new Error("Failed to delete memory.");
  }
}
