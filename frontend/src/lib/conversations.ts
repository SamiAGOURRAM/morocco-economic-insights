"use client"

export type ChatMode = "lookup" | "trend" | "compare" | "define" | "forecast" | null

export type ChatMessage = {
  role: "user" | "assistant"
  content: string
  chart?: object | null
  latency_s?: number
  timestamp: number
  mode?: ChatMode
  feedback?: "up" | "down" | null
}

export type Conversation = {
  id: string
  title: string
  messages: ChatMessage[]
  createdAt: number
  updatedAt: number
}

const KEY = "morocco-insights:conversations:v1"
const ACTIVE_KEY = "morocco-insights:active:v1"

export function loadConversations(): Conversation[] {
  if (typeof window === "undefined") return []
  try {
    const raw = window.localStorage.getItem(KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as Conversation[]
    return parsed.sort((a, b) => b.updatedAt - a.updatedAt)
  } catch {
    return []
  }
}

export function saveConversations(list: Conversation[]) {
  if (typeof window === "undefined") return
  window.localStorage.setItem(KEY, JSON.stringify(list))
}

export function loadActiveId(): string | null {
  if (typeof window === "undefined") return null
  return window.localStorage.getItem(ACTIVE_KEY)
}

export function saveActiveId(id: string | null) {
  if (typeof window === "undefined") return
  if (id) window.localStorage.setItem(ACTIVE_KEY, id)
  else window.localStorage.removeItem(ACTIVE_KEY)
}

export function newConversation(): Conversation {
  const now = Date.now()
  return {
    id: `c-${now}-${Math.random().toString(36).slice(2, 8)}`,
    title: "New conversation",
    messages: [],
    createdAt: now,
    updatedAt: now,
  }
}

export function deriveTitle(messages: ChatMessage[]): string {
  const firstUser = messages.find((m) => m.role === "user")
  if (!firstUser) return "New conversation"
  const txt = firstUser.content.trim().replace(/\s+/g, " ")
  return txt.length > 56 ? txt.slice(0, 56) + "…" : txt
}

export function formatRelativeTime(ts: number): string {
  const diff = Date.now() - ts
  const m = Math.floor(diff / 60000)
  if (m < 1) return "just now"
  if (m < 60) return `${m}m ago`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h}h ago`
  const d = Math.floor(h / 24)
  if (d < 7) return `${d}d ago`
  return new Date(ts).toLocaleDateString(undefined, { month: "short", day: "numeric" })
}
