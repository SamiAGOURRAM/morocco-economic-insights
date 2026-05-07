"use client"

import { useState, useRef, useEffect, useCallback, useMemo } from "react"
import {
  ChatContainerRoot,
  ChatContainerContent,
  ChatContainerScrollAnchor,
} from "@/components/prompt-kit/chat-container"
import { Markdown } from "@/components/prompt-kit/markdown"
import {
  PromptInput,
  PromptInputTextarea,
  PromptInputActions,
} from "@/components/prompt-kit/prompt-input"
import {
  type ChatMessage,
  type ChatMode,
  type Conversation,
  loadConversations,
  saveConversations,
  loadActiveId,
  saveActiveId,
  newConversation,
  deriveTitle,
  formatRelativeTime,
} from "@/lib/conversations"
import { refineChart, inferChartTypeLabel } from "@/lib/chart-refine"
import { downloadBlob } from "@/lib/export"

// ── API ────────────────────────────────────────────────────────────────────

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080"

async function askQuestion(
  question: string,
  history: { role: string; content: string }[],
  mode: ChatMode,
  forecastMethod: ForecastMethod,
): Promise<ChatMessage> {
  // For forecast mode with an explicit method, sneak it into the question
  // so the agent passes it to the forecast_indicator tool.
  const finalQ =
    mode === "forecast" && forecastMethod !== "auto"
      ? `${question}\n\n(Use forecast method: ${forecastMethod}.)`
      : question
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: finalQ, history, mode }),
  })
  if (!res.ok) throw new Error(`API error: ${res.status}`)
  const data = await res.json()
  return {
    role: "assistant",
    content: data.text || "No answer received.",
    chart: data.chart || null,
    latency_s: data.latency_s,
    timestamp: Date.now(),
    mode,
    feedback: null,
  }
}

async function postFeedback(args: {
  conversation_id: string
  message_index: number
  question: string
  answer: string
  rating: "up" | "down"
  mode?: ChatMode
}): Promise<void> {
  await fetch(`${API_BASE}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...args, comment: "" }),
  })
}

// ── Modes ──────────────────────────────────────────────────────────────────

type ForecastMethod = "auto" | "ets" | "holt" | "arima" | "linear"

const FORECAST_METHODS: { id: ForecastMethod; label: string; hint: string }[] = [
  { id: "auto",   label: "Auto",   hint: "Picks ETS or ARIMA based on series shape" },
  { id: "ets",    label: "ETS",    hint: "Damped Holt-Winters exponential smoothing" },
  { id: "holt",   label: "Holt",   hint: "Holt's linear-trend exponential smoothing" },
  { id: "arima",  label: "ARIMA",  hint: "ARIMA(1,1,1)" },
  { id: "linear", label: "Linear", hint: "OLS linear regression" },
]

type ModeDef = { id: NonNullable<ChatMode>; label: string; hint: string }

const MODES: ModeDef[] = [
  { id: "lookup",   label: "Lookup",   hint: "Single value, no chart" },
  { id: "trend",    label: "Trend",    hint: "Time series + chart" },
  { id: "compare",  label: "Compare",  hint: "Multiple indicators side-by-side" },
  { id: "define",   label: "Define",   hint: "Methodology / definition" },
  { id: "forecast", label: "Forecast", hint: "Statistical projection (Holt ETS)" },
]

// ── Sample questions ───────────────────────────────────────────────────────

const SAMPLES: { mode: NonNullable<ChatMode>; eyebrow: string; label: string; question: string }[] = [
  { mode: "lookup",   eyebrow: "Lookup",   label: "Morocco's GDP in 2022",        question: "What was Morocco's GDP in 2022?" },
  { mode: "trend",    eyebrow: "Trend",    label: "Unemployment, 2015 — 2023",    question: "Show unemployment rate trend from 2015 to 2023" },
  { mode: "compare",  eyebrow: "Compare",  label: "GDP vs population growth",     question: "Compare GDP growth and population growth from 2015 to 2022" },
  { mode: "define",   eyebrow: "Define",   label: "How unemployment is measured", question: "How is the unemployment rate defined?" },
  { mode: "forecast", eyebrow: "Forecast", label: "GDP, next 3 years",            question: "Forecast Morocco's GDP for the next 3 years" },
]

// ── Plotly chart with refinement + PNG export ───────────────────────────────

type AnyDict = Record<string, unknown>

/** Pick a sensible min-height that grows with the number of stacked subplots. */
function chartHeight(refined: { data?: unknown[]; layout?: AnyDict } | null): number {
  if (!refined) return 340
  const layout = refined.layout || {}
  const yaxes = Object.keys(layout).filter((k) => /^yaxis\d*$/.test(k))
  if (yaxes.length > 1) return 240 + yaxes.length * 200
  return (refined.data?.length ?? 0) > 1 ? 380 : 340
}

function ChartView({ chart }: { chart: object }) {
  const containerRef = useRef<HTMLDivElement>(null)
  const refined = useMemo(() => refineChart(chart as AnyDict), [chart])
  const typeLabel = useMemo(() => inferChartTypeLabel(refined as AnyDict), [refined])

  useEffect(() => {
    let mounted = true
    async function render() {
      if (!refined) return
      const Plotly = (await import("plotly.js-dist-min")).default
      if (!mounted || !containerRef.current) return

      const incoming = (refined.layout as AnyDict | undefined) || {}
      const traceCount = refined.data?.length ?? 0
      const hasMultiple = traceCount > 1
      const incomingTitle = (incoming.title ?? null) as unknown
      const titleObj =
        incomingTitle == null
          ? undefined
          : typeof incomingTitle === "string"
          ? { text: incomingTitle, font: { size: 14, color: "#111111" }, x: 0.02, xanchor: "left" as const }
          : incomingTitle

      const axisStyle = {
        gridcolor: "#f1f0ee",
        linecolor: "#eaeaea",
        tickcolor: "#eaeaea",
        tickfont: { color: "#787774", size: 11 },
        zeroline: false,
      }

      // Detect stacked-subplot layouts (xaxis2, yaxis2, …) and theme each.
      const subplotKeys = Object.keys(incoming).filter((k) => /^[xy]axis\d*$/.test(k))
      const hasSubplots = subplotKeys.length > 2

      const layout: AnyDict = {
        ...incoming,
        font: {
          family: "var(--font-geist-sans), Helvetica, Arial, sans-serif",
          color: "#2f3437",
          size: 12,
        },
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#ffffff",
        margin: { l: 60, r: 28, t: titleObj ? 56 : 28, b: hasMultiple ? 88 : 56 },
        title: titleObj,
        showlegend: hasMultiple,
        legend: {
          orientation: "h" as const,
          y: -0.22,
          x: 0,
          xanchor: "left" as const,
          font: { size: 11, color: "#2f3437" },
          bgcolor: "rgba(255,255,255,0)",
        },
        hoverlabel: {
          bgcolor: "#ffffff",
          bordercolor: "#eaeaea",
          font: { family: "var(--font-geist-mono), monospace", color: "#111111", size: 11 },
        },
      }

      if (hasSubplots) {
        for (const k of subplotKeys) {
          layout[k] = { ...axisStyle, ...(incoming[k] as AnyDict | undefined) }
        }
      } else {
        layout.xaxis = { ...axisStyle, ...(incoming.xaxis as AnyDict | undefined) }
        layout.yaxis = { ...axisStyle, ...(incoming.yaxis as AnyDict | undefined) }
      }

      Plotly.newPlot(
        containerRef.current,
        (refined.data ?? []) as Parameters<typeof Plotly.newPlot>[1],
        layout as Parameters<typeof Plotly.newPlot>[2],
        { responsive: true, displayModeBar: false },
      )
    }
    render()
    return () => {
      mounted = false
      if (containerRef.current) {
        const w = window as unknown as { Plotly?: { purge: (el: HTMLElement) => void } }
        if (w.Plotly) w.Plotly.purge(containerRef.current)
      }
    }
  }, [refined])

  const downloadPng = useCallback(async () => {
    if (!containerRef.current) return
    const Plotly = (await import("plotly.js-dist-min")).default
    const ts = new Date().toISOString().slice(0, 10)
    await Plotly.downloadImage(containerRef.current, {
      format: "png",
      filename: `morocco-insights-${ts}`,
      width: 1280,
      height: 720,
    })
  }, [])

  if (!refined) return null

  return (
    <figure className="md-fade mt-5 border border-[var(--color-rule)] bg-white rounded-lg overflow-hidden">
      <figcaption className="px-5 pt-3 pb-2.5 flex items-center justify-between border-b border-[var(--color-rule-soft)] gap-4">
        <span className="font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)]">
          {typeLabel}
        </span>
        <button
          type="button"
          onClick={downloadPng}
          className="font-mono text-[10px] tracking-[0.06em] uppercase px-2 py-1 rounded border border-[var(--color-rule)] bg-white text-[var(--color-ink)] hover:border-[var(--color-ink)] shrink-0"
          title="Download chart as PNG (with title and legend)"
        >
          ↓ PNG
        </button>
      </figcaption>
      <div
        ref={containerRef}
        className="w-full px-3 pt-3 pb-3"
        style={{ minHeight: chartHeight(refined) }}
      />
    </figure>
  )
}

// ── Main page ──────────────────────────────────────────────────────────────

export default function ChatPage() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [input, setInput] = useState("")
  const [mode, setMode] = useState<ChatMode>(null)
  const [forecastMethod, setForecastMethod] = useState<ForecastMethod>("auto")
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    const list = loadConversations()
    if (list.length === 0) {
      const c = newConversation()
      setConversations([c])
      setActiveId(c.id)
      saveConversations([c])
      saveActiveId(c.id)
    } else {
      setConversations(list)
      const stored = loadActiveId()
      const id = stored && list.find((c) => c.id === stored) ? stored : list[0].id
      setActiveId(id)
    }
  }, [])

  const active = useMemo(
    () => conversations.find((c) => c.id === activeId) || null,
    [conversations, activeId],
  )

  const persist = useCallback((list: Conversation[], id: string | null) => {
    setConversations(list)
    saveConversations(list)
    if (id !== undefined) {
      setActiveId(id)
      saveActiveId(id)
    }
  }, [])

  const updateActive = useCallback(
    (mutate: (c: Conversation) => Conversation) => {
      setConversations((prev) => {
        const next = prev.map((c) => (c.id === activeId ? mutate(c) : c))
        next.sort((a, b) => b.updatedAt - a.updatedAt)
        saveConversations(next)
        return next
      })
    },
    [activeId],
  )

  const startNewChat = useCallback(() => {
    const current = conversations.find((c) => c.id === activeId)
    if (current && current.messages.length === 0) return
    const c = newConversation()
    persist([c, ...conversations], c.id)
    setInput("")
    setMode(null)
  }, [activeId, conversations, persist])

  const switchTo = useCallback((id: string) => {
    setActiveId(id)
    saveActiveId(id)
    setInput("")
    setMode(null)
  }, [])

  const deleteConvo = useCallback(
    (id: string) => {
      const next = conversations.filter((c) => c.id !== id)
      if (next.length === 0) {
        const c = newConversation()
        persist([c], c.id)
      } else {
        persist(next, id === activeId ? next[0].id : activeId)
      }
    },
    [conversations, activeId, persist],
  )

  const send = useCallback(
    async (q: string, modeOverride?: ChatMode) => {
      if (!q.trim() || loading || !active) return
      const useMode = modeOverride !== undefined ? modeOverride : mode
      const userMsg: ChatMessage = {
        role: "user",
        content: q,
        timestamp: Date.now(),
        mode: useMode,
      }
      const baseMessages = [...active.messages, userMsg]
      updateActive((c) => ({
        ...c,
        messages: baseMessages,
        title: c.messages.length === 0 ? deriveTitle(baseMessages) : c.title,
        updatedAt: Date.now(),
      }))
      setInput("")
      setLoading(true)
      try {
        const history = active.messages.map((m) => ({ role: m.role, content: m.content }))
        const reply = await askQuestion(q, history, useMode, forecastMethod)
        updateActive((c) => ({
          ...c,
          messages: [...baseMessages, reply],
          updatedAt: Date.now(),
        }))
      } catch (err) {
        const errMsg = err instanceof Error ? err.message : String(err)
        updateActive((c) => ({
          ...c,
          messages: [
            ...baseMessages,
            {
              role: "assistant",
              content: `**Request failed.** ${errMsg}`,
              timestamp: Date.now(),
            },
          ],
          updatedAt: Date.now(),
        }))
      } finally {
        setLoading(false)
      }
    },
    [active, loading, mode, forecastMethod, updateActive],
  )

  const rateMessage = useCallback(
    async (index: number, rating: "up" | "down") => {
      if (!active) return
      const msg = active.messages[index]
      const prevUser = active.messages.slice(0, index).reverse().find((m) => m.role === "user")
      if (!msg || msg.role !== "assistant") return
      const newRating = msg.feedback === rating ? null : rating
      updateActive((c) => ({
        ...c,
        messages: c.messages.map((m, i) =>
          i === index ? { ...m, feedback: newRating } : m
        ),
      }))
      if (newRating) {
        try {
          await postFeedback({
            conversation_id: active.id,
            message_index: index,
            question: prevUser?.content ?? "",
            answer: msg.content,
            rating: newRating,
            mode: msg.mode ?? null,
          })
        } catch {
          /* feedback is best-effort */
        }
      }
    },
    [active, updateActive],
  )

  const exportConversation = useCallback(() => {
    if (!active) return
    const md: string[] = [`# ${active.title}`, ""]
    for (const m of active.messages) {
      md.push(m.role === "user" ? `**You:**` : `**Analyst:**`)
      md.push(m.content)
      md.push("")
    }
    const blob = new Blob([md.join("\n")], { type: "text/markdown;charset=utf-8" })
    downloadBlob(blob, `${active.title.replace(/[^a-z0-9-]+/gi, "-").slice(0, 40)}.md`)
  }, [active])

  const messages = active?.messages ?? []

  return (
    <div className="flex h-screen">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        onNew={startNewChat}
        onSwitch={switchTo}
        onDelete={deleteConvo}
      />

      <div className="flex flex-col flex-1 min-w-0">
        <header className="shrink-0 border-b border-[var(--color-rule)] bg-[var(--color-canvas)]">
          <div className="px-8 py-4 flex items-center justify-between">
            <div className="flex items-center gap-3 min-w-0">
              <div
                aria-hidden
                className="h-6 w-6 border border-[var(--color-ink)] shrink-0"
                style={{
                  background:
                    "linear-gradient(135deg, #ffffff 0%, #ffffff 49%, #111111 49%, #111111 100%)",
                }}
              />
              <div className="flex items-baseline gap-3 min-w-0">
                <span className="font-serif text-[17px] text-[var(--color-ink)] tracking-tight truncate">
                  {active?.title || "Morocco Economic Insights"}
                </span>
                <span className="font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)] shrink-0">
                  World Bank · MAR
                </span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={exportConversation}
                  className="font-mono text-[10px] tracking-[0.06em] uppercase px-2.5 py-1.5 rounded border border-[var(--color-rule)] bg-white text-[var(--color-ink)] hover:border-[var(--color-ink)]"
                >
                  ↓ Export
                </button>
              )}
            </div>
          </div>
        </header>

        <ChatContainerRoot className="flex-1">
          <ChatContainerContent>
            <div className="max-w-4xl mx-auto px-8 py-10 w-full">
              {messages.length === 0 ? (
                <Welcome onAsk={(q, m) => send(q, m)} />
              ) : (
                <div className="space-y-12">
                  {messages.map((msg, i) => (
                    <MessageBlock
                      key={i}
                      msg={msg}
                      onRate={(rating) => rateMessage(i, rating)}
                    />
                  ))}
                  {loading && <ThinkingIndicator mode={mode} />}
                  <ChatContainerScrollAnchor />
                </div>
              )}
            </div>
          </ChatContainerContent>
        </ChatContainerRoot>

        <div className="shrink-0 border-t border-[var(--color-rule)] bg-[var(--color-canvas)]">
          <div className="max-w-4xl mx-auto px-8 py-4">
            {/* Mode chip group */}
            <div className="flex items-center gap-2 mb-3 flex-wrap">
              <span className="font-mono text-[10px] tracking-[0.1em] uppercase text-[var(--color-ink-muted)] mr-1">
                Mode
              </span>
              <ModeChip
                active={mode === null}
                label="Auto"
                hint="Let the assistant decide"
                onClick={() => setMode(null)}
              />
              {MODES.map((m) => (
                <ModeChip
                  key={m.id}
                  active={mode === m.id}
                  label={m.label}
                  hint={m.hint}
                  onClick={() => setMode(mode === m.id ? null : m.id)}
                />
              ))}
            </div>

            {mode === "forecast" && (
              <div className="md-fade flex items-center gap-2 mb-3 flex-wrap pl-1">
                <span className="font-mono text-[10px] tracking-[0.1em] uppercase text-[var(--color-ink-muted)] mr-1">
                  Model
                </span>
                {FORECAST_METHODS.map((f) => (
                  <ModeChip
                    key={f.id}
                    active={forecastMethod === f.id}
                    label={f.label}
                    hint={f.hint}
                    onClick={() => setForecastMethod(f.id)}
                  />
                ))}
              </div>
            )}

            <PromptInput
              onSubmit={() => send(input)}
              value={input}
              onValueChange={setInput}
              isLoading={loading}
              disabled={loading}
              className="!bg-white !border-[var(--color-rule)] !rounded-lg !shadow-none px-4 py-3"
            >
              <PromptInputTextarea
                placeholder={
                  messages.length === 0
                    ? "Ask about Morocco's GDP, inflation, employment, or any World Bank indicator…"
                    : "Follow-up — the assistant remembers this conversation."
                }
                className="!text-[15px] !text-[var(--color-ink)] placeholder:!text-[var(--color-ink-muted)]"
              />
              <PromptInputActions>
                <button
                  onClick={() => send(input)}
                  disabled={loading || !input.trim()}
                  className="font-mono text-[11px] tracking-[0.08em] uppercase px-3.5 py-1.5 rounded-md border border-[var(--color-ink)] bg-[var(--color-ink)] text-white transition-all duration-200 hover:bg-[#333] active:scale-[0.98] disabled:opacity-30 disabled:cursor-not-allowed"
                >
                  {loading ? "…" : "Ask"}
                </button>
              </PromptInputActions>
            </PromptInput>
            <div className="mt-2 px-1 font-mono text-[10px] tracking-[0.04em] text-[var(--color-ink-muted)] flex items-center justify-between">
              <span>
                Press <Kbd>Enter</Kbd> to send · <Kbd>Shift</Kbd>+<Kbd>Enter</Kbd> for newline
              </span>
              <span>Source: World Bank Open Data · Indicator codes shown inline</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

// ── Mode chip ──────────────────────────────────────────────────────────────

function ModeChip({
  active,
  label,
  hint,
  onClick,
}: {
  active: boolean
  label: string
  hint: string
  onClick: () => void
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={hint}
      className={`font-mono text-[10px] tracking-[0.08em] uppercase px-2.5 py-1 rounded-md border transition-all duration-200 ${
        active
          ? "bg-[var(--color-ink)] text-white border-[var(--color-ink)]"
          : "bg-white text-[var(--color-ink-soft)] border-[var(--color-rule)] hover:border-[var(--color-ink)]"
      }`}
    >
      {label}
    </button>
  )
}

// ── Sidebar ────────────────────────────────────────────────────────────────

function Sidebar({
  conversations,
  activeId,
  onNew,
  onSwitch,
  onDelete,
}: {
  conversations: Conversation[]
  activeId: string | null
  onNew: () => void
  onSwitch: (id: string) => void
  onDelete: (id: string) => void
}) {
  return (
    <aside className="hidden md:flex flex-col w-[280px] shrink-0 border-r border-[var(--color-rule)] bg-[var(--color-canvas)]">
      <div className="px-5 py-4 border-b border-[var(--color-rule)]">
        <button
          type="button"
          onClick={onNew}
          className="w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-[var(--color-ink)] bg-[var(--color-ink)] text-white hover:bg-[#333] transition-colors duration-200"
        >
          <span className="font-mono text-[11px] tracking-[0.08em] uppercase">New chat</span>
          <span className="font-mono text-[12px]">+</span>
        </button>
      </div>

      <div className="px-5 py-3">
        <div className="font-mono text-[10px] tracking-[0.1em] uppercase text-[var(--color-ink-muted)]">
          History
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 pb-4">
        {conversations.length === 0 ? (
          <div className="px-3 py-6 text-[13px] text-[var(--color-ink-muted)]">
            No conversations yet.
          </div>
        ) : (
          <ul className="flex flex-col gap-0.5">
            {conversations.map((c) => {
              const isActive = c.id === activeId
              return (
                <li key={c.id}>
                  <div
                    className={`group flex items-start gap-2 px-3 py-2 rounded-md cursor-pointer transition-colors duration-200 ${
                      isActive
                        ? "bg-white border border-[var(--color-rule)]"
                        : "border border-transparent hover:bg-white hover:border-[var(--color-rule)]"
                    }`}
                    onClick={() => onSwitch(c.id)}
                  >
                    <div className="flex-1 min-w-0">
                      <div
                        className={`text-[13px] truncate ${
                          isActive ? "text-[var(--color-ink)]" : "text-[var(--color-ink-soft)]"
                        }`}
                      >
                        {c.title || "Untitled"}
                      </div>
                      <div className="font-mono text-[9px] tracking-[0.06em] uppercase text-[var(--color-ink-muted)] mt-0.5 flex items-center gap-2">
                        <span>{formatRelativeTime(c.updatedAt)}</span>
                        <span>·</span>
                        <span>{c.messages.length} msg</span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        if (confirm("Delete this conversation?")) onDelete(c.id)
                      }}
                      className="opacity-0 group-hover:opacity-100 transition-opacity text-[var(--color-ink-muted)] hover:text-[var(--color-ink)] font-mono text-[14px] leading-none px-1"
                      title="Delete"
                    >
                      ×
                    </button>
                  </div>
                </li>
              )
            })}
          </ul>
        )}
      </nav>
    </aside>
  )
}

// ── Welcome / hero ──────────────────────────────────────────────────────────

function Welcome({ onAsk }: { onAsk: (q: string, mode: ChatMode) => void }) {
  return (
    <section className="md-fade pt-6 pb-10">
      <div className="font-mono text-[10px] tracking-[0.12em] uppercase text-[var(--color-ink-muted)] mb-4">
        A conversational analyst, grounded in World Bank data
      </div>
      <h1 className="font-serif text-[44px] leading-[1.05] tracking-[-0.025em] text-[var(--color-ink)] max-w-3xl">
        Ask questions about Morocco&rsquo;s economy.
        <span className="block text-[var(--color-ink-muted)] italic mt-1">
          Get cited numbers, charts, and clean tables.
        </span>
      </h1>
      <p className="mt-6 max-w-2xl text-[15px] leading-[1.7] text-[var(--color-ink-soft)]">
        Backed by the World Bank&rsquo;s indicator catalogue for Morocco
        (<code className="font-mono text-[12px] px-1 py-0.5 rounded bg-[#f4f4f3] border border-[var(--color-rule)]">
          MAR
        </code>{" "}
        country code, 2000&ndash;2024). Every answer cites the indicator code it queried, and
        the assistant remembers what you&rsquo;ve already discussed in this chat.
      </p>

      <div className="mt-10 grid grid-cols-1 md:grid-cols-2 gap-3">
        {SAMPLES.map((s, i) => (
          <button
            key={s.question}
            onClick={() => onAsk(s.question, s.mode)}
            className="md-fade group text-left border border-[var(--color-rule)] bg-white rounded-lg px-5 py-4 transition-all duration-200 hover:border-[var(--color-ink)] hover:shadow-[0_2px_8px_rgba(0,0,0,0.04)]"
            style={{ animationDelay: `${i * 80}ms` }}
          >
            <div className="font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)] mb-1.5">
              {s.eyebrow}
            </div>
            <div className="font-serif text-[17px] tracking-tight text-[var(--color-ink)] group-hover:text-black">
              {s.label}
            </div>
            <div className="mt-3 font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)] flex items-center gap-1">
              <span>Ask</span>
              <span className="transition-transform duration-200 group-hover:translate-x-0.5">→</span>
            </div>
          </button>
        ))}
      </div>
    </section>
  )
}

// ── Message block ───────────────────────────────────────────────────────────

function MessageBlock({
  msg,
  onRate,
}: {
  msg: ChatMessage
  onRate: (rating: "up" | "down") => void
}) {
  if (msg.role === "user") {
    return (
      <div className="md-fade flex flex-col items-end">
        <div className="font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)] mb-2 flex items-center gap-2">
          {msg.mode && (
            <span
              className="px-1.5 py-0.5 rounded-full"
              style={{
                background: "var(--color-tag-blue-bg)",
                color: "var(--color-tag-blue-fg)",
              }}
            >
              {msg.mode}
            </span>
          )}
          <span>You · {new Date(msg.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
        </div>
        <div className="max-w-2xl border border-[var(--color-rule)] bg-white rounded-lg px-5 py-3 text-[15px] text-[var(--color-ink)] whitespace-pre-wrap">
          {msg.content}
        </div>
      </div>
    )
  }

  return (
    <article className="md-fade">
      <div className="flex items-center gap-3 mb-3">
        <span aria-hidden className="h-2 w-2 rounded-full" style={{ background: "var(--color-ink)" }} />
        <div className="font-mono text-[10px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)] flex items-center gap-3">
          <span>Analyst</span>
          <span>·</span>
          <span>{new Date(msg.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
          {typeof msg.latency_s === "number" && msg.latency_s > 0.05 && (
            <>
              <span>·</span>
              <span>{msg.latency_s.toFixed(1)}s</span>
            </>
          )}
        </div>
      </div>
      <Markdown>{msg.content}</Markdown>
      {msg.chart ? <ChartView chart={msg.chart} /> : null}

      {/* Feedback row */}
      <div className="mt-4 flex items-center gap-1">
        <button
          type="button"
          onClick={() => onRate("up")}
          aria-pressed={msg.feedback === "up"}
          className={`h-7 w-7 inline-flex items-center justify-center rounded-md border transition-colors duration-200 ${
            msg.feedback === "up"
              ? "border-[var(--color-ink)] bg-[var(--color-tag-green-bg)] text-[var(--color-tag-green-fg)]"
              : "border-transparent text-[var(--color-ink-muted)] hover:border-[var(--color-rule)] hover:text-[var(--color-ink)]"
          }`}
          title="Helpful"
        >
          <ThumbUpIcon />
        </button>
        <button
          type="button"
          onClick={() => onRate("down")}
          aria-pressed={msg.feedback === "down"}
          className={`h-7 w-7 inline-flex items-center justify-center rounded-md border transition-colors duration-200 ${
            msg.feedback === "down"
              ? "border-[var(--color-ink)] bg-[var(--color-tag-red-bg)] text-[var(--color-tag-red-fg)]"
              : "border-transparent text-[var(--color-ink-muted)] hover:border-[var(--color-rule)] hover:text-[var(--color-ink)]"
          }`}
          title="Not helpful"
        >
          <ThumbDownIcon />
        </button>
        <button
          type="button"
          onClick={() => navigator.clipboard.writeText(msg.content)}
          className="ml-1 h-7 px-2 inline-flex items-center justify-center rounded-md border border-transparent text-[var(--color-ink-muted)] hover:border-[var(--color-rule)] hover:text-[var(--color-ink)] font-mono text-[10px] tracking-[0.06em] uppercase"
          title="Copy answer"
        >
          Copy
        </button>
      </div>
    </article>
  )
}

// ── Thinking indicator ──────────────────────────────────────────────────────

function ThinkingIndicator({ mode }: { mode: ChatMode }) {
  const label = mode === "forecast"
    ? "Fitting forecast model"
    : mode === "compare"
    ? "Pulling comparison series"
    : mode === "trend"
    ? "Building time series"
    : mode === "define"
    ? "Looking up methodology"
    : "Querying World Bank indicators"
  return (
    <div className="md-fade flex items-center gap-3">
      <span className="h-2 w-2 rounded-full bg-[var(--color-ink)] animate-pulse" />
      <span className="font-mono text-[11px] tracking-[0.08em] uppercase text-[var(--color-ink-muted)]">
        {label}
        <span className="inline-block ml-2 animate-pulse">···</span>
      </span>
    </div>
  )
}

// ── Tiny inline icons ──────────────────────────────────────────────────────

function ThumbUpIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M7 11v9" />
      <path d="M3 11h4v9H3z" />
      <path d="M7 11l4-7a2 2 0 0 1 4 1v5h5a2 2 0 0 1 2 2.4l-1.6 6a2 2 0 0 1-2 1.6H7" />
    </svg>
  )
}

function ThumbDownIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M17 13V4" />
      <path d="M21 4h-4v9h4z" />
      <path d="M17 13l-4 7a2 2 0 0 1-4-1v-5H4a2 2 0 0 1-2-2.4l1.6-6A2 2 0 0 1 5.6 4H17" />
    </svg>
  )
}

// ── Keystroke ──────────────────────────────────────────────────────────────

function Kbd({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="font-mono text-[10px] px-1 py-0.5 rounded border border-[var(--color-rule)] bg-white text-[var(--color-ink)]">
      {children}
    </kbd>
  )
}
