/**
 * Refine the chart spec produced by Vanna's PlotlyChartGenerator.
 *
 * Vanna's heuristic emits "scatter (markers)" for any two numeric columns,
 * which makes year-vs-value series look like dots floating on a plane.
 * We post-process to choose a more honest chart type:
 *   - sequential integer x (years) → line+markers
 *   - categorical x with ≤ 12 buckets → vertical bar
 *   - 1 trace, ≤ 8 points, all-positive numeric → leave as line+markers
 *     (pie is reserved for explicit share-of-whole prompts; we don't auto-pie)
 */

type Trace = Record<string, unknown> & {
  type?: string
  mode?: string
  x?: unknown[]
  y?: unknown[]
}

type ChartSpec = {
  data?: Trace[]
  layout?: Record<string, unknown>
}

const PALETTE = ["#111111", "#9F2F2D", "#1F6C9F", "#346538", "#956400"]

function isSequentialIntegers(arr: unknown[]): boolean {
  if (arr.length < 3) return false
  const nums = arr.map((v) => (typeof v === "number" ? v : Number(v)))
  if (nums.some((n) => Number.isNaN(n) || !Number.isFinite(n))) return false
  if (nums.some((n) => !Number.isInteger(n))) return false
  // Treat any monotonic-ish sequence of years (1900-2100) as time-like
  const min = Math.min(...nums)
  const max = Math.max(...nums)
  if (min < 1900 || max > 2100) return false
  return true
}

function isCategorical(arr: unknown[]): boolean {
  if (arr.length === 0) return false
  return arr.every((v) => typeof v === "string")
}

export function refineChart(spec: ChartSpec | null | undefined): ChartSpec | null {
  if (!spec || !Array.isArray(spec.data) || spec.data.length === 0) return null

  // If our backend tools (forecast, compare) already crafted a polished spec,
  // don't second-guess them. Heuristic: the spec has named traces.
  const allNamed = spec.data.every((t) => typeof t.name === "string" && t.name.length > 0)
  if (allNamed && spec.data.length > 1) {
    return { data: spec.data.map((t) => ({ ...t })), layout: { ...(spec.layout || {}) } }
  }

  const traces = spec.data.map((t) => ({ ...t })) as Trace[]
  const first = traces[0]
  const x = (first.x as unknown[]) || []

  const yearLike = isSequentialIntegers(x)
  const categorical = isCategorical(x)
  const tooFewForLine = (x.length || 0) < 3

  for (let i = 0; i < traces.length; i++) {
    const t = traces[i]
    const color = PALETTE[i % PALETTE.length]

    if (yearLike) {
      t.type = "scatter"
      t.mode = "lines+markers"
      t.line = {
        color,
        width: 2.25,
        shape: "spline",
        smoothing: 0.6,
        ...(t.line as object | undefined),
      }
      t.marker = { color, size: 6, ...(t.marker as object | undefined) }
      // Soft area fill only for SINGLE-series time charts
      if (traces.length === 1) {
        t.fill = "tozeroy"
        t.fillcolor = "rgba(17,17,17,0.04)"
      }
      t.hovertemplate = "%{x}: <b>%{y:,.2f}</b><extra></extra>"
    } else if (categorical) {
      t.type = "bar"
      t.marker = {
        color,
        line: { color: "#111111", width: 0.5 },
        ...(t.marker as object | undefined),
      }
      delete t.mode
      t.hovertemplate = "%{x}: <b>%{y:,.2f}</b><extra></extra>"
    } else if (tooFewForLine) {
      t.type = "bar"
      t.marker = { color, ...(t.marker as object | undefined) }
      delete t.mode
    } else {
      t.type = "scatter"
      t.mode = "lines+markers"
      t.line = { color, width: 2, ...(t.line as object | undefined) }
      t.marker = { color, size: 5, ...(t.marker as object | undefined) }
    }

    if (!t.name) t.name = `Series ${i + 1}`
  }

  const layout: Record<string, unknown> = { ...(spec.layout || {}) }
  // Keep the title — we want it baked into the PNG export.
  if (yearLike) {
    layout.xaxis = {
      ...(layout.xaxis as object | undefined),
      tickmode: "linear",
      dtick: 1,
      type: "linear",
    }
  }

  return { data: traces, layout }
}

export function inferChartTypeLabel(spec: ChartSpec | null | undefined): string {
  if (!spec || !Array.isArray(spec.data) || spec.data.length === 0) return "Chart"
  const t = spec.data[0]
  const type = String(t.type || "").toLowerCase()
  if (type === "bar") return "Bar chart"
  if (type === "pie") return "Pie chart"
  const mode = String(t.mode || "").toLowerCase()
  if (mode.includes("lines")) return "Line chart"
  if (mode.includes("markers")) return "Scatter"
  return "Chart"
}
