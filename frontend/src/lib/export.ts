export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement("a")
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

function escapeCsvCell(s: string): string {
  if (/[",\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`
  return s
}

export function tableElementToCsv(table: HTMLTableElement): string {
  const rows: string[] = []
  for (const row of Array.from(table.rows)) {
    const cells = Array.from(row.cells).map((c) =>
      escapeCsvCell(c.textContent?.trim() ?? "")
    )
    rows.push(cells.join(","))
  }
  return rows.join("\n")
}

export function downloadTableAsCsv(table: HTMLTableElement, name: string) {
  const csv = tableElementToCsv(table)
  downloadBlob(new Blob([csv], { type: "text/csv;charset=utf-8" }), `${name}.csv`)
}

/** Convert a rendered <table> to a GitHub-flavoured markdown string. */
export function tableElementToMarkdown(table: HTMLTableElement): string {
  const lines: string[] = []
  const rows = Array.from(table.rows)
  if (rows.length === 0) return ""

  const head = rows[0]
  const headCells = Array.from(head.cells).map((c) => (c.textContent ?? "").trim())
  lines.push("| " + headCells.join(" | ") + " |")
  lines.push("|" + headCells.map(() => "---").join("|") + "|")

  for (let i = 1; i < rows.length; i++) {
    const cells = Array.from(rows[i].cells).map((c) =>
      (c.textContent ?? "").replace(/\|/g, "\\|").trim(),
    )
    lines.push("| " + cells.join(" | ") + " |")
  }
  return lines.join("\n")
}
