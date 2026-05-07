"use client"

import { cn } from "@/lib/utils"
import { downloadTableAsCsv, tableElementToMarkdown } from "@/lib/export"
import { useState } from "react"
import { marked } from "marked"
import { memo, useId, useMemo, useRef } from "react"
import ReactMarkdown, { Components } from "react-markdown"
import remarkBreaks from "remark-breaks"
import remarkGfm from "remark-gfm"
import { CodeBlock, CodeBlockCode } from "./code-block"

export type MarkdownProps = {
  children: string
  id?: string
  className?: string
  components?: Partial<Components>
}

function parseMarkdownIntoBlocks(markdown: string): string[] {
  const tokens = marked.lexer(markdown)
  return tokens.map((token) => token.raw)
}

function extractLanguage(className?: string): string {
  if (!className) return "plaintext"
  const match = className.match(/language-(\w+)/)
  return match ? match[1] : "plaintext"
}

function ExportableTable({ children }: { children: React.ReactNode }) {
  const ref = useRef<HTMLTableElement>(null)
  const [copied, setCopied] = useState(false)

  return (
    <div className="table-wrap relative group">
      <div className="absolute right-2 top-2 z-10 flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity duration-200">
        <button
          type="button"
          onClick={async () => {
            if (!ref.current) return
            const md = tableElementToMarkdown(ref.current)
            try {
              await navigator.clipboard.writeText(md)
              setCopied(true)
              window.setTimeout(() => setCopied(false), 1200)
            } catch {
              /* clipboard may be denied */
            }
          }}
          className="font-mono text-[10px] tracking-[0.06em] uppercase px-2 py-1 rounded border border-[var(--color-rule)] bg-white text-[var(--color-ink)] hover:bg-[var(--color-canvas)] hover:border-[var(--color-ink)]"
          title="Copy table as markdown"
        >
          {copied ? "✓ MD" : "⧉ MD"}
        </button>
        <button
          type="button"
          onClick={() => {
            if (ref.current) {
              const ts = new Date().toISOString().slice(0, 10)
              downloadTableAsCsv(ref.current, `morocco-insights-${ts}`)
            }
          }}
          className="font-mono text-[10px] tracking-[0.06em] uppercase px-2 py-1 rounded border border-[var(--color-rule)] bg-white text-[var(--color-ink)] hover:bg-[var(--color-canvas)] hover:border-[var(--color-ink)]"
          title="Download table as CSV"
        >
          ↓ CSV
        </button>
      </div>
      <table ref={ref}>{children}</table>
    </div>
  )
}

const INITIAL_COMPONENTS: Partial<Components> = {
  code: function CodeComponent({ className, children, ...props }) {
    const isInline =
      !props.node?.position?.start.line ||
      props.node?.position?.start.line === props.node?.position?.end.line

    if (isInline) {
      return <code className={className}>{children}</code>
    }

    const language = extractLanguage(className)
    return (
      <CodeBlock className={className}>
        <CodeBlockCode code={children as string} language={language} />
      </CodeBlock>
    )
  },
  pre: function PreComponent({ children }) {
    return <>{children}</>
  },
  table: function TableComponent({ children }) {
    return <ExportableTable>{children}</ExportableTable>
  },
}

const MemoizedMarkdownBlock = memo(
  function MarkdownBlock({
    content,
    components = INITIAL_COMPONENTS,
  }: {
    content: string
    components?: Partial<Components>
  }) {
    return (
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkBreaks]}
        components={components}
      >
        {content}
      </ReactMarkdown>
    )
  },
  function propsAreEqual(prevProps, nextProps) {
    return prevProps.content === nextProps.content
  }
)

MemoizedMarkdownBlock.displayName = "MemoizedMarkdownBlock"

function MarkdownComponent({
  children,
  id,
  className,
  components = INITIAL_COMPONENTS,
}: MarkdownProps) {
  const generatedId = useId()
  const blockId = id ?? generatedId
  const blocks = useMemo(() => parseMarkdownIntoBlocks(children), [children])

  return (
    <div className={cn("md-body", className)}>
      {blocks.map((block, index) => (
        <MemoizedMarkdownBlock
          key={`${blockId}-block-${index}`}
          content={block}
          components={components}
        />
      ))}
    </div>
  )
}

const Markdown = memo(MarkdownComponent)
Markdown.displayName = "Markdown"

export { Markdown }
