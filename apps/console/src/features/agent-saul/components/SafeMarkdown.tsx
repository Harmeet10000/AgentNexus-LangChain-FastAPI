import { useMemo, type ReactNode } from "react";

const MAX_RENDERED_CHARS = 100_000;
const MAX_RENDERED_LINES = 2_000;
const MAX_LINKS = 100;

function safeHref(value: string): string | null {
  try {
    const url = new URL(value, window.location.origin);
    if (url.protocol !== "https:" && url.protocol !== "http:") return null;
    return url.href;
  } catch {
    return null;
  }
}

function inline(text: string, linkBudget: { count: number }): ReactNode[] {
  const pieces: ReactNode[] = [];
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]]+\]\([^)\s]+\))/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > cursor) pieces.push(text.slice(cursor, index));
    const token = match[0];
    if (token.startsWith("`")) {
      pieces.push(<code key={`${index}-code`}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("**")) {
      pieces.push(
        <strong key={`${index}-strong`}>{token.slice(2, -2)}</strong>,
      );
    } else {
      const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(token);
      const href = link?.[2] ? safeHref(link[2]) : null;
      if (link && href && linkBudget.count < MAX_LINKS) {
        linkBudget.count += 1;
        pieces.push(
          <a
            key={`${index}-link`}
            href={href}
            target="_blank"
            rel="noopener noreferrer"
          >
            {link[1]}
          </a>,
        );
      } else {
        pieces.push(token);
      }
    }
    cursor = index + token.length;
  }
  if (cursor < text.length) pieces.push(text.slice(cursor));
  return pieces;
}

export function SafeMarkdown({ content }: { content: string }) {
  const rendered = useMemo(() => {
    const clipped = content.slice(0, MAX_RENDERED_CHARS);
    const budget = { count: 0 };
    return clipped
      .split("\n")
      .slice(0, MAX_RENDERED_LINES)
      .map((rawLine, index) => {
        const heading = /^(#{1,3})\s+/.exec(rawLine);
        const list = /^[-*]\s+/.exec(rawLine);
        const line = rawLine.replace(/^(?:#{1,3}|[-*])\s+/, "");
        return {
          key: `${index}-${line.slice(0, 12)}`,
          nodes: inline(line, budget),
          heading,
          list,
        };
      });
  }, [content]);

  return (
    <div className="safe-markdown space-y-2 break-words">
      {rendered.map((line) => {
        if (line.heading) {
          return (
            <h3 key={line.key} className="font-semibold">
              {line.nodes}
            </h3>
          );
        }
        if (line.list) {
          return (
            <p key={line.key} className="pl-4 before:mr-2 before:content-['•']">
              {line.nodes}
            </p>
          );
        }
        return <p key={line.key}>{line.nodes.length ? line.nodes : " "}</p>;
      })}
      {(content.length > MAX_RENDERED_CHARS ||
        content.split("\n", MAX_RENDERED_LINES + 1).length >
          MAX_RENDERED_LINES) && (
        <p className="text-xs text-muted">Output truncated for safe display.</p>
      )}
    </div>
  );
}
