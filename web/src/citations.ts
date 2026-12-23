import type { Citation } from "./types";

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "cite"; raw: string; docId: string; page: number };

// Canonical citation from TDD section 6: [doc_id p.N]
const CITE_RE = /\[([A-Za-z0-9_.\-/]+) p\.(\d+)\]/g;

export function splitCitations(text: string): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  for (const m of text.matchAll(CITE_RE)) {
    const start = m.index ?? 0;
    if (start > last) out.push({ kind: "text", text: text.slice(last, start) });
    out.push({ kind: "cite", raw: m[0], docId: m[1], page: Number(m[2]) });
    last = start + m[0].length;
  }
  if (last < text.length) out.push({ kind: "text", text: text.slice(last) });
  return out;
}

export function findCitation(cites: Citation[], docId: string, page: number): Citation | undefined {
  return cites.find((c) => c.doc_id === docId && c.page === page);
}

/** Only allow http(s) links, so a bad source_url can't become a javascript: link. */
export function safeUrl(url: string | undefined): string | undefined {
  if (!url) return undefined;
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : undefined;
  } catch {
    return undefined;
  }
}
