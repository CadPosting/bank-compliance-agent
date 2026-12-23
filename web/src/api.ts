import { readSse, type SseEvent } from "./sse";
import type { Citation, ResumeAction, StreamEvent } from "./types";

const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");
export const MOCK = import.meta.env.VITE_MOCK === "1";

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const isStr = (v: unknown): v is string => typeof v === "string";

function isCitation(v: unknown): v is Citation {
  return (
    isObj(v) &&
    isStr(v.chunk_id) &&
    isStr(v.doc_id) &&
    Number.isInteger(v.page) &&
    isStr(v.text) &&
    isStr(v.source_url)
  );
}

const MALFORMED: StreamEvent = { type: "error", message: "", code: "malformed" };
const CONTRACT = new Set(["progress", "answer", "interrupt", "done", "error"]);

/**
 * Turn one raw SSE event into a typed StreamEvent, strictly per TDD section 7.
 * Contract events with bad JSON or missing fields become a retryable error,
 * so a cut-off payload can never open an approval card or count as success.
 * Unknown event names are dropped.
 */
export function toStreamEvent(ev: SseEvent): StreamEvent | null {
  if (!CONTRACT.has(ev.event)) return null;
  let d: unknown;
  try {
    d = JSON.parse(ev.data);
  } catch {
    return MALFORMED;
  }
  if (!isObj(d)) return MALFORMED;
  switch (ev.event) {
    case "progress":
      return isStr(d.node) ? { type: "progress", node: d.node } : MALFORMED;
    case "answer":
      return isStr(d.text) && Array.isArray(d.citations) && d.citations.every(isCitation)
        ? { type: "answer", text: d.text, citations: d.citations }
        : MALFORMED;
    case "interrupt":
      return isStr(d.draft) ? { type: "interrupt", draft: d.draft } : MALFORMED;
    case "done":
      return { type: "done" };
    default: // error
      return isStr(d.message) ? { type: "error", message: d.message } : MALFORMED;
  }
}

/** HTTP failure with the server's safe `{"message"}` text (may be empty). */
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function failure(res: Response): Promise<ApiError> {
  let message = "";
  try {
    const json = (await res.json()) as { message?: unknown };
    if (typeof json.message === "string") message = json.message.slice(0, 300);
  } catch {
    // no JSON body: the UI falls back to a localized message
  }
  return new ApiError(res.status, message);
}

/** Map anything thrown by a request to an error event the UI can show. */
export function toErrorEvent(e: unknown): Extract<StreamEvent, { type: "error" }> {
  if (e instanceof ApiError) {
    const code = e.status === 429 ? "rate" : e.status === 503 ? "quota" : "http";
    return { type: "error", message: e.message, code };
  }
  return { type: "error", message: "", code: "http" };
}

/**
 * Pass events through; if the stream ends without done, interrupt or error,
 * add an error event so a dropped connection never looks like success.
 */
export async function* withEndCheck(events: AsyncIterable<StreamEvent>): AsyncGenerator<StreamEvent> {
  for await (const ev of events) {
    yield ev;
    if (ev.type === "done" || ev.type === "interrupt" || ev.type === "error") return;
  }
  yield { type: "error", message: "", code: "premature" };
}

async function* stream(path: string, body: unknown, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
  const res = await fetch(BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await failure(res);
  if (!res.body) throw new ApiError(res.status, "");
  for await (const raw of readSse(res.body)) {
    const ev = toStreamEvent(raw);
    if (ev) yield ev;
  }
}

async function createThreadReal(): Promise<string> {
  const res = await fetch(BASE + "/threads", { method: "POST" });
  if (!res.ok) throw await failure(res);
  const json = (await res.json()) as { thread_id: string };
  return json.thread_id;
}

// ---------- mock mode ----------
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const MOCK_CITES: Citation[] = [
  {
    chunk_id: "mock-1",
    doc_id: "kvkk-6698-en",
    page: 4,
    text: "Kişisel veriler, ilgili kişinin açık rızası olmaksızın işlenemez. (Mock passage)",
    source_url: "https://www.kvkk.gov.tr/",
  },
  {
    chunk_id: "mock-2",
    doc_id: "bddk-bilgi-sistemleri-tr",
    page: 12,
    text: "Banks keep audit logs of access to customer data. (Mock passage)",
    source_url: "https://www.bddk.org.tr/",
  },
];

async function* mockMessage(text: string): AsyncGenerator<StreamEvent> {
  for (const node of ["guard", "retrieve", "answer", "grade"]) {
    await sleep(400);
    yield { type: "progress", node };
  }
  if (/fail|hata/i.test(text)) {
    yield { type: "error", message: "Mock error" };
    return;
  }
  if (/drop|kop/i.test(text)) return; // simulates a stream that ends early
  if (/email|e-posta/i.test(text)) {
    yield { type: "interrupt", draft: "Hello,\n\nPlease review our data retention policy against KVKK article 7.\n\nRegards" };
    return;
  }
  // "xss" in the question returns markup, so tests can prove it stays text.
  const extra = /xss/i.test(text) ? " <script>alert(1)</script> stays plain text." : "";
  yield {
    type: "answer",
    text: `Personal data generally needs explicit consent before processing [kvkk-6698-en p.4]. Banks must also log access to it [bddk-bilgi-sistemleri-tr p.12].${extra}`,
    citations: MOCK_CITES,
  };
  yield { type: "done" };
}

async function* mockResume(action: ResumeAction): AsyncGenerator<StreamEvent> {
  await sleep(400);
  yield { type: "progress", node: "draft_email" };
  const done = { approve: "approved", edit: "edited", reject: "rejected" }[action];
  yield { type: "answer", text: `Mock: draft ${done}.`, citations: [] };
  yield { type: "done" };
}

// ---------- public API ----------
export function createThread(): Promise<string> {
  return MOCK ? Promise.resolve(crypto.randomUUID()) : createThreadReal();
}

export function sendMessage(threadId: string, text: string, signal?: AbortSignal) {
  return MOCK ? mockMessage(text) : stream(`/threads/${encodeURIComponent(threadId)}/messages`, { text }, signal);
}

export function resume(threadId: string, action: ResumeAction, text?: string, signal?: AbortSignal) {
  const body = action === "edit" ? { action, text } : { action };
  return MOCK ? mockResume(action) : stream(`/threads/${encodeURIComponent(threadId)}/resume`, body, signal);
}
