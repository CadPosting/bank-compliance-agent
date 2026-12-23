import { describe, expect, it } from "vitest";
import { SseParser, readSse } from "./sse";
import { ApiError, toErrorEvent, toStreamEvent, withEndCheck } from "./api";
import type { StreamEvent } from "./types";

describe("SseParser", () => {
  it("parses named events and JSON data", () => {
    const p = new SseParser();
    const evs = p.feed('event: progress\ndata: {"node":"guard"}\n\nevent: done\ndata: {}\n\n');
    expect(evs).toEqual([
      { event: "progress", data: '{"node":"guard"}' },
      { event: "done", data: "{}" },
    ]);
  });

  it("handles events split across chunks", () => {
    const p = new SseParser();
    expect(p.feed("event: ans")).toEqual([]);
    expect(p.feed('wer\ndata: {"text"')).toEqual([]);
    expect(p.feed(':"hi"}\n')).toEqual([]);
    expect(p.feed("\n")).toEqual([{ event: "answer", data: '{"text":"hi"}' }]);
  });

  it("joins multi-line data, ignores comments, accepts CRLF", () => {
    const p = new SseParser();
    const evs = p.feed(": ping\r\n\r\ndata: a\r\ndata: b\r\n\r\n");
    expect(evs).toEqual([{ event: "message", data: "a\nb" }]);
  });

  it("handles a CRLF split across two chunks", () => {
    const p = new SseParser();
    // "\r" at the end of one chunk, "\n" at the start of the next must count as one line break.
    expect(p.feed("event: progress\r")).toEqual([]);
    expect(p.feed('\ndata: {"node":"guard"}\r')).toEqual([]);
    expect(p.feed("\n\r")).toEqual([]);
    expect(p.feed("\nevent: done\r\ndata: {}\r\n\r\n")).toEqual([
      { event: "progress", data: '{"node":"guard"}' },
      { event: "done", data: "{}" },
    ]);
  });

  it("drops an unterminated event at flush", () => {
    const p = new SseParser();
    expect(p.feed("event: done\ndata: {}\r")).toEqual([]);
    p.flush();
    expect(p.feed("\n")).toEqual([]); // buffer really cleared
  });

  it("reads a byte stream with a split multibyte char", async () => {
    const bytes = new TextEncoder().encode("event: error\ndata: ğ\n\n");
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, 20)); // cuts inside ğ (2 bytes)
        c.enqueue(bytes.slice(20));
        c.close();
      },
    });
    const out = [];
    for await (const ev of readSse(body)) out.push(ev);
    expect(out).toEqual([{ event: "error", data: "ğ" }]);
  });
});

describe("toStreamEvent", () => {
  it("maps contract events", () => {
    expect(toStreamEvent({ event: "progress", data: '{"node":"retrieve"}' })).toEqual({ type: "progress", node: "retrieve" });
    expect(toStreamEvent({ event: "interrupt", data: '{"draft":"Hi"}' })).toEqual({ type: "interrupt", draft: "Hi" });
    expect(toStreamEvent({ event: "error", data: '{"message":"x"}' })).toEqual({ type: "error", message: "x" });
    expect(toStreamEvent({ event: "token", data: "x" })).toBeNull();
  });

  it("rejects malformed JSON for answer", () => {
    expect(toStreamEvent({ event: "answer", data: '{"text":"Consent is need' })).toEqual({
      type: "error",
      message: "",
      code: "malformed",
    });
  });

  it("rejects contract events with missing or wrong fields", () => {
    const bad = { type: "error", message: "", code: "malformed" };
    expect(toStreamEvent({ event: "answer", data: '{"text":"x"}' })).toEqual(bad);
    expect(toStreamEvent({ event: "answer", data: '{"text":"x","citations":[{"doc_id":"a","page":1}]}' })).toEqual(bad);
    expect(toStreamEvent({ event: "interrupt", data: "{}" })).toEqual(bad);
    expect(toStreamEvent({ event: "progress", data: "guard" })).toEqual(bad);
    expect(toStreamEvent({ event: "done", data: "" })).toEqual(bad);
  });
});

function bodyOf(text: string): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({ start(c) { c.enqueue(bytes); c.close(); } });
}

describe("truncated interrupt at EOF", () => {
  it("is discarded, so the stream ends as premature instead of opening a card", async () => {
    const raw = 'event: progress\ndata: {"node":"guard"}\n\nevent: interrupt\ndata: {"draft":"Hello, plea';
    const parsed: StreamEvent[] = [];
    for await (const ev of readSse(bodyOf(raw))) {
      const se = toStreamEvent(ev);
      if (se) parsed.push(se);
    }
    expect(parsed).toEqual([{ type: "progress", node: "guard" }]);
    const out: StreamEvent[] = [];
    async function* gen() { yield* parsed; }
    for await (const ev of withEndCheck(gen())) out.push(ev);
    expect(out.at(-1)).toEqual({ type: "error", message: "", code: "premature" });
  });
});

async function collect(evs: StreamEvent[]): Promise<StreamEvent[]> {
  async function* gen() {
    yield* evs;
  }
  const out: StreamEvent[] = [];
  for await (const ev of withEndCheck(gen())) out.push(ev);
  return out;
}

describe("withEndCheck", () => {
  it("adds a premature error when the stream ends early", async () => {
    const out = await collect([{ type: "progress", node: "guard" }]);
    expect(out.at(-1)).toEqual({ type: "error", message: "", code: "premature" });
  });

  it("passes clean endings through unchanged", async () => {
    const done = await collect([{ type: "answer", text: "x", citations: [] }, { type: "done" }]);
    expect(done.map((e) => e.type)).toEqual(["answer", "done"]);
    const intr = await collect([{ type: "interrupt", draft: "d" }]);
    expect(intr.map((e) => e.type)).toEqual(["interrupt"]);
  });
});

describe("toErrorEvent", () => {
  it("keeps the server message and tags 429/503", () => {
    expect(toErrorEvent(new ApiError(429, "slow down"))).toEqual({ type: "error", message: "slow down", code: "rate" });
    expect(toErrorEvent(new ApiError(503, ""))).toEqual({ type: "error", message: "", code: "quota" });
    expect(toErrorEvent(new TypeError("fetch failed")).code).toBe("http");
  });
});
