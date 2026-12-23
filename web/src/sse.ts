// Minimal parser for text/event-stream over a fetch() body.
// EventSource only supports GET, and our endpoints are POST, so we parse by hand.

export interface SseEvent {
  event: string;
  data: string;
}

export class SseParser {
  private buffer = "";
  private heldCR = false; // a chunk ended in \r: it may be the first half of \r\n

  /** Feed a decoded text chunk. Returns every event completed by this chunk. */
  feed(chunk: string): SseEvent[] {
    let text = (this.heldCR ? "\r" : "") + chunk;
    this.heldCR = text.endsWith("\r");
    if (this.heldCR) text = text.slice(0, -1);
    // Normalise CRLF and lone CR so we only deal with \n.
    this.buffer += text.replace(/\r\n?/g, "\n");
    const events: SseEvent[] = [];
    let idx: number;
    while ((idx = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, idx);
      this.buffer = this.buffer.slice(idx + 2);
      const ev = parseBlock(block);
      if (ev) events.push(ev);
    }
    return events;
  }

  /**
   * Call at end of stream. Anything still buffered never got its terminating
   * blank line, so it may be cut off: drop it rather than dispatch half an event.
   */
  flush(): void {
    this.buffer = "";
    this.heldCR = false;
  }
}

function parseBlock(block: string): SseEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue; // comment / keep-alive
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  if (data.length === 0) return null;
  return { event, data: data.join("\n") };
}

/** Read a fetch Response body as SSE events. */
export async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    yield* parser.feed(decoder.decode(value, { stream: true }));
  }
  yield* parser.feed(decoder.decode());
  parser.flush(); // discard an unterminated trailing event
}
