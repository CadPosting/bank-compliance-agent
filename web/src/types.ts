// Payload shapes from TDD section 7, "SSE event payloads" table.

export interface Citation {
  chunk_id: string;
  doc_id: string;
  page: number;
  text: string; // cited passage
  source_url: string;
}

export type StreamEvent =
  | { type: "progress"; node: string }
  | { type: "answer"; text: string; citations: Citation[] }
  | { type: "interrupt"; draft: string }
  | { type: "done" }
  // code is client-side only: lets the UI show a localized message when the server sent none.
  | { type: "error"; message: string; code?: "premature" | "malformed" | "rate" | "quota" | "http" };

export type ResumeAction = "approve" | "edit" | "reject";
