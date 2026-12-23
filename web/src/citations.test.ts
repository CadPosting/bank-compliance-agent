import { describe, expect, it } from "vitest";
import { findCitation, safeUrl, splitCitations } from "./citations";

describe("splitCitations", () => {
  it("splits text and [doc_id p.N] chips", () => {
    expect(splitCitations("Consent needed [kvkk-6698 p.4]. Logs too [bddk_bs p.12]")).toEqual([
      { kind: "text", text: "Consent needed " },
      { kind: "cite", raw: "[kvkk-6698 p.4]", docId: "kvkk-6698", page: 4 },
      { kind: "text", text: ". Logs too " },
      { kind: "cite", raw: "[bddk_bs p.12]", docId: "bddk_bs", page: 12 },
    ]);
  });

  it("leaves non-canonical brackets and HTML as plain text", () => {
    const s = "See [1] and [doc p.x] <script>alert(1)</script>";
    expect(splitCitations(s)).toEqual([{ kind: "text", text: s }]);
  });

  it("handles empty text", () => {
    expect(splitCitations("")).toEqual([]);
  });

  it("finds the cited passage by doc and page", () => {
    const cites = [
      { chunk_id: "c1", doc_id: "a", page: 1, text: "x", source_url: "https://example.org" },
      { chunk_id: "c2", doc_id: "a", page: 2, text: "y", source_url: "https://example.org" },
    ];
    expect(findCitation(cites, "a", 2)?.text).toBe("y");
    expect(findCitation(cites, "b", 1)).toBeUndefined();
  });
});

describe("safeUrl", () => {
  it("allows http(s) only", () => {
    expect(safeUrl("https://www.kvkk.gov.tr/x")).toBe("https://www.kvkk.gov.tr/x");
    expect(safeUrl("javascript:alert(1)")).toBeUndefined();
    expect(safeUrl("not a url")).toBeUndefined();
    expect(safeUrl(undefined)).toBeUndefined();
  });
});
