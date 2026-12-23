import { useEffect, useRef, useState } from "react";
import { MOCK, createThread, resume, sendMessage, toErrorEvent, withEndCheck } from "./api";
import { findCitation, safeUrl, splitCitations } from "./citations";
import { dict, type Dict, type Lang } from "./i18n";
import { applyTheme, initialTheme, toggleTheme } from "./theme";
import type { Citation, ResumeAction, StreamEvent } from "./types";

function errorText(ev: Extract<StreamEvent, { type: "error" }>, t: Dict): string {
  if (ev.message) return ev.message;
  if (ev.code === "premature") return t.errPremature;
  if (ev.code === "malformed") return t.errMalformed;
  if (ev.code === "rate") return t.errRate;
  if (ev.code === "quota") return t.errQuota;
  return t.errNetwork;
}

type Msg =
  | { id: number; role: "user"; text: string }
  | { id: number; role: "assistant"; text: string; citations: Citation[] }
  | { id: number; role: "approval"; draft: string; outcome?: ResumeAction }
  // Each error keeps the exact action that failed, so retry resends that one.
  | { id: number; role: "error"; message: string; retry?: () => Promise<void> };

type NewMsg = Msg extends infer M ? (M extends Msg ? Omit<M, "id"> : never) : never;
const MAX_LEN = 2000;
let nextId = 1;

export default function App() {
  const [theme, setTheme] = useState(() => initialTheme(window.localStorage, window.matchMedia("(prefers-color-scheme: dark)").matches));
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const update = () => {
      const next = initialTheme(window.localStorage, media.matches);
      applyTheme(next);
      setTheme(next);
    };
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  const [lang, setLang] = useState<Lang>("en");
  const t = dict[lang];
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [node, setNode] = useState<string | null>(null);
  const threadId = useRef<string | null>(null);
  const messageArea = useRef<HTMLElement>(null);

  useEffect(() => {
    if (msgs.length > 0 && messageArea.current) {
      messageArea.current.scrollTop = messageArea.current.scrollHeight;
    }
  }, [msgs, busy, node]);

  const pendingApproval = msgs.some((m) => m.role === "approval" && m.outcome === undefined);
  const lastErrorId = [...msgs].reverse().find((m) => m.role === "error")?.id;

  const push = (m: NewMsg) => {
    const id = nextId++; // outside the updater: StrictMode may call updaters twice
    setMsgs((xs) => [...xs, { ...m, id } as Msg]);
  };

  /** Runs one request. Returns true if the stream ended cleanly (done or interrupt). */
  async function run(
    events: () => AsyncGenerator<StreamEvent> | Promise<AsyncGenerator<StreamEvent>>,
    retry: () => Promise<void>,
  ): Promise<boolean> {
    setBusy(true);
    setNode(null);
    try {
      for await (const ev of withEndCheck(await events())) {
        if (ev.type === "progress") setNode(ev.node);
        else if (ev.type === "answer") push({ role: "assistant", text: ev.text, citations: ev.citations });
        else if (ev.type === "interrupt") {
          push({ role: "approval", draft: ev.draft });
          return true;
        } else if (ev.type === "error") {
          push({ role: "error", message: errorText(ev, t), retry });
          return false;
        } else if (ev.type === "done") return true;
      }
      return false; // unreachable: withEndCheck always ends with a terminal event
    } catch (e) {
      push({ role: "error", message: errorText(toErrorEvent(e), t), retry });
      return false;
    } finally {
      setBusy(false);
      setNode(null);
    }
  }

  async function send(rawText: string) {
    const text = rawText.trim();
    if (!text || busy || pendingApproval || text.length > MAX_LEN) return;
    setInput("");
    push({ role: "user", text });
    const action = async () => {
      await run(async () => {
        threadId.current ??= await createThread();
        return sendMessage(threadId.current, text);
      }, action);
    };
    await action();
  }

  async function onResume(msgId: number, action: ResumeAction, text?: string) {
    const go = async () => {
      // The card stays open until the server confirms; on failure the user can retry or choose again.
      const ok = await run(() => resume(threadId.current!, action, text), go);
      if (ok) setMsgs((xs) => xs.map((m) => (m.id === msgId && m.role === "approval" ? { ...m, outcome: action } : m)));
    };
    await go();
  }

  return (
    <div className="mx-auto flex h-dvh max-w-4xl flex-col px-4 sm:px-8">
      <header className="flex items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-700 py-5 sm:py-6">
        <div className="flex min-w-0 items-center gap-3">
          <span aria-hidden="true" className="brand-mark">B</span>
          <div><p className="eyebrow">{t.eyebrow}</p><h1 className="text-base font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-lg">{t.title}</h1></div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
        <button type="button" role="switch" aria-label={t.darkMode} aria-checked={theme === "dark"}
          className="theme-switch" onClick={() => { const next = toggleTheme(theme, window.localStorage); applyTheme(next); setTheme(next); }}>
          <span aria-hidden="true" className="theme-switch-thumb" />
        </button>
        <button
          type="button"
          onClick={() => setLang(lang === "en" ? "tr" : "en")}
          className="language-button"
        >
          {t.language}
        </button>
        </div>
      </header>

      <div role="note" className="notice mt-5">
        <strong>{t.disclaimerTitle}</strong> {t.disclaimer}
        {MOCK && <p className="mt-1 font-medium">{t.mock}</p>}
      </div>

      <main ref={messageArea} className="min-h-0 flex-1 space-y-5 overflow-y-auto py-6 sm:py-8" aria-live="polite">
        {msgs.length === 0 && !busy && (
          <section className="welcome" aria-labelledby="welcome-title">
            <div aria-hidden="true" className="welcome-icon">✦</div>
            <h2 id="welcome-title" className="mt-5 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100 sm:text-3xl">{t.welcome}</h2>
            <p className="mt-2 max-w-xl leading-relaxed text-slate-600 dark:text-slate-300">{t.welcomeText}</p>
            <p className="eyebrow mt-8">{t.examplesLabel}</p>
            <div className="mt-3 grid gap-2 sm:grid-cols-2">
              {t.examples.map((example) => <button key={example} type="button" className="example" onClick={() => { void send(example); }}>{example}<span aria-hidden="true">↗</span></button>)}
            </div>
          </section>
        )}
        {msgs.map((m) => (
          <MessageView key={m.id} m={m} t={t} busy={busy} canRetry={m.id === lastErrorId && m.id === msgs[msgs.length - 1].id} onResume={onResume} />
        ))}
        {busy && (
          <p role="status" className="progress">
            <span className="progress-dot" aria-hidden="true" />
            {node ? (t.nodes[node] ?? node) : t.working}…
          </p>
        )}
      </main>

      {pendingApproval && <p className="mb-2 text-sm font-medium text-amber-900 dark:text-amber-200">{t.approvalPending}</p>}
      <form onSubmit={(e) => { e.preventDefault(); void send(input); }} className="composer shrink-0">
        <div className="flex items-end gap-2">
        <label className="sr-only" htmlFor="q">{t.placeholder}</label>
        <textarea
          id="q"
          rows={2}
          value={input}
          maxLength={MAX_LEN}
          disabled={pendingApproval}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
          placeholder={t.placeholder}
          className="composer-input"
        />
        <button
          type="submit"
          disabled={busy || pendingApproval || !input.trim()}
          className="primary-button"
        >
          {t.send}
        </button>
        </div>
        <p className="mt-2 hidden text-xs text-slate-500 dark:text-slate-300 sm:block">{t.inputHint}</p>
      </form>
    </div>
  );
}

function MessageView(props: {
  m: Msg;
  t: Dict;
  busy: boolean;
  canRetry: boolean;
  onResume: (id: number, a: ResumeAction, text?: string) => void;
}) {
  const { m, t } = props;
  if (m.role === "user")
    return <div className="user-message">{m.text}</div>;
  if (m.role === "assistant") return <Answer text={m.text} citations={m.citations} t={t} />;
  if (m.role === "approval") return <ApprovalCard m={m} t={t} busy={props.busy} onResume={props.onResume} />;
  return (
    <div role="alert" className="error-card">
      <strong>{t.errorTitle}</strong> <span className="break-words">{m.message}</span>{" "}
      {m.retry && props.canRetry && (
        <button type="button" disabled={props.busy} onClick={m.retry} className="font-semibold underline underline-offset-2">
          {t.retry}
        </button>
      )}
    </div>
  );
}

// SEC-6: model text is rendered as React text nodes only, never as HTML.
function Answer({ text, citations, t }: { text: string; citations: Citation[]; t: Dict }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="answer-card">
      <p className="whitespace-pre-wrap break-words leading-relaxed [overflow-wrap:anywhere]">
        {splitCitations(text).map((s, i) =>
          s.kind === "text" ? (
            <span key={i}>{s.text}</span>
          ) : (
            <button
              key={i}
              type="button"
              onClick={() => setOpen(open === `${i}` ? null : `${i}`)}
              aria-expanded={open === `${i}`}
              className="citation"
            >
              {s.docId} p.{s.page}
            </button>
          ),
        )}
      </p>
      {splitCitations(text).map((s, i) =>
        s.kind === "cite" && open === `${i}` ? (
          <Passage key={i} c={findCitation(citations, s.docId, s.page)} label={s.raw} t={t} onClose={() => setOpen(null)} />
        ) : null,
      )}
    </div>
  );
}

function Passage({ c, label, t, onClose }: { c?: Citation; label: string; t: Dict; onClose: () => void }) {
  const url = safeUrl(c?.source_url);
  return (
    <div role="dialog" aria-label={label} className="passage">
      <div className="mb-1 flex justify-between gap-2">
        <span className="font-medium">{label}</span>
        <button type="button" onClick={onClose} className="text-stone-500 dark:text-slate-300 underline">{t.close}</button>
      </div>
      <blockquote className="whitespace-pre-wrap break-words text-stone-700 dark:text-slate-200">{c ? c.text : t.passageMissing}</blockquote>
      {url && (
        <a href={url} target="_blank" rel="noopener noreferrer" className="mt-2 inline-block break-all text-sky-800 dark:text-sky-300 underline">
          {t.source}
        </a>
      )}
    </div>
  );
}

function ApprovalCard(props: {
  m: Extract<Msg, { role: "approval" }>;
  t: Dict;
  busy: boolean;
  onResume: (id: number, a: ResumeAction, text?: string) => void;
}) {
  const { m, t, busy, onResume } = props;
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(m.draft);
  const done = m.outcome !== undefined;
  const outcomeText = { approve: t.approved, edit: t.edited, reject: t.rejected };
  return (
    <div className="approval-card">
      {!done && <p className="decision-badge">{t.decision}</p>}
      <p className="mb-3 mt-2 font-semibold text-slate-900 dark:text-slate-100">{t.approvalTitle}</p>
      {editing && !done ? (
        <textarea
          aria-label={t.draftLabel}
          value={draft}
          maxLength={MAX_LEN}
          onChange={(e) => setDraft(e.target.value)}
          rows={8}
          className="draft-input"
        />
      ) : (
        <pre className="draft-preview">{m.draft}</pre>
      )}
      {done ? (
        <p className="mt-2 text-sm text-stone-600 dark:text-slate-300">{outcomeText[m.outcome!]}</p>
      ) : (
        <div className="mt-3 flex flex-wrap gap-2">
          {editing ? (
            <>
              <button type="button" disabled={busy || !draft.trim()} onClick={() => onResume(m.id, "edit", draft)} className="action-primary">{t.saveEdit}</button>
              <button type="button" onClick={() => setEditing(false)} className="action-secondary">{t.cancel}</button>
            </>
          ) : (
            <>
              <button type="button" disabled={busy} onClick={() => onResume(m.id, "approve")} className="action-primary">{t.approve}</button>
              <button type="button" disabled={busy} onClick={() => setEditing(true)} className="action-secondary">{t.edit}</button>
              <button type="button" disabled={busy} onClick={() => onResume(m.id, "reject")} className="action-reject">{t.reject}</button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
