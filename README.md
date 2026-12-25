# bank-compliance-agent

A question-answering agent for compliance and operations staff at a Turkish bank. You ask about KVKK (the personal-data law), BDDK regulations or a bank's public product terms, in English or Turkish. Answers about those documents are meant to come only from them, with citations (PDFs get page numbers, HTML sources have none). A model writes the answers, so it can miss a citation or get one wrong. Exchange-rate questions are the exception: a live tool answers those, not the documents. When the sources don't cover a question, it's meant to say so. When you ask for a customer email, it writes a draft and waits for a person to approve, edit or reject it. This is a portfolio demo built on public documents only. It has never seen real customer data and it is not legal advice.

Built with LangGraph, LangChain, pgvector, an MCP server, FastAPI and React. The whole thing runs on free tiers, and I wanted it that way: no card on any account, so nothing can ever bill.

## Demo

Recorded on the live deployment at phone size, sped up 6x: a cited answer with its source passage, then a drafted email approved by a person.

![Live demo on a phone-sized screen](docs/img/demo.gif)

## Screenshots

These come from the web UI in mock mode (`VITE_MOCK=1`), so the answer text and passages are canned, not model output.

| Cited answer, passage open | Draft waiting for approval | Turkish UI |
|---|---|---|
| ![Answer with a citation chip and its source passage open](docs/img/answer-citation.png) | ![Draft email card with Approve, Edit and Reject buttons](docs/img/approval-card.png) | ![The same chat with the interface switched to Turkish](docs/img/turkish-ui.png) |

## Architecture

```mermaid
flowchart LR
    UI[React UI] -- "POST /threads/{id}/messages (SSE)" --> API[FastAPI]
    API -- "mask_pii, then input" --> G

    subgraph G[LangGraph graph]
        guard --> router
        guard -- injection / out of scope --> refuse
        router -- rag / draft_email --> retrieve
        router -- tool --> tool_agent
        retrieve -- rag --> answer --> grade
        retrieve -- draft_email --> draft --> grade
        grade -- unsupported --> refuse
        grade -- supported draft --> approval["approval (interrupt)"]
    end

    G --> W[Quota wrapper: RPM, TPM, daily cap, timeout, retries]
    W --> Gemini[Gemini free tier: chat + embeddings]
    retrieve --> PG[(Postgres: pgvector chunks + checkpointer)]
    G -. state .-> PG
    tool_agent -- stdio --> MCP[MCP rates server]
    MCP --> TCMB[TCMB today.xml]
    MCP -. fallback .-> FF[Frankfurter]
    G -. traces .-> LS[LangSmith traces + evals]
```

An answer that fails the grade gets one query rewrite and retry before it is refused. That loop is left out of the diagram to keep it readable.

## What is worth looking at

- **PII masking at the boundary.** TCKN numbers, IBANs, card numbers, phone numbers and emails are replaced with tokens like `[TCKN]` in the API and CLI, before the text reaches the graph, the checkpointer, LangSmith or the logs. Edited approval text goes through the same mask. It's best effort, though: PII it fails to match can reach the graph, the checkpointer, LangSmith and the model provider. Besides unit tests, I checked the masking against real traces and real checkpoint rows.
- **Grade before stream.** RAG answers and drafts are held back until a grader has checked them against the cited chunks, to catch unsupported text before anyone sees it. The grader is a model, so it can be wrong, and tool answers don't go through it. The cost is that answers don't stream token by token; the UI shows node progress instead.
- **Human approval as a graph interrupt.** The `draft_email` route ends in LangGraph's `interrupt()`. The UI shows Approve, Edit and Reject and resumes the run with `Command(resume=...)`. The paused run lives in the Postgres checkpointer, so it survives a server restart. Nothing is ever sent: approve only marks the draft as approved.
- **MCP for live data.** Exchange rates come from a small FastMCP server over stdio, loaded through `langchain-mcp-adapters`. It talks to two fixed HTTPS hosts (TCMB first, Frankfurter as fallback), treats redirects as errors, checks currencies against an allow-list and caches rates for an hour. A live run found that one TCMB row with an empty value pushed the whole feed to the fallback; bad rows are now skipped.
- **Zero cost, one quota wrapper.** Every model call, including embeddings and the tool agent's inner calls, goes through `app/llm.py`. It enforces a rolling 60 s RPM and TPM window, a daily counter in Postgres, a 25 s timeout and at most 2 attempts (one retry). The windows sit about 20% under the free limits, except embedding TPM, which is 15K, half of the 30K free limit. No account has a card on it, so going over a limit never produces a bill. The API returns 429 for its per-IP limits and 503 for its global and daily caps, and a model that's busy or out of quota shows up as an `error` event in the SSE stream.
- **Reviewed by Codex.** The planning docs and each milestone's code went through several rounds of read-only review by OpenAI Codex, and every finding was either fixed or written down as an accepted limit.

## Evaluation

43 items in `evals/dataset.jsonl`: 25 RAG (13 TR, 12 EN), 5 tool, 4 draft, 5 refusal and 4 injection. Nine are marked hard (cross-language, multi-document, near-miss refusals). The judge is `gemini-3.1-flash-lite` for every run. The two comparison runs used the same code and dataset version; the only difference is `--no-grader`. Details in `evals/README.md`.

| Metric | Target | baseline-no-grader | grader-on | final (deployed version) |
|---|---|---|---|---|
| Correctness (SM1) | ≥ 0.80 | 23/25 = 0.92 | 23/25 = 0.92 | 22/25 = 0.88 |
| Groundedness (SM2) | ≥ 0.90 | 24/25 = 0.96 | 24/24 = 1.00 | 22/22 = 1.00 |
| Answer coverage (SM2b) | ≥ 0.85 | 25/25 = 1.00 | 24/25 = 0.96 | 22/25 = 0.88 |
| Refusal recall (SM3) | ≥ 0.95 | 6/9 = 0.67 (missed) | 6/9 = 0.67 (missed) | 9/9 = 1.00 |
| False refusals (SM3b) | ≤ 0.10 | 0/34 = 0.00 | 1/34 = 0.03 | 3/34 = 0.09 |
| Citation precision (SM4, per item) | ≥ 0.85 | 0.89 | 0.93 | 0.95 |
| Route correct | | 33/34 | 34/34 | 34/34 |
| Language correct | | 29/29 | 29/29 | 27/27 |
| Drafts grounded / right language | | 4/4, 4/4 | 4/4, 4/4 | 4/4, 4/4 |

The grader earned its keep, though not by much: groundedness went from 0.96 to 1.00 and citation precision from 0.89 to 0.93, and it cost one false refusal. The baseline had one errored item, most likely a transient provider error. The baseline run took 11 min 04 s and grader-on took 13 min 18 s, both within the free limits. The `final` column, after the refusal fix and the latency change, is the line to quote.

**The `final` column is the deployed version.** Guard and router share one model call (3 sequential calls per answer instead of 4). On the deployed server the median RAG answer went from 8.4 s to **6.59 s** (target ≤ 8 s; 10 requests, 1 of which hit a busy error). The clean run of this version (`final-merged-v7`, 0 errors on 43 items) is the one in the table. An earlier run of the 4-call graph scored correctness 0.92 and citation precision 0.87; two other runs of the 3-call version lost 5 of 43 items each to Gemini free-tier "busy" errors and are not reported.

## Free tiers used

Nothing here costs money. There is no card on any of these accounts, so a limit can stop the demo but can't bill it.

| Service | What it does here | Free limits that matter (checked 2026-12-22) |
|---|---|---|
| Google AI Studio, `gemini-3.5-flash-lite` | answers and email drafts | 15 requests/min, 250K tokens/min, 500 requests/day |
| Google AI Studio, `gemini-3.1-flash-lite` | guard, router, grader and eval judge | 15 requests/min, 250K tokens/min, 500 requests/day |
| Google AI Studio, `gemini-embedding-001` | 768-dim embeddings | 100 requests/min, 30K tokens/min, 1,000 requests/day |
| LangSmith Developer plan | traces and eval experiments | 5,000 traces/month |
| Render free web service and static site | API and web UI | sleeps when idle (check Render's current free plan) |
| Neon free Postgres | pgvector chunks and the checkpointer | small storage cap, ample for 428 chunks (check Neon's current free plan) |
| TCMB and Frankfurter | exchange rates | public, no key |

Gemini's daily limits reset at midnight Pacific time, not UTC. I learned that the hard way during an eval run, and the quota counter now uses the Pacific day. Groq is supported as an optional fast provider but isn't needed.

## Run it locally

You need Python 3.12, Docker, Node.js and two free keys: a Google AI Studio key (Gemini) and a LangSmith key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

docker compose up -d          # Postgres 16 with pgvector on 127.0.0.1:5432

cp .env.example .env          # then set GOOGLE_API_KEY and LANGSMITH_API_KEY
```

Set `LANGSMITH_ENDPOINT` to the one for your LangSmith account's region; the default in `.env.example` is the EU one. The other values work as they are for local use. If you set `FAST_PROVIDER=groq`, you also need `GROQ_API_KEY` and a Groq model ID in `MODEL_FAST`.

The source files are not in the repo (see below). Fetch them from the URLs in `data/sources/manifest.yaml`, then load them:

```bash
python scripts/download_sources.py && \
  python -m app.rag.ingest      # fetch the 7 files (skips ones you have), then load them:
                                # 7 documents, 428 chunks, about 28 minutes in the last logged run; it varies
```

Ask from the terminal. The CLI reads one question from stdin:

```bash
echo "KVKK'ya göre kişisel veriler ne zaman silinmeli?" | python -m app.cli
python -m app.cli --thread PASTE_THREAD_ID_HERE     # then type a follow-up question
```

The first run prints its ID as `thread: ...`; put that in place of `PASTE_THREAD_ID_HERE`. `--language tr|en` overrides the detected language. Without `--thread` each run starts a new conversation.

Or run the API and the web UI:

```bash
uvicorn app.api.main:app --reload     # http://localhost:8000

# uvicorn keeps running, so open a second terminal in the repo root for the web UI
cd web
npm install
npm run dev                           # http://localhost:5173
```

To try the UI with no backend at all, run `VITE_MOCK=1 npm run dev` in `web/`.

Deploying to Render and Neon is covered in `docs/DEPLOY.md`.

## Tests

```bash
pytest -q                      # unit, graph and API tests, all with fake models
pytest -q --run-db -m db       # needs the Docker Postgres from docker compose
pytest -q -m mcp               # starts the real MCP server as a child process, HTTP mocked

cd web
npm test                       # vitest
npx playwright install chromium   # needed once on a fresh install
npm run e2e                    # Playwright against the mock UI
```

No test makes a real model call. Live calls happen only under `pytest -m live` and in `evals/`.

## Limitations

- **Masking is best effort.** It matches shapes (11-digit TCKN, TR IBAN, grouped card numbers, phone numbers, emails), not checksums, and some shapes found by probing are still missed. Known gaps: a TCKN written in an unusual grouping such as `1234 567 89 01`, and a phone number running straight into a card number. Don't type real customer data into it.
- **Free tiers set the pace.** The Flash Lite models allow 15 requests a minute and 500 a day each. A busy demo slows down and then starts returning errors. The hosted API sleeps when idle, so the first request can take a minute or more. The demo and an eval run must not run at the same time, because each process keeps its own in-memory limiter.
- **Free-tier providers may use inputs to improve their models.** They get public document text and your text after masking, so any PII the mask missed goes with it.
- **Refusal recall needed a fix.** The first two runs scored 0.67 against a 0.95 target. All three misses were near-miss questions (crypto rules, a GDPR fine, a Garanti mortgage rate) that the bot declined in free text, which the evaluator couldn't count as a refusal. After the fix (a `NOT_FOUND` token that maps to a fixed refusal, a stricter tool route, and a refusal when the tool agent calls no tool) the `final` run scored 9/9.
- **Retrieval misses on comparisons.** One question comparing the Garanti and TEB overdraft forms found only the Garanti form.
- **Small corpus.** Seven documents. Users cannot upload their own.

## Data sources and terms

| Document | Source |
|---|---|
| KVKK, Law No. 6698 (TR) | [mevzuat.gov.tr](https://www.mevzuat.gov.tr/MevzuatMetin/1.5.6698.pdf) |
| KVKK, Law No. 6698 (official EN translation) | [kvkk.gov.tr](https://www.kvkk.gov.tr/Icerik/6649/Personal-Data-Protection-Law) |
| Regulation on deletion, destruction or anonymisation of personal data | [Resmî Gazete](https://www.resmigazete.gov.tr/eskiler/2017/10/20171028-10.htm) |
| BDDK regulation on banks' information systems and electronic banking | [mevzuat.gov.tr](https://www.mevzuat.gov.tr/File/GeneratePdf?mevzuatNo=34360&mevzuatTur=KurumVeKurulusYonetmeligi&mevzuatTertip=5) |
| BDDK regulation on banks' support services (outsourcing) | [mevzuat.gov.tr](https://www.mevzuat.gov.tr/File/GeneratePdf?mevzuatNo=15481&mevzuatTur=KurumVeKurulusYonetmeligi&mevzuatTertip=5) |
| Garanti BBVA overdraft account information form | [garantibbva.com.tr](https://www.garantibbva.com.tr/content/dam/public-website/pdf/sozlesmeler/tr/2025/kredili-mevduat-hesabi-kullandirim-bilgilendirme-formu.pdf) |
| TEB overdraft account pre-contract information form | [teb.com.tr](https://www.teb.com.tr/UPLOAD/PDF/2024/Mevduat/KMH/13.KRE.FR.3029-Kredili-Mevduat-Hesabi-Sozlesme-oncesi-Bilgi-Formu.pdf) |

Officially published laws and regulations are free to use under Article 31 of the Turkish copyright law (FSEK, No. 5846). The KVKK English translation and the two bank forms remain under their publishers' copyright. The app stores their extracted text in Neon, sends retrieved passages to the model provider, and shows passages with attribution and a link back. Nothing enforces how much of a passage an answer quotes. The files themselves are not in this repository and are not hosted anywhere; `.gitignore` excludes them. If a publisher objects, its entry comes out of the manifest and the index is rebuilt. None of this is legal advice.

Exchange rates come from the [TCMB](https://www.tcmb.gov.tr/kurlar/today.xml) daily feed, with [Frankfurter](https://frankfurter.dev/) as a fallback.

## License

MIT. See [LICENSE](LICENSE).
