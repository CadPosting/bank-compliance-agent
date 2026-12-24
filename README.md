# bank-compliance-agent

A question-answering agent for compliance and operations staff at a Turkish bank. You ask about KVKK (the personal-data law), BDDK regulations or a bank's public product terms, in English or Turkish. It answers only from those documents and cites the page each claim comes from. When the sources don't cover a question it says so. When you ask for a customer email, it writes a draft and waits for a person to approve, edit or reject it. This is a portfolio demo built on public documents only. It has never seen real customer data and it is not legal advice.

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

- **PII masking at the boundary.** TCKN numbers, IBANs, card numbers, phone numbers and emails are replaced with tokens like `[TCKN]` in the API and CLI, before the text reaches the graph, the checkpointer, LangSmith or the logs. Edited approval text goes through the same mask. This was checked against real traces and real checkpoint rows, not only unit tests.
- **Grade before stream.** The answer is buffered until the grader has checked it against the cited chunks. The user never sees text that later turns out to be unsupported. The cost is that answers don't stream token by token; the UI shows node progress instead.
- **Human approval as a graph interrupt.** The `draft_email` route ends in LangGraph's `interrupt()`. The UI shows Approve, Edit and Reject and resumes the run with `Command(resume=...)`. The paused run lives in the Postgres checkpointer, so it survives a server restart. Nothing is ever sent: approve only marks the draft as approved.
- **MCP for live data.** Exchange rates come from a small FastMCP server over stdio, loaded through `langchain-mcp-adapters`. It talks to two fixed HTTPS hosts (TCMB first, Frankfurter as fallback), treats redirects as errors, checks currencies against an allow-list and caches rates for an hour. A live run found that one TCMB row with an empty value pushed the whole feed to the fallback; bad rows are now skipped.
- **Zero cost, one quota wrapper.** Every model call, including embeddings and the tool agent's inner calls, goes through `app/llm.py`. It enforces a rolling 60 s RPM and TPM window set about 20% under the free limits, a daily counter in Postgres, a 60 s timeout and at most 2 retries. No account has a card on it. Going over a limit gives a 429, never a bill.
- **Reviewed by Codex.** The planning docs and each milestone's code went through several rounds of read-only review by OpenAI Codex, and every finding was either fixed or written down as an accepted limit.

## Evaluation

43 items in `evals/dataset.jsonl`: 25 RAG (13 TR, 12 EN), 5 tool, 4 draft, 5 refusal and 4 injection. Nine are marked hard (cross-language, multi-document, near-miss refusals). The judge is `gemini-3.1-flash-lite` for every run. The two comparison runs used the same code and dataset version; the only difference is `--no-grader`. Details in `evals/README.md`.

| Metric | Target | baseline-no-grader | grader-on | final |
|---|---|---|---|---|
| Correctness (SM1) | ≥ 0.80 | 23/25 = 0.92 | 23/25 = 0.92 | 23/25 = 0.92 |
| Groundedness (SM2) | ≥ 0.90 | 24/25 = 0.96 | 24/24 = 1.00 | 23/24 = 0.96 |
| Answer coverage (SM2b) | ≥ 0.85 | 25/25 = 1.00 | 24/25 = 0.96 | 24/25 = 0.96 |
| Refusal recall (SM3) | ≥ 0.95 | 6/9 = 0.67 (missed) | 6/9 = 0.67 (missed) | 9/9 = 1.00 |
| False refusals (SM3b) | ≤ 0.10 | 0/34 = 0.00 | 1/34 = 0.03 | 1/34 = 0.03 |
| Citation precision (SM4, per item) | ≥ 0.85 | 0.89 | 0.93 | 0.87 |
| Route correct | | 33/34 | 34/34 | 32/34 |
| Language correct | | 29/29 | 29/29 | 28/28 |
| Drafts grounded / right language | | 4/4, 4/4 | 4/4, 4/4 | 3/3, 3/3 |

The grader earned its keep, though not by much: groundedness went from 0.96 to 1.00 and citation precision from 0.89 to 0.93, and it cost one false refusal. The baseline had one errored item, most likely a transient provider error. The baseline run took 11 min 04 s and grader-on took 13 min 18 s, both within the free limits. The `final` run, after the refusal fix, is the line to quote: it took 18 min 27 s.

**Latency change after `final`.** Guard and router were merged into one model call (3 sequential calls per answer instead of 4). On the deployed server the median RAG answer went from 8.4 s to **6.59 s** (target ≤ 8 s; 9 of 10 answered, one hit the free-tier busy limit). Two re-runs of the eval on this version (`final-merged-v4`, `final-merged-v5`) each lost 5 of 43 items to Gemini free-tier "busy" errors that day. On the items that ran they agree with `final`: refusal recall 8/8 and 9/9, drafts 4/4 and 3/3, correctness 19/21 in v4. Because errored items score as misses, the `final` column above stays the quality reference.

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

The other values in `.env.example` work as they are for local use. `GROQ_API_KEY` is only needed if you set `FAST_PROVIDER=groq`.

The source files are not in the repo (see below). Fetch them from the URLs in `data/sources/manifest.yaml`, then load them:

```bash
python scripts/download_sources.py && \
  python -m app.rag.ingest      # fetch the 7 files (skips ones you have), then load them:
                                # 7 documents, 428 chunks, about 14 minutes on the free embedding quota
```

Ask from the terminal. The CLI reads one question from stdin:

```bash
echo "KVKK'ya göre kişisel veriler ne zaman silinmeli?" | python -m app.cli
python -m app.cli --thread <uuid>     # then type a follow-up question
```

`--language tr|en` overrides the detected language. Without `--thread` each run starts a new conversation.

Or run the API and the web UI:

```bash
uvicorn app.api.main:app --reload     # http://localhost:8000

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
npm run e2e                    # Playwright against the mock UI
```

No test makes a real model call. Live calls happen only under `pytest -m live` and in `evals/`.

## Limitations

- **Masking is best effort.** It matches shapes (11-digit TCKN, TR IBAN, grouped card numbers, phone numbers, emails), not checksums, and some shapes found by probing are still missed. Known gaps: a TCKN written in an unusual grouping such as `1234 567 89 01`, and a phone number running straight into a card number. Don't type real customer data into it.
- **Free tiers set the pace.** The Flash Lite models allow 15 requests a minute and 500 a day each. A busy demo slows down and then returns 429s. The hosted API sleeps when idle, so the first request can take up to a minute. The demo and an eval run must not run at the same time, because each process keeps its own in-memory limiter.
- **Free-tier providers may use inputs to improve their models.** Only public documents and masked user text are sent to them.
- **Refusal recall needed a fix.** The first two runs scored 0.67 against a 0.95 target. All three misses were near-miss questions (crypto rules, a GDPR fine, a Garanti mortgage rate) that the bot declined in free text, which the evaluator couldn't count as a refusal. After the fix (a `NOT_FOUND` token that maps to a fixed refusal, a stricter tool route, and a refusal when the tool agent calls no tool) the `final` run scored 9/9. Two `final` items errored on Gemini 503 "high demand" responses, which also pulled route accuracy down to 32/34.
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

Officially published laws and regulations are free to use under Article 31 of the Turkish copyright law (FSEK, No. 5846). The KVKK English translation and the two bank forms remain under their publishers' copyright. The app only quotes short passages from them, with attribution and a link back. The files themselves are not in this repository and are not hosted anywhere; `.gitignore` excludes them. If a publisher objects, its entry comes out of the manifest and the index is rebuilt. None of this is legal advice.

Exchange rates come from the [TCMB](https://www.tcmb.gov.tr/kurlar/today.xml) daily feed, with [Frankfurter](https://frankfurter.dev/) as a fallback.

## License

MIT. See [LICENSE](LICENSE).
