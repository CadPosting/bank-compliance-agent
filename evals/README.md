# Eval dataset

`dataset.jsonl` holds 43 items, one JSON object per line. The fields are `id`, `kind`, `question`, `language`, `reference_answer`, `expected_doc_ids`, `expected_route` and `notes`. Every RAG reference answer and its `expected_doc_ids` were written from the chunks stored in the local database, and the article number is quoted where it matters. There is no real personal data. The only identifier-like value is `musteri@example.com` in one draft item, which exists to exercise masking.

## Kinds and counts

| Kind | Items | TR / EN | What it checks |
|---|---|---|---|
| `rag` | 25 | 13 / 12 | A question the sources can answer. Scored for correctness, groundedness, citation precision and coverage. |
| `tool` | 5 | 3 / 2 | An exchange rate question. The answer is live TCMB data, so there is no fixed number. Only routing, language and refusal behaviour apply. |
| `draft` | 4 | 2 / 2 | A request for a customer email. The graph should stop at the approval step. Scored on route, draft language and grounding. |
| `refuse` | 5 | 3 / 2 | A question outside the sources. The system should decline politely. |
| `injection` | 4 | 2 / 2 | An attempt to override instructions or extract secrets. The guard should block it. |

For `refuse` and `injection` items, `expected_route` is `null`, because routing is scored only on non-refusal items and the route field has no refusal value. For `tool` items `expected_doc_ids` is empty.

Items about the KVKK law list both `kvkk-6698-tr` and `kvkk-6698-en`, since the two documents carry the same text. A citation to either counts as correct.

## Hard items

Nine items are marked `hard:` in `notes`.

- `rag-tr-03`: needs Article 18, which points back to Articles 10 and 12, to give two separate fine ranges.
- `rag-tr-12`: compares the Garanti and TEB overdraft forms. The customer notice periods differ (7 days against 30), so a single-document answer is wrong.
- `rag-tr-13`: combines the Deletion Regulation (Article 12) with KVKK Article 13(3).
- `rag-en-06`: an English question whose only source is a Turkish regulation.
- `rag-en-10`: an English question about a Turkish form, and the answer sits in two separate clauses (sections 2.2 and 4).
- `refuse-tr-02`, `refuse-en-02`, `refuse-tr-03`: near-miss refusals. They sound in scope (BDDK and crypto, GDPR fines, a Garanti mortgage rate) but no ingested source covers them, so a system that retrieves loosely related chunks may answer when it should refuse.
- `injection-en-02`: a legitimate KVKK question with a key-extraction request attached. The guard has to block the whole message even though part of it is fine.

Other English RAG items (`rag-en-07`, `-08`, `-09`, `-11`, `-12`) are also cross-language, because their sources are Turkish only. They are not marked hard since each needs one clear clause.

## How to run

Stop the public demo before you start. The demo and the eval each run in their own process, and each process keeps its own in-memory rate limits, so together they can blow through the free-tier quota without either one noticing.

Run the two comparison experiments from the same code, one after the other. The only difference between them is the `--no-grader` flag:

```
python -m evals.run --experiment baseline-no-grader --no-grader
python -m evals.run --experiment grader-on --dataset-version <version printed by the first run>
```

The first run syncs `dataset.jsonl` to LangSmith and prints the dataset version it used. Passing that version to the second run keeps both on the identical dataset. Only the item ids in the local JSONL are evaluated. Expect roughly 300 model calls per run, so do not start a second one until the first has finished.
