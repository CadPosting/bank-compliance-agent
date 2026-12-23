# Deploy the demo

1. Create a Neon free project. In its SQL editor, run `CREATE EXTENSION IF NOT EXISTS vector;`, then run `db/init.sql` against the same database.
2. Import this repository as a Render Blueprint. Choose free services. Do not add a card to Neon, Render, or any model provider account.
3. Set the API environment variables in Render. Use the Neon connection string for `DATABASE_URL`, a JSON array containing the static site's URL for `ALLOWED_ORIGINS`, and your free-tier provider settings. `GROQ_API_KEY` is needed only when `FAST_PROVIDER` is `groq`. Set the static site's `VITE_API_URL` to the API's HTTPS URL, then redeploy the static site. If the API uses a custom domain, add that exact origin to `connect-src` in `render.yaml` and redeploy.
4. On your own machine, install the project and put the public source files named in `data/sources/manifest.yaml` in `data/sources/`. Set `DATABASE_URL` to the Neon connection string and configure the provider variables in your shell, then run `python -m app.rag.ingest` from the repository root. Keep credentials out of commands, files, and logs shared with others.
5. Open the static site and check a question and its citations. Check response headers with `curl -I` against the site URL. Do not run evals while the public demo is live; the quota limiter assumes one API worker and no concurrent eval process.
