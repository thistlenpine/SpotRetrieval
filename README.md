# Drive RAG

Ask questions over your `G:\My Drive` files (everything except `999_Private`,
which is never indexed). Retrieval is hybrid (vector + keyword) with a
Claude-based rerank step; generation is Claude with cited sources.

## Prerequisites

1. **Python packages**

   ```
   pip install -r requirements.txt
   ```

2. **Anthropic API key** — create one at https://console.anthropic.com,
   then copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY`.

3. **Ollama** (local embeddings, so document content never leaves your
   machine during indexing):
   - Install from https://ollama.com
   - Pull the embedding model: `ollama pull nomic-embed-text`
   - Make sure the Ollama app/service is running before you ingest or ask
     questions.

4. **Google Drive/Docs/Sheets API access** (needed because `.gdoc`/`.gsheet`
   files in Drive are pointer stubs, not real content):
   - Go to https://console.cloud.google.com and create a project (or reuse
     one).
   - Enable the **Google Drive API**, **Google Docs API**, and **Google
     Sheets API** for that project.
   - Go to "APIs & Services > Credentials" > "Create Credentials" > "OAuth
     client ID" > Application type **Desktop app**.
   - Download the client secret JSON and save it as
     `credentials/client_secret.json` in this project.
   - Run `python scripts/setup_google_auth.py` once — it opens a browser to
     complete the consent flow and caches a token in
     `credentials/token.json`.

## Usage

Index (or re-index) your Drive files:

```
python scripts/ingest.py
```

This is incremental — re-running it only reprocesses new or changed files.
You can also trigger it from the app's sidebar.

Launch the app:

```
streamlit run src/app.py
```

## What's excluded

Any directory literally named `999_Private`, at any depth under `G:\My
Drive`, is skipped during ingestion — it's never read, chunked, embedded, or
indexed. Check the ingestion log output to confirm exclusions.

## Testing

The test suite covers chunking, file walking/exclusion, text extraction,
embedding calls, the sqlite-vec/BM25 index, hybrid search fusion, Claude
rerank/generation (mocked), and the incremental ingestion pipeline. External
services (Ollama, Anthropic, Google APIs) are mocked; sqlite-vec and BM25 run
for real against a temporary on-disk index.

```
pip install -r requirements-dev.txt
pytest
```

CI runs the same suite on every push and pull request via
`.github/workflows/tests.yml`.

## Project layout

- `src/ingest/` — walks Drive, extracts/export text, chunks, embeds, indexes
- `src/retrieval/` — hybrid (vector + BM25) search and Claude rerank
- `src/generation/` — builds the cited prompt and calls Claude for answers
- `src/app.py` — Streamlit UI
- `scripts/` — CLI entry points for one-off tasks
- `data/` — sqlite-vec DB, BM25 index, ingestion state (gitignored)
- `credentials/` — Google OAuth client secret + token (gitignored)
