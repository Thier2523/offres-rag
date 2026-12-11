# Offres RAG — internship-offer search assistant

Ask a question in natural language (*"Any AI internships in Canada?"*) and get the matching internship offers
from my engineering school's shared folder, with their key facts and an LLM-written answer that cites its sources.

- **End-to-end RAG**: data ingestion from a Nextcloud share (WebDAV), text extraction, chunking, retrieval, grounded generation.
- **FastAPI** service with request validation, NDJSON **streaming**, auto-generated API docs (`/docs`).
- **Runs fully locally** with [Ollama](https://ollama.com) (Qwen2.5 3B on CPU) — or any OpenAI-compatible API.
- **Docker** image + `docker compose` setup; automatic background sync of new offers.
- **Evaluated**: retrieval test set (correct offer in the top 6 for 16/16 questions, top 1 for 14/16) and unit/API tests with pytest.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688) ![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

## How it works

```
Nextcloud share ──WebDAV PROPFIND/GET──► data/files ──pdftotext / docx──► clean text
   (every 6 h, only new or modified files)                                  │
                                                                            ▼
                         rule-based fact sheet per offer (company, location, duration, deadline, contact)
                         sentence-aware chunks (~1,200 chars, 200 overlap)
                         BM25 index  [+ embeddings when an embedding API is configured]
                                                                            │
question ─► query analysis (stop words, FR/EN synonyms, location detection & expansion)
         ─► hybrid retrieval (BM25 + vectors, reciprocal rank fusion)
         ─► per-offer re-ranking (title match bonus, location filter)
         ─► stream #1: offer cards (instant, facts copied from the documents)
         ─► stream #2: LLM answer grounded in the fact sheets + extracts, with [S1] citations
```

Design choices:

| Problem | Solution |
|---|---|
| Small CPU-only model hallucinates locations | Facts are extracted by rules and shown as cards; the LLM only summarises and receives the fact sheet first |
| Answers took ~75 s with nothing on screen | Cards stream in ~2 s, the LLM answer streams token by token; model kept warm in memory |
| 70-offer booklets outranked specific offers | Document-level re-ranking with a title-match bonus |
| "Canada" missed offers that only say "Québec" | Location dictionary (FR/EN + cities) used for query expansion and filtering |
| Offers written in English, questions in French | FR↔EN technical synonym groups (and optional multilingual embeddings) |
| Folder updated regularly by the school | Incremental WebDAV sync (size + last-modified), deleted files removed, index rebuilt only on change |
| HTTPS inspected by an antivirus | OS trust store via `truststore`; extra root CAs injectable in the Docker build (`certs/`) |

## Project layout

```
app/
  box.py        Nextcloud/WebDAV client (PROPFIND listing, downloads)
  extract.py    PDF (poppler) and DOCX text extraction
  fiche.py      rule-based fact sheet: locations, durations, deadlines, e-mails
  search.py     chunking, BM25, vector search, hybrid fusion and re-ranking
  llm.py        Ollama / OpenAI-compatible chat (streaming) and embeddings
  pipeline.py   sync + index build (CLI: python -m app.pipeline)
  main.py       FastAPI app: /api/ask (NDJSON stream), /api/health, /api/sync, /file/{id}
index.html      single-page UI
scripts/eval_retrieval.py   retrieval benchmark (top-1 / top-3 / top-6)
tests/          pytest: search, fact extraction, WebDAV parsing (mocked), API streaming
```

## Run it

1. `cp config.example.json config.json` and paste the public share link in `shareUrl`.
2. Install [Ollama](https://ollama.com) and pull the model: `ollama pull qwen2.5:3b`.

**With Docker**

```bash
docker compose up --build        # http://127.0.0.1:3210
```

**Without Docker** (Python 3.11+, `pdftotext` from poppler on the PATH)

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m app.main                                   # http://127.0.0.1:3210 — API docs at /docs
```

The first start downloads and indexes the offers; afterwards the service checks the share every `syncEveryHours`.

### Use a cloud model instead (optional)

Any OpenAI-compatible API works. Example with Google Gemini (free tier) — put `GEMINI_API_KEY=...` in `.env`, then in `config.json`:

```json
"chat":       { "provider": "openai", "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-2.5-flash", "apiKeyEnv": "GEMINI_API_KEY" },
"embeddings": { "provider": "openai", "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-embedding-001", "dimensions": 768, "apiKeyEnv": "GEMINI_API_KEY" },
"fallbackChat": { "provider": "ollama", "baseUrl": "http://127.0.0.1:11434", "model": "qwen2.5:3b" }
```

Embeddings are cached by content hash: only new chunks are embedded on later syncs. If the cloud API fails, the local model answers.

## API

```bash
curl -N -X POST http://127.0.0.1:3210/api/ask -H "Content-Type: application/json" \
     -d '{"question": "AI internships in Canada?", "profile": "Python, PyTorch, 6 months"}'
```

Response: one JSON object per line — `sources` (offer cards), optional `notice`, `model`, many `token`, then `done`.

## Tests and evaluation

```bash
pytest                              # unit + API tests (no network, no LLM)
ruff check .                        # lint (config in pyproject.toml)
python -m scripts.eval_retrieval    # retrieval benchmark on the real index
```

Current results (keyword mode, 215 offers): **top-1 14/16, top-3 15/16, top-6 16/16**.

## Limits

- The 3B local model can still over-interpret sources: the cards (extracted facts) are the reference.
- No OCR yet: scanned PDFs and images are indexed by file name only.
- Fact sheets are rule-based (regular expressions): always check the original offer.
- The offer documents themselves are not part of this repository.

## License

MIT — see [LICENSE](LICENSE).
