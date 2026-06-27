# 🤖 NNRG AI Assistant — Web Knowledge Bot with PDF RAG

**Team Ravenclaw** · GenAI Internship 2026 · Milestone 3

An AI chatbot that answers questions **only** from the live NNRG College website
(https://nnrg.edu.in/) and/or a PDF uploaded by the user — never from general
knowledge, and never by hallucinating.

| Member | Responsibility |
|---|---|
| Shiva Patel | Backend, RAG pipeline, FastAPI, ChromaDB, Groq integration, Deployment |
| Ramya | Frontend, chat widget, responsive UI, JavaScript integration |
| Vaishnavi Sony | Website scraping, PDF processing, testing, README, documentation, demo |

---

## 1. Project Overview

The assistant answers questions about NNRG College — admissions, courses,
departments, faculty, placements, hostel, fees, academic calendar, etc. — by
combining two knowledge sources:

1. **Website** — fetched **live** from nnrg.edu.in on every single question.
   **Nothing from the website is ever cached or stored** (no ChromaDB, no
   disk file). Every answer reflects the page content at the moment the
   question is asked, so it's always up to date.
2. **Uploaded PDF** — extracted, chunked, embedded, and stored in **ChromaDB**
   so a user can ask follow-up questions about the same document without
   re-uploading it.

If a question is unrelated to NNRG College (e.g. "Who won the IPL?"), the bot
politely declines instead of answering from general knowledge.

---

## 2. Features

### ✅ Mandatory
- **Website knowledge** — live fetch + clean-text extraction (BeautifulSoup),
  no navigation/footer noise, ranked by semantic similarity to the question.
- **PDF RAG** — upload a PDF (brochure, syllabus, calendar, fee structure...),
  extracted with `pypdf` (falls back to PyMuPDF for image-heavy PDFs), chunked
  with `RecursiveCharacterTextSplitter`, embedded with HuggingFace
  `all-MiniLM-L6-v2`, stored in ChromaDB.
- **Smart source attribution** — every answer is tagged 🌐 Website,
  📄 Uploaded PDF, or 🌐📄 Both.
- **Out-of-domain detection** — keyword-based guard rejects unrelated
  questions before they ever reach the LLM.
- **Chat history** — session-based, sent with every request, used for
  conversational context.
- **Download chat** — export the full conversation as CSV.

### ✨ Bonus
- Floating chat widget (minimize/maximize, mobile responsive)
- Typing animation + auto-scroll
- Dark / light mode
- Markdown-formatted responses
- Copy-answer button
- 👍 / 👎 feedback on each response
- Suggested-question quick buttons
- Voice input (Web Speech API)
- Hybrid search (semantic similarity + keyword URL scoring) for the website
  side, semantic search for PDFs

---

## 3. Architecture

```
                         User
                           │
                           ▼
                Floating Chat Widget (HTML/CSS/JS)
                           │
                           ▼
                     FastAPI Backend
                           │
            ┌──────────────┴──────────────┐
            │                              │
     Live Website Fetch              Uploaded PDF
   (requests + BeautifulSoup)         (pypdf / PyMuPDF)
            │                              │
      Chunk (RecursiveCharacterTextSplitter, both paths)
            │                              │
   HuggingFace Embeddings            HuggingFace Embeddings
            │                              │
    Rank in-memory (NOT stored)      Stored in ChromaDB
            │                              │
            └──────────────┬───────────────┘
                            │
                  Merge top-k chunks
                            │
                   Groq (Llama 3.3 70B)
                            │
                            ▼
                  Final Answer + Source Badge
```

**Key design decision:** website content is *never persisted*. Every chat
request triggers a fresh live fetch of the relevant NNRG pages, so the bot
can never serve stale website information. PDF content *is* persisted in
ChromaDB (scoped to the session's uploaded documents) so the user isn't
forced to re-upload the same file for every follow-up question.

---

## 4. Folder Structure

```
NNRG-AI-Agent/
├── backend/
│   ├── app.py            # FastAPI app, routes, request/response models
│   ├── rag.py             # Unified RAG pipeline, out-of-domain guard, chunking
│   ├── scraper.py         # Live website discovery + fetch + clean-text extraction
│   ├── pdf_loader.py      # PDF text extraction (pypdf + PyMuPDF fallback)
│   ├── embeddings.py      # HuggingFace sentence-transformer wrapper
│   ├── vector_db.py       # ChromaDB integration (PDF chunks only)
│   ├── prompts.py         # System prompt + context-grounded prompt builder
│   ├── llm.py             # Groq API wrapper (Llama 3.3 70B)
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── uploads/                # PDF files saved here at upload time
├── chroma_db/              # ChromaDB persistence (PDF chunks only)
├── render.yaml             # Render deployment config (backend)
├── netlify.toml             # Netlify deployment config (frontend)
├── .gitignore
└── README.md
```

---

## 5. RAG Pipeline (step by step)

**Website path (live, no storage):**
```
User question → discover candidate NNRG URLs (search / sitemap / crawl)
             → fetch live HTML → strip nav/header/footer/ads
             → split into chunks → embed → rank by cosine similarity
             → top-k chunks passed to the prompt (discarded after the request)
```

**PDF path (persisted):**
```
PDF upload → extract text per page (pypdf, fallback PyMuPDF)
           → split into chunks → embed → upsert into ChromaDB
           ↓
User question → embed query → ChromaDB similarity search → top-k chunks
```

**Both paths converge:**
```
Website chunks + PDF chunks → grounded prompt (system prompt forbids
hallucination) → Groq Llama 3.3 70B → answer + source badge
```

---

## 6. API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check (used by Render) |
| `GET` | `/api/sources` | List indexed PDF documents + ChromaDB stats |
| `POST` | `/chat` | Ask a question. Body: `{"question": str, "session_history": [...]}` |
| `POST` | `/upload` | Upload a PDF (multipart form, field name `file`) |
| `DELETE` | `/session` | Clear session (client-side no-op signal) |
| `DELETE` | `/api/pdf/{doc_id}` | Remove an indexed PDF from ChromaDB |

**Example `/chat` response:**
```json
{
  "answer": "B.Tech admissions begin in June...\n\n🌐 **Website**",
  "source": "website",
  "website_sources": [{"url": "https://nnrg.edu.in/admissions"}],
  "pdf_sources": [],
  "is_out_of_domain": false
}
```

Interactive Swagger docs are auto-generated at `/docs` once the backend is
running.

---

## 7. Installation (local)

### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your GROQ_API_KEY
uvicorn app:app --reload --port 8000
```

### Frontend
```bash
cd frontend
# Open index.html directly in a browser, or serve it:
python -m http.server 3000
```
Visit `http://localhost:3000`. The widget talks to `http://localhost:8000`
by default (same-origin in production — see `API_BASE` in `script.js`).

---

## 8. Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | — | Free key from https://console.groq.com/keys |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Groq model name |
| `NNRG_BASE_URL` | No | `https://nnrg.edu.in/` | Website to scrape live |
| `MAX_PAGES_PER_QUERY` | No | `6` | Pages fetched live per question |
| `MAX_CHARS_PER_DOC` | No | `6000` | Max text kept per fetched page |
| `CHROMA_DB_PATH` | No | `./chroma_db` | PDF vector store location |
| `UPLOAD_DIR` | No | `./uploads` | Where uploaded PDFs are saved |
| `FRONTEND_URL` | No | `*` | CORS allowed origin (set to your Netlify URL in prod) |
| `PORT` | No | `8000` | Server port (Render sets this automatically) |

**Never commit your real `.env` file** — only `.env.example` is checked in.

---

## 9. Deployment

### Backend → Render
1. Push this repo to GitHub.
2. On Render: **New → Web Service** → connect the repo, root directory `backend`.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Add the `GROQ_API_KEY` environment variable in the Render dashboard
   (and any other overrides you need — see table above).
6. A `render.yaml` is included at the repo root for one-click "Blueprint" deploys.

### Frontend → Netlify / Vercel
1. Update `API_BASE` in `frontend/script.js` to your live Render URL.
2. **Netlify:** drag-and-drop the `frontend/` folder, or connect the repo
   with publish directory `frontend` (a `netlify.toml` is included).
3. **Vercel:** `vercel --cwd frontend` or import the repo and set the root
   directory to `frontend`.
4. Set `FRONTEND_URL` on the Render backend to your deployed frontend URL
   to lock down CORS.

---

## 10. Code Quality

- Modular architecture — each concern (scraping, PDF parsing, embeddings,
  vector store, prompting, LLM calls) lives in its own file.
- Type hints throughout function signatures.
- Structured logging (`logging` module, not `print`).
- Explicit exception handling with user-facing error messages
  (`PDFLoadError`, `LLMError`, `EmbeddingError`).
- No hardcoded secrets — all config via environment variables.

---

## 11. Screenshots

> _Add screenshots of the chat widget, PDF upload flow, and source
> attribution badges here before submission._

| Chat Widget | PDF Upload | Source Badge |
|---|---|---|
| _screenshot.png_ | _screenshot.png_ | _screenshot.png_ |

---

## 12. Future Improvements

- Replace the keyword-based out-of-domain detector with an embedding-based
  classifier for more nuanced gating.
- Add a re-ranking step (e.g. cross-encoder) on top of the cosine-similarity
  retrieval for higher precision on long pages.
- Persist chat history server-side (Redis) for multi-device continuity.
- Add Gemini as a fallback LLM if Groq rate-limits or a model is deprecated.
- Cache live website fetches for a few seconds per unique URL within a
  single multi-user burst (still no long-term storage) to reduce duplicate
  network calls under load.

---

## 13. Notes on the "No Storage" Website Design

Per project requirements, **the website is never scraped-and-stored** — there
is no persistent index of nnrg.edu.in content anywhere in this codebase.
Every question triggers a fresh `requests` fetch + BeautifulSoup parse, and
those chunks live only in memory for the duration of that single request.
This trades a small amount of latency per question for a guarantee that
website answers can never go stale or out of sync with the live site.
PDF content is the only thing persisted (in ChromaDB), since a PDF is a
static document the user explicitly uploaded for repeated reference within
a session.
