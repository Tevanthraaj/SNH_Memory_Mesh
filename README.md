# MemoryMesh

A general-purpose, conflict-aware long-term memory management engine for AI applications and agents.

## Architecture

- **Frontend:** Streamlit (`frontend/dashboard.py`) — pure HTTP client (no DB or LLM keys).
- **Backend API:** FastAPI (`app/main.py`, `app/api/*`).
- **Core Engine:** Deterministic Python (`app/core/*`) separating extraction (`extractor.py`), normalization (`normalizer.py`), local embeddings (`embedder.py`), candidate comparison (`comparator.py`), conflict resolution (`resolver.py`), and retrieval (`retriever.py`).
- **Database:** Supabase PostgreSQL + `pgvector` (`db/migrations/001_init.sql`, `app/db/*`) as the single source of truth.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   - `DATABASE_URL`: Supabase PostgreSQL connection string (`sslmode=require`, `pgvector` enabled).
   - `GROQ_API_KEY`: Groq API key.
3. Run the FastAPI backend (automatically applies `db/migrations/001_init.sql` on startup):
   ```powershell
   uvicorn app.main:app --reload
   ```
4. In a second terminal, launch the Streamlit dashboard:
   ```powershell
   streamlit run frontend/dashboard.py
   ```

## Testing

Run the Pytest suite:
```powershell
pytest -v
```

