# Adaptive Corrective RAG (CRAG) with LangGraph

A full-stack AI document & web assistant built with **LangGraph**, **Groq**, **FastAPI**, and **React**. Upload any PDF or text file and ask questions—if your file doesn't have the answer, the agent automatically searches the live web and fact-checks its own response before replying.

---

## 1. What Problem Does It Solve?

Normal RAG (Retrieval-Augmented Generation) chatbots follow a blind, one-way pipeline (`Search → Answer`), which breaks in three common ways:
1. **Irrelevant chunks pollute the answer:** Vector/keyword search always returns *something*, even when none of the chunks actually answer the question.
2. **Stuck when data is missing:** If your PDF doesn't contain the answer, normal RAG either fails or guesses.
3. **No hallucination check:** The AI may invent facts outside the retrieved text or miss what you asked.

**This project solves all three** by checking chunk quality first, switching to live web search automatically when local documents fall short, and verifying the final answer for hallucinations before showing it.

---

## 2. Why CRAG and Why LangGraph?

- **Why CRAG (Corrective RAG)?** Standard RAG blindly trusts whatever chunks it retrieves; CRAG adds decision checkpoints so bad chunks are filtered out and missing local knowledge automatically triggers external web search.
- **Why LangGraph?** Standard chains only run in a straight line; LangGraph models the assistant as a cyclic state machine (`StateGraph`) that can branch (`Local Docs` vs. `Web Search`) and loop back to fix itself if verification fails.

---

## 3. How It Works (Step-by-Step)

When you upload a document and ask a question, the system runs this pipeline:

1. **PDF / File Extraction & Chunking (`api/index.py`, `src/retriever.py`)**  
   When you upload a `.pdf`, `.txt`, `.md`, `.csv`, `.json`, or `.py` file (up to 10 MB), `pypdf` extracts text page-by-page (tagging sources like `file.pdf (p.3)`), and splits it into ~750-character overlapping chunks (120-character overlap) along paragraph breaks.
2. **Storage & Fast Retrieval — No Heavy Vector DB (`src/retriever.py`)**  
   Instead of running PyTorch/ChromaDB (which exceeds Vercel's 250 MB serverless limit), parsed chunks are kept statelessly in the React session and passed with your question to `/api/ask`. At query time, a pure-Python **Okapi BM25** retriever scores chunks by keyword frequency, term rarity (IDF), length normalization, and a `1.25×` exact-phrase boost to pick the top 3 matches (**0 LLM calls**). *(If no file is uploaded, it uses `data/sample_docs.txt`.)*
3. **Batch Document Scoring (`grade_documents`)**  
   A single structured Groq call evaluates all 3 retrieved chunks at once and keeps only the ones that genuinely help answer your question. *(If BM25 finds zero keyword overlap, it skips this call completely to save Groq quota.)*
4. **Automatic Web Search Fallback (`transform_query` → `web_search`)**  
   If no local chunks pass the check, Groq rewrites your question into focused search keywords and queries **Tavily Search** (falling back automatically to **DuckDuckGo** if no Tavily key is configured).
5. **Answer Generation & Self-Check (`generate` → `verify_generation`)**  
   Groq writes an answer strictly from the curated context, then runs one combined verification check confirming that **(a)** every claim is grounded in the context and **(b)** the answer actually addresses your question—capped by a `MAX_RETRIES = 2` circuit breaker so it never loops endlessly.

```mermaid
flowchart TD
    Start([User Question]) --> Retrieve["1. Retrieve (Okapi BM25, 0 LLM calls)"]
    Retrieve --> Grade["2. Batch Grade Chunks (1 Groq call)"]
    Grade --> Route{"Relevant local chunks found?"}
    Route -- Yes --> Generate["4. Generate Grounded Answer"]
    Route -- No --> Rewrite["3a. Rewrite Search Query"]
    Rewrite --> WebSearch["3b. Web Search (Tavily / DuckDuckGo)"]
    WebSearch --> Generate
    Generate --> Verify["5. Verify Grounding & Relevance"]
    Verify --> Done{"Passed or Max Retries (2)?"}
    Done -- "Retry < 2" --> Generate
    Done -- Yes --> End([Final Answer + Sources])
```

---

## 4. Tech Stack

### Frontend
- **React 19 + Vite (`web/`, `package.json`):** Single-page chat interface with file upload, light/dark mode toggle, source drawers, and a collapsible LangGraph trace.
- **Lucide React (`lucide-react`):** Minimal icon set used for upload actions, theme switching, and local-vs-web badges.

### Backend & API
- **FastAPI + Uvicorn (`api/index.py`):** Stateless REST API serving `/api/health`, `/api/upload`, and `/api/ask` locally and as a Vercel serverless function.
- **Pydantic & Python-Multipart (`pydantic`, `python-multipart`):** Validates API requests, parses uploaded file forms, and enforces structured JSON schemas on LLM judges.

### Document Parsing, Chunking & Retrieval
- **PDF & Text Extraction (`pypdf`, `src/retriever.py`):** Extracts text page-by-page from uploaded PDFs (preserving page citations) as well as `.txt`, `.md`, `.csv`, `.json`, and `.py` files.
- **Overlapping Text Chunker (`src/retriever.py`):** Splits extracted text into ~750-character chunks with 120-character overlap on paragraph boundaries so ideas aren't cut in half.
- **Stateless Chunk Store & Okapi BM25 Retriever (`src/retriever.py`):** Holds chunks in session state (no heavy PyTorch/ChromaDB needed) and ranks top-3 chunks using Okapi BM25 + a `1.25×` exact-phrase boost with zero LLM calls.

### Orchestration, LLM & Web Search
- **LangGraph (`langgraph`, `src/graph.py`):** Stateful cyclic workflow managing conditional routing (`Local` vs. `Web Fallback`) and self-correction loops (`MAX_RETRIES = 2`).
- **LangChain Core + Groq (`langchain-core`, `langchain-groq`, `src/evaluators.py`):** Runs prompt chains and fast Groq inference (`qwen/qwen3.8-27b` default) in roughly 2–4 LLM calls per query.
- **Tavily & DuckDuckGo (`tavily-python`, `duckduckgo-search`, `src/nodes.py`):** Executes live web search via Tavily API when local context fails, automatically falling back to DuckDuckGo if no Tavily key is set.

### Evaluation & Configuration
- **Benchmark Harness (`eval.py`, `eval_results.json`):** Evaluates 3 end-to-end scenarios (in-domain and web fallback) for faithfulness and answer relevance.
- **Environment & Routing (`python-dotenv`, `vercel.json`):** Loads API keys from `.env` / environment variables and routes `/` to the React `dist/` bundle and `/api/*` to FastAPI.

---

## 5. Project Structure

```text
Adaptive-CRAG-LangGraph/
├── api/
│   └── index.py           # FastAPI endpoints (/api/health, /api/upload, /api/ask)
├── data/
│   └── sample_docs.txt    # Built-in fallback sample notes
├── src/
│   ├── state.py           # Shared GraphState TypedDict
│   ├── retriever.py       # pypdf extraction, chunking, and Okapi BM25 search
│   ├── vectorstore.py     # Lightweight retriever compatibility wrapper
│   ├── evaluators.py      # Batched chunk grader & combined hallucination/relevance judge
│   ├── nodes.py           # 6 LangGraph action nodes
│   ├── edges.py           # Read-only routing edges & MAX_RETRIES = 2 circuit breaker
│   └── graph.py           # Compiled LangGraph StateGraph
├── web/
│   ├── App.jsx            # React chat UI, uploader, dark/light toggle, sources & trace
│   ├── main.jsx           # React entry point
│   └── styles.css         # Light & dark theme styling
├── eval.py                # 3-scenario benchmark script (writes eval_results.json)
├── eval_results.json      # Latest benchmark results (3/3 passed, 1.0 faithfulness & relevance)
├── requirements.txt       # Lean Python dependencies for Vercel & local dev
├── package.json           # React + Vite dependencies
├── vite.config.ts         # Vite build & /api local proxy config
└── vercel.json            # Vercel build, SPA routing, and Python function config
```

---

## 6. Run Locally

### Prerequisites
- Python 3.10+ and Node.js 18+
- A free [Groq API Key](https://console.groq.com/keys) *(and optional [Tavily API Key](https://app.tavily.com) — otherwise DuckDuckGo is used automatically)*

### Setup
```bash
# 1. Create and activate Python virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

# 2. Install Python & frontend dependencies
pip install -r requirements.txt
npm install

# 3. Configure environment variables
copy .env.example .env   # (or cp .env.example .env on macOS/Linux)
# Add your GROQ_API_KEY inside .env
```

### Start the App (2 Terminals)
```bash
# Terminal 1: FastAPI backend
uvicorn api.index:app --reload --port 8000

# Terminal 2: React frontend
npm run dev
```
Open `http://localhost:5173`.

### Run Automated Benchmark
```bash
python eval.py
```
Runs 3 scenarios (2 in-domain + 1 live web fallback) and updates `eval_results.json`.
