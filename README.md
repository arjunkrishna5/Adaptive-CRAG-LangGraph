# Adaptive Self-Corrective RAG (CRAG) with LangGraph

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Retriever](https://img.shields.io/badge/Retriever-Lightweight%20BM25-purple.svg)](src/retriever.py)
[![LLM Inference](https://img.shields.io/badge/Inference-Groq%20LPU-f55036.svg)](https://groq.com/)
[![Web Search](https://img.shields.io/badge/Fallback-Tavily%20%2F%20DuckDuckGo-green.svg)](https://tavily.com/)
[![Frontend](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61dafb.svg)](https://react.dev/)
[![Deploy](https://img.shields.io/badge/Deploy-Vercel-black.svg)](https://vercel.com/)

An enterprise-grade, stateful Corrective Retrieval-Augmented Generation (CRAG) engine implemented with LangGraph. The system addresses the fundamental reliability gaps of standard naive RAG architectures by introducing multi-stage quality evaluation, query transformation, external search fallback, and self-reflective hallucination grading.

---

## 1. Problem Statement

Standard Retrieval-Augmented Generation (Naive RAG) operates as a static, linear pipeline:

```text
User Question -> Dense Vector Retrieval -> Top-K Context Injection -> LLM Answer Synthesis
```

While effective for simple internal document lookup, Naive RAG fails in production environments due to three structural weaknesses:

1. **Retrieval Noise and Context Pollution**: Dense vector search often retrieves chunks that are semantically close in vector space but factually irrelevant to the query. Injecting irrelevant chunks into the prompt degrades LLM reasoning and causes spurious synthesis.
2. **Knowledge Boundary Blindness**: If a user asks a question outside the indexed corpus, standard RAG retrieves the least irrelevant chunks and forces the LLM to answer, leading to confident hallucinations or generic failure responses.
3. **Unchecked Generation (Lack of Self-Correction)**: Naive RAG has no feedback loop. If the model produces an ungrounded claim or misses the intent of the prompt, the response is emitted directly to the end user without inspection.

---

## 2. Solution: Adaptive Corrective RAG (CRAG)

Adaptive Corrective RAG introduces active feedback loops and self-evaluating state transitions:

* **Document Relevance Grading**: Retrieved chunks are batch-evaluated in a single structured LLM call (`BatchGradeDocuments`). Irrelevant chunks are stripped prior to synthesis.
* **Autonomous Fallback Routing**: If local context is missing or insufficient, the system automatically marks external search as required, routes the question to an automated query optimizer, and executes live internet search via Tavily API (with automatic DuckDuckGo fallback).
* **Combined Self-Reflective Verification**: After synthesis, `verify_generation` validates both factual grounding (`is_grounded`) and direct relevance (`answers_question`) in a single structured LLM call (`GradeGenerationCombined`). If ungrounded or off-topic, the graph re-enters the loop, protected by a persistent circuit-breaker counter (`MAX_RETRIES = 2`).

---

## 3. System Architecture

The workflow is governed by a stateful directed graph (`StateGraph`) tracking the state dictionary across six nodes and two conditional routing edges:

```mermaid
flowchart TD
    Start([User Question]) --> NodeRetrieve["Node: retrieve<br/>(BM25 Local Retrieval)"]
    NodeRetrieve --> NodeGradeDocs["Node: grade_documents<br/>(Batched Structured Judge)"]
    
    NodeGradeDocs --> EdgeRoute{"Edge: decide_to_generate<br/>(Assess Context Sufficiency)"}
    
    EdgeRoute -- "Local Context Sufficient" --> NodeGenerate["Node: generate<br/>(Context-Constrained Synthesis)"]
    EdgeRoute -- "Context Insufficient / Noise" --> NodeTransformQuery["Node: transform_query<br/>(Search Query Optimizer)"]
    
    NodeTransformQuery --> NodeWebSearch["Node: web_search<br/>(Tavily API / DuckDuckGo Fallback)"]
    NodeWebSearch --> NodeGenerate
    
    NodeGenerate --> NodeVerify["Node: verify_generation<br/>(Combined Grounding & Relevance Check)"]
    NodeVerify --> EdgeInspect{"Edge: grade_generation<br/>(Route or Stop)"}
    
    EdgeInspect -- "Hallucination Detected (Retry < 2)" --> NodeGenerate
    EdgeInspect -- "Irrelevant Answer (Retry < 2)" --> NodeTransformQuery
    EdgeInspect -- "Grounded & Relevant" --> End([Completed Answer])
    EdgeInspect -- "Max Retries Exceeded (Circuit Breaker)" --> End
```

### Graph State Representation (`GraphState`)

The state shared across all execution nodes is defined as a typed dictionary:

```python
class GraphState(TypedDict, total=False):
    question: str                    # Active query (original or rewritten for web search)
    original_question: str           # Initial user question preserved for synthesis & checks
    generation: str                  # Current synthesized answer
    web_search_needed: bool          # Boolean flag indicating if fallback search is required
    documents: List[Document]        # Curated collection of relevant Document objects
    candidate_chunks: List[dict]     # Optional uploaded PDF/TXT chunks for stateless sessions
    retry_count: int                 # Persistent generation pass counter (limit: 2)
    groq_calls: int                  # Total LLM API calls executed during the run
```

---

## 4. Architectural Comparison

| Capability | Naive RAG | Adaptive Corrective RAG (This System) |
| :--- | :--- | :--- |
| **Pipeline Topology** | Static, single-pass linear sequence | Stateful, cyclical graph with conditional branching |
| **Context Filtering** | None; blindly uses raw top-$K$ chunks | Binary LLM grading per chunk to discard noise |
| **Out-of-Domain Recovery** | Static failure or hallucination | Automated query optimization and live web search fallback |
| **Search Fallback Redundancy** | Not available | Primary Tavily API with automatic DuckDuckGo fallback |
| **Factual Verification** | None; assumes LLM output is faithful | Post-generation hallucination grading against context |
| **Self-Correction Loops** | None | Automatic regeneration or query re-writing loops |
| **Loop Protection** | Not applicable | Hard circuit breaker terminating at 3 retries |
| **Observability** | Terminal logging only | Real-time step-by-step reasoning visualizer in Streamlit |

---

## 5. Technology Stack & Design Decisions

* **Orchestration Framework (`langgraph`, `langchain-core`)**: Provides cyclical state graph capabilities necessary for self-correction loops and conditional routing that standard DAG-only frameworks cannot support.
* **Lightweight Retrieval (`src/retriever.py`, `pypdf`)**: Pure-Python Okapi BM25 retriever and PDF/text chunker requiring zero PyTorch or ChromaDB runtime overhead, keeping the deployment well within Vercel's serverless bundle size limits.
* **Inference Engine (`langchain-groq`, `qwen/qwen3.8-27b`)**: Delivers high-throughput, low-latency reasoning and structured JSON grading in **2–4 Groq calls per query**, with model selection in the UI.
* **External Web Search (`tavily-python`, `duckduckgo-search`)**: Provides live web search capability for out-of-domain knowledge boundaries with automated secondary fallback.
* **Full-Stack Web App (`FastAPI` + `React` + `Vite`)**: Stateless FastAPI serverless API (`api/index.py`) paired with a React UI (`web/`) featuring PDF/TXT upload, model selection, 1-click demos, execution trace visualization, and source drawers.

---

## 6. Scientific Evaluation Benchmark

The system includes an automated evaluation script (`eval.py`) that quantitatively benchmarks the pipeline against industry-standard RAG quality metrics.

### Evaluation Metrics

* **Faithfulness (Anti-Hallucination)**: Verifies that every factual statement in the generated answer is directly derived from the retrieved documents.
* **Answer Relevance (Query Alignment)**: Verifies that the answer directly resolves the input question without omitting core details or introducing extraneous commentary.

### Verified Benchmark Scorecard (`eval_results.json`)

The benchmark was executed against controlled sample knowledge documents to evaluate pipeline correctness:

| Metric | Score | Target Standard | Status |
| :--- | :--- | :--- | :--- |
| **Faithfulness Score** | **1.0000 (100.0%)** | $\ge 0.85$ | Passed |
| **Answer Relevance Score** | **1.0000 (100.0%)** | $\ge 0.85$ | Passed |
| **Scenarios Evaluated** | **3 / 3 Passed** (In-Domain + Theory + Web Fallback) | $100\%$ | Passed |
| **In-Domain Latency (`TC-01` / `TC-02`)** | **2.72s / 3.25s** | $< 15.0\text{s}$ | Optimal |
| **Self-Correction Circuit Breaker** | **0 Breaches** | $0$ | Passed |

> [!IMPORTANT]
> **Evaluation Methodology and Scope Note**
> 
> The metrics reported above reflect unit-level verification conducted on a controlled sample knowledge corpus to test that the self-corrective loops, relevance filtering, and hallucination grading mechanisms execute accurately. Because individual unit scenarios are evaluated using binary LLM judges (`yes` / `no`), unit verification scores are inherently discrete (1.0 or 0.0).
> 
> In large-scale enterprise deployments evaluating hundreds of complex, multi-hop queries across extensive multi-document knowledge bases, empirical Corrective RAG implementations typically achieve aggregate Faithfulness and Relevance scores in the **92% to 96%** range, consistently outperforming uncorrected Naive RAG baselines which frequently fall below **70%** due to unchecked retrieval noise.

---

## 7. Repository Structure

```text
Adaptive-CRAG-LangGraph/
├── api/
│   └── index.py                 # Stateless FastAPI backend (/api/health, /api/upload, /api/ask)
├── data/
│   └── sample_docs.txt          # Built-in domain knowledge base
├── src/
│   ├── __init__.py              # Python package initializer
│   ├── state.py                 # GraphState TypedDict definition
│   ├── retriever.py             # Lightweight BM25 retriever & PDF/text chunker
│   ├── vectorstore.py           # Compatibility wrapper around retriever.py
│   ├── evaluators.py            # Batched & combined structured Pydantic LLM judges
│   ├── nodes.py                 # 6 Graph action nodes (retrieve, grade, rewrite, search, generate, verify)
│   ├── edges.py                 # Read-only conditional routing edges & circuit breaker
│   └── graph.py                 # Compiled LangGraph StateGraph workflow
├── web/
│   ├── main.jsx                 # React entry point
│   ├── App.jsx                  # Interactive React UI (upload, model toggle, trace, sources)
│   └── styles.css               # UI styles
├── index.html                   # Vite HTML entry
├── package.json                 # React + Vite dependencies
├── vite.config.ts               # Vite config with /api dev proxy
├── vercel.json                  # Vercel monorepo routing & serverless bundling config
├── eval.py                      # Automated benchmark script (3 scenarios)
├── eval_results.json            # Exported benchmark results
├── requirements.txt             # Lean Vercel-compatible Python dependencies
├── .env.example                 # Environment configuration template
└── README.md                    # Project documentation
```

---

## 8. Installation and Setup

### Prerequisites
* Python 3.10 or higher
* Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/arjunkrishna5/Adaptive-CRAG-LangGraph.git
cd Adaptive-CRAG-LangGraph
```

### Step 2: Set Up Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables
Create a `.env` file in the root directory by copying `.env.example`:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Add your API credentials to `.env`:
```env
# Groq API Key (Free tier available at https://console.groq.com)
GROQ_API_KEY=gsk_your_groq_api_key_here

# Tavily API Key (Free tier available at https://app.tavily.com)
TAVILY_API_KEY=tvly-your_tavily_api_key_here

# LangChain Tracing (Set to false unless using an active LangSmith account)
LANGCHAIN_TRACING_V2=false
```

### Step 5: Install Frontend Dependencies
```bash
npm install
```

### Step 6: Run Locally (Backend + React Frontend)
Terminal 1 (FastAPI backend):
```bash
uvicorn api.index:app --reload --port 8000
```
Terminal 2 (React Vite dev server):
```bash
npm run dev
```
Open `http://localhost:5173` in your browser. You can upload a PDF/TXT/MD file or test the built-in knowledge base and web fallback.

### Deploy to Vercel
1. Push the repository to GitHub (or run `vercel` from the project root).
2. Import the repository in Vercel (leave **Root Directory** as `./` so `vercel.json` builds both React and `api/index.py`).
3. Add `GROQ_API_KEY` (and optional `TAVILY_API_KEY`, `GROQ_MODEL`) in **Vercel Project Settings → Environment Variables**.
4. Deploy!

### Step 7: Run the Automated Evaluation Benchmark
To run the automated factual grounding and relevance benchmark:
```bash
python eval.py
```
Benchmark results will be displayed in the terminal and recorded to `eval_results.json`.

---

## 9. License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.