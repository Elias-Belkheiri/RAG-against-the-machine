# RAG Against The Machine

A high-performance, modular Retrieval-Augmented Generation (RAG) system engineered for the **vLLM v0.10.1** codebase.

The system ingests the complete vLLM codebase (Python and Markdown), chunks it using syntax-aware strategies, indexes snippets with both BM25 and dense FAISS embeddings, retrieves relevant code and documentation via Reciprocal Rank Fusion (RRF), and generates concise, accurate answers with **Qwen/Qwen3-0.6B** on CPU.

---

## Performance Highlights

- **Indexing**: Full repository indexed in **< 2 minutes** (~113s for BM25 + dense FAISS, < 5s for BM25 alone).
- **Retrieval Speed**: < 1.5 seconds for 100 questions.
- **Retrieval Accuracy (Hybrid Min-Max RRF Recall@5 with IoU >= 0.05)**:
  - **Documentation**: **84.00%** (Recall@1 lifted from 67.0% BM25 to 70.0% hybrid)
  - **Codebase**: **76.77%** (+2.0% over BM25's 74.75% and +28.3% over dense-only 48.48%)
  - **Combined (199 queries)**: **80.40% Recall@5** / **84.92% Recall@10** (outperforming both BM25 alone at 79.40% and semantic alone at 54.27%)
- **Strict Code Quality**: Passes `flake8 .` and strict `mypy` (`--disallow-untyped-defs`, `--check-untyped-defs`, `--warn-return-any`) with zero errors.
- **Safety**: 100% of chunks respect `--max_chunk_size` (default 2000 characters). Character offsets match verbatim without data corruption.

---

## Architecture

```
Corpus (vLLM v0.10.1)
  │
  ├── Python (.py) ──────> PythonChunker (AST-based, functions & classes)
  └── Markdown (.md) ────> MarkdownChunker (Heading-based & paragraphs)
                                │
                                ▼
                       Chunks (≤ 2000 chars)
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
        BM25 Index                         Semantic Index
    (Custom Inverted Index               (Jina Code / MiniLM
    + Metadata Boosting)                 + FAISS FlatIP)
              │                                   │
              └─────────────────┬─────────────────┘
                                ▼
                         Hybrid Retriever
                     (Reciprocal Rank Fusion)
                                │
                                ▼
                         Top-k Sources
                                │
                                ▼
                        Answer Generator
                       (Qwen/Qwen3-0.6B)
                                │
                                ▼
                         Final Answer
```

---

## Project Structure

```
.
├── src/
│   ├── __init__.py        # Package init & OpenMP environment config
│   ├── __main__.py        # Python Fire CLI entrypoint
│   ├── cache.py           # Index manifest & LRU query result caching
│   ├── models.py          # Pydantic data models
│   ├── chunker.py         # AST Python and heading Markdown chunking
│   ├── indexer.py         # Custom BM25 and FAISS dense indexers
│   ├── retriever.py       # BM25, Semantic, and Hybrid RRF retrievers
│   ├── generator.py       # Qwen3-0.6B CPU answer generation
│   ├── evaluator.py       # IoU and Recall@k internal evaluator
│   ├── server.py          # HTTP REST API server
│   └── utils.py           # Shared file I/O, text cleaning, serialization
├── tests/
│   └── test_rag.py        # Unit test suite
├── Makefile               # Standard targets (install, run, clean, lint)
├── pyproject.toml         # PEP 621 metadata & dependencies for uv
├── uv.lock                # Deterministic lockfile
└── README.md
```

---

## Installation & Setup

All package management is performed via `uv`:

```bash
# Sync dependencies into local virtual environment
uv sync

# Set up corpus symlink if not already present
mkdir -p data/raw
ln -s ../../vllm-0.10.1 data/raw/vllm-0.10.1
```

---

## CLI Usage

Every command is executed via `uv run python -m src <command>`:

### 1. Build Index

Build the BM25 index (default, < 5 seconds):

```bash
uv run python -m src index --max_chunk_size 2000
```

To build both BM25 and Semantic FAISS indexes:

```bash
uv run python -m src index --max_chunk_size 2000 --build_semantic True
```

Optional flags:
- `--semantic_model`: Embedding model to use when building the semantic index (default `jinaai/jina-embeddings-v2-base-code`, or `all-MiniLM-L6-v2`)
- `--force True`: Rebuild indexes even if the cached index manifest is still valid

### 2. Search (Single Query)

```bash
uv run python -m src search "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 5
```

Options:
- `--retrieval_mode`: `hybrid` (default), `bm25`, or `semantic`
- `--k`: Number of sources (default 5)
- `--show_scores`: If `True`, display BM25/RRF score per result (e.g., `path [start:end] (score=12.3456)`)
- `--use_cache`: Whether to use cached query results (default `True`)
- `--clear_cache`: If `True`, clear the query cache before searching (default `False`)

### 3. Batch Search on Dataset

```bash
uv run python -m src search_dataset \
  --dataset_path datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/docs \
  --retrieval_mode hybrid
```

### 4. Answer Generation (Single Query)

```bash
uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 3
```

### 5. Batch Answer Generation

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/docs/search_results.json \
  --save_directory data/output/answers/docs
```

### 6. Evaluate Retrieval (Internal Recall@k)

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/docs/search_results.json \
  --dataset_path datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

### 7. Run REST API Server

```bash
uv run python -m src serve --port 8000
```

Endpoints available:
- `GET  /health` — Healthcheck and indexed chunk count
- `POST /search` — `{"query": "...", "k": 5, "retrieval_mode": "hybrid"}`
- `POST /answer` — `{"query": "...", "k": 3, "retrieval_mode": "hybrid"}`

---

## Code Quality & Verification

Run the lint and test suite:

```bash
# Run flake8 and mypy
make lint

# Run unit tests
uv run --with pytest python -m pytest tests/test_rag.py
```

Or manually:

```bash
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```
