"""Unit tests for RAG Against The Machine core modules."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from src.cache import IndexCacheManager, QueryCache
from src.chunker import MarkdownChunker, PythonChunker
from src.evaluator import compute_iou, recall_at_k
from src.generator import AnswerGenerator
from src.indexer import SemanticIndex, _stem, build_bm25_index, tokenize
from src.models import Chunk, MinimalSource
from src.retriever import (
    Retriever,
    search_bm25,
    search_hybrid_with_scores,
    validate_retrieval_mode,
)
from src.server import RagRequestHandler


def test_tokenize_preserves_acronyms_and_splits_camel_case() -> None:
    """Verify LoRA, MoE, RoPE, vLLM, and KV survive tokenization."""
    assert tokenize("LoRA") == ["lora"]
    assert tokenize("MoE") == ["moe"]
    assert tokenize("RoPE") == ["rope"]
    assert tokenize("vLLM") == tokenize("vllm") == ["vllm"]
    assert tokenize("FusedBatchedMoE") == [_stem("fused"), _stem("batched"), "moe"]
    assert tokenize("KV-cache") == ["kv", _stem("cache")]
    query_tokens = tokenize(
        "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?"
    )
    assert "lora" in query_tokens
    assert "vllm" in query_tokens
    assert "http" in query_tokens


def test_chunkers_respect_max_size_and_character_offsets() -> None:
    """Verify Python and Markdown chunkers preserve exact character slices."""
    py_src = (
        "import os\n\n"
        "def alpha(x: int) -> int:\n"
        "    return x + 1\n\n"
        "class Worker:\n"
        "    def run(self) -> str:\n"
        "        return 'ok'\n"
    )
    py_chunks = PythonChunker(max_chunk_size=120).chunk_file("a.py", py_src)
    assert py_chunks
    for c in py_chunks:
        assert len(c.content) <= 120
        assert py_src[c.first_character_index : c.last_character_index] == c.content

    md_src = (
        "# Intro\n\nFirst paragraph.\n\n"
        "```python\n# not a heading\nprint(1)\n```\n\n"
        "## Usage\n\nSecond paragraph with details.\n"
    )
    md_chunks = MarkdownChunker(max_chunk_size=120).chunk_file("a.md", md_src)
    assert md_chunks
    assert all(c.heading != "not a heading" for c in md_chunks)
    for c in md_chunks:
        assert len(c.content) <= 120
        assert md_src[c.first_character_index : c.last_character_index] == c.content


def test_bm25_matches_lora_and_vllm_queries() -> None:
    """Verify BM25 finds LoRA and vLLM chunks after tokenization fix."""
    chunks = [
        Chunk(
            chunk_id=0,
            file_path="data/raw/vllm-0.10.1/docs/lora.md",
            first_character_index=0,
            last_character_index=45,
            content="Use POST /v1/load_lora_adapter to load LoRA.",
            chunk_type="markdown",
            heading="LoRA Serving",
        ),
        Chunk(
            chunk_id=1,
            file_path="data/raw/vllm-0.10.1/vllm/engine.py",
            first_character_index=0,
            last_character_index=40,
            content="def init_kv_cache():\n    return True\n",
            chunk_type="python",
            function_name="init_kv_cache",
        ),
    ]
    bm25 = build_bm25_index(chunks)
    res = search_bm25("How to load LoRA adapter?", k=1, index=bm25)
    assert len(res) == 1
    assert res[0].file_path.endswith("docs/lora.md")


class _FakeFaissIndex:
    """Minimal mock FAISS index returning preconfigured scores and IDs."""

    def __init__(self, indices: List[int], scores: List[float]) -> None:
        self._indices = np.array([indices], dtype=np.int64)
        self._scores = np.array([scores], dtype=np.float32)

    def search(
        self, q_vec: Any, fetch_k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._scores[:, :fetch_k], self._indices[:, :fetch_k]


class _FakeEncoder:
    """Minimal mock SentenceTransformer encoder."""

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32)


def test_hybrid_weighted_rrf_protects_exact_bm25_hit() -> None:
    """Verify semantic rank-1 noise cannot beat a strong BM25 rank-1 match."""
    chunks = [
        Chunk(
            chunk_id=0,
            file_path="data/raw/vllm-0.10.1/vllm/lora_api.py",
            first_character_index=0,
            last_character_index=30,
            content="def load_lora_adapter(): pass",
            chunk_type="python",
            function_name="load_lora_adapter",
        ),
        Chunk(
            chunk_id=1,
            file_path="data/raw/vllm-0.10.1/docs/unrelated.md",
            first_character_index=0,
            last_character_index=35,
            content="adapter loading general overview",
            chunk_type="markdown",
        ),
        Chunk(
            chunk_id=2,
            file_path="data/raw/vllm-0.10.1/docs/other.md",
            first_character_index=0,
            last_character_index=25,
            content="general serving guide",
            chunk_type="markdown",
        ),
    ]
    bm25 = build_bm25_index(chunks)
    # Semantic ranks chunk 1 (#1) highest even though it misses exact function name
    sem = SemanticIndex(
        chunk_ids=[0, 1, 2],
        faiss_index=_FakeFaissIndex(indices=[1, 2], scores=[0.81, 0.75]),
        model_name="all-MiniLM-L6-v2",
    )
    with patch("src.retriever.get_sentence_transformer", return_value=_FakeEncoder()):
        ranked = search_hybrid_with_scores(
            "load_lora_adapter", k=2, bm25_index=bm25, sem_index=sem
        )
    assert ranked[0][0].file_path.endswith("lora_api.py")


def test_hybrid_lifts_close_bm25_candidate_with_semantic_support() -> None:
    """Verify semantic agreement lifts a close BM25 runner-up."""
    chunks = [
        Chunk(
            chunk_id=0,
            file_path="data/raw/vllm-0.10.1/docs/a.md",
            first_character_index=0,
            last_character_index=30,
            content="lora adapter config flags",
            chunk_type="markdown",
        ),
        Chunk(
            chunk_id=1,
            file_path="data/raw/vllm-0.10.1/docs/b.md",
            first_character_index=0,
            last_character_index=36,
            content="lora adapter serving endpoint",
            chunk_type="markdown",
        ),
    ]
    bm25 = build_bm25_index(chunks)
    sem = SemanticIndex(
        chunk_ids=[0, 1],
        faiss_index=_FakeFaissIndex(indices=[1], scores=[0.90]),
        model_name="all-MiniLM-L6-v2",
    )
    with patch("src.retriever.get_sentence_transformer", return_value=_FakeEncoder()):
        ranked = search_hybrid_with_scores(
            "lora adapter", k=2, bm25_index=bm25, sem_index=sem
        )
    assert ranked[0][0].file_path.endswith("b.md")


def test_validate_retrieval_mode_rejects_unknown_mode() -> None:
    """Verify invalid retrieval modes raise ValueError."""
    assert validate_retrieval_mode(" HYBRID ") == "hybrid"
    with pytest.raises(ValueError, match="Unsupported retrieval_mode"):
        validate_retrieval_mode("hybird")


def test_index_cache_invalidates_on_model_or_tokenizer_change(
    tmp_path: Path,
) -> None:
    """Verify IndexCacheManager tracks semantic_model and tokenizer_version."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.py").write_text("def hello():\n    return 1\n", encoding="utf-8")

    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "bm25_index.pkl").write_bytes(b"x")
    (processed / "semantic_index.pkl").write_bytes(b"x")

    manifest_path = processed / "index_manifest.json"
    mgr = IndexCacheManager(manifest_path=str(manifest_path))
    mgr.save_manifest(
        str(corpus),
        2000,
        True,
        semantic_model="all-MiniLM-L6-v2",
        tokenizer_version="v2",
    )

    assert mgr.is_valid(
        str(corpus),
        2000,
        True,
        semantic_model="all-MiniLM-L6-v2",
        tokenizer_version="v2",
    )
    assert not mgr.is_valid(
        str(corpus),
        2000,
        True,
        semantic_model="jinaai/jina-embeddings-v2-base-code",
        tokenizer_version="v2",
    )
    assert not mgr.is_valid(
        str(corpus),
        2000,
        True,
        semantic_model="all-MiniLM-L6-v2",
        tokenizer_version="v1",
    )


def test_query_cache_lru_and_persistence(tmp_path: Path) -> None:
    """Verify QueryCache evicts LRU entries and reloads from disk."""
    cache_file = tmp_path / "query_cache.json"
    qc = QueryCache(cache_path=str(cache_file), max_size=2)
    s1 = [
        MinimalSource(
            file_path="a.py", first_character_index=0, last_character_index=5
        )
    ]
    s2 = [
        MinimalSource(
            file_path="b.py", first_character_index=0, last_character_index=5
        )
    ]
    s3 = [
        MinimalSource(
            file_path="c.py", first_character_index=0, last_character_index=5
        )
    ]

    qc.set("q1", 5, "bm25", s1)
    qc.set("q2", 5, "bm25", s2)
    assert qc.get("  Q1 ", 5, "BM25") == s1  # refreshes q1
    qc.set("q3", 5, "bm25", s3)  # evicts q2

    qc_reloaded = QueryCache(cache_path=str(cache_file), max_size=2)
    assert qc_reloaded.get("q1", 5, "bm25") == s1
    assert qc_reloaded.get("q2", 5, "bm25") is None
    assert qc_reloaded.get("q3", 5, "bm25") == s3


class _DummyTokenizer:
    """Simple whitespace tokenizer for testing AnswerGenerator.build_prompt."""

    chat_template = None

    def encode(self, text: str) -> List[str]:
        return text.split()

    def decode(self, tokens: List[str], skip_special_tokens: bool = True) -> str:
        return " ".join(tokens)


def test_generator_build_prompt_truncates_large_first_snippet(
    tmp_path: Path,
) -> None:
    """Verify oversized first snippet is truncated instead of dropped."""
    src_file = tmp_path / "big.py"
    words = [f"tok{i}" for i in range(100)]
    text = " ".join(words)
    src_file.write_text(text, encoding="utf-8")

    gen = AnswerGenerator()
    gen._tokenizer = _DummyTokenizer()
    gen._model = SimpleNamespace()

    src = MinimalSource(
        file_path=str(src_file),
        first_character_index=0,
        last_character_index=len(text),
    )
    prompt = gen.build_prompt("What does big.py do?", [src], max_context_tokens=20)
    assert "tok0" in prompt
    assert f"File: {src_file}" in prompt
    assert "tok99" not in prompt


def test_evaluator_iou_and_recall() -> None:
    """Verify IoU calculation and Recall@k thresholding."""
    gold = [
        MinimalSource(
            file_path="a.py", first_character_index=0, last_character_index=100
        )
    ]
    pred_hit = [
        MinimalSource(
            file_path="a.py", first_character_index=90, last_character_index=150
        )
    ]
    assert compute_iou(pred_hit[0], gold[0]) == pytest.approx(10.0 / 150.0)
    assert recall_at_k(pred_hit, gold, threshold=0.05) == 1.0
    assert recall_at_k(pred_hit, gold, threshold=0.20) == 0.0


def test_server_validation_and_search_endpoint() -> None:
    """Verify HTTP server validates payloads and serves /health and /search."""
    chunks = [
        Chunk(
            chunk_id=0,
            file_path="data/raw/vllm-0.10.1/docs/lora.md",
            first_character_index=0,
            last_character_index=20,
            content="LoRA adapter docs.",
            chunk_type="markdown",
        )
    ]
    bm25 = build_bm25_index(chunks)
    RagRequestHandler.bm25_index = bm25
    RagRequestHandler.sem_index = None
    RagRequestHandler.retriever = Retriever(bm25_index=bm25, sem_index=None)
    RagRequestHandler.generator = None

    server = ThreadingHTTPServer(("127.0.0.1", 0), RagRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        health: Dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert health["indexed_chunks"] == 1

        # Invalid k returns 400
        bad_payload = json.dumps({"query": "LoRA", "k": 0})
        conn.request(
            "POST",
            "/search",
            body=bad_payload,
            headers={"Content-Type": "application/json"},
        )
        resp_bad = conn.getresponse()
        resp_bad.read()
        assert resp_bad.status == 400

        # Invalid retrieval_mode returns 400
        bad_mode = json.dumps({"query": "LoRA", "k": 1, "retrieval_mode": "invalid"})
        conn.request(
            "POST",
            "/search",
            body=bad_mode,
            headers={"Content-Type": "application/json"},
        )
        resp_mode = conn.getresponse()
        resp_mode.read()
        assert resp_mode.status == 400

        # Valid search returns 200 with retrieved source
        ok_payload = json.dumps({"query": "LoRA", "k": 1, "retrieval_mode": "bm25"})
        conn.request(
            "POST",
            "/search",
            body=ok_payload,
            headers={"Content-Type": "application/json"},
        )
        resp_ok = conn.getresponse()
        body_ok: Dict[str, Any] = json.loads(resp_ok.read().decode("utf-8"))
        assert resp_ok.status == 200
        assert len(body_ok["retrieved_sources"]) == 1
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
