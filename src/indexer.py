"""Index construction for BM25 and dense semantic retrieval."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from src.chunker import chunk_corpus
from src.models import Chunk
from src.utils import (
    ensure_directory,
    load_pickle,
    preprocess_for_embedding,
    preprocess_for_tokenization,
    save_pickle,
)

# Lazy import to avoid circular deps - imported inside function

logger = logging.getLogger(__name__)

RE_SUFFIX_ACRONYM = re.compile(
    r"([a-z0-9])(QLoRA|LoRA|DoRA|MoE|RoPE|vLLM)\b"
)
RE_ACRONYM_PROTECT = re.compile(
    r"(?<![A-Za-z])(vLLM|QLoRA|LoRA|DoRA|MoE|RoPE|gRPC|xFormers|macOS)(?![a-z])"
)
RE_CAMEL_1 = re.compile(r"([a-z]{2,})([A-Z])")
RE_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z]{2,})")
RE_WORDS = re.compile(r"\b[a-z0-9]{2,}\b")

TOKENIZER_VERSION = "v2"
ALLOWED_SEMANTIC_MODELS = {
    "all-MiniLM-L6-v2",
    "jinaai/jina-embeddings-v2-base-code",
}

STOPWORDS: set[str] = {
    "the",
    "to",
    "how",
    "is",
    "in",
    "a",
    "of",
    "and",
    "or",
    "for",
    "on",
    "with",
    "as",
    "at",
    "by",
    "an",
    "be",
    "are",
    "what",
    "am",
    "do",
    "he",
    "if",
    "it",
    "me",
    "my",
    "no",
    "so",
    "up",
    "us",
    "we",
}

try:
    from nltk.stem import PorterStemmer as _PorterStemmer

    _stemmer: Any = _PorterStemmer()
except Exception:
    _stemmer = None


def _stem(token: str) -> str:
    """Stem a single token if a stemmer is available.

    Args:
        token: Input token string.

    Returns:
        Stemmed token if stemmer exists, otherwise original token.
    """
    if _stemmer is not None:
        try:
            return str(_stemmer.stem(token))
        except Exception:
            return token
    return token


def tokenize(text: str) -> List[str]:
    """Tokenize text for BM25 indexing and querying.

    Preserves mixed-case technical acronyms (LoRA, MoE, vLLM, RoPE),
    splits camelCase and snake_case identifiers, lowercases, removes
    stopwords, and extracts alphanumeric tokens with length >= 2.

    Args:
        text: Input string.

    Returns:
        List of cleaned token strings.
    """
    if not text:
        return []
    s = RE_SUFFIX_ACRONYM.sub(r"\1 \2", text)
    s = RE_ACRONYM_PROTECT.sub(lambda m: f" {m.group(1).lower()} ", s)
    s = RE_CAMEL_1.sub(r"\1 \2", s)
    s = RE_CAMEL_2.sub(r"\1 \2", s)
    s = s.lower().replace("_", " ")
    toks = RE_WORDS.findall(s)
    return [_stem(tok) for tok in toks if tok not in STOPWORDS]


@dataclass
class BM25Index:
    """In-memory data structure for BM25 Okapi index."""

    chunks: List[Chunk]
    inverted_index: Dict[str, List[Tuple[int, int]]]
    doc_lengths: List[int]
    avg_doc_length: float
    total_docs: int
    idf: Dict[str, float]
    k1: float = 1.5
    b: float = 0.45


@dataclass
class SemanticIndex:
    """FAISS dense embedding index."""

    chunk_ids: List[int]
    faiss_index: Any
    model_name: str = "jinaai/jina-embeddings-v2-base-code"


def build_bm25_index(
    chunks: List[Chunk],
    k1: float = 1.5,
    b: float = 0.45,
) -> BM25Index:
    """Construct a BM25 index from chunks using Robertson-Spärck Jones IDF.

    Args:
        chunks: List of Chunk objects.
        k1: BM25 term frequency saturation parameter.
        b: BM25 document length normalization parameter.

    Returns:
        Constructed BM25Index object.
    """
    inverted_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    doc_lengths: List[int] = []

    for chunk in tqdm(chunks, desc="Building BM25 index"):
        enriched_text = preprocess_for_tokenization(chunk)
        tokens = tokenize(enriched_text)
        doc_lengths.append(len(tokens))

        tf_counter = Counter(tokens)
        for token, freq in tf_counter.items():
            inverted_index[token].append((chunk.chunk_id, freq))

    n_docs = len(chunks)
    avg_dl = sum(doc_lengths) / n_docs if n_docs > 0 else 0.0

    idf: Dict[str, float] = {}
    for token, postings in inverted_index.items():
        df = len(postings)
        # BM25 standard formula with + 1.0 to avoid negative IDF
        idf[token] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    return BM25Index(
        chunks=chunks,
        inverted_index=dict(inverted_index),
        doc_lengths=doc_lengths,
        avg_doc_length=avg_dl,
        total_docs=n_docs,
        idf=idf,
        k1=k1,
        b=b,
    )


def load_sentence_transformer(model_name: str) -> Any:
    """Instantiate a SentenceTransformer locally first, falling back to Hub.

    Args:
        model_name: HuggingFace sentence-transformers model identifier.

    Returns:
        Loaded SentenceTransformer instance.
    """
    from sentence_transformers import SentenceTransformer

    kwargs: Dict[str, Any] = {}
    if model_name.startswith("jinaai/"):
        kwargs["trust_remote_code"] = True
    try:
        return SentenceTransformer(model_name, local_files_only=True, **kwargs)
    except Exception:
        return SentenceTransformer(model_name, **kwargs)


def build_semantic_index(
    chunks: List[Chunk],
    model_name: str = "jinaai/jina-embeddings-v2-base-code",
    batch_size: int = 64,
) -> SemanticIndex:
    """Construct a dense semantic embedding index with FAISS.

    Args:
        chunks: List of Chunk objects.
        model_name: HuggingFace sentence-transformers model identifier.
        batch_size: Embedding batch size.

    Returns:
        Populated SemanticIndex instance.
    """
    import faiss
    import numpy as np

    logger.info("Loading sentence transformer: %s", model_name)
    model = load_sentence_transformer(model_name)

    texts = [preprocess_for_embedding(c) for c in chunks]
    logger.info("Encoding %d chunks with %s", len(texts), model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    arr = np.asarray(embeddings, dtype=np.float32)
    dim = arr.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(arr)

    return SemanticIndex(
        chunk_ids=[c.chunk_id for c in chunks],
        faiss_index=index,
        model_name=model_name,
    )


def index_corpus(
    corpus_root: str = "data/raw/vllm-0.10.1",
    max_chunk_size: int = 2000,
    output_dir: str = "data/processed",
    build_semantic: bool = False,
    semantic_model: str = "jinaai/jina-embeddings-v2-base-code",
    force: bool = False,
) -> Tuple[BM25Index, Optional[SemanticIndex]]:
    """Ingest corpus, build BM25 and semantic indexes, and persist them.

    Args:
        corpus_root: Path to corpus root.
        max_chunk_size: Maximum character chunk size.
        output_dir: Directory where indexes will be saved.
        build_semantic: Whether to build the dense semantic FAISS index.
        semantic_model: HuggingFace model for semantic index.
        force: If True, ignore cached manifest and rebuild.

    Returns:
        Tuple of (BM25Index, Optional[SemanticIndex]).
    """
    if build_semantic and semantic_model not in ALLOWED_SEMANTIC_MODELS:
        logger.warning(
            "semantic_model '%s' is not allowed; forcing to "
            "'jinaai/jina-embeddings-v2-base-code'.",
            semantic_model,
        )
        semantic_model = "jinaai/jina-embeddings-v2-base-code"

    # Check index manifest cache unless forced
    if not force:
        try:
            from src.cache import IndexCacheManager

            manifest_path = os.path.join(output_dir, "index_manifest.json")
            mgr = IndexCacheManager(manifest_path=manifest_path)
            if mgr.is_valid(
                corpus_root,
                max_chunk_size,
                build_semantic,
                semantic_model=semantic_model,
                tokenizer_version=TOKENIZER_VERSION,
            ):
                try:
                    logger.info("Index cache hit - loading existing indexes")
                    print("Index cache hit - loading existing indexes")
                    return load_indexes(output_dir)
                except Exception as e:
                    logger.warning(
                        "Cache valid but load failed: %s. Rebuilding.", e
                    )
        except Exception as e:
            logger.warning("Index cache check failed: %s", e)

    # Clear stale query cache when rebuilding (force or invalid manifest)
    try:
        qc_path = os.path.join(output_dir, "query_cache.json")
        if os.path.exists(qc_path):
            try:
                from src.cache import QueryCache

                qc = QueryCache(cache_path=qc_path)
                qc.clear()
                logger.info("Cleared stale query cache at %s", qc_path)
            except Exception:
                try:
                    os.remove(qc_path)
                except Exception:
                    pass
    except Exception as e:
        logger.warning("Failed to clear stale query cache: %s", e)

    ensure_directory(output_dir)
    logger.info("Starting corpus chunking from: %s", corpus_root)
    chunks = chunk_corpus(corpus_root, max_chunk_size=max_chunk_size)
    logger.info("Generated %d chunks.", len(chunks))

    bm25_index = build_bm25_index(chunks)
    bm25_path = os.path.join(output_dir, "bm25_index.pkl")
    save_pickle(bm25_index, bm25_path)
    logger.info("Saved BM25 index to %s", bm25_path)

    sem_index: Optional[SemanticIndex] = None
    if build_semantic:
        try:
            sem_index = build_semantic_index(chunks, model_name=semantic_model)
            sem_path = os.path.join(output_dir, "semantic_index.pkl")
            save_pickle(sem_index, sem_path)
            logger.info("Saved semantic index to %s", sem_path)
        except Exception as e:
            logger.warning(
                "Could not build semantic index: %s. Continuing with BM25 only.", e
            )

    # Save manifest after successful indexing
    try:
        from src.cache import IndexCacheManager

        manifest_path = os.path.join(output_dir, "index_manifest.json")
        mgr = IndexCacheManager(manifest_path=manifest_path)
        mgr.save_manifest(
            corpus_root,
            max_chunk_size,
            sem_index is not None,
            semantic_model=semantic_model,
            tokenizer_version=TOKENIZER_VERSION,
        )
    except Exception as e:
        logger.warning("Failed to save index manifest: %s", e)

    # Ensure stale query cache removed if rebuild happened due to hash mismatch
    try:
        qc_path = os.path.join(output_dir, "query_cache.json")
        # If manifest was just saved, old cache may be stale; ensure cleared
        # Only clear if file exists from previous run (not newly populated)
        # We check existence and if manifest was rebuilt, clear to avoid offsets
        # Do not crash on failure.
        if os.path.exists(qc_path):
            # If cache file predates manifest, it is stale; clear it
            try:
                from src.cache import QueryCache

                # Check if cache is non-empty; if rebuilt, clear stale entries
                # Use file mtime comparison as heuristic
                try:
                    manifest_mtime = os.path.getmtime(
                        os.path.join(output_dir, "index_manifest.json")
                    )
                    cache_mtime = os.path.getmtime(qc_path)
                    if cache_mtime < manifest_mtime:
                        qc2 = QueryCache(cache_path=qc_path)
                        qc2.clear()
                        logger.info("Cleared stale query cache after rebuild")
                except Exception:
                    pass
            except Exception:
                pass
    except Exception as e:
        logger.warning("Failed post-rebuild query cache check: %s", e)

    return (bm25_index, sem_index)


def load_indexes(
    processed_dir: str = "data/processed",
    load_semantic: bool = True,
) -> Tuple[BM25Index, Optional[SemanticIndex]]:
    """Load pre-built indexes from processed directory.

    Args:
        processed_dir: Directory containing pickled indexes.
        load_semantic: Whether to load semantic_index.pkl (skip for BM25-only).

    Returns:
        Tuple of (BM25Index, Optional[SemanticIndex]).

    Raises:
        FileNotFoundError: If the BM25 index is missing.
    """
    bm25_path = os.path.join(processed_dir, "bm25_index.pkl")
    if not os.path.exists(bm25_path):
        raise FileNotFoundError(
            f"BM25 index not found at '{bm25_path}'. "
            "Please run 'uv run python -m src index' first."
        )

    bm25_index: BM25Index = load_pickle(bm25_path)

    sem_index: Optional[SemanticIndex] = None
    if load_semantic:
        sem_path = os.path.join(processed_dir, "semantic_index.pkl")
        if os.path.exists(sem_path):
            try:
                sem_index = load_pickle(sem_path)
            except Exception as e:
                logger.warning(
                    "Could not load semantic index from %s: %s", sem_path, e
                )

    return (bm25_index, sem_index)
