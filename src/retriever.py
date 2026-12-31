"""Search and retrieval algorithms: BM25, dense semantic, and hybrid RRF."""

from collections import defaultdict
from functools import lru_cache
import logging
import os
from typing import Any, Dict, List, Optional, Tuple


from tqdm import tqdm

from src.indexer import (
    BM25Index,
    SemanticIndex,
    load_sentence_transformer,
    tokenize,
)
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.utils import ensure_directory, load_json, save_json

logger = logging.getLogger(__name__)

VALID_RETRIEVAL_MODES = {"bm25", "semantic", "hybrid"}


def validate_retrieval_mode(retrieval_mode: str) -> str:
    """Normalize and validate retrieval mode string.

    Args:
        retrieval_mode: Requested retrieval mode.

    Returns:
        Normalized lowercase retrieval mode.

    Raises:
        ValueError: If mode is not one of bm25, semantic, or hybrid.
    """
    mode = retrieval_mode.strip().lower()
    if mode not in VALID_RETRIEVAL_MODES:
        valid = ", ".join(sorted(VALID_RETRIEVAL_MODES))
        raise ValueError(
            f"Unsupported retrieval_mode '{retrieval_mode}'. Choose from: {valid}"
        )
    return mode


def _compute_bm25_scores(
    query: str,
    index: BM25Index,
) -> Dict[int, float]:
    """Compute BM25 scores for all documents matching query.

    Args:
        query: Query text.
        index: Populated BM25Index instance.

    Returns:
        Mapping from chunk_id to BM25 score.
    """
    tokens = tokenize(query)
    if not tokens:
        return {}
    scores: Dict[int, float] = defaultdict(float)
    for token in tokens:
        if token not in index.idf:
            continue
        idf = index.idf[token]
        postings = index.inverted_index.get(token, [])
        for chunk_id, tf in postings:
            dl = index.doc_lengths[chunk_id]
            norm = 1.0 - index.b + index.b * (dl / index.avg_doc_length)
            denom = tf + index.k1 * norm
            term_score = idf * (tf * (index.k1 + 1.0)) / denom
            scores[chunk_id] += term_score
    return dict(scores)


def search_bm25(
    query: str,
    k: int,
    index: BM25Index,
) -> List[MinimalSource]:
    """Search top-k sources using BM25 Okapi inverted index scoring.

    Args:
        query: Query text.
        k: Number of sources to retrieve.
        index: Populated BM25Index instance.

    Returns:
        List of top-k MinimalSource objects.
    """
    return [src for src, _ in search_bm25_with_scores(query, k, index)]


def search_bm25_with_scores(
    query: str,
    k: int,
    index: BM25Index,
) -> List[Tuple[MinimalSource, float]]:
    """Search top-k sources with BM25 scores.

    Args:
        query: Query text.
        k: Number of sources to retrieve.
        index: Populated BM25Index instance.

    Returns:
        List of tuples (MinimalSource, bm25_score) ranked by score.
    """
    if not query.strip() or k <= 0:
        return []

    scores = _compute_bm25_scores(query, index)
    if not scores:
        return []

    ranked_cids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    results: List[Tuple[MinimalSource, float]] = []
    for cid in ranked_cids[:k]:
        chunk = index.chunks[cid]
        src = MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index,
        )
        results.append((src, float(scores[cid])))

    return results


_MODEL_CACHE: dict[str, Any] = {}


def get_sentence_transformer(model_name: str) -> Any:
    """Load a SentenceTransformer instance with in-memory caching.

    Args:
        model_name: Model name or identifier.

    Returns:
        SentenceTransformer instance (cached after first load).
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    model = load_sentence_transformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def search_semantic(
    query: str,
    k: int,
    bm25_index: BM25Index,
    sem_index: SemanticIndex,
) -> List[MinimalSource]:
    """Search top-k sources using dense sentence embeddings and FAISS.

    Args:
        query: Query text.
        k: Number of sources to retrieve.
        bm25_index: BM25 index containing source chunks.
        sem_index: Dense FAISS semantic index.

    Returns:
        List of top-k MinimalSource objects.
    """
    return [
        src for src, _ in search_semantic_with_scores(query, k, bm25_index, sem_index)
    ]


def search_semantic_with_scores(
    query: str,
    k: int,
    bm25_index: BM25Index,
    sem_index: SemanticIndex,
) -> List[Tuple[MinimalSource, float]]:
    """Search top-k with semantic similarity scores.

    Args:
        query: Query text.
        k: Number of sources to retrieve.
        bm25_index: BM25 index containing source chunks.
        sem_index: Dense FAISS semantic index.

    Returns:
        List of tuples (MinimalSource, cosine_score) ranked by score.
    """
    if not query.strip() or k <= 0:
        return []

    logger.info("Semantic search with model %s, k=%d", sem_index.model_name, k)

    try:
        import numpy as np

        model = get_sentence_transformer(sem_index.model_name)
        q_emb = model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        q_vec = np.asarray(q_emb, dtype=np.float32)

        fetch_k = min(k, len(sem_index.chunk_ids))
        if fetch_k <= 0:
            return []

        scores, indices = sem_index.faiss_index.search(q_vec, fetch_k)

        results: List[Tuple[MinimalSource, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(sem_index.chunk_ids):
                continue
            chunk_id = sem_index.chunk_ids[idx]
            chunk = bm25_index.chunks[chunk_id]
            src = MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            results.append((src, float(score)))
        return results
    except Exception as e:
        logger.warning("Error in semantic search: %s. Falling back to BM25.", e)
        return search_bm25_with_scores(query, k, bm25_index)


def search_hybrid(
    query: str,
    k: int,
    bm25_index: BM25Index,
    sem_index: Optional[SemanticIndex],
    k_rrf: int = 60,
    bm25_weight: float = 0.75,
    sem_weight: float = 0.25,
) -> List[MinimalSource]:
    """Retrieve sources via score-aware Reciprocal Rank Fusion (RRF).

    Args:
        query: Query string.
        k: Top-k items to return.
        bm25_index: Populated BM25 index.
        sem_index: Optional FAISS semantic index.
        k_rrf: Smoothing constant for RRF (default 60).
        bm25_weight: Weight applied to BM25 rank/score signal.
        sem_weight: Weight applied to dense semantic rank/score signal.

    Returns:
        List of top-k fused MinimalSource objects.
    """
    return [
        src
        for src, _ in search_hybrid_with_scores(
            query,
            k,
            bm25_index,
            sem_index,
            k_rrf=k_rrf,
            bm25_weight=bm25_weight,
            sem_weight=sem_weight,
        )
    ]


def search_hybrid_with_scores(
    query: str,
    k: int,
    bm25_index: BM25Index,
    sem_index: Optional[SemanticIndex],
    k_rrf: int = 60,
    bm25_weight: float = 0.75,
    sem_weight: float = 0.25,
) -> List[Tuple[MinimalSource, float]]:
    """Retrieve sources via score-aware RRF with fused scores.

    Blends normalized BM25/semantic confidence scores with RRF rank terms so
    semantic noise cannot displace high-margin exact lexical matches while
    still promoting semantically aligned candidates.

    Args:
        query: Query string.
        k: Top-k items to return.
        bm25_index: Populated BM25 index.
        sem_index: Optional FAISS semantic index.
        k_rrf: Smoothing constant for RRF (default 60).
        bm25_weight: Weight applied to BM25 signal.
        sem_weight: Weight applied to dense semantic signal.

    Returns:
        List of tuples (MinimalSource, fused_score) ranked by score.
    """
    if not query.strip() or k <= 0:
        return []

    if sem_index is None:
        logger.warning("Hybrid: semantic index missing, using BM25 only")
        return search_bm25_with_scores(query, k, bm25_index)

    logger.info("Hybrid search with RRF, k=%d, k_rrf=%d", k, k_rrf)

    candidate_k = max(k * 10, 50)
    bm25_scored = search_bm25_with_scores(query, candidate_k, bm25_index)
    sem_scored = search_semantic_with_scores(query, candidate_k, bm25_index, sem_index)

    bm25_vals = [score for _, score in bm25_scored]
    bm25_min = min(bm25_vals, default=0.0)
    bm25_max = max(bm25_vals, default=0.0)
    bm25_span = bm25_max - bm25_min

    sem_vals = [score for _, score in sem_scored]
    sem_min = min(sem_vals, default=0.0)
    sem_max = max(sem_vals, default=0.0)
    sem_span = sem_max - sem_min

    fused_scores: Dict[Tuple[str, int, int], float] = defaultdict(float)
    source_map: Dict[Tuple[str, int, int], MinimalSource] = {}

    for rank, (src, bm25_s) in enumerate(bm25_scored):
        key = (src.file_path, src.first_character_index, src.last_character_index)
        if bm25_span > 0.0:
            norm_bm25 = (bm25_s - bm25_min) / bm25_span
        else:
            norm_bm25 = 1.0 if bm25_s > 0.0 else 0.0
        rrf_rank = (k_rrf + 1.0) / (k_rrf + rank + 1.0)
        fused_scores[key] += bm25_weight * (0.5 * norm_bm25 + 0.5 * rrf_rank)
        source_map[key] = src

    for rank, (src, sem_s) in enumerate(sem_scored):
        key = (src.file_path, src.first_character_index, src.last_character_index)
        if sem_span > 0.0:
            norm_sem = (sem_s - sem_min) / sem_span
        else:
            norm_sem = max(0.0, min(1.0, sem_s))
        rrf_rank = (k_rrf + 1.0) / (k_rrf + rank + 1.0)
        fused_scores[key] += sem_weight * (0.5 * norm_sem + 0.5 * rrf_rank)
        source_map[key] = src

    sorted_keys = sorted(
        fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True
    )
    return [(source_map[key], float(fused_scores[key])) for key in sorted_keys[:k]]


@lru_cache(maxsize=1024)
def _cached_search_key(

    query: str,
    k: int,
    mode: str,
) -> str:
    """Internal key generator for query caching."""
    return f"{mode}:{k}:{query}"


class Retriever:
    """Retriever coordinator with LRU caching and multi-strategy support."""

    def __init__(
        self,
        bm25_index: BM25Index,
        sem_index: Optional[SemanticIndex] = None,
        query_cache: Optional[Any] = None,
        processed_dir: Optional[str] = None,
    ) -> None:
        """Initialize Retriever.

        Args:
            bm25_index: BM25 index.
            sem_index: Optional semantic FAISS index.
            query_cache: Optional QueryCache instance for LRU+disk caching.
            processed_dir: Directory for query_cache.json if query_cache
                not provided. If given, a QueryCache is created.
        """
        self.bm25_index = bm25_index
        self.sem_index = sem_index
        self._cache: Dict[str, List[MinimalSource]] = {}
        self.query_cache: Optional[Any] = query_cache
        # Init QueryCache from processed_dir if not explicitly provided
        if self.query_cache is None and processed_dir is not None:
            try:
                from src.cache import QueryCache

                import os as _os

                cache_path = _os.path.join(processed_dir, "query_cache.json")
                self.query_cache = QueryCache(cache_path=cache_path)
            except Exception as e:
                logger.warning("Failed to init QueryCache from %s: %s",
                               processed_dir, e)
                self.query_cache = None

    def search(
        self,
        query: str,
        k: int = 5,
        retrieval_mode: str = "hybrid",
        use_cache: bool = True,
    ) -> List[MinimalSource]:
        """Perform search using the requested retrieval strategy.

        Args:
            query: Query string.
            k: Top-k sources.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.
            use_cache: Whether to use LRU+disk query cache.

        Returns:
            List of retrieved MinimalSource objects.
        """
        if not query.strip() or k <= 0:
            return []

        mode = validate_retrieval_mode(retrieval_mode)

        # Try QueryCache first if enabled
        if use_cache and self.query_cache is not None:
            try:
                cached = self.query_cache.get(query, k, mode)
                if cached is not None:
                    logger.info(
                        "Query cache hit for '%s' k=%d mode=%s",
                        query[:50], k, mode
                    )
                    return list(cached)
            except Exception as e:
                logger.warning("QueryCache get failed: %s", e)

        # Fallback to legacy in-memory dict
        cache_key = _cached_search_key(query, k, mode)
        if use_cache and cache_key in self._cache:
            logger.info(
                "In-memory query cache hit for '%s' k=%d mode=%s",
                query[:50], k, mode
            )
            # Also populate QueryCache if available for persistence
            if self.query_cache is not None:
                try:
                    self.query_cache.set(query, k, mode, self._cache[cache_key])
                except Exception:
                    pass
            return self._cache[cache_key]

        if mode == "semantic":
            if self.sem_index is not None:
                results = search_semantic(query, k, self.bm25_index, self.sem_index)
            else:
                print(
                    "Error: semantic index missing. "
                    "Run 'uv run python -m src index --build_semantic True' first."
                )
                results = []
                logger.warning("Semantic index not available. Returning 0.")
        elif mode == "hybrid":
            if self.sem_index is None:
                logger.warning(
                    "Semantic index not available. Falling back to BM25 for hybrid."
                )
            results = search_hybrid(query, k, self.bm25_index, self.sem_index)
        else:
            results = search_bm25(query, k, self.bm25_index)

        if use_cache:
            self._cache[cache_key] = results
            if self.query_cache is not None:
                try:
                    self.query_cache.set(query, k, mode, results)
                except Exception as e:
                    logger.warning("QueryCache set failed: %s", e)
        return results

    def search_with_scores(
        self,
        query: str,
        k: int = 5,
        retrieval_mode: str = "hybrid",
    ) -> List[Tuple[MinimalSource, float]]:
        """Perform search and return sources with scores.

        Args:
            query: Query string.
            k: Top-k sources.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.

        Returns:
            List of tuples (MinimalSource, score) ranked by score.
        """
        if not query.strip() or k <= 0:
            return []

        mode = validate_retrieval_mode(retrieval_mode)
        if mode == "semantic":
            if self.sem_index is not None:
                return search_semantic_with_scores(
                    query, k, self.bm25_index, self.sem_index
                )
            print(
                "Error: semantic index missing. "
                "Run 'uv run python -m src index --build_semantic True' first."
            )
            logger.warning("Semantic index not available. Returning 0.")
            return []
        if mode == "hybrid":
            return search_hybrid_with_scores(
                query, k, self.bm25_index, self.sem_index
            )
        return search_bm25_with_scores(query, k, self.bm25_index)

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        retrieval_mode: str = "hybrid",
        use_cache: bool = True,
    ) -> StudentSearchResults:
        """Batch search over a dataset file and write output JSON.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Top-k sources to retrieve per question.
            save_directory: Output directory for search_results.json.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.
            use_cache: Whether to use cached query results.

        Returns:
            The created StudentSearchResults object.
        """
        dataset = load_json(dataset_path, RagDataset)
        results: List[MinimalSearchResults] = []

        for q in tqdm(dataset.rag_questions, desc="Searching questions"):
            sources = self.search(
                q.question, k=k, retrieval_mode=retrieval_mode, use_cache=use_cache
            )
            results.append(
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=sources,
                )
            )

        output = StudentSearchResults(search_results=results, k=k)
        ensure_directory(save_directory)
        out_path = os.path.join(save_directory, "search_results.json")
        save_json(output, out_path)
        logger.info("Saved search results to %s", out_path)
        return output
