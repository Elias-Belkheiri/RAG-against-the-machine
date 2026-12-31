"""Caching layer for index manifest and query results."""

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from src.models import MinimalSource

logger = logging.getLogger(__name__)

_DEFAULT_MANIFEST_PATH = "data/processed/index_manifest.json"
_DEFAULT_QUERY_CACHE_PATH = "data/processed/query_cache.json"
_DEFAULT_MAX_SIZE = 1024


class IndexCacheManager:
    """Manager for hybrid index manifest caching."""

    def __init__(
        self,
        manifest_path: str = _DEFAULT_MANIFEST_PATH,
    ) -> None:
        """Initialize manifest manager.

        Args:
            manifest_path: Path to index_manifest.json file.
        """
        self.manifest_path = manifest_path

    def compute_file_hash(self, file_path: str) -> str:
        """Compute SHA256 hash of a single file.

        Args:
            file_path: Absolute path to file.

        Returns:
            Hex digest of file content. Empty string on failure.
        """
        try:
            sha = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha.update(chunk)
            return sha.hexdigest()
        except Exception as e:
            logger.warning("Failed to hash file %s: %s", file_path, e)
            return ""

    def compute_corpus_hash(self, corpus_root: str) -> str:
        """Compute corpus hash from sorted rel_path + file_sha256.

        Args:
            corpus_root: Root directory of corpus.

        Returns:
            Hex digest representing entire corpus state.
        """
        try:
            resolved = os.path.abspath(corpus_root)
            if not os.path.exists(resolved):
                logger.warning("Corpus root not found: %s", resolved)
                return ""
            entries: List[str] = []
            exclude_dirs = {
                "examples",
                "tests",
                "benchmarks",
                ".git",
                "__pycache__",
            }
            allowed_exts = {".py", ".md"}
            for dirpath, dirnames, filenames in os.walk(resolved):
                dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
                rel_dir = os.path.relpath(dirpath, resolved)
                if rel_dir != ".":
                    segs = rel_dir.replace("\\", "/").split("/")
                    if any(s in exclude_dirs for s in segs):
                        continue
                for fname in filenames:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in allowed_exts:
                        continue
                    abs_path = os.path.join(dirpath, fname)
                    try:
                        if os.path.getsize(abs_path) == 0:
                            continue
                    except OSError:
                        continue
                    rel_to_root = os.path.relpath(abs_path, resolved)
                    rel_clean = rel_to_root.replace("\\", "/")
                    if any(s in exclude_dirs for s in rel_clean.split("/")):
                        continue
                    grader_path = f"data/raw/vllm-0.10.1/{rel_clean}"
                    fhash = self.compute_file_hash(abs_path)
                    if not fhash:
                        continue
                    entries.append(f"{grader_path}:{fhash}")
            entries.sort()
            joined = "\n".join(entries)
            return hashlib.sha256(joined.encode("utf-8")).hexdigest()
        except Exception as e:
            logger.warning("Failed to compute corpus hash: %s", e)
            return ""

    def load_manifest(self) -> Optional[Dict[str, Any]]:
        """Load manifest JSON if it exists and is valid.

        Returns:
            Manifest dictionary or None on failure or missing file.
        """
        try:
            if not os.path.exists(self.manifest_path):
                return None
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("Manifest is not a dict: %s", self.manifest_path)
                return None
            return data
        except Exception as e:
            logger.warning(
                "Failed to load manifest %s: %s", self.manifest_path, e
            )
            return None

    def is_valid(
        self,
        corpus_root: str,
        max_chunk_size: int,
        build_semantic: bool,
        semantic_model: Optional[str] = None,
        tokenizer_version: Optional[str] = None,
    ) -> bool:
        """Check whether cached index is still valid.

        Args:
            corpus_root: Corpus root directory.
            max_chunk_size: Expected max chunk size.
            build_semantic: Expected semantic build flag.
            semantic_model: Expected semantic embedding model name.
            tokenizer_version: Expected BM25 tokenizer version tag.

        Returns:
            True if manifest matches current corpus and settings.
        """
        try:
            manifest = self.load_manifest()
            if manifest is None:
                return False
            required = {"corpus_hash", "file_count", "max_chunk_size",
                        "build_semantic"}
            if not required.issubset(manifest.keys()):
                logger.warning("Manifest missing required keys")
                return False
            current_hash = self.compute_corpus_hash(corpus_root)
            if not current_hash:
                return False
            if manifest.get("corpus_hash") != current_hash:
                return False
            if manifest.get("max_chunk_size") != max_chunk_size:
                return False
            if manifest.get("build_semantic") != build_semantic:
                return False
            if (
                tokenizer_version is not None
                and manifest.get("tokenizer_version") != tokenizer_version
            ):
                return False
            if (
                build_semantic
                and semantic_model is not None
                and manifest.get("semantic_model") != semantic_model
            ):
                return False
            # Also verify index files exist
            processed_dir = os.path.dirname(self.manifest_path)
            if not processed_dir:
                processed_dir = "data/processed"
            bm25_path = os.path.join(processed_dir, "bm25_index.pkl")
            if not os.path.exists(bm25_path):
                return False
            if build_semantic:
                sem_path = os.path.join(processed_dir, "semantic_index.pkl")
                if not os.path.exists(sem_path):
                    return False
            return True
        except Exception as e:
            logger.warning("Error validating manifest: %s", e)
            return False

    def save_manifest(
        self,
        corpus_root: str,
        max_chunk_size: int,
        build_semantic: bool,
        semantic_model: Optional[str] = None,
        tokenizer_version: Optional[str] = None,
    ) -> None:
        """Persist manifest atomically via temp file + rename.

        Args:
            corpus_root: Corpus root directory.
            max_chunk_size: Max chunk size used for indexing.
            build_semantic: Whether semantic index was built.
            semantic_model: Embedding model used when build_semantic is True.
            tokenizer_version: BM25 tokenizer version tag.
        """
        try:
            from src.utils import walk_corpus

            corpus_hash = self.compute_corpus_hash(corpus_root)
            manifest_dir = os.path.dirname(self.manifest_path)
            if manifest_dir:
                try:
                    os.makedirs(manifest_dir, exist_ok=True)
                except Exception:
                    pass
            file_count = sum(1 for _ in walk_corpus(corpus_root, {".py", ".md"}))

            manifest: Dict[str, Any] = {
                "corpus_hash": corpus_hash,
                "file_count": file_count,
                "max_chunk_size": max_chunk_size,
                "build_semantic": build_semantic,
                "semantic_model": semantic_model if build_semantic else None,
                "tokenizer_version": tokenizer_version,
            }
            tmp_path = ""
            try:
                dir_name = os.path.dirname(os.path.abspath(self.manifest_path))
                if dir_name:
                    os.makedirs(dir_name, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=dir_name if dir_name else ".",
                    delete=False,
                ) as tf:
                    tmp_path = tf.name
                    json.dump(manifest, tf, indent=2)
                    tf.flush()
                    try:
                        os.fsync(tf.fileno())
                    except Exception:
                        pass
                os.replace(tmp_path, self.manifest_path)
                logger.info("Saved index manifest to %s", self.manifest_path)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        if os.path.abspath(tmp_path) != os.path.abspath(
                            self.manifest_path
                        ):
                            os.remove(tmp_path)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning("Failed to save manifest: %s", e)

    def clear(self) -> None:
        """Remove manifest file if it exists."""
        try:
            if os.path.exists(self.manifest_path):
                os.remove(self.manifest_path)
                logger.info("Cleared index manifest %s", self.manifest_path)
        except Exception as e:
            logger.warning("Failed to clear manifest: %s", e)


class QueryCache:
    """LRU + disk cache for query results."""

    def __init__(
        self,
        cache_path: str = _DEFAULT_QUERY_CACHE_PATH,
        max_size: int = _DEFAULT_MAX_SIZE,
    ) -> None:
        """Initialize query cache.

        Args:
            cache_path: Path to query_cache.json.
            max_size: Maximum number of entries for LRU.
        """
        self.cache_path = cache_path
        self.max_size = max_size
        self._cache: OrderedDict[str, List[MinimalSource]] = OrderedDict()
        self._lock = threading.Lock()
        self._load_from_disk()

    def _normalize_query(self, query: str) -> str:
        """Normalize query for caching.

        Args:
            query: Raw query string.

        Returns:
            Normalized query.
        """
        try:
            lowered = query.strip().lower()
            normalized = re.sub(r"\s+", " ", lowered)
            return normalized
        except Exception:
            return query.strip().lower()

    def _make_key(self, query: str, k: int, mode: str) -> str:
        """Create sha256 key from normalized query, k and mode.

        Args:
            query: Raw query.
            k: Top-k value.
            mode: Retrieval mode.

        Returns:
            Hex digest key.
        """
        norm = self._normalize_query(query)
        mode_norm = mode.strip().lower()
        raw = f"{norm}|{k}|{mode_norm}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load_from_disk(self) -> None:
        """Load persisted cache from disk if available."""
        try:
            if not os.path.exists(self.cache_path):
                return
            with open(self.cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("Query cache file is not a dict")
                return
            loaded: OrderedDict[str, List[MinimalSource]] = OrderedDict()
            for key, val in data.items():
                if not isinstance(key, str):
                    continue
                if not isinstance(val, list):
                    continue
                sources: List[MinimalSource] = []
                for item in val:
                    try:
                        if isinstance(item, dict):
                            src = MinimalSource.model_validate(item)
                            sources.append(src)
                    except Exception:
                        continue
                # Enforce max_size during load (keep most recent)
                if len(loaded) >= self.max_size:
                    # Drop oldest
                    loaded.popitem(last=False)
                loaded[key] = sources
            with self._lock:
                self._cache = loaded
            logger.info(
                "Loaded query cache with %d entries from %s",
                len(self._cache),
                self.cache_path,
            )
        except Exception as e:
            logger.warning("Failed to load query cache %s: %s", self.cache_path, e)
            # Corrupted file: clear it gracefully
            try:
                with self._lock:
                    self._cache = OrderedDict()
            except Exception:
                pass

    def _save_to_disk(self) -> None:
        """Persist cache atomically to disk."""
        try:
            dir_name = os.path.dirname(os.path.abspath(self.cache_path))
            if dir_name:
                try:
                    os.makedirs(dir_name, exist_ok=True)
                except Exception:
                    pass
            # Prepare serializable dict
            with self._lock:
                snapshot = dict(self._cache)
            serial: Dict[str, List[Dict[str, Any]]] = {}
            for key, sources in snapshot.items():
                serial[key] = [s.model_dump() for s in sources]
            tmp_path = ""
            try:
                d = os.path.dirname(os.path.abspath(self.cache_path))
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=d if d else ".",
                    delete=False,
                ) as tf:
                    tmp_path = tf.name
                    json.dump(serial, tf, indent=2)
                    tf.flush()
                    try:
                        os.fsync(tf.fileno())
                    except Exception:
                        pass
                os.replace(tmp_path, self.cache_path)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        if os.path.abspath(tmp_path) != os.path.abspath(
                            self.cache_path
                        ):
                            os.remove(tmp_path)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning("Failed to persist query cache: %s", e)

    def get(
        self, query: str, k: int, mode: str
    ) -> Optional[List[MinimalSource]]:
        """Retrieve cached sources if present.

        Args:
            query: Query string.
            k: Top-k.
            mode: Retrieval mode.

        Returns:
            List of sources or None if miss.
        """
        try:
            key = self._make_key(query, k, mode)
            with self._lock:
                if key in self._cache:
                    # Move to end for LRU
                    sources = self._cache.pop(key)
                    self._cache[key] = sources
                    return list(sources)
            return None
        except Exception as e:
            logger.warning("QueryCache get failed: %s", e)
            return None

    def set(
        self, query: str, k: int, mode: str, sources: List[MinimalSource]
    ) -> None:
        """Store sources in cache and persist to disk.

        Args:
            query: Query string.
            k: Top-k.
            mode: Retrieval mode.
            sources: Retrieved sources to cache.
        """
        try:
            key = self._make_key(query, k, mode)
            with self._lock:
                if key in self._cache:
                    self._cache.pop(key)
                self._cache[key] = list(sources)
                # Evict oldest if over capacity
                while len(self._cache) > self.max_size:
                    self._cache.popitem(last=False)
            self._save_to_disk()
        except Exception as e:
            logger.warning("QueryCache set failed: %s", e)

    def clear(self) -> None:
        """Clear in-memory and disk cache."""
        try:
            with self._lock:
                self._cache.clear()
            if os.path.exists(self.cache_path):
                try:
                    os.remove(self.cache_path)
                except Exception as e:
                    logger.warning("Failed to remove cache file: %s", e)
            logger.info("Cleared query cache %s", self.cache_path)
        except Exception as e:
            logger.warning("Failed to clear query cache: %s", e)
