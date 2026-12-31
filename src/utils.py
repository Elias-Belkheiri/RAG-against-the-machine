"""Shared utilities, I/O helpers, and text preprocessing functions."""

import json
import logging
import os
import pickle
import re
from typing import Any, Iterator, Optional, Set, Tuple, Type, TypeVar

from pydantic import BaseModel

from src.models import Chunk

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

RE_SPDX = re.compile(
    r"^#\s*(SPDX-License-Identifier|Copyright|Licensed under).*$", re.MULTILINE
)
RE_TYPE_IGNORE = re.compile(r"#\s*type:\s*ignore(\[[^\]]*\])?")
RE_NOQA = re.compile(r"#\s*noqa(:[^\n]*)?")
RE_ADMONITION = re.compile(r"^\s*(\?{3}|!{3})\+?\s*\w*.*$", re.MULTILINE)
RE_GH_TAGS = re.compile(r"<gh-[^>]+>")
RE_HTML_COMMENTS = re.compile(r"<!--[\s\S]*?-->")


def walk_corpus(
    root_dir: str,
    extensions: Set[str],
    exclude_dirs: Optional[Set[str]] = None,
) -> Iterator[Tuple[str, str]]:
    """Walk corpus directory recursively and yield relative and absolute paths.

    Constructs the relative file path with the exact prefix
    'data/raw/vllm-0.10.1/' to match ground truth format.
    Skips noisy directories (examples, tests, benchmarks, etc.) to improve
    BM25 retrieval accuracy while preserving vllm/* and docs/* content.

    Args:
        root_dir: The root directory to walk (e.g. data/raw/vllm-0.10.1 or vllm-0.10.1).
        extensions: Set of allowed extensions (e.g. {'.py', '.md'}).
        exclude_dirs: Set of directory names to exclude. Defaults to
            {"examples", "tests", "benchmarks", ".git", "__pycache__"}.

    Yields:
        Tuple of (file_path_for_grader, absolute_path).
    """
    try:
        if exclude_dirs is None:
            exclude_dirs = {
                "examples",
                "tests",
                "benchmarks",
                ".git",
                "__pycache__",
            }
        resolved_root = os.path.abspath(root_dir)
        if not os.path.exists(resolved_root):
            logger.warning("Corpus root directory not found: %s", resolved_root)
            return

        for dirpath, dirnames, filenames in os.walk(resolved_root):
            # Prune excluded directories to avoid descending into them.
            dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
            # Skip current dirpath if any segment matches exclude_dirs.
            rel_dir = os.path.relpath(dirpath, resolved_root)
            if rel_dir != ".":
                segments = rel_dir.replace("\\", "/").split("/")
                if any(seg in exclude_dirs for seg in segments):
                    continue
            for filename in filenames:
                ext = os.path.splitext(filename)[1].lower()
                if ext not in extensions:
                    continue

                abs_path = os.path.join(dirpath, filename)
                try:
                    if os.path.getsize(abs_path) == 0:
                        continue
                except OSError:
                    continue

                rel_to_root = os.path.relpath(abs_path, resolved_root)
                # Normalize path separators
                rel_clean = rel_to_root.replace("\\", "/")
                # Ensure file path does not contain excluded segments.
                if any(seg in exclude_dirs for seg in rel_clean.split("/")):
                    continue
                file_path_for_grader = f"data/raw/vllm-0.10.1/{rel_clean}"
                yield (file_path_for_grader, abs_path)
    except Exception as e:
        logger.error("Error walking corpus %s: %s", root_dir, e)


def read_file_safe(path: str) -> Optional[str]:
    """Read file content safely, trying UTF-8 first then latin-1 fallback.

    Args:
        path: Path to the file to read.

    Returns:
        The file content string, or None if reading failed.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(path, "r", encoding="latin-1") as f:
                return f.read()
        except Exception as e:
            logger.warning("Failed to decode file %s with latin-1: %s", path, e)
            return None
    except Exception as e:
        logger.warning("Failed to read file %s: %s", path, e)
        return None


def preprocess_for_tokenization(chunk: Chunk) -> str:
    """Preprocess text for BM25 tokenization with metadata enrichment.

    Prepends metadata (class_name, function_name, heading) and strips
    syntactic noise such as license headers, type ignores, and admonitions.
    This does NOT modify chunk.content.

    Args:
        chunk: The internal Chunk object.

    Returns:
        Cleaned and enriched text string for BM25 tokenization.
    """
    try:
        parts = []
        if chunk.class_name:
            parts.append(chunk.class_name)
        if chunk.function_name:
            parts.append(chunk.function_name)
        if chunk.heading:
            if chunk.chunk_type == "markdown":
                parts.extend([chunk.heading, chunk.heading])
            else:
                parts.append(chunk.heading)

        text = chunk.content
        text = RE_SPDX.sub("", text)
        text = RE_TYPE_IGNORE.sub("", text)
        text = RE_NOQA.sub("", text)
        text = RE_ADMONITION.sub("", text)
        text = RE_GH_TAGS.sub("", text)
        text = RE_HTML_COMMENTS.sub("", text)

        parts.append(text)
        return " ".join(parts)
    except Exception as e:
        logger.warning("Error preprocessing chunk %d: %s", chunk.chunk_id, e)
        return chunk.content


def preprocess_for_embedding(chunk: Chunk) -> str:
    """Clean text for semantic dense embeddings.

    Removes noisy headers and code fence tags, but preserves meaningful
    metadata context. Does NOT modify chunk.content.

    Args:
        chunk: The internal Chunk object.

    Returns:
        Cleaned text string for embedding model.
    """
    try:
        parts = []
        if chunk.heading:
            parts.append(f"Section: {chunk.heading}\n")
        if chunk.class_name:
            parts.append(f"Class: {chunk.class_name}\n")
        if chunk.function_name:
            parts.append(f"Function: {chunk.function_name}\n")

        text = chunk.content
        text = RE_SPDX.sub("", text)
        text = RE_GH_TAGS.sub("", text)
        text = RE_HTML_COMMENTS.sub("", text)
        text = re.sub(r"^```\w*\n", "", text, flags=re.MULTILINE)
        text = text.replace("```", "")

        parts.append(text)
        return "".join(parts)
    except Exception as e:
        logger.warning("Error in embedding preprocessing %d: %s", chunk.chunk_id, e)
        return chunk.content


def ensure_directory(path: str) -> None:
    """Ensure directory exists, creating parents if necessary.

    Args:
        path: Directory path to create.
    """
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        logger.error("Failed to create directory %s: %s", path, e)
        raise


def load_json(path: str, model_cls: Type[T]) -> T:
    """Load JSON from disk and validate into a Pydantic model.

    Args:
        path: Path to the JSON file.
        model_cls: Pydantic model class to validate into.

    Returns:
        Instantiated and validated Pydantic model.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If JSON decoding or validation fails.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return model_cls.model_validate(data)
    except Exception as e:
        raise ValueError(f"Failed to load and validate {path}: {e}") from e


def save_json(data: BaseModel, path: str) -> None:
    """Save a Pydantic model to a JSON file.

    Args:
        data: The Pydantic model instance.
        path: Destination file path.
    """
    try:
        parent_dir = os.path.dirname(path)
        if parent_dir:
            ensure_directory(parent_dir)
        with open(path, "w", encoding="utf-8") as f:
            f.write(data.model_dump_json(indent=2))
    except Exception as e:
        logger.error("Failed to save JSON to %s: %s", path, e)
        raise


def save_pickle(obj: Any, path: str) -> None:
    """Save an object to disk using pickle.

    Args:
        obj: Python object to pickle.
        path: Target file path.
    """
    try:
        parent_dir = os.path.dirname(path)
        if parent_dir:
            ensure_directory(parent_dir)
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        logger.error("Failed to save pickle to %s: %s", path, e)
        raise


def load_pickle(path: str) -> Any:
    """Load an object from a pickle file.

    Args:
        path: Source pickle file path.

    Returns:
        Unpickled Python object.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If unpickling fails.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pickle file not found: {path}")

    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load pickle from {path}: {e}") from e
