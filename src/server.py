"""HTTP REST API Server for search and answer endpoints."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from src.generator import DEFAULT_MODEL_NAME, AnswerGenerator
from src.indexer import BM25Index, SemanticIndex, load_indexes
from src.models import MinimalAnswer, MinimalSearchResults
from src.retriever import Retriever, validate_retrieval_mode

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 1_048_576


class RagRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for RAG REST endpoints."""

    retriever: Optional[Retriever] = None
    generator: Optional[AnswerGenerator] = None
    bm25_index: Optional[BM25Index] = None
    sem_index: Optional[SemanticIndex] = None
    query_cache: Optional[Any] = None
    _gen_lock: threading.Lock = threading.Lock()

    def _set_json_headers(self, status_code: int = 200) -> None:
        """Set standard JSON response headers.

        Args:
            status_code: HTTP response status code.
        """
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Read and parse JSON from request body.

        Returns:
            Tuple of (parsed_dict, error_message).
        """
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_len)
        except ValueError:
            return None, "Invalid Content-Length header"
        if content_length <= 0:
            return None, "Empty request body"
        if content_length > MAX_BODY_BYTES:
            return None, f"Request body exceeds {MAX_BODY_BYTES} bytes"
        try:
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
            if not isinstance(data, dict):
                return None, "JSON body must be a dictionary"
            return data, None
        except Exception as e:
            return None, f"Invalid JSON body: {e}"

    def do_GET(self) -> None:
        """Handle GET requests."""
        parsed_url = urlparse(self.path)
        if parsed_url.path == "/health":
            self._set_json_headers(200)
            total = self.bm25_index.total_docs if self.bm25_index else 0
            has_sem = self.sem_index is not None
            resp = {
                "status": "healthy",
                "indexed_chunks": total,
                "semantic_index_available": has_sem,
            }
            self.wfile.write(json.dumps(resp).encode("utf-8"))
        else:
            self._set_json_headers(404)
            err_msg = json.dumps({"error": "Endpoint not found"})
            self.wfile.write(err_msg.encode("utf-8"))

    def do_POST(self) -> None:

        """Handle POST requests for /search and /answer."""
        parsed_url = urlparse(self.path)

        if parsed_url.path not in ("/search", "/answer"):
            self._set_json_headers(404)
            err_msg = json.dumps({"error": "Endpoint not found"})
            self.wfile.write(err_msg.encode("utf-8"))
            return

        body, err = self._read_json_body()

        if err or body is None:
            self._set_json_headers(400)
            self.wfile.write(json.dumps({"error": err}).encode("utf-8"))
            return

        raw_query = body.get("query", "")
        if not isinstance(raw_query, str) or not raw_query.strip():
            self._set_json_headers(400)
            err_msg = json.dumps({"error": "query must be a non-empty string"})
            self.wfile.write(err_msg.encode("utf-8"))
            return
        query = raw_query

        raw_k = body.get("k", 5)
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k <= 0:
            self._set_json_headers(400)
            err_msg = json.dumps({"error": "k must be a positive integer"})
            self.wfile.write(err_msg.encode("utf-8"))
            return
        k = raw_k

        raw_mode = body.get("retrieval_mode", "hybrid")
        if not isinstance(raw_mode, str):
            self._set_json_headers(400)
            err_msg = json.dumps({"error": "retrieval_mode must be a string"})
            self.wfile.write(err_msg.encode("utf-8"))
            return
        try:
            mode = validate_retrieval_mode(raw_mode)
        except ValueError as e:
            self._set_json_headers(400)
            self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        use_cache = bool(body.get("use_cache", True))

        if self.retriever is None:
            self._set_json_headers(500)
            self.wfile.write(
                json.dumps({"error": "Retriever not initialized"}).encode("utf-8")
            )
            return

        try:
            sources = self.retriever.search(
                query, k=k, retrieval_mode=mode, use_cache=use_cache
            )

            if parsed_url.path == "/search":
                results = MinimalSearchResults(
                    question_id=str(body.get("question_id", "adhoc")),
                    question=query,
                    retrieved_sources=sources,
                )
                self._set_json_headers(200)
                self.wfile.write(results.model_dump_json().encode("utf-8"))

            elif parsed_url.path == "/answer":
                with self._gen_lock:
                    if RagRequestHandler.generator is None:
                        RagRequestHandler.generator = AnswerGenerator()
                    ans_text = RagRequestHandler.generator.generate_answer(
                        query, sources
                    )
                ans = MinimalAnswer(
                    question_id=str(body.get("question_id", "adhoc")),
                    question=query,
                    retrieved_sources=sources,
                    answer=ans_text,
                )
                self._set_json_headers(200)
                self.wfile.write(ans.model_dump_json().encode("utf-8"))

        except Exception as e:
            logger.error("API error handling %s: %s", parsed_url.path, e)
            self._set_json_headers(500)
            self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    processed_dir: str = "data/processed",
) -> None:
    """Run HTTP server listening on specified host and port.

    Args:
        host: Host IP or hostname.
        port: Port number.
        processed_dir: Path to directory containing pickled indexes.
    """
    bm25_idx, sem_idx = load_indexes(processed_dir)
    # Shared QueryCache for server process
    query_cache = None
    try:
        import os as _os

        from src.cache import QueryCache

        cache_path = _os.path.join(processed_dir, "query_cache.json")
        query_cache = QueryCache(cache_path=cache_path)
        logger.info("Initialized shared QueryCache at %s", cache_path)
    except Exception as e:
        logger.warning("Failed to init QueryCache for server: %s", e)
        query_cache = None
    retriever = Retriever(
        bm25_index=bm25_idx, sem_index=sem_idx, query_cache=query_cache
    )

    RagRequestHandler.bm25_index = bm25_idx
    RagRequestHandler.sem_index = sem_idx
    RagRequestHandler.retriever = retriever
    # Share same QueryCache via retriever
    RagRequestHandler.query_cache = query_cache
    RagRequestHandler.generator = AnswerGenerator(DEFAULT_MODEL_NAME)

    server = ThreadingHTTPServer((host, port), RagRequestHandler)
    print(f"RAG Server listening at http://{host}:{port}/")
    print("Endpoints:")
    print("  GET  /health")
    print("  POST /search")
    print("  POST /answer")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
