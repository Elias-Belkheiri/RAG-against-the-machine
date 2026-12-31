"""Command-line interface entry point using Python Fire."""

import json
import logging
import sys

import fire


from src.evaluator import evaluate_results
from src.generator import DEFAULT_MODEL_NAME, AnswerGenerator
from src.indexer import index_corpus, load_indexes
from src.retriever import Retriever, validate_retrieval_mode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("rag")


class RagCLI:
    """CLI interface for RAG Against The Machine."""

    def index(
        self,
        max_chunk_size: int = 2000,
        corpus_root: str = "data/raw/vllm-0.10.1",
        output_dir: str = "data/processed",
        build_semantic: bool = False,
        semantic_model: str = "jinaai/jina-embeddings-v2-base-code",
        force: bool = False,
    ) -> None:
        """Build BM25 and dense semantic indexes from the vLLM corpus.

        Args:
            max_chunk_size: Maximum character length for each chunk.
            corpus_root: Root directory of vLLM codebase.
            output_dir: Directory where indexes will be saved.
            build_semantic: Whether to build dense semantic embeddings.
            semantic_model: HuggingFace model for semantic embeddings.
            force: If True, rebuild even if cache is valid.
        """
        try:
            if max_chunk_size <= 0:
                print(f"Error: max_chunk_size must be positive, got {max_chunk_size}")
                return

            print(
                f"Indexing corpus from '{corpus_root}' "
                f"(max_chunk_size={max_chunk_size})..."
            )

            bm25_idx, sem_idx = index_corpus(
                corpus_root=corpus_root,
                max_chunk_size=max_chunk_size,
                output_dir=output_dir,
                build_semantic=build_semantic,
                semantic_model=semantic_model,
                force=force,
            )
            print(f"Successfully indexed {bm25_idx.total_docs} chunks.")
            if sem_idx is not None:
                print("Semantic index generated successfully.")
            print(f"Indexes saved to '{output_dir}/'.")
        except KeyboardInterrupt:
            print("\nIndexing interrupted by user.")
        except Exception as e:
            print(f"Indexing failed: {e}")

    def search(
        self,
        query: str,
        k: int = 5,
        retrieval_mode: str = "hybrid",
        processed_dir: str = "data/processed",
        show_scores: bool = False,
        use_cache: bool = True,
        clear_cache: bool = False,
    ) -> None:
        """Search top-k sources matching a query.

        Args:
            query: Question or code search query string.
            k: Number of sources to retrieve.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.
            processed_dir: Path to directory containing pickled indexes.
            show_scores: If True, display BM25/RRF score per result.
            use_cache: Whether to use cached query results.
            clear_cache: If True, clear query cache before searching.
        """
        try:
            if not query.strip():
                print("Query is empty. Returning 0 sources.")
                return

            if k <= 0:
                print("k must be > 0. Returning 0 sources.")
                return

            mode = validate_retrieval_mode(retrieval_mode)

            if clear_cache:
                try:
                    from src.cache import QueryCache
                    import os as _os

                    qc = QueryCache(
                        cache_path=_os.path.join(processed_dir, "query_cache.json")
                    )
                    qc.clear()
                    print("Query cache cleared")
                except Exception as e:
                    print(f"Failed to clear query cache: {e}")

            bm25_idx, sem_idx = load_indexes(
                processed_dir, load_semantic=(mode != "bm25")
            )
            retriever = Retriever(
                bm25_index=bm25_idx,
                sem_index=sem_idx,
                processed_dir=processed_dir,
            )

            if show_scores:
                scored = retriever.search_with_scores(
                    query, k=k, retrieval_mode=mode
                )
                for s, score in scored:
                    print(  # noqa: E501
                        f"{s.file_path} [{s.first_character_index}:{s.last_character_index}] (score={score:.4f})"  # noqa: E501
                    )
                return

            sources = retriever.search(
                query, k=k, retrieval_mode=mode, use_cache=use_cache
            )
            # Cache hit logging is handled inside Retriever

            for s in sources:
                print(  # noqa: E501
                    f"{s.file_path} [{s.first_character_index}:{s.last_character_index}]"  # noqa: E501
                )
        except KeyboardInterrupt:
            print("\nSearch cancelled by user.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Search failed: {e}")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        retrieval_mode: str = "hybrid",
        processed_dir: str = "data/processed",
        use_cache: bool = True,
        clear_cache: bool = False,
    ) -> None:
        """Batch search for questions in a dataset and save results.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Top-k sources to retrieve.
            save_directory: Destination directory for search_results.json.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.
            processed_dir: Directory containing indexes.
            use_cache: Whether to use cached query results.
            clear_cache: If True, clear query cache before batch.
        """
        try:
            if k <= 0:
                print("k must be > 0.")
                return

            mode = validate_retrieval_mode(retrieval_mode)

            if clear_cache:
                try:
                    from src.cache import QueryCache
                    import os as _os

                    qc = QueryCache(
                        cache_path=_os.path.join(processed_dir, "query_cache.json")
                    )
                    qc.clear()
                    print("Query cache cleared")
                except Exception as e:
                    print(f"Failed to clear query cache: {e}")

            bm25_idx, sem_idx = load_indexes(
                processed_dir, load_semantic=(mode != "bm25")
            )
            retriever = Retriever(
                bm25_index=bm25_idx,
                sem_index=sem_idx,
                processed_dir=processed_dir,
            )
            retriever.search_dataset(
                dataset_path=dataset_path,
                k=k,
                save_directory=save_directory,
                retrieval_mode=mode,
                use_cache=use_cache,
            )
            print(f"Batch search complete. Results saved in '{save_directory}'.")
        except KeyboardInterrupt:
            print("\nBatch search cancelled by user.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Batch search failed: {e}")

    def answer(
        self,
        query: str,
        k: int = 5,
        retrieval_mode: str = "hybrid",
        processed_dir: str = "data/processed",
        model_name: str = DEFAULT_MODEL_NAME,
        use_cache: bool = True,
        clear_cache: bool = False,
    ) -> None:
        """Answer a question using retrieved sources and local LLM.

        Args:
            query: Question to answer.
            k: Number of sources to retrieve for context.
            retrieval_mode: 'bm25', 'semantic', or 'hybrid'.
            processed_dir: Directory containing pickled indexes.
            model_name: Generation model repository ID.
            use_cache: Whether to use cached query results.
            clear_cache: If True, clear query cache before searching.
        """
        try:
            if not query.strip():
                print("Query is empty. Please provide a question.")
                return

            if k <= 0:
                print("k must be > 0.")
                return

            mode = validate_retrieval_mode(retrieval_mode)

            if clear_cache:
                try:
                    from src.cache import QueryCache
                    import os as _os

                    qc = QueryCache(
                        cache_path=_os.path.join(processed_dir, "query_cache.json")
                    )
                    qc.clear()
                    print("Query cache cleared")
                except Exception as e:
                    print(f"Failed to clear query cache: {e}")

            bm25_idx, sem_idx = load_indexes(
                processed_dir, load_semantic=(mode != "bm25")
            )
            retriever = Retriever(
                bm25_index=bm25_idx,
                sem_index=sem_idx,
                processed_dir=processed_dir,
            )
            sources = retriever.search(
                query, k=k, retrieval_mode=mode, use_cache=use_cache
            )

            generator = AnswerGenerator(model_name=model_name)
            response = generator.generate_answer(query, sources)

            print(f"\nQuestion: {query}")
            print("\nRetrieved Sources:")
            for s in sources:
                print(
                    f" - {s.file_path} "
                    f"[{s.first_character_index}:{s.last_character_index}]"
                )

            print(f"\nAnswer:\n{response}\n")
        except KeyboardInterrupt:
            print("\nAnswer generation cancelled by user.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Answer generation failed: {e}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/answers",
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """Batch generate answers for retrieved search results in JSON.

        Args:
            student_search_results_path: Path to search_results.json.
            save_directory: Destination directory for answers.json.
            model_name: Generation model repository ID.
        """
        try:
            generator = AnswerGenerator(model_name=model_name)
            generator.answer_dataset(
                student_search_results_path=student_search_results_path,
                save_directory=save_directory,
            )
            print(f"Batch answers generated in '{save_directory}'.")
        except KeyboardInterrupt:
            print("\nBatch answering cancelled by user.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Batch answer failed: {e}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        threshold: float = 0.05,
    ) -> None:
        """Evaluate retrieval Recall@k against answered dataset.

        Args:
            student_search_results_path: Path to search_results.json.
            dataset_path: Path to gold dataset JSON.
            threshold: IoU threshold for a hit (default 0.05).
        """
        try:
            metrics = evaluate_results(
                student_search_results_path=student_search_results_path,
                dataset_path=dataset_path,
                threshold=threshold,
            )
            print(json.dumps(metrics, indent=2))
        except KeyboardInterrupt:
            print("\nEvaluation cancelled by user.")
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Evaluation failed: {e}")

    def serve(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        processed_dir: str = "data/processed",
    ) -> None:
        """Start the HTTP REST API server.

        Args:
            host: Host IP or interface.
            port: Port number.
            processed_dir: Path to directory containing pickled indexes.
        """
        try:
            from src.server import run_server

            run_server(host=host, port=port, processed_dir=processed_dir)
        except KeyboardInterrupt:
            print("\nServer stopped.")
        except Exception as e:
            print(f"Server error: {e}")


def main() -> None:

    """Main entry point."""
    try:
        fire.Fire(RagCLI)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"Fatal error: {e}")


if __name__ == "__main__":
    main()
