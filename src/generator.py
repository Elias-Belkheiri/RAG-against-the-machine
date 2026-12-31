"""Answer generation using Qwen/Qwen3-0.6B on CPU."""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from src.models import (
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.utils import ensure_directory, load_json, read_file_safe, save_json

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class AnswerGenerator:
    """Lazy-loaded answer generator using causal language models."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Initialize AnswerGenerator.

        Args:
            model_name: HuggingFace model repo ID.
        """
        self.model_name = model_name
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None

    def _ensure_loaded(self) -> Tuple[Any, Any]:
        """Load model and tokenizer on CPU if not already loaded.

        Returns:
            Tuple of (model, tokenizer).
        """
        if self._model is None or self._tokenizer is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info("Loading generation model: %s on CPU", self.model_name)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="cpu",
            )
            model.eval()
            self._tokenizer = tokenizer
            self._model = model

        return self._model, self._tokenizer

    def extract_source_content(self, source: MinimalSource) -> str:
        """Read source snippet from corpus file using character offsets.

        Args:
            source: The MinimalSource object.

        Returns:
            The extracted text snippet, or empty string on error.
        """
        raw_text = read_file_safe(source.file_path)
        if raw_text is None:
            return ""
        start = max(0, source.first_character_index)
        end = min(len(raw_text), source.last_character_index)
        return raw_text[start:end]

    def build_prompt(
        self,
        question: str,
        sources: List[MinimalSource],
        max_context_tokens: int = 1500,
    ) -> str:
        """Assemble context chunks and query into a formatted prompt.

        Args:
            question: The user query string.
            sources: Retrieved sources.
            max_context_tokens: Budget for context tokens.

        Returns:
            Formatted prompt string.
        """
        _, tokenizer = self._ensure_loaded()

        context_snippets: List[str] = []
        for src in sources:
            snippet = self.extract_source_content(src).strip()
            if snippet:
                header = (
                    f"File: {src.file_path} "
                    f"[{src.first_character_index}:{src.last_character_index}]"
                )
                context_snippets.append(f"{header}\n{snippet}")

        assembled_snippets: List[str] = []
        current_tokens = 0

        for snippet in context_snippets:
            token_ids = tokenizer.encode(snippet)
            snippet_tokens = len(token_ids)
            if current_tokens + snippet_tokens <= max_context_tokens:
                assembled_snippets.append(snippet)
                current_tokens += snippet_tokens
                continue

            remaining = max_context_tokens - current_tokens
            if remaining >= 64 or (not assembled_snippets and remaining > 0):
                truncated_ids = token_ids[:remaining]
                if hasattr(tokenizer, "decode"):
                    truncated_text = str(
                        tokenizer.decode(truncated_ids, skip_special_tokens=True)
                    ).strip()
                else:
                    ratio = float(remaining) / float(max(snippet_tokens, 1))
                    char_limit = max(1, int(len(snippet) * ratio))
                    truncated_text = snippet[:char_limit].strip()
                if truncated_text:
                    assembled_snippets.append(truncated_text)
                    current_tokens += len(truncated_ids)
            break

        context_str = "\n---\n".join(assembled_snippets)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful and concise assistant. "
                    "Answer questions factually using the provided context. /no_think"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_str}\n\n"
                    f"Question: {question}\n\n"
                    "Answer:"
                ),
            },
        ]

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt: str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = (
                "Given the following context from the vLLM codebase, "
                "provide a concise and accurate answer to the question.\n\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )
        return prompt

    def generate_answer(
        self,
        question: str,
        sources: List[MinimalSource],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate an answer using retrieved context snippets.

        Args:
            question: The question to answer.
            sources: List of relevant source snippets.
            max_new_tokens: Maximum new tokens to generate.

        Returns:
            Generated answer string.
        """
        if not question.strip():
            return "Please provide a non-empty question."

        try:
            import torch

            model, tokenizer = self._ensure_loaded()
            prompt = self.build_prompt(question, sources)

            inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"]
            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if "attention_mask" in inputs:
                gen_kwargs["attention_mask"] = inputs["attention_mask"]

            with torch.no_grad():
                output_ids = model.generate(**gen_kwargs)

            new_tokens = output_ids[0][input_ids.shape[1] :]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            if "</think>" in answer:
                answer = answer.split("</think>", 1)[1].strip()

            if not answer:
                return "Could not determine an answer from the provided context."
            return str(answer)
        except Exception as e:
            logger.error("Generation error for query '%s': %s", question, e)

            return f"Error generating answer: {e}"

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/answers",
    ) -> StudentSearchResultsAndAnswer:
        """Batch answer all search results in a file and write JSON.

        Args:
            student_search_results_path: Path to search_results.json.
            save_directory: Output directory for answers.json.

        Returns:
            StudentSearchResultsAndAnswer object.
        """
        search_data = load_json(student_search_results_path, StudentSearchResults)
        answers: List[MinimalAnswer] = []

        for item in tqdm(search_data.search_results, desc="Generating answers"):
            ans_text = self.generate_answer(
                question=item.question,
                sources=item.retrieved_sources,
            )
            answers.append(
                MinimalAnswer(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=item.retrieved_sources,
                    answer=ans_text,
                )
            )

        output = StudentSearchResultsAndAnswer(
            search_results=answers,
            k=search_data.k,
        )
        ensure_directory(save_directory)
        out_path = os.path.join(save_directory, "answers.json")
        save_json(output, out_path)
        logger.info("Saved answers to %s", out_path)
        return output
