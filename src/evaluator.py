"""Evaluation metrics: IoU and Recall@k for internal benchmarking."""

import logging
from typing import Any, Dict, List

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.utils import load_json

logger = logging.getLogger(__name__)


def compute_iou(pred: MinimalSource, gold: MinimalSource) -> float:
    """Compute Intersection over Union (IoU) of character spans within a file.

    Args:
        pred: Predicted source span.
        gold: Ground truth source span.

    Returns:
        IoU float value in range [0.0, 1.0].
    """
    if pred.file_path != gold.file_path:
        return 0.0

    inter_start = max(pred.first_character_index, gold.first_character_index)
    inter_end = min(pred.last_character_index, gold.last_character_index)
    intersection = max(0, inter_end - inter_start)

    union_start = min(pred.first_character_index, gold.first_character_index)
    union_end = max(pred.last_character_index, gold.last_character_index)
    union = union_end - union_start

    if union <= 0:
        return 0.0
    return float(intersection) / float(union)


def recall_at_k(
    predicted: List[MinimalSource],
    gold: List[MinimalSource],
    threshold: float = 0.05,
) -> float:
    """Compute Recall@k where a hit requires IoU >= threshold.

    Args:
        predicted: List of retrieved MinimalSource objects.
        gold: List of ground-truth MinimalSource objects.
        threshold: Minimum IoU threshold to consider a hit (default 0.05).

    Returns:
        Recall float value in range [0.0, 1.0].
    """
    if not gold:
        return 1.0

    found = 0
    for g in gold:
        for p in predicted:
            if compute_iou(p, g) >= threshold:
                found += 1
                break
    return float(found) / float(len(gold))


def evaluate_results(
    student_search_results_path: str,
    dataset_path: str,
    threshold: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate retrieval results against an answered dataset.

    Args:
        student_search_results_path: Path to student's search_results.json.
        dataset_path: Path to answered dataset JSON.
        threshold: IoU hit threshold (default 0.05).

    Returns:
        Dictionary containing overall metrics and per-question breakdown.
    """
    results_data = load_json(student_search_results_path, StudentSearchResults)
    dataset_data = load_json(dataset_path, RagDataset)

    gold_map: Dict[str, List[MinimalSource]] = {}
    for q in dataset_data.rag_questions:
        if isinstance(q, AnsweredQuestion):
            gold_map[q.question_id] = q.sources

    recalls: List[float] = []
    hits = 0
    total = 0

    print("\n" + "=" * 60)
    print(f"EVALUATION REPORT: k={results_data.k}, threshold={threshold}")
    print("=" * 60)

    for item in results_data.search_results:
        qid = item.question_id
        if qid not in gold_map:
            continue

        gold_sources = gold_map[qid]
        score = recall_at_k(item.retrieved_sources, gold_sources, threshold=threshold)
        recalls.append(score)
        total += 1
        if score > 0.0:
            hits += 1

    mean_recall = (sum(recalls) / len(recalls)) if recalls else 0.0

    hit_pct = (hits / total * 100) if total else 0.0
    print(f"Questions with Hit:        {hits}/{total} ({hit_pct:.1f}%)")
    print(f"Mean Recall@{results_data.k}:          {mean_recall * 100:.2f}%")

    print("=" * 60 + "\n")

    return {
        "k": results_data.k,
        "threshold": threshold,
        "total_questions": total,
        "hits": hits,
        "mean_recall": mean_recall,
    }
