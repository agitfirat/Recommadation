from __future__ import annotations

import numpy as np
from typing import Iterable, Set, List, Dict

def recall_at_k(recommended_ids: List[int], ground_truth_set: Set[int], k: int = 10) -> float:
    if not ground_truth_set:
        return 0.0
    rec_k = recommended_ids[:k]
    hits = sum(1 for mid in rec_k if mid in ground_truth_set)
    return hits / float(len(ground_truth_set))

def ndcg_at_k(recommended_ids: List[int], ground_truth_set: Set[int], k: int = 10) -> float:
    rec_k = recommended_ids[:k]
    relevance = [1 if mid in ground_truth_set else 0 for mid in rec_k]
    dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevance))
    ideal = sorted(relevance, reverse=True)
    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0

def normalize_scores(score_dict: Dict[int, float]) -> Dict[int, float]:
    """Min-max normalize dict values into [0,1]."""
    if not score_dict:
        return {}
    vals = np.array(list(score_dict.values()), dtype=float)
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-12:
        return {k: 0.0 for k in score_dict}
    return {k: (float(v) - vmin) / (vmax - vmin) for k, v in score_dict.items()}
