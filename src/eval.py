from __future__ import annotations

from typing import Callable, Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .metrics import recall_at_k, ndcg_at_k


def evaluate_recommender(
    test_df: pd.DataFrame,
    recommender_fn: Callable[..., List[Tuple[int, float]]],
    k: int = 10,
    min_rel_rating: float = 4.0,
    max_users: Optional[int] = None,
    **kwargs: Any
) -> Dict[str, Any]:
    """Evaluate a recommender function on a per-user basis.
    recommender_fn(user_id, n=k, **kwargs) -> [(movieId, score), ...]
    """
    users = [int(u) for u in test_df["userId"].unique()]
    if max_users is not None:
        users = users[:max_users]

    recalls, ndcgs = [], []
    skipped_no_gt, skipped_no_recs = 0, 0

    for uid in tqdm(users, desc="Eval users"):
        gt = set(
            test_df.loc[(test_df["userId"] == uid) & (test_df["rating"] >= min_rel_rating), "movieId"]
            .astype(int)
            .values
        )
        if not gt:
            skipped_no_gt += 1
            continue

        recs = recommender_fn(uid, n=k, **kwargs)
        if not recs:
            skipped_no_recs += 1
            continue
        rec_ids = [int(mid) for mid, _ in recs]

        recalls.append(recall_at_k(rec_ids, gt, k=k))
        ndcgs.append(ndcg_at_k(rec_ids, gt, k=k))

    return {
        "k": int(k),
        "min_rel_rating": float(min_rel_rating),
        "n_users_eval": int(len(recalls)),
        "skipped_no_gt": int(skipped_no_gt),
        "skipped_no_recs": int(skipped_no_recs),
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "ndcg": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }
