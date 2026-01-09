from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd

from cornac.data import Dataset
from cornac.models import PMF


@dataclass
class MFArtifacts:
    model: PMF
    train_set: Dataset
    user_to_idx: Dict[int, int]
    item_to_idx: Dict[int, int]

def train_pmf(
    train_df: pd.DataFrame,
    user_to_idx: Dict[int, int],
    item_to_idx: Dict[int, int],
    seed: int = 42,
    k: int = 64,
    max_iter: int = 50,
    learning_rate: float = 0.01,
    lambda_reg: float = 0.01,
) -> MFArtifacts:
    """Train a PMF model (Cornac) on explicit ratings."""
    uir = []
    for r in train_df.itertuples(index=False):
        uid = int(r.userId)
        mid = int(r.movieId)
        rating = float(r.rating)
        if uid in user_to_idx and mid in item_to_idx:
            uir.append((user_to_idx[uid], item_to_idx[mid], rating))

    train_set = Dataset.from_uir(uir)

    model = PMF(
        k=k,
        max_iter=max_iter,
        learning_rate=learning_rate,
        lambda_reg=lambda_reg,
        seed=seed,
        verbose=True,
    )
    model.fit(train_set)

    return MFArtifacts(model=model, train_set=train_set, user_to_idx=user_to_idx, item_to_idx=item_to_idx)


def get_user_rated_items(df: pd.DataFrame, user_id: int) -> Set[int]:
    return set(df.loc[df["userId"] == user_id, "movieId"].astype(int).values)


def recommend_mf_only(
    user_id: int,
    mf: MFArtifacts,
    train_df: pd.DataFrame,
    n: int = 10,
) -> List[Tuple[int, float]]:
    """Return top-n recommendations from MF, filtering already-rated items."""
    if user_id not in mf.user_to_idx:
        return []
    uidx = mf.user_to_idx[user_id]
    scores = mf.model.score(uidx)  # scores for ALL items in train_set order
    rated = get_user_rated_items(train_df, user_id)

    # Map item indices back to movieIds
    idx_to_item = {i: mid for mid, i in mf.item_to_idx.items()}
    recs = []
    for item_idx, s in enumerate(scores):
        mid = idx_to_item.get(item_idx)
        if mid is None or mid in rated:
            continue
        recs.append((mid, float(s)))
    recs.sort(key=lambda x: x[1], reverse=True)
    return recs[:n]


def mf_score_dict_for_user(
    user_id: int,
    mf: MFArtifacts,
    train_df: pd.DataFrame,
) -> Dict[int, float]:
    """Scores for all candidate items (not already rated) as {movieId: score}."""
    if user_id not in mf.user_to_idx:
        return {}
    uidx = mf.user_to_idx[user_id]
    scores = mf.model.score(uidx)
    rated = get_user_rated_items(train_df, user_id)
    idx_to_item = {i: mid for mid, i in mf.item_to_idx.items()}
    out: Dict[int, float] = {}
    for item_idx, s in enumerate(scores):
        mid = idx_to_item.get(item_idx)
        if mid is None or mid in rated:
            continue
        out[mid] = float(s)
    return out
