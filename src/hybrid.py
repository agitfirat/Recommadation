from __future__ import annotations

from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd

from .metrics import normalize_scores
from .mf import MFArtifacts, mf_score_dict_for_user, get_user_rated_items


def _user_profile_from_likes(
    user_id: int,
    train_df: pd.DataFrame,
    embeddings: Dict[int, np.ndarray],
    min_like_rating: float = 4.0,
) -> np.ndarray | None:
    liked = train_df.loc[(train_df["userId"] == user_id) & (train_df["rating"] >= min_like_rating), "movieId"].astype(int).values
    liked_embs = [embeddings[mid] for mid in liked if mid in embeddings]
    if not liked_embs:
        return None
    prof = np.mean(np.vstack(liked_embs), axis=0)
    # normalize
    norm = np.linalg.norm(prof)
    if norm < 1e-12:
        return None
    return (prof / norm).astype(np.float32)


def recommend_hybrid_v2(
    user_id: int,
    train_df: pd.DataFrame,
    mf: MFArtifacts,
    embeddings: Dict[int, np.ndarray],
    n: int = 10,
    alpha: float = 0.90,
    min_like_rating: float = 4.0,
) -> List[Tuple[int, float]]:
    """Hybrid v2: MF scores + content scores (user profile = mean embeddings of liked items).
    Scores are min-max normalized before mixing.
    """
    if user_id not in mf.user_to_idx:
        return []

    profile = _user_profile_from_likes(user_id, train_df, embeddings, min_like_rating=min_like_rating)
    if profile is None:
        # fallback: MF only
        from .mf import recommend_mf_only
        return recommend_mf_only(user_id, mf, train_df, n=n)

    rated = get_user_rated_items(train_df, user_id)
    candidates = [mid for mid in embeddings.keys() if mid not in rated]

    # content scores
    cand_matrix = np.vstack([embeddings[mid] for mid in candidates])
    content_scores = cand_matrix @ profile
    content_dict = {mid: float(s) for mid, s in zip(candidates, content_scores)}

    # mf scores
    mf_dict = mf_score_dict_for_user(user_id, mf, train_df)

    # normalize and mix
    mf_norm = normalize_scores(mf_dict)
    cont_norm = normalize_scores(content_dict)

    final = [(mid, alpha * mf_norm.get(mid, 0.0) + (1 - alpha) * cont_norm.get(mid, 0.0)) for mid in cont_norm.keys()]
    final.sort(key=lambda x: x[1], reverse=True)
    return final[:n]


# ---------- Hybrid v3: add genres similarity ----------

def _parse_genres(genres_str: str) -> List[str]:
    if not isinstance(genres_str, str):
        return []
    if genres_str == "(no genres listed)":
        return []
    return [g.strip() for g in genres_str.split("|") if g.strip()]


def build_genre_matrix(movies_df: pd.DataFrame, item_ids: List[int]) -> Tuple[np.ndarray, List[str]]:
    """One-hot genre matrix aligned with item_ids."""
    vocab = set()
    genres_map: Dict[int, List[str]] = {}
    for r in movies_df.itertuples(index=False):
        mid = int(r.movieId)
        if mid not in set(item_ids):
            continue
        gs = _parse_genres(str(r.genres))
        genres_map[mid] = gs
        vocab.update(gs)
    vocab = sorted(vocab)
    g2i = {g:i for i,g in enumerate(vocab)}

    mat = np.zeros((len(item_ids), len(vocab)), dtype=np.float32)
    mid2row = {mid:i for i,mid in enumerate(item_ids)}
    for mid, gs in genres_map.items():
        row = mid2row[mid]
        for g in gs:
            mat[row, g2i[g]] = 1.0
    # L2 normalize rows (avoid division by 0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    mat = mat / norms
    return mat, vocab


def _user_genre_profile(
    user_id: int,
    train_df: pd.DataFrame,
    item_ids: List[int],
    genre_mat: np.ndarray,
    min_like_rating: float = 4.0,
) -> np.ndarray | None:
    liked = train_df.loc[(train_df["userId"] == user_id) & (train_df["rating"] >= min_like_rating), "movieId"].astype(int).values
    liked = [int(mid) for mid in liked if int(mid) in set(item_ids)]
    if not liked:
        return None
    mid2row = {mid:i for i,mid in enumerate(item_ids)}
    rows = [genre_mat[mid2row[mid]] for mid in liked]
    prof = np.mean(np.vstack(rows), axis=0)
    norm = np.linalg.norm(prof)
    if norm < 1e-12:
        return None
    return (prof / norm).astype(np.float32)


def recommend_hybrid_v3(
    user_id: int,
    train_df: pd.DataFrame,
    mf: MFArtifacts,
    embeddings: Dict[int, np.ndarray],
    item_ids: List[int],
    genre_mat: np.ndarray,
    n: int = 10,
    alpha: float = 0.90,
    gamma: float = 0.10,
    min_like_rating: float = 4.0,
) -> List[Tuple[int, float]]:
    """Hybrid v3: mix MF + content + genre similarity.
    final = alpha*MF + (1-alpha)*((1-gamma)*content + gamma*genre)
    (all components min-max normalized)
    """
    if user_id not in mf.user_to_idx:
        return []

    rated = get_user_rated_items(train_df, user_id)
    candidates = [mid for mid in embeddings.keys() if mid not in rated]
    if not candidates:
        return []

    # MF
    mf_dict = mf_score_dict_for_user(user_id, mf, train_df)
    mf_norm = normalize_scores(mf_dict)

    # Content
    prof = _user_profile_from_likes(user_id, train_df, embeddings, min_like_rating=min_like_rating)
    if prof is None:
        # fallback: MF only
        from .mf import recommend_mf_only
        return recommend_mf_only(user_id, mf, train_df, n=n)

    cand_matrix = np.vstack([embeddings[mid] for mid in candidates])
    cont_scores = cand_matrix @ prof
    cont_dict = {mid: float(s) for mid, s in zip(candidates, cont_scores)}
    cont_norm = normalize_scores(cont_dict)

    # Genre
    gprof = _user_genre_profile(user_id, train_df, item_ids=item_ids, genre_mat=genre_mat, min_like_rating=min_like_rating)
    if gprof is None:
        genre_norm = {mid: 0.0 for mid in candidates}
    else:
        mid2row = {mid:i for i,mid in enumerate(item_ids)}
        rows = np.vstack([genre_mat[mid2row[mid]] for mid in candidates if mid in mid2row])
        g_scores = rows @ gprof
        # candidates list and rows align only if all candidates in item_ids (for ml-latest-small they should)
        g_dict = {mid: float(s) for mid, s in zip(candidates, g_scores)}
        genre_norm = normalize_scores(g_dict)

    final = []
    for mid in candidates:
        mix_content = (1 - gamma) * cont_norm.get(mid, 0.0) + gamma * genre_norm.get(mid, 0.0)
        score = alpha * mf_norm.get(mid, 0.0) + (1 - alpha) * mix_content
        final.append((mid, float(score)))
    final.sort(key=lambda x: x[1], reverse=True)
    return final[:n]
