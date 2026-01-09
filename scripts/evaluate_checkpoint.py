#!/usr/bin/env python
from __future__ import annotations

import pickle
from pathlib import Path

from src.paths import ProjectPaths
from src.data import download_movielens, load_raw, build_movie_content, user_wise_split, build_mappings
from src.mf import recommend_mf_only
from src.embeddings import load_embeddings
from src.hybrid import recommend_hybrid_v2, build_genre_matrix, recommend_hybrid_v3
from src.eval import evaluate_recommender


SEED = 42

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = ProjectPaths.from_repo_root(root)

    mf_path = paths.models_dir / "pmf_cornac.pkl"
    emb_path = paths.models_dir / "minilm_emb.pkl"

    if not mf_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            "Checkpoint manquant. Lance d'abord: python scripts/run_all.py (ça créera models/pmf_cornac.pkl et models/minilm_emb.pkl)."
        )

    with open(mf_path, "rb") as f:
        mf = pickle.load(f)
    emb = load_embeddings(emb_path)

    # Rebuild the same data split (same SEED) to evaluate
    ml_dir = download_movielens(paths.data_dir)
    ratings_df, movies_df, tags_df = load_raw(ml_dir)
    train_df, test_df = user_wise_split(ratings_df, seed=SEED, min_ratings=5, test_size=0.2)

    # NOTE: mappings must match training. Here we rebuild them from train_df (same split).
    user_to_idx, item_to_idx, idx_to_user, idx_to_item = build_mappings(train_df)

    # Evaluate
    mf_metrics = evaluate_recommender(
        test_df,
        recommender_fn=lambda uid, n=10: recommend_mf_only(uid, mf, train_df, n=n),
        k=10,
        min_rel_rating=4.0
    )

    # You can adjust these to match your best values
    best_alpha = 0.90
    best_gamma = 0.10

    hyb_v2_metrics = evaluate_recommender(
        test_df,
        recommender_fn=lambda uid, n=10: recommend_hybrid_v2(uid, train_df, mf, emb.embeddings, n=n, alpha=best_alpha),
        k=10,
        min_rel_rating=4.0
    )

    item_ids = sorted(list(emb.embeddings.keys()))
    genre_mat, _ = build_genre_matrix(movies_df, item_ids=item_ids)

    hyb_v3_metrics = evaluate_recommender(
        test_df,
        recommender_fn=lambda uid, n=10: recommend_hybrid_v3(
            uid, train_df, mf, emb.embeddings,
            item_ids=item_ids, genre_mat=genre_mat,
            n=n, alpha=best_alpha, gamma=best_gamma
        ),
        k=10,
        min_rel_rating=4.0
    )

    print("MF:", mf_metrics)
    print(f"Hybrid v2 (alpha={best_alpha}):", hyb_v2_metrics)
    print(f"Hybrid v3 (alpha={best_alpha}, gamma={best_gamma}):", hyb_v3_metrics)


if __name__ == "__main__":
    main()
