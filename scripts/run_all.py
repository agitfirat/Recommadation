#!/usr/bin/env python
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.paths import ProjectPaths
from src.data import download_movielens, load_raw, build_movie_content, user_wise_split, build_mappings
from src.mf import train_pmf, recommend_mf_only
from src.embeddings import compute_text_embeddings, save_embeddings
from src.hybrid import recommend_hybrid_v2, build_genre_matrix, recommend_hybrid_v3
from src.eval import evaluate_recommender


SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

ALPHAS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
GAMMAS = [0.00, 0.05, 0.10, 0.15, 0.20]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = ProjectPaths.from_repo_root(root)

    # 1) Data
    ml_dir = download_movielens(paths.data_dir)
    ratings_df, movies_df, tags_df = load_raw(ml_dir)
    movie_content = build_movie_content(movies_df, tags_df, top_tags=5)

    # 2) Split + mappings
    train_df, test_df = user_wise_split(ratings_df, seed=SEED, min_ratings=5, test_size=0.2)
    user_to_idx, item_to_idx, idx_to_user, idx_to_item = build_mappings(train_df)

    print(f"train_df={train_df.shape} | test_df={test_df.shape} | users={len(user_to_idx)} | items={len(item_to_idx)}")

    # 3) Train MF baseline
    print("\n🧠 Training MF (Cornac PMF)...")
    mf = train_pmf(train_df, user_to_idx=user_to_idx, item_to_idx=item_to_idx, seed=SEED)
    mf_path = paths.models_dir / "pmf_cornac.pkl"
    with open(mf_path, "wb") as f:
        pickle.dump(mf, f)
    print(f"✅ Saved: {mf_path}")

    # 4) Compute embeddings
    print("\n🧠 Computing text embeddings (MiniLM)...")
    emb = compute_text_embeddings(movie_content, model_name=MODEL_NAME, batch_size=64)
    emb_path = paths.models_dir / "minilm_emb.pkl"
    save_embeddings(emb, emb_path)
    print(f"✅ Saved: {emb_path}")

    # 5) Evaluate MF
    print("\n📏 Evaluate MF-only...")
    mf_metrics = evaluate_recommender(
        test_df,
        recommender_fn=lambda uid, n=10: recommend_mf_only(uid, mf, train_df, n=n),
        k=10,
        min_rel_rating=4.0
    )
    print("MF metrics:", mf_metrics)

    # 6) Hybrid v2 grid search (alpha)
    print("\n🔎 Grid search alpha (Hybrid v2)...")
    alpha_rows = []
    for a in ALPHAS:
        m = evaluate_recommender(
            test_df,
            recommender_fn=lambda uid, n=10, a=a: recommend_hybrid_v2(uid, train_df, mf, emb.embeddings, n=n, alpha=a),
            k=10,
            min_rel_rating=4.0
        )
        alpha_rows.append({"alpha": float(a), "recall@10": m["recall"], "ndcg@10": m["ndcg"]})
        print(f"alpha={a:.2f} -> recall={m['recall']:.4f} ndcg={m['ndcg']:.4f}")

    alpha_df = pd.DataFrame(alpha_rows).sort_values("ndcg@10", ascending=False)
    best_alpha = float(alpha_df.iloc[0]["alpha"])
    print("\n🏁 Best alpha:", best_alpha)
    hyb_v2_metrics = evaluate_recommender(
        test_df,
        recommender_fn=lambda uid, n=10: recommend_hybrid_v2(uid, train_df, mf, emb.embeddings, n=n, alpha=best_alpha),
        k=10,
        min_rel_rating=4.0
    )

    # 7) Hybrid v3 grid search (gamma) using best alpha
    print("\n🧩 Build genre matrix + grid search gamma (Hybrid v3)...")
    item_ids = sorted(list(emb.embeddings.keys()))
    genre_mat, genre_vocab = build_genre_matrix(movies_df, item_ids=item_ids)

    gamma_rows = []
    for g in GAMMAS:
        m = evaluate_recommender(
            test_df,
            recommender_fn=lambda uid, n=10, g=g: recommend_hybrid_v3(
                uid, train_df, mf, emb.embeddings,
                item_ids=item_ids, genre_mat=genre_mat,
                n=n, alpha=best_alpha, gamma=g
            ),
            k=10,
            min_rel_rating=4.0
        )
        gamma_rows.append({"alpha": float(best_alpha), "gamma": float(g), "recall@10": m["recall"], "ndcg@10": m["ndcg"]})
        print(f"gamma={g:.2f} -> recall={m['recall']:.4f} ndcg={m['ndcg']:.4f}")

    gamma_df = pd.DataFrame(gamma_rows).sort_values("ndcg@10", ascending=False)
    best_gamma = float(gamma_df.iloc[0]["gamma"])
    print("\n🏁 Best gamma:", best_gamma)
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

    # 8) Save results
    results = {
        "mf": mf_metrics,
        "hybrid_v2": {"alpha": best_alpha, **hyb_v2_metrics},
        "hybrid_v3": {"alpha": best_alpha, "gamma": best_gamma, **hyb_v3_metrics},
    }
    (paths.results_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (paths.results_dir / "alpha_grid.json").write_text(alpha_df.to_json(orient="records", indent=2), encoding="utf-8")
    (paths.results_dir / "gamma_grid.json").write_text(gamma_df.to_json(orient="records", indent=2), encoding="utf-8")

    # 9) Plot
    methods = ["MF", f"Hybrid v2 (α={best_alpha})", f"Hybrid v3 (α={best_alpha}, γ={best_gamma})"]
    recalls = [results["mf"]["recall"], results["hybrid_v2"]["recall"], results["hybrid_v3"]["recall"]]
    ndcgs = [results["mf"]["ndcg"], results["hybrid_v2"]["ndcg"], results["hybrid_v3"]["ndcg"]]

    x = np.arange(len(methods))
    width = 0.35

    plt.figure(figsize=(10, 4))
    plt.bar(x - width/2, recalls, width, label="Recall@10")
    plt.bar(x + width/2, ndcgs, width, label="NDCG@10")
    plt.xticks(x, methods, rotation=12, ha="right")
    plt.title("Comparison — MF vs Hybrid v2 vs Hybrid v3")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths.results_dir / "comparison_bar.png", dpi=200)
    plt.close()

    print("\n✅ Done.")
    print("Results saved in:", paths.results_dir)
    print("Files:", sorted([p.name for p in paths.results_dir.glob('*')]))


if __name__ == "__main__":
    main()
