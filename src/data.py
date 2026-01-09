from __future__ import annotations

import zipfile
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


ML_ZIP_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ML_FOLDER = "ml-latest-small"

def download_movielens(data_dir: Path, force: bool = False) -> Path:
    """Download and extract MovieLens 'ml-latest-small' in data_dir.
    Returns the extracted folder path.
    """
    ml_dir = data_dir / ML_FOLDER
    if ml_dir.exists() and not force:
        return ml_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ml-latest-small.zip"

    print(f"📥 Download: {ML_ZIP_URL}")
    urllib.request.urlretrieve(ML_ZIP_URL, zip_path)

    print("📂 Extract...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_dir)

    zip_path.unlink(missing_ok=True)
    print(f"✅ Ready: {ml_dir}")
    return ml_dir


def load_raw(ml_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings_df = pd.read_csv(ml_dir / "ratings.csv")
    movies_df = pd.read_csv(ml_dir / "movies.csv")
    tags_df = pd.read_csv(ml_dir / "tags.csv")
    return ratings_df, movies_df, tags_df


def build_movie_content(movies_df: pd.DataFrame, tags_df: pd.DataFrame, top_tags: int = 5) -> Dict[int, str]:
    """Build a text field per movie: title + genres + top tags."""
    # Top tags per movie (most frequent)
    movie_tags = (
        tags_df.groupby(["movieId", "tag"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["movieId", "cnt"], ascending=[True, False])
    )

    tags_str = (
        movie_tags.groupby("movieId")
        .head(top_tags)
        .groupby("movieId")["tag"]
        .apply(lambda s: " ".join([str(t) for t in s]))
        .to_dict()
    )

    movie_content: Dict[int, str] = {}
    for r in movies_df.itertuples(index=False):
        mid = int(r.movieId)
        title = str(r.title) if hasattr(r, "title") else ""
        genres = str(r.genres) if hasattr(r, "genres") else ""
        tags = tags_str.get(mid, "")
        content = f"{title} {genres} {tags}".strip()
        movie_content[mid] = content if content else "movie"
    return movie_content


def user_wise_split(
    ratings_df: pd.DataFrame,
    seed: int = 42,
    min_ratings: int = 5,
    test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/test per-user.
    Users with >= min_ratings get an 80/20 split; others stay in train.
    """
    train_parts, test_parts = [], []
    for user_id, group in ratings_df.groupby("userId"):
        if len(group) >= min_ratings:
            user_train, user_test = train_test_split(group, test_size=test_size, random_state=seed)
            train_parts.append(user_train)
            test_parts.append(user_test)
        else:
            train_parts.append(group)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if len(test_parts) else ratings_df.iloc[0:0].copy()
    return train_df, test_df


def build_mappings(train_df: pd.DataFrame):
    users = train_df["userId"].unique()
    items = train_df["movieId"].unique()
    user_to_idx = {int(u): i for i, u in enumerate(users)}
    item_to_idx = {int(m): i for i, m in enumerate(items)}
    idx_to_user = {i: int(u) for u, i in user_to_idx.items()}
    idx_to_item = {i: int(m) for m, i in item_to_idx.items()}
    return user_to_idx, item_to_idx, idx_to_user, idx_to_item
