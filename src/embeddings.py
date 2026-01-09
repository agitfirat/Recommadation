from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel


@dataclass
class EmbeddingArtifacts:
    model_name: str
    dim: int
    embeddings: Dict[int, np.ndarray]  # movieId -> normalized vector


def _mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def compute_text_embeddings(
    movie_content: Dict[int, str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str | None = None,
) -> EmbeddingArtifacts:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    movie_ids = list(movie_content.keys())
    texts = [movie_content[mid] for mid in movie_ids]

    emb_dict: Dict[int, np.ndarray] = {}
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding items"):
        batch_texts = texts[start:start+batch_size]
        batch_ids = movie_ids[start:start+batch_size]
        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc)
        pooled = _mean_pooling(out.last_hidden_state, enc["attention_mask"])
        pooled = F.normalize(pooled, p=2, dim=1)
        embs = pooled.detach().cpu().numpy().astype(np.float32)
        for mid, e in zip(batch_ids, embs):
            emb_dict[int(mid)] = e

    dim = int(next(iter(emb_dict.values())).shape[0]) if emb_dict else 0
    return EmbeddingArtifacts(model_name=model_name, dim=dim, embeddings=emb_dict)


def save_embeddings(art: EmbeddingArtifacts, path: Path) -> None:
    payload = {"model_name": art.model_name, "dim": art.dim, "embeddings": art.embeddings}
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_embeddings(path: Path) -> EmbeddingArtifacts:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return EmbeddingArtifacts(
        model_name=payload["model_name"],
        dim=int(payload["dim"]),
        embeddings=payload["embeddings"],
    )
