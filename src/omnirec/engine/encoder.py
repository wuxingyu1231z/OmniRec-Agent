"""Dense Text Encoders: Pretrained BGE Bi-Encoder (GPU/CPU) and Compact SVD Fallback."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class CompactTextEncoder:
    """Zero-network 64-dim dense encoder (TF-IDF + TruncatedSVD + L2 norm) for CI and fast smoke tests."""

    encoder_type = "svd"

    def __init__(self, embedding_dim: int = 64, max_features: int = 12000) -> None:
        self.embedding_dim = embedding_dim
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
        )
        self.svd: TruncatedSVD | None = None
        self._actual_dim = embedding_dim

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(texts)
        n_features = tfidf.shape[1]
        n_samples = tfidf.shape[0]
        comp = min(self.embedding_dim, max(2, min(n_features - 1, n_samples - 1)))
        self._actual_dim = comp
        self.svd = TruncatedSVD(n_components=comp, random_state=42)
        reduced = self.svd.fit_transform(tfidf).astype(np.float32)
        if comp < self.embedding_dim:
            pad = np.zeros((reduced.shape[0], self.embedding_dim - comp), dtype=np.float32)
            reduced = np.hstack([reduced, pad])
        return normalize(reduced, norm="l2", axis=1).astype(np.float32)

    def encode_passages(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        return self.encode(texts)

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        return self.encode(queries)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("CompactTextEncoder has not been fitted.")
        tfidf = self.vectorizer.transform(texts)
        reduced = self.svd.transform(tfidf).astype(np.float32)
        if self._actual_dim < self.embedding_dim:
            pad = np.zeros((reduced.shape[0], self.embedding_dim - self._actual_dim), dtype=np.float32)
            reduced = np.hstack([reduced, pad])
        return normalize(reduced, norm="l2", axis=1).astype(np.float32)


class BGETextEncoder:
    """Pretrained BAAI/bge-small-en-v1.5 (384-dim) semantic bi-encoder with CUDA fp16 support."""

    encoder_type = "bge"

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        cache_folder: str | Path | None = None,
        use_fp16: bool = True,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_folder = str(cache_folder) if cache_folder else None
        try:
            self.model = SentenceTransformer(
                model_name,
                device=self.device,
                cache_folder=self.cache_folder,
                local_files_only=True,
            )
        except Exception:
            self.model = SentenceTransformer(
                model_name,
                device=self.device,
                cache_folder=self.cache_folder,
                local_files_only=False,
            )
        if use_fp16 and self.device.startswith("cuda"):
            self.model.half()
        self.embedding_dim: int = int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, texts: list[str], batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        prefixed = [f"{BGE_QUERY_INSTRUCTION}{q}" for q in queries]
        vecs = self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Default online encode() targets search queries with the official BGE instruction prefix."""
        return self.encode_queries(texts)


def save_encoder(encoder: CompactTextEncoder | BGETextEncoder, idx_dir: Path) -> None:
    meta: dict[str, Any] = {
        "encoder_type": encoder.encoder_type,
        "embedding_dim": int(encoder.embedding_dim),
    }
    if isinstance(encoder, BGETextEncoder):
        meta["model_name"] = encoder.model_name
        if encoder.cache_folder:
            meta["cache_folder"] = encoder.cache_folder
    else:
        with (idx_dir / "text_encoder.pkl").open("wb") as f:
            pickle.dump(encoder, f)
    (idx_dir / "encoder_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_encoder(idx_dir: Path) -> CompactTextEncoder | BGETextEncoder:
    meta_path = idx_dir / "encoder_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("encoder_type") == "bge":
            return BGETextEncoder(
                model_name=str(meta.get("model_name", "BAAI/bge-small-en-v1.5")),
                cache_folder=meta.get("cache_folder"),
            )
    with (idx_dir / "text_encoder.pkl").open("rb") as f:
        return pickle.load(f)
