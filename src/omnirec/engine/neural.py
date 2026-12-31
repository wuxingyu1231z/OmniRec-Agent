"""Optional local BGE query tower and joint query/title reranker. No network or API calls."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from omnirec.engine.encoder import BGE_QUERY_INSTRUCTION


def local_bge(cache: Path) -> Path:
    paths = list(cache.glob("models--BAAI--bge-small-en-v1.5/snapshots/*/model.safetensors"))
    if len(paths) != 1:
        raise ValueError("Expected one local bge-small-en-v1.5 snapshot. Pass --backbone explicitly.")
    return paths[0].parent


class SearchEncoder(nn.Module):
    """Query mode returns a unit CLS vector. Cross mode scores a jointly encoded pair."""

    def __init__(self, backbone: Path, cross: bool, train_layers: int = 4):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(backbone), local_files_only=True)
        self.bert = AutoModel.from_pretrained(str(backbone), local_files_only=True,
                                              use_safetensors=True, add_pooling_layer=False)
        self.bert.requires_grad_(False)
        if not 1 <= train_layers <= len(self.bert.encoder.layer):
            raise ValueError("Invalid number of trainable transformer blocks")
        self.bert.encoder.layer[-train_layers:].requires_grad_(True)
        self.head = nn.Linear(self.bert.config.hidden_size, 1) if cross else None
        self.train_layers = train_layers
        self.revision = backbone.name

    @property
    def device(self):
        return next(self.parameters()).device

    def tokenize(self, queries, titles=None):
        if (titles is None) != (self.head is None):
            raise ValueError("Cross-encoder inputs must include titles, query inputs must omit them")
        texts = queries if titles is not None else [BGE_QUERY_INSTRUCTION + q for q in queries]
        return dict(self.tokenizer(texts, text_pair=titles, padding=True, truncation=True,
                                   max_length=96 if titles is not None else 64,
                                   pad_to_multiple_of=8, return_tensors="pt"))

    def forward(self, tokens):
        amp = (torch.autocast("cuda", dtype=torch.bfloat16)
               if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext())
        with amp:
            cls = self.bert(**tokens).last_hidden_state[:, 0].float()
        if self.head is None:
            return F.normalize(cls, dim=-1)
        return self.head(cls).squeeze(-1)

    @torch.inference_mode()
    def predict(self, queries, titles=None, batch_size=128):
        self.eval()
        batches = []
        for i in range(0, len(queries), batch_size):
            end = i + batch_size
            tokens = self.tokenize(queries[i:end], None if titles is None else titles[i:end])
            batches.append(self({k: v.to(self.device) for k, v in tokens.items()}).cpu().numpy())
        return np.concatenate(batches)

    def save_delta(self, path: Path):
        trainable = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        torch.save(dict(weights=trainable, revision=self.revision, layers=self.train_layers,
                        cross=self.head is not None), path)

    @classmethod
    def from_delta(cls, backbone: Path, path: Path, device: str):
        delta = torch.load(path, map_location="cpu", weights_only=True)
        if backbone.name != delta["revision"]:
            raise ValueError("BGE snapshot revision mismatch")
        model = cls(backbone, delta["cross"], delta["layers"])
        expected = {k for k, v in model.named_parameters() if v.requires_grad}
        if set(delta["weights"]) != expected:
            raise ValueError("Incomplete or incompatible checkpoint")
        model.load_state_dict(delta["weights"], strict=False)
        return model.to(device).eval()
