"""Text-line recognition with manga-ocr-base-CPT-flex instead of kha-white/manga-ocr-base.

CPT-flex is manga-ocr-base after continued pre-training (github.com/muscgab/manga-ocr-CPT): the same network (ViT-B/16
encoder, 2-layer BERT decoder), with its own 6,817-character vocabulary, input that keeps the crop's aspect ratio (at most
196 patches of 16 px) and greedy decoding. Detection, line crops and everything around them stay mokuro's.

The pipeline hands one tensor per batch from the worker processes to the model process, so each crop is packed into one
row: the 196 x 768 patch values followed by the patch grid's height and width. The valid-patch mask follows from the grid.
"""
from __future__ import annotations

import re

import jaconv
import numpy as np
import torch

from mokuro.stamp import MODEL, REVISION

MODEL_FILES = ["model.safetensors", "config.json", "nar_vocabulary_6817.json"]

BUDGET, FEAT = 196, 768
ROW = BUDGET * FEAT + 2


def model_dir(name_or_path: str | None = None):
    """A local directory holding the model files, or the pinned Hugging Face snapshot (downloaded if missing)."""
    from pathlib import Path

    if name_or_path and (Path(name_or_path).expanduser() / "model.safetensors").exists():
        return Path(name_or_path).expanduser()
    from huggingface_hub import snapshot_download

    repo = name_or_path or MODEL
    return Path(snapshot_download(repo, revision=REVISION if repo == MODEL else None, allow_patterns=MODEL_FILES))


def preprocess(crops, fit: str = "aspect"):
    """PIL crops -> float32 tensor (N, ROW), or None without crops."""
    from PIL import Image
    from manga_ocr_cpt.preprocess import preprocess as cpt_preprocess

    if not crops:
        return None
    out = np.empty((len(crops), ROW), np.float32)
    for i, crop in enumerate(crops):
        if isinstance(crop, np.ndarray):
            crop = Image.fromarray(crop)
        P, _V, gh, gw = cpt_preprocess(crop, fit)
        out[i, :-2] = P.reshape(-1)
        out[i, -2:] = (gh, gw)
    return torch.from_numpy(out)


def post_process(text: str) -> str:
    """manga-ocr's own clean-up, so the text looks like the rest of a mokuro library."""
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda x: (x.end() - x.start()) * ".", text)
    return jaconv.h2z(text, ascii=True, digit=True)


class Recognizer:
    def __init__(self, name_or_path: str | None = None, device: str = "cpu", half_decoder: bool = False):
        import json

        from manga_ocr_cpt.model import MangaOcrNet

        path = model_dir(name_or_path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.fit = cfg["input"]["fit"]
        self.chars = json.loads((path / "nar_vocabulary_6817.json").read_text(encoding="utf-8"))["characters"]
        self.device = torch.device(device)
        self.net = MangaOcrNet.load(path, self.device, half_decoder=half_decoder)

    def _text(self, ids) -> str:
        ids = list(ids)
        ids = ids[: ids.index(3)] if 3 in ids else ids
        return "".join(self.chars[t - 5] for t in ids if t >= 5)

    @torch.inference_mode()
    def __call__(self, rows: torch.Tensor) -> list[str]:
        """Packed rows from :func:`preprocess` -> one text per crop."""
        rows = rows.to(self.device, non_blocking=True)
        n = rows.shape[0]
        P = rows[:, :-2].reshape(n, BUDGET, FEAT)
        grids = [(int(h), int(w)) for h, w in rows[:, -2:].cpu().tolist()]
        V = torch.zeros(n, BUDGET, dtype=torch.bool, device=self.device)
        for i, (gh, gw) in enumerate(grids):
            V[i, : gh * gw] = True
        pe = torch.stack([self.net.pe(gh, gw) for gh, gw in grids])
        ids = self.net.greedy(P, V, pe).tolist()
        return [post_process(self._text(r)) for r in ids]
