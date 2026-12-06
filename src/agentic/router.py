"""Agentic routing: YOLO handles confident detections; uncertain ones are routed to DINOv2-small.

DINOv2 (frozen, facebook/dinov2-small, an allowed foundation model) describes each routed
detection by its patch features averaged inside the predicted mask. The description is compared
(cosine, k nearest neighbours) with a bank of annotated training objects of every class. The
router then keeps the detection with the class voted by its neighbours, or rejects it when its
best similarity is below a threshold chosen on the validation split only.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.dataset import CLASS_NAMES, ROOT, gt_masks, is_original, load_split

MODEL_ID = "facebook/dinov2-small"
BANK = ROOT / "data" / "derived" / "router" / "bank_dinov2_small.pt"
SIZE = 448                        # 448 / 14 = 32 x 32 patches
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Dino:
    def __init__(self, device: str = "cuda"):
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.model.to(device).eval()

    @torch.no_grad()
    def patches(self, image: Image.Image) -> torch.Tensor:
        x = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None]).to(self.device, self.model.dtype)
        tokens = self.model(pixel_values=x).last_hidden_state[0, 1:]     # (1024, 384), CLS dropped
        g = SIZE // 14
        return tokens.float().reshape(g, g, -1)                         # (32, 32, 384)

    @staticmethod
    def pool(patches: torch.Tensor, masks: np.ndarray) -> torch.Tensor:
        """masks (n, H, W) bool -> (n, 384) L2-normalised mean features inside each mask."""
        g = patches.shape[0]
        m = torch.from_numpy(masks.astype(np.float32))[:, None]
        w = torch.nn.functional.adaptive_avg_pool2d(m, g)[:, 0].to(patches.device)   # (n, 32, 32)
        w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-6)
        f = torch.einsum("nij,ijc->nc", w, patches)
        return torch.nn.functional.normalize(f, dim=1)


def build_bank(dino: Dino, per_class: int = 150, seed: int = 0) -> dict:
    """Annotated objects from training ORIGINAL images only (no validation or test)."""
    if BANK.exists():
        return torch.load(BANK)
    rng = random.Random(seed)
    images = [p for p in load_split("train") if is_original(p)]
    rng.shuffle(images)
    feats = {c: [] for c in range(len(CLASS_NAMES))}
    for p in images:
        if all(len(v) >= per_class for v in feats.values()):
            break
        with Image.open(p) as im:
            im = im.convert("RGB")
        masks, cls = gt_masks(p, im.height, im.width)
        need = [k for k, c in enumerate(cls) if len(feats[int(c)]) < per_class and masks[k].any()]
        if not need:
            continue
        f = Dino.pool(dino.patches(im), masks[need]).cpu()
        for k, row in zip(need, f):
            feats[int(cls[k])].append(row)
    bank = {"feats": torch.cat([torch.stack(v) for v in feats.values() if v]),
            "labels": torch.tensor([c for c, v in feats.items() for _ in v]),
            "per_class": {CLASS_NAMES[c]: len(v) for c, v in feats.items()}}
    BANK.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, BANK)
    return bank


class Router:
    def __init__(self, dino: Dino, bank: dict, low: float = 0.25, high: float = 0.5, k: int = 10):
        self.dino, self.low, self.high, self.k = dino, low, high, k
        self.feats = bank["feats"].to(dino.device)
        self.labels = bank["labels"].to(dino.device)

    def describe(self, image: Image.Image, masks: np.ndarray) -> list[dict]:
        """For each mask: best similarity, voted class, vote share."""
        if not len(masks):
            return []
        f = Dino.pool(self.dino.patches(image), masks)
        sims = f @ self.feats.T
        top, idx = sims.topk(min(self.k, sims.shape[1]), dim=1)
        out = []
        for s, i in zip(top, idx):
            votes = torch.zeros(len(CLASS_NAMES), device=s.device).index_add_(0, self.labels[i], s.clamp_min(0))
            c = int(votes.argmax())
            out.append({"best_sim": float(s[0]), "class": c, "vote_share": float(votes[c] / votes.sum().clamp_min(1e-6))})
        return out

    def in_band(self, score: float) -> bool:
        return self.low <= score < self.high
