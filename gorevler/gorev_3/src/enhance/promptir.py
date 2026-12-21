"""
promptir.py — Yerel PromptIR (Seviye 3 derin all-in-one restorasyon) yukleyici.
==============================================================================
PromptIR reposu proje icinde (varsayilan: <proje>/PromptIR).
demo.py mantigini ic-surecte calistirir: PromptIRModel(net=PromptIR(decoder=True)),
checkpoint yukle, giriti 8'in katina padle, (opsiyonel) tiling ile isle.

restore(img_rgb) -> iyilestirilmis RGB uint8 dizi.  Model bir kez yuklenir (cache).
Gereksinim: pip install lightning einops   (torch zaten kurulu)
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CACHE = None  # (model, device, key)
_DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "PromptIR")


def _pad(x, m=8):
    h, w = x.shape[2], x.shape[3]
    H = ((h + m) // m) * m
    W = ((w + m) // m) * m
    ph = H - h if h % m != 0 else 0
    pw = W - w if w % m != 0 else 0
    return F.pad(x, (0, pw, 0, ph), "reflect"), h, w


def _tile_eval(model, x, tile=720, overlap=32):
    b, c, h, w = x.shape
    tile = min(tile, h, w)
    tile = tile - (tile % 8)
    tile = max(tile, 8)
    stride = max(tile - overlap, 1)
    hs = list(range(0, max(h - tile, 0), stride)) + [max(h - tile, 0)]
    ws = list(range(0, max(w - tile, 0), stride)) + [max(w - tile, 0)]
    E = torch.zeros(b, c, h, w).type_as(x)
    Wt = torch.zeros_like(E)
    for hi in hs:
        for wi in ws:
            p = x[..., hi:hi + tile, wi:wi + tile]
            o = model(p)
            E[..., hi:hi + tile, wi:wi + tile].add_(o)
            Wt[..., hi:hi + tile, wi:wi + tile].add_(torch.ones_like(o))
    return torch.clamp(E.div_(Wt), 0, 1)


def load_promptir(promptir_dir=None, ckpt="model.ckpt", device=None):
    global _CACHE
    d = os.path.abspath(promptir_dir) if promptir_dir else _DEFAULT_DIR
    ckpt_path = ckpt if os.path.isabs(ckpt) else os.path.join(d, "ckpt", ckpt)
    key = (d, ckpt_path)
    if _CACHE is not None and _CACHE[2] == key:
        return _CACHE[0], _CACHE[1]
    if d not in sys.path:
        sys.path.insert(0, d)
    from net.model import PromptIR
    import lightning.pytorch as pl

    class PromptIRModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = PromptIR(decoder=True)
            self.loss_fn = nn.L1Loss()

        def forward(self, x):
            return self.net(x)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = PromptIRModel.load_from_checkpoint(ckpt_path, map_location=device).to(device).eval()
    _CACHE = (model, device, key)
    return model, device


@torch.no_grad()
def restore(img_rgb, promptir_dir=None, ckpt="model.ckpt", tile=False, tile_size=720):
    model, device = load_promptir(promptir_dir, ckpt)
    arr = np.asarray(img_rgb).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    t, h, w = _pad(t, 8)
    out = _tile_eval(model, t, tile_size) if tile else model(t)
    out = out[..., :h, :w]
    out = torch.clamp(out, 0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return (out * 255.0).astype(np.uint8)
