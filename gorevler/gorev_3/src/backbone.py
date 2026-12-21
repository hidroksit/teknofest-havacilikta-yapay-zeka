"""
backbone.py — DINOv2 (torch.hub) / DINOv3 (HuggingFace) ortak sarmalayıcı.
=========================================================================
  - DINOv2 : torch.hub facebookresearch/dinov2  (patch 14)  — varsayilan, calisir
  - DINOv3 : HuggingFace transformers AutoModel (patch 16)   — gated; erisim + login gerekir

Ad HuggingFace repo id ise ("facebook/dinov3-..." ya da icinde "dinov3") -> HF yolu.
Aksi halde DINOv2 torch.hub yolu.

  bb = DinoBackbone("dinov2_vits14")
  bb = DinoBackbone("facebook/dinov3-vitl16-pretrain-sat493m")
  emb = bb(x)                 # (B, dim) global embedding
  pt  = bb.patch_tokens(x)    # (B, N, dim) yama tokenlari
  bb.patch_size, bb.dim
"""
import torch

_DIM_V2 = {
    "dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024,
    "dinov2_vits14_reg": 384, "dinov2_vitb14_reg": 768, "dinov2_vitl14_reg": 1024,
}


class DinoBackbone(torch.nn.Module):
    def __init__(self, name="dinov2_vits14"):
        super().__init__()
        self.name = name
        if ("dinov3" in name) or name.startswith("facebook/") or ("/" in name):
            # ---- DINOv3 (HuggingFace transformers) ----
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(name)
            self.patch_size = getattr(self.model.config, "patch_size", 16)
            self.dim = self.model.config.hidden_size
            self.kind = "hf"
        else:
            # ---- DINOv2 (torch.hub) ----
            self.model = torch.hub.load("facebookresearch/dinov2", name, pretrained=True)
            self.patch_size = 14
            self.dim = _DIM_V2.get(name, 384)
            self.kind = "dinov2"
        self.model.eval()

    def forward(self, x):
        """Global embedding (B, dim)."""
        if self.kind == "hf":
            out = self.model(pixel_values=x)
            return out.last_hidden_state[:, 0]          # CLS token
        out = self.model.forward_features(x)
        if isinstance(out, dict) and "x_norm_clstoken" in out:
            return out["x_norm_clstoken"]
        return self.model(x)

    def patch_tokens(self, x):
        """(B, N, dim) yama tokenlari."""
        if self.kind == "hf":
            hs = self.model(pixel_values=x).last_hidden_state   # (B, 1+reg+N, D)
            nph = x.shape[-2] // self.patch_size
            npw = x.shape[-1] // self.patch_size
            n = nph * npw
            return hs[:, hs.shape[1] - n:, :]                   # son N token = yamalar
        out = self.model.forward_features(x)
        if isinstance(out, dict) and "x_norm_patchtokens" in out:
            return out["x_norm_patchtokens"]
        return self.model.get_intermediate_layers(x, n=1, reshape=False)[0]
