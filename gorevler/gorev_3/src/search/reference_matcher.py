"""
reference_matcher.py — FAISS tabanlı referans nesne arama (eşleştirme) katmanı
=============================================================================
DINOv2 embedding'leri ile referans nesneleri görüntü karelerinde aramak için
kosinüs benzerliği (L2-normalize edilmiş iç çarpım) üzerinden en-yakın-komşu
araması yapar. Brute-force ``torch.matmul`` yerine FAISS ``IndexFlatIP``
kullanır:

  * Çok sayıda referans nesneye ölçeklenir (Görev 3: oturum başında birden
    fazla referans nesne paylaşılır).
  * Her sorgu için yalnızca en yüksek skoru değil, en iyi eşleşen referansın
    ETİKETİNİ de döndürür (hangi nesne eşleşti).
  * İnternetsiz (offline) çalışır — yarışma kısıtına uygundur.
  * Eşik (threshold) ile "referans nesne karede yok" senaryosu doğal olarak
    çözülür.

FAISS kurulu değilse otomatik olarak NumPy/torch matmul'a geri düşer
(fallback), böylece sistem her koşulda çalışmaya devam eder.

Kullanım
--------
>>> matcher = ReferenceMatcher(dim=384)
>>> matcher.add_reference(ref_embeddings_araba, name="araba")   # (K, 384)
>>> matcher.add_reference(ref_embeddings_kisi,  name="kisi")
>>> matcher.build()
>>> max_scores, best_labels = matcher.search_max(patch_tokens)   # (N,), (N,)

Mevcut ``torch.matmul(q, ref_matrix.t())`` + ``torch.max(...)`` kalıbının
bire bir yerine geçer: girdi torch tensor ise ``max_scores`` da aynı cihazda
torch tensor olarak döner.
"""

from __future__ import annotations

import numpy as np

try:  # FAISS opsiyoneldir; yoksa fallback devreye girer
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None  # type: ignore
    _HAS_FAISS = False

try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


def _to_numpy_f32(x) -> np.ndarray:
    """torch.Tensor / list / ndarray -> bitişik (contiguous) float32 ndarray (N, D)."""
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.ascontiguousarray(np.asarray(x), dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    return x


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


class ReferenceMatcher:
    """Referans embedding bankası üzerinde kosinüs en-yakın-komşu araması.

    Parameters
    ----------
    dim : int
        Embedding boyutu (DINOv2 ViT-S/14 için 384).
    use_faiss : bool
        FAISS kullanılsın mı (kuruluysa). False ise NumPy matmul fallback.
    normalize : bool
        Eklenen ve sorgulanan vektörler L2-normalize edilsin mi. Kosinüs
        benzerliği için True olmalı (varsayılan).
    """

    def __init__(self, dim: int, use_faiss: bool = True, normalize: bool = True):
        self.dim = int(dim)
        self.normalize = bool(normalize)
        self.use_faiss = bool(use_faiss) and _HAS_FAISS
        self.label_names: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._index = None
        self._bank: np.ndarray | None = None
        self._bank_labels: np.ndarray | None = None
        self._built = False

    # ------------------------------------------------------------------
    # Banka oluşturma
    # ------------------------------------------------------------------
    def add_reference(self, embeddings, name: str | None = None) -> int:
        """Tek bir referans nesnenin (varyasyonlarıyla birlikte) embedding'lerini
        ekler. Tüm vektörler aynı etiketi (label_id) paylaşır.

        Returns
        -------
        int : atanan label_id
        """
        emb = _to_numpy_f32(embeddings)
        if emb.shape[1] != self.dim:
            raise ValueError(
                f"Embedding boyutu uyumsuz: beklenen {self.dim}, gelen {emb.shape[1]}"
            )
        if self.normalize:
            emb = _l2_normalize(emb)
        label_id = len(self.label_names)
        self.label_names.append(name if name is not None else f"ref_{label_id}")
        self._vectors.append(emb)
        self._labels.append(np.full(emb.shape[0], label_id, dtype=np.int64))
        self._built = False
        return label_id

    def build(self) -> "ReferenceMatcher":
        """Eklenen tüm referansları tek bir aranabilir indekste birleştirir."""
        if not self._vectors:
            raise RuntimeError("Önce add_reference(...) ile referans ekleyin.")
        self._bank = np.concatenate(self._vectors, axis=0).astype(np.float32)
        self._bank_labels = np.concatenate(self._labels, axis=0)
        if self.use_faiss:
            self._index = faiss.IndexFlatIP(self.dim)  # iç çarpım = normalize'de kosinüs
            self._index.add(self._bank)
        self._built = True
        return self

    @classmethod
    def from_embeddings(cls, embeddings, name: str = "ref", **kwargs) -> "ReferenceMatcher":
        """Tek bir referans matrisinden (ör. mevcut ``ref_matrix``) hızlıca
        matcher kurar. Geriye dönük uyumluluk için."""
        emb = _to_numpy_f32(embeddings)
        matcher = cls(dim=emb.shape[1], **kwargs)
        matcher.add_reference(emb, name=name)
        return matcher.build()

    # ------------------------------------------------------------------
    # Arama
    # ------------------------------------------------------------------
    def _search_np(self, queries, k: int = 1):
        q = _to_numpy_f32(queries)
        if self.normalize:
            q = _l2_normalize(q)
        k = min(k, self._bank.shape[0])
        if self.use_faiss:
            scores, idx = self._index.search(q, k)
        else:
            sims = q @ self._bank.T  # (N, M)
            idx = np.argsort(-sims, axis=1)[:, :k]
            scores = np.take_along_axis(sims, idx, axis=1)
        labels = self._bank_labels[idx]
        return scores.astype(np.float32), labels.astype(np.int64)

    def search(self, queries, k: int = 1):
        """En iyi k eşleşmeyi döndürür.

        Returns
        -------
        scores : (N, k) float32  — kosinüs benzerlikleri (azalan)
        labels : (N, k) int64    — eşleşen referansların label_id'leri
        """
        if not self._built:
            self.build()
        return self._search_np(queries, k=k)

    def search_max(self, queries):
        """Her sorgu için en yüksek kosinüs skorunu ve en iyi referans
        etiketini döndürür. ``torch.max(torch.matmul(q, ref.t()), dim=1)``
        kalıbının bire bir yerine geçer.

        Girdi torch.Tensor ise ``max_scores`` aynı cihazda torch.Tensor olur
        (mevcut downstream ``.view().cpu().numpy()`` / ``.item()`` çağrıları
        değişmeden çalışsın diye). Etiketler her zaman NumPy int64 dizisidir.

        Returns
        -------
        max_scores : (N,)  torch.Tensor (girdi torch ise) ya da np.ndarray
        best_labels: (N,)  np.ndarray[int64]
        """
        if not self._built:
            self.build()
        is_torch = _HAS_TORCH and isinstance(queries, torch.Tensor)
        device = queries.device if is_torch else None
        scores, labels = self._search_np(queries, k=1)
        max_scores = scores[:, 0]
        best_labels = labels[:, 0]
        if is_torch:
            max_scores = torch.from_numpy(np.ascontiguousarray(max_scores)).to(device)
        return max_scores, best_labels

    def label_name(self, label_id: int) -> str:
        return self.label_names[int(label_id)]

    # ------------------------------------------------------------------
    @property
    def num_references(self) -> int:
        return len(self.label_names)

    @property
    def num_vectors(self) -> int:
        return 0 if self._bank is None else int(self._bank.shape[0])

    @property
    def backend(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def __repr__(self) -> str:
        return (
            f"ReferenceMatcher(dim={self.dim}, refs={self.num_references}, "
            f"vectors={self.num_vectors}, backend={self.backend})"
        )
