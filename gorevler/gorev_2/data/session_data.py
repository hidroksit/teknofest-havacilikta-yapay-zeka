"""Pipeline boyunca taşınan veri yapıları.

Tek bir sözleşme: sunucudan gelen her şey FramePacket, gönderdiğimiz her şey
PositionEstimate. Algoritma bu tiplerle konuşur; verinin diskten mi sunucudan
mı geldiğini bilmez.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class FramePacket:
    """Sunucudan (veya diskten) gelen tek bir kare ve yan bilgileri."""
    index: int                       # 0-tabanlı sıra numarası (oturum içi)
    frame_id: str                    # benzersiz isim/url; sonuç gönderirken kullanılır
    image: np.ndarray                # BGR ya da tek kanal (modalite PreProcessor'da belirlenir)
    health_status: int               # 1 = referans sağlıklı, 0 = kestirim zorunlu
    ref_translation: Optional[np.ndarray]  # health=1 ise (x,y,z) referans; değilse None


@dataclass
class PositionEstimate:
    """Sunucuya geri gönderilen kestirim. NaN = değerlendirme dışı (warm-up)."""
    frame_id: str
    translation: np.ndarray          # shape (3,), [x, y, z] metre; np.nan olabilir

    @classmethod
    def nan(cls, frame_id: str) -> "PositionEstimate":
        return cls(frame_id=frame_id, translation=np.full(3, np.nan))
