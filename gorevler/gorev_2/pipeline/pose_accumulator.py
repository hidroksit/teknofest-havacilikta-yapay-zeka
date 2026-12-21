"""Karelerin birleştirilmesi: göreli (R_rel, t_metrik) -> global yörünge.

Konvansiyon: X_k = R_rel X_{k-1} + t_metrik  (frame k-1 koord -> frame k koord)
Dünya->kamera pozu zincirlenir:
    R_k = R_rel @ R_{k-1}
    t_k = R_rel @ t_{k-1} + t_metrik
Drone konumu (kamera merkezi):  p_k = -R_k^T @ t_k
Frame 0: R_0=I, t_0=0  =>  p_0 = 0  (şartname: ilk kare origin).

Re-anchor: sağlık tekrar 1'e dönerse konumu referansa eşitle, drift'i sıfırla.
"""
import numpy as np


class PoseAccumulator:
    def __init__(self):
        self.R = np.eye(3)
        self.t = np.zeros(3)

    def integrate(self, R_rel: np.ndarray, t_metric: np.ndarray):
        self.t = R_rel @ self.t + t_metric
        self.R = R_rel @ self.R

    def position(self) -> np.ndarray:
        """Dünya (ilk-kare) çerçevesinde kamera merkezi -> drone konumu."""
        return -self.R.T @ self.t

    def reanchor(self, world_position: np.ndarray):
        """Bilinen dünya konumuna (GT) sabitle; biriken drift sıfırlanır.

        Yönelimi (R) korur, sadece konumu eşitler: t = -R @ p_world.
        """
        self.t = -self.R @ world_position
