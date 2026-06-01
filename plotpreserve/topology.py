"""Persistent-homology utilities used by the error-checking module."""

from __future__ import annotations

import numpy as np
from ripser import ripser

from .models import PersistentDiagram

try:
    import persim

    PERSIM_AVAILABLE = True
except ImportError:
    persim = None
    PERSIM_AVAILABLE = False


class TopologyAnalyzer:
    """Compute Vietoris-Rips persistence diagrams and bottleneck distances."""

    MAX_DIAGRAM_POINTS = 200

    def __init__(self, max_dimension: int = 1) -> None:
        self.max_dimension = max_dimension

    @staticmethod
    def _finite(dgm: np.ndarray) -> np.ndarray:
        if dgm.size == 0:
            return np.array([], dtype=np.float64).reshape(0, 2)
        return dgm[dgm[:, 1] < np.inf]

    @staticmethod
    def _trim(dgm: np.ndarray) -> np.ndarray:
        if len(dgm) <= TopologyAnalyzer.MAX_DIAGRAM_POINTS:
            return dgm
        persistence = dgm[:, 1] - dgm[:, 0]
        idx = np.argpartition(persistence, -TopologyAnalyzer.MAX_DIAGRAM_POINTS)[
            -TopologyAnalyzer.MAX_DIAGRAM_POINTS :
        ]
        return dgm[idx]

    def compute_persistent_diagram(self, data: np.ndarray) -> PersistentDiagram:
        result = ripser(np.asarray(data, dtype=np.float64), maxdim=self.max_dimension)
        h0 = result["dgms"][0] if len(result["dgms"]) > 0 else np.empty((0, 2))
        h1 = result["dgms"][1] if len(result["dgms"]) > 1 else np.empty((0, 2))
        return PersistentDiagram(h0=h0, h1=h1)

    def calculate_bottleneck_distance(
        self,
        diagram1: PersistentDiagram,
        diagram2: PersistentDiagram,
        dimension: int,
    ) -> float:
        dgm1 = diagram1.h0 if dimension == 0 else diagram1.h1
        dgm2 = diagram2.h0 if dimension == 0 else diagram2.h1
        dgm1 = self._trim(self._finite(dgm1))
        dgm2 = self._trim(self._finite(dgm2))
        if len(dgm1) == 0 and len(dgm2) == 0:
            return 0.0
        if PERSIM_AVAILABLE:
            return float(persim.bottleneck(dgm1, dgm2))
        return self._bottleneck_fallback(dgm1, dgm2)

    @staticmethod
    def _bottleneck_fallback(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
        """Small fallback used only if persim is unavailable."""
        if len(dgm1) == 0 or len(dgm2) == 0:
            return 1.0
        p1 = np.sort(dgm1[:, 1] - dgm1[:, 0])
        p2 = np.sort(dgm2[:, 1] - dgm2[:, 0])
        min_len = min(len(p1), len(p2))
        if min_len == 0:
            return 1.0
        distance = float(np.max(np.abs(p1[-min_len:] - p2[-min_len:])))
        if len(p1) != len(p2):
            distance += abs(len(p1) - len(p2)) / max(len(p1), len(p2))
        return distance

