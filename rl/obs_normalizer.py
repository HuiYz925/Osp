"""Running observation normaliser (ML-Agents style).

The OSP state vector mixes quantities with wildly different magnitudes —
metre positions (0–30), headings (0–2π), 8-way distances (0–100) and
sub-space areas (0–900).  Feeding those raw into the LSTM makes the
network's job much harder; Unity ML-Agents normalises vector observations
automatically, so the exact-reproduction port needs the same treatment.

Statistics are updated with Welford's online algorithm while training and
are stored inside the checkpoint so evaluation uses identical scaling.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


class RunningObsNormalizer:
    """Per-dimension running mean/std normaliser."""

    def __init__(self, dim: int, eps: float = 1e-8, clip: float = 5.0):
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)   # sum of squared deviations
        self.count = 1e-4                                 # avoid div-by-zero at start

    # ------------------------------------------------------------------
    def update(self, x: np.ndarray) -> None:
        """Accumulate one raw observation of shape (dim,)."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {x.shape[0]}")
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def var(self) -> np.ndarray:
        return self.m2 / max(self.count, 1.0)

    # ------------------------------------------------------------------
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Scale observations to roughly unit variance and clip outliers."""
        x = np.asarray(x, dtype=np.float64)
        z = (x - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(z, -self.clip, self.clip)

    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"mean": self.mean.copy(), "m2": self.m2.copy(),
                "count": np.array(self.count, dtype=np.float64)}

    def load_state_dict(self, state: Dict) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.m2 = np.asarray(state["m2"], dtype=np.float64).copy()
        self.count = float(state["count"])
