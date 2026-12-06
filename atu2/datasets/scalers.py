"""Per-feature standardisation fitted on training rows only (FR-07, ADR 0014).

mean and std per feature over every finite value of the fitting dates (all assets pooled);
transform = (x - mean) / std clipped to [-clip, clip]; NaN stays NaN. A constant feature
(std 0) maps to 0.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class Standardiser:
    """Fitted means and standard deviations (one per feature) and the clip."""

    mean: npt.NDArray[np.float64]
    std: npt.NDArray[np.float64]
    clip: float

    @classmethod
    def fit(cls, values: npt.NDArray[np.float64], clip: float) -> "Standardiser":
        """Fits on values (..., features) of the fitting rows only."""
        flat = values.reshape(-1, values.shape[-1])
        mean = np.nanmean(flat, axis=0)
        std = np.nanstd(flat, axis=0)
        return cls(np.nan_to_num(mean), np.where(np.isfinite(std) & (std > 0), std, np.inf), clip)

    def transform(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Standardised and clipped values; NaN kept."""
        out: npt.NDArray[np.float64] = np.clip((values - self.mean) / self.std, -self.clip, self.clip)
        return out
