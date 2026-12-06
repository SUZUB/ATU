"""Sliding windows (FR-07): for each requested date, the `length` rows ending at that date.

windows(values, idx, length) with values (dates, assets, features) returns (len(idx), assets,
length, features); rows before the first date and NaN values are filled with 0 (the
standardised mean), so a window never reads a row after its own date.
"""

import numpy as np
import numpy.typing as npt


def windows(values: npt.NDArray[np.float32], idx: npt.NDArray[np.int64], length: int) -> npt.NDArray[np.float32]:
    """Windows ending at each date index in `idx` (see module docstring)."""
    offsets = np.arange(-length + 1, 1)
    rows = idx[:, None] + offsets[None, :]  # (n, length)
    valid = rows >= 0
    out = values[np.clip(rows, 0, None)]  # (n, length, assets, features)
    out = np.where(valid[:, :, None, None], out, 0.0)
    out = np.nan_to_num(out, nan=0.0).astype(np.float32)
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3))
