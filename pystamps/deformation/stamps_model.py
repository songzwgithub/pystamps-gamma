from __future__ import annotations
import math
import numpy as np
MATLAB_DATENUM_2000_01_01 = 730486.0
TWO_PI = 2.0 * math.pi

def _official_time_design(day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    years = (np.asarray(day, dtype=np.float64) - MATLAB_DATENUM_2000_01_01) / 365.25
    A = np.column_stack(
        (
            years * years,
            years,
            np.sin(TWO_PI * years),
            np.cos(TWO_PI * years) - 1.0,
            np.ones_like(years),
        )
    )
    return years, A


def _ols_projector(A: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(np.asarray(A, dtype=np.float64))
