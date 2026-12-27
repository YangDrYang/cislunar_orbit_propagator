"""Read the normalized, triangular coefficient tables shipped with the model."""

import numpy as np


def normalizedharmonics(filepath, degree):
    """Return fully normalized cosine and sine coefficients through degree."""
    size = degree + 1
    rows, cols = np.tril_indices(size)
    data = np.loadtxt(filepath, max_rows=len(rows), ndmin=2)
    if (data.shape != (len(rows), 4)
            or not np.array_equal(data[:, :2], np.column_stack((rows, cols)))
            or not np.isfinite(data).all()):
        raise ValueError(f"Invalid or incomplete coefficients through degree {degree}: {filepath}")
    Cnm = np.zeros((size, size))
    Snm = np.zeros_like(Cnm)
    Cnm[rows, cols] = data[:, 2]
    Snm[rows, cols] = data[:, 3]
    return Cnm, Snm
