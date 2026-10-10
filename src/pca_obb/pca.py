"""Principal Component Analysis for 3-D point clouds.

This module implements PCA from scratch using NumPy.  It is the
mathematical core of the OBB computation and has **no dependency on
Blender** so that it can be tested and reused in any Python environment.

Mathematical background
-----------------------
Given *N* vertices with coordinates stored row-wise in an (N, 3) matrix
**V**, PCA proceeds as follows:

1. Compute the centroid  μ = (1/N) Σ vᵢ.
2. Centre the data        X = V − μ.
3. Compute the sample covariance matrix  C = Xᵀ X / (N − 1).
4. Find the eigendecomposition of C.  Because C is real and symmetric,
   all eigenvalues are real and the eigenvectors are orthogonal.
5. Sort the eigenvalues λ₁ ≥ λ₂ ≥ λ₃ and reorder the eigenvectors
   to match.
6. Ensure the resulting basis is right-handed.

The eigenvectors give the principal directions; the eigenvalues quantify
the spread (variance) along each direction.

Sign ambiguity
--------------
Eigenvectors are determined only up to sign: if **e** is an eigenvector,
so is **−e**.  We enforce a right-handed coordinate system
(det(axes) > 0), but do *not* impose any further sign convention.

Repeated eigenvalues
--------------------
When two or more eigenvalues coincide (e.g. for a sphere or cylinder),
the corresponding eigenvectors span a subspace rather than a unique
direction.  The returned basis is *a* valid orthonormal basis for that
subspace; a different run or a small perturbation of the data may yield
a rotated basis within the same subspace.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pca_obb.types import PCAResult

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_pca(vertices: NDArray[np.floating]) -> PCAResult:
    """Compute Principal Component Analysis on a (N, 3) point cloud.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Row-wise vertex positions.  Must contain at least 2 vertices
        so that the sample covariance matrix is well-defined.

    Returns
    -------
    PCAResult
        A frozen dataclass with fields ``center``, ``axes``, and
        ``eigenvalues``.  See :class:`pca_obb.types.PCAResult` for
        full documentation.

    Raises
    ------
    TypeError
        If *vertices* cannot be interpreted as a floating-point array.
    ValueError
        If the array has wrong shape, fewer than 2 vertices, or
        contains non-finite values (NaN / Inf).

    Notes
    -----
    The covariance matrix is computed with Bessel's correction
    (division by N − 1) to yield an unbiased estimate of the
    population covariance.  ``np.linalg.eigh`` is used because
    the covariance matrix is guaranteed to be real symmetric,
    giving real eigenvalues and an orthogonal eigenvector matrix.
    """
    # ---- 1. Input validation ------------------------------------------------
    vertices = _validated_vertices(vertices)
    n = vertices.shape[0]

    # ---- 2. Centroid (mean vertex position) ---------------------------------
    #  μ = (1/N) Σ vᵢ
    center: NDArray[np.floating] = np.mean(vertices, axis=0)  # shape (3,)

    # ---- 3. Centre the data -------------------------------------------------
    #  X = V − μ   (each row shifted so that the cloud is centred at the origin)
    centered: NDArray[np.floating] = vertices - center  # shape (N, 3)

    # ---- 4. Sample covariance matrix ----------------------------------------
    #  C = Xᵀ X / (N − 1)
    #  The (i, j) entry is the sample covariance between coordinate axes i and j.
    cov: NDArray[np.floating] = centered.T @ centered / (n - 1)  # shape (3, 3)

    # ---- 5. Eigendecomposition ----------------------------------------------
    #  Because C is real symmetric, np.linalg.eigh is appropriate and
    #  guarantees real eigenvalues and orthonormal eigenvectors.
    #  eigh returns eigenvalues in *ascending* order.
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    #  eigenvalues  : shape (3,)      — ascending
    #  eigenvectors : shape (3, 3)    — columns are the eigenvectors

    # ---- 6. Sort eigenvalues descending -------------------------------------
    #  We want λ₁ ≥ λ₂ ≥ λ₃ so that the first column of *axes* is the
    #  direction of maximum variance.
    descending_order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[descending_order]
    axes = eigenvectors[:, descending_order]  # reorder columns

    # ---- 7. Guarantee a right-handed basis ----------------------------------
    #  A right-handed (proper-rotation) matrix has determinant +1.
    #  If the determinant is −1 we flip the third axis to fix it.
    if np.linalg.det(axes) < 0.0:
        axes[:, 2] = -axes[:, 2]

    return PCAResult(
        center=center,
        axes=axes,
        eigenvalues=eigenvalues,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validated_vertices(vertices: object) -> NDArray[np.floating]:
    """Convert *vertices* to a validated float64 (N, 3) array.

    Raises
    ------
    TypeError
        If *vertices* is not convertible to a numeric NumPy array.
    ValueError
        If the array is not 2-D with 3 columns, has fewer than 2 rows,
        or contains non-finite values.
    """
    # -- Convert to ndarray ---------------------------------------------------
    try:
        arr = np.asarray(vertices, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise TypeError(
            f"vertices must be array-like of numbers, got {type(vertices).__name__}"
        ) from exc

    # -- Shape checks ---------------------------------------------------------
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"vertices must have shape (N, 3), got {arr.shape}"
        )
    if arr.shape[0] < 2:
        raise ValueError(
            f"Need at least 2 vertices for PCA, got {arr.shape[0]}"
        )

    # -- Finite check ---------------------------------------------------------
    if not np.all(np.isfinite(arr)):
        raise ValueError("vertices must contain only finite values (no NaN or Inf)")

    return arr

