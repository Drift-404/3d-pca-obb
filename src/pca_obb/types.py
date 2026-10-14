"""Shared data types for the PCA-OBB project.

This module defines the data structures used to communicate results
between the PCA computation, OBB construction, and collision-detection
modules.  Keeping them in a single place avoids circular imports and
gives every team member a clear interface contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PCAResult:
    """Result of a PCA decomposition on a set of 3-D vertices.

    Attributes
    ----------
    center : NDArray[np.floating]
        Mean position of the input vertices, shape ``(3,)``.
        This is the centroid of the point cloud and serves as the
        centre of the oriented bounding box.

    axes : NDArray[np.floating]
        Orthonormal principal axes stored **column-wise** in a
        ``(3, 3)`` matrix.  ``axes[:, 0]`` is the direction of
        greatest variance (first principal component), ``axes[:, 1]``
        is the second, and ``axes[:, 2]`` is the third.

        The columns are guaranteed to form a right-handed orthonormal
        basis.

    eigenvalues : NDArray[np.floating]
        The three eigenvalues of the sample covariance matrix, sorted
        in **descending** order.  ``eigenvalues[k]`` corresponds to
        ``axes[:, k]``.

    Notes
    -----
    * Eigenvector *signs* are inherently arbitrary — for any eigenvector
      **v**, its negation **−v** is equally valid.  The implementation
      enforces a right-handed basis, but the individual column directions
      should not be relied upon beyond that guarantee.

    * When two or more eigenvalues are equal (e.g. a sphere or a
      cylinder), the corresponding principal directions span a subspace
      rather than a unique line.  The returned axes are *a* valid
      orthonormal basis for that subspace, but not *the* unique one.
    """

    center: NDArray[np.floating]
    axes: NDArray[np.floating]
    eigenvalues: NDArray[np.floating]

