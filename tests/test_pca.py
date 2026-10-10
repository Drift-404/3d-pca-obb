"""Comprehensive tests for the PCA module.

Every test in this file exercises the pure mathematical PCA pipeline and
runs in a standard Python + NumPy environment — **no Blender required**.

Blender-specific integration tests (mesh extraction, evaluated modifiers,
etc.) are collected separately in ``test_blender_smoke.py`` and are
automatically skipped when ``bpy`` is not available.

Test categories
---------------
1. Centroid calculation
2. Covariance matrix
3. Descending eigenvalue order
4. Orthonormality of eigenvectors
5. Eigenvalue / eigenvector consistency  (A·v = λ·v)
6. Known rectangular cuboid
7. Rotated rectangular cuboid
8. Translated point cloud
9. Invalid input / non-finite values
10. Degenerate / repeated-eigenvalue cases
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pca_obb.pca import compute_pca
from pca_obb.types import PCAResult


# ---------------------------------------------------------------------------
# Helper fixtures & utilities
# ---------------------------------------------------------------------------

def _cuboid_vertices(
    lx: float = 4.0, ly: float = 2.0, lz: float = 1.0,
) -> np.ndarray:
    """Return the 8 corners of an axis-aligned cuboid centred at the origin.

    Half-extents: lx/2 along x, ly/2 along y, lz/2 along z.
    """
    hx, hy, hz = lx / 2, ly / 2, lz / 2
    return np.array([
        [-hx, -hy, -hz],
        [-hx, -hy,  hz],
        [-hx,  hy, -hz],
        [-hx,  hy,  hz],
        [ hx, -hy, -hz],
        [ hx, -hy,  hz],
        [ hx,  hy, -hz],
        [ hx,  hy,  hz],
    ], dtype=np.float64)


def _rotation_matrix_z(angle_deg: float) -> np.ndarray:
    """Return a 3×3 rotation matrix about the Z-axis."""
    θ = np.radians(angle_deg)
    c, s = np.cos(θ), np.sin(θ)
    return np.array([
        [ c, -s, 0.0],
        [ s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _rotation_matrix_y(angle_deg: float) -> np.ndarray:
    """Return a 3×3 rotation matrix about the Y-axis."""
    θ = np.radians(angle_deg)
    c, s = np.cos(θ), np.sin(θ)
    return np.array([
        [ c,  0.0, s],
        [0.0, 1.0, 0.0],
        [-s,  0.0, c],
    ])


# ---------------------------------------------------------------------------
# 1. Correct centroid calculation
# ---------------------------------------------------------------------------

class TestCentroid:
    """Verify that PCAResult.center equals the arithmetic mean."""

    def test_origin_centred_cuboid(self):
        verts = _cuboid_vertices()
        result = compute_pca(verts)
        assert_allclose(result.center, [0.0, 0.0, 0.0], atol=1e-14)

    def test_translated_cloud(self):
        offset = np.array([10.0, -5.0, 3.0])
        verts = _cuboid_vertices() + offset
        result = compute_pca(verts)
        assert_allclose(result.center, offset, atol=1e-12)

    def test_single_axis_spread(self):
        """Points spread only along X; centroid should be on X axis."""
        verts = np.array([[0, 0, 0], [4, 0, 0], [8, 0, 0]], dtype=float)
        result = compute_pca(verts)
        assert_allclose(result.center, [4.0, 0.0, 0.0], atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Correct covariance matrix
# ---------------------------------------------------------------------------

class TestCovarianceMatrix:
    """Verify the sample covariance matrix indirectly.

    We check that eigenvalues * (N-1) equal the sum of squared deviations
    along the corresponding principal directions.
    """

    def test_cuboid_variances(self):
        """For an axis-aligned cuboid the sample variances along each
        axis should equal Σ(x_i − x̄)² / (N-1)."""
        lx, ly, lz = 4.0, 2.0, 1.0
        verts = _cuboid_vertices(lx, ly, lz)
        n = verts.shape[0]

        # Expected sample variances (cuboid centred at origin):
        #   Each coordinate takes values ±half_extent, each appearing 4 times.
        #   Var_x = (1/(N-1)) * Σ (x_i)^2 = (1/7) * 8 * (2.0)^2
        var_x = (n * (lx / 2) ** 2) / (n - 1)
        var_y = (n * (ly / 2) ** 2) / (n - 1)
        var_z = (n * (lz / 2) ** 2) / (n - 1)

        result = compute_pca(verts)
        # eigenvalues are descending → var_x > var_y > var_z
        assert_allclose(
            np.sort(result.eigenvalues)[::-1],
            sorted([var_x, var_y, var_z], reverse=True),
            atol=1e-12,
        )

    def test_manual_covariance(self):
        """Compute covariance by hand for a tiny point set."""
        verts = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ])
        center = verts.mean(axis=0)
        X = verts - center
        cov_expected = X.T @ X / (3 - 1)

        result = compute_pca(verts)
        # Reconstruct covariance from eigendecomposition: C = Q Λ Qᵀ
        cov_reconstructed = (
            result.axes @ np.diag(result.eigenvalues) @ result.axes.T
        )
        assert_allclose(cov_reconstructed, cov_expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Descending eigenvalue order
# ---------------------------------------------------------------------------

class TestEigenvalueOrder:

    def test_descending(self):
        verts = _cuboid_vertices(4.0, 2.0, 1.0)
        result = compute_pca(verts)
        assert result.eigenvalues[0] >= result.eigenvalues[1]
        assert result.eigenvalues[1] >= result.eigenvalues[2]

    def test_strictly_descending_distinct(self):
        """When all three extents differ, eigenvalues should be strictly
        ordered."""
        verts = _cuboid_vertices(6.0, 3.0, 1.0)
        result = compute_pca(verts)
        assert result.eigenvalues[0] > result.eigenvalues[1]
        assert result.eigenvalues[1] > result.eigenvalues[2]

    def test_equal_eigenvalues_order(self):
        """Two equal extents → two equal eigenvalues; order is still
        non-increasing."""
        verts = _cuboid_vertices(4.0, 4.0, 1.0)
        result = compute_pca(verts)
        assert result.eigenvalues[0] >= result.eigenvalues[1]
        assert result.eigenvalues[1] >= result.eigenvalues[2]


# ---------------------------------------------------------------------------
# 4. Orthonormality of eigenvectors
# ---------------------------------------------------------------------------

class TestOrthonormality:

    def test_columns_unit_length(self):
        verts = _cuboid_vertices()
        axes = compute_pca(verts).axes
        for col in range(3):
            assert_allclose(np.linalg.norm(axes[:, col]), 1.0, atol=1e-14)

    def test_columns_mutually_orthogonal(self):
        verts = _cuboid_vertices()
        axes = compute_pca(verts).axes
        # AᵀA should be the identity for orthonormal columns
        assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14)

    def test_right_handed(self):
        """The determinant of the axes matrix should be +1
        (right-handed basis)."""
        verts = _cuboid_vertices()
        axes = compute_pca(verts).axes
        assert_allclose(np.linalg.det(axes), 1.0, atol=1e-14)

    def test_right_handed_random(self):
        """Right-handedness must hold for arbitrary point clouds too."""
        rng = np.random.default_rng(42)
        verts = rng.standard_normal((50, 3))
        axes = compute_pca(verts).axes
        assert_allclose(np.linalg.det(axes), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Eigenvalue / eigenvector consistency  (C · v = λ · v)
# ---------------------------------------------------------------------------

class TestEigenConsistency:

    def test_eigen_equation(self):
        """For each eigenpair (λ, v): C · v ≈ λ · v."""
        verts = _cuboid_vertices(5.0, 3.0, 1.0)
        result = compute_pca(verts)

        centered = verts - result.center
        cov = centered.T @ centered / (verts.shape[0] - 1)

        for k in range(3):
            v = result.axes[:, k]
            lam = result.eigenvalues[k]
            assert_allclose(cov @ v, lam * v, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Rectangular cuboid with known principal directions
# ---------------------------------------------------------------------------

class TestKnownCuboid:

    def test_axis_aligned_cuboid_directions(self):
        """For an axis-aligned cuboid (lx > ly > lz), the principal
        directions should align with the coordinate axes."""
        verts = _cuboid_vertices(6.0, 3.0, 1.0)
        result = compute_pca(verts)

        # Each principal axis should align (up to sign) with x, y, or z.
        expected_dirs = np.eye(3)
        for k in range(3):
            axis = result.axes[:, k]
            # The absolute dot product with one canonical axis should be ≈1
            dots = np.abs(expected_dirs @ axis)
            assert np.max(dots) > 1.0 - 1e-12, (
                f"Principal axis {k} does not align with any coordinate axis"
            )

    def test_eigenvalue_magnitudes(self):
        """Eigenvalues should reflect the variance along each extent."""
        lx, ly, lz = 6.0, 3.0, 1.0
        verts = _cuboid_vertices(lx, ly, lz)
        result = compute_pca(verts)

        n = verts.shape[0]
        expected = sorted(
            [n * (l / 2) ** 2 / (n - 1) for l in (lx, ly, lz)],
            reverse=True,
        )
        assert_allclose(result.eigenvalues, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Rotated rectangular cuboid
# ---------------------------------------------------------------------------

class TestRotatedCuboid:

    def test_rotated_z_45(self):
        """Rotate the cuboid 45° about Z; the eigenvalues should be
        unchanged, and the principal axes should rotate accordingly."""
        verts_orig = _cuboid_vertices(6.0, 2.0, 1.0)
        R = _rotation_matrix_z(45.0)
        verts_rot = (R @ verts_orig.T).T

        res_orig = compute_pca(verts_orig)
        res_rot = compute_pca(verts_rot)

        # Eigenvalues must be identical (rotation-invariant).
        assert_allclose(res_rot.eigenvalues, res_orig.eigenvalues, atol=1e-12)

        # Each rotated axis should be the rotation of the original axis
        # (up to sign, because eigenvectors have sign ambiguity).
        for k in range(3):
            expected = R @ res_orig.axes[:, k]
            actual = res_rot.axes[:, k]
            # Allow either direction
            assert (
                np.allclose(actual, expected, atol=1e-12)
                or np.allclose(actual, -expected, atol=1e-12)
            ), f"Axis {k} did not rotate correctly"

    def test_rotated_y_30(self):
        """Rotate 30° about Y and translate; eigenvalues unchanged."""
        verts = _cuboid_vertices(5.0, 3.0, 1.0)
        R = _rotation_matrix_y(30.0)
        shift = np.array([100.0, -200.0, 50.0])
        verts_transformed = (R @ verts.T).T + shift

        res = compute_pca(verts_transformed)

        # Center should be at the shifted origin.
        assert_allclose(res.center, shift, atol=1e-11)
        # Eigenvalues match the non-rotated version.
        res_orig = compute_pca(verts)
        assert_allclose(res.eigenvalues, res_orig.eigenvalues, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. Translated point cloud
# ---------------------------------------------------------------------------

class TestTranslation:

    def test_translation_invariance_of_eigenvalues(self):
        rng = np.random.default_rng(99)
        verts = rng.standard_normal((30, 3))
        shifted = verts + np.array([1e6, -1e6, 42.0])

        res = compute_pca(verts)
        res_shifted = compute_pca(shifted)

        assert_allclose(res_shifted.eigenvalues, res.eigenvalues, atol=1e-6)

    def test_translation_invariance_of_axes(self):
        rng = np.random.default_rng(7)
        verts = rng.standard_normal((20, 3))
        shifted = verts + np.array([50.0, 50.0, 50.0])

        axes1 = compute_pca(verts).axes
        axes2 = compute_pca(shifted).axes

        # Columns may differ by sign.
        for k in range(3):
            assert (
                np.allclose(axes1[:, k], axes2[:, k], atol=1e-12)
                or np.allclose(axes1[:, k], -axes2[:, k], atol=1e-12)
            )


# ---------------------------------------------------------------------------
# 9. Invalid input / non-finite values
# ---------------------------------------------------------------------------

class TestInvalidInput:

    def test_empty_array(self):
        with pytest.raises(ValueError, match="at least 2"):
            compute_pca(np.empty((0, 3)))

    def test_single_vertex(self):
        with pytest.raises(ValueError, match="at least 2"):
            compute_pca(np.array([[1.0, 2.0, 3.0]]))

    def test_wrong_columns(self):
        with pytest.raises(ValueError, match="shape.*\\(N, 3\\)"):
            compute_pca(np.ones((5, 2)))

    def test_1d_input(self):
        with pytest.raises(ValueError):
            compute_pca(np.array([1.0, 2.0, 3.0]))

    def test_3d_input(self):
        with pytest.raises(ValueError):
            compute_pca(np.ones((2, 3, 4)))

    def test_nan_values(self):
        verts = np.array([[1, 2, 3], [4, np.nan, 6]], dtype=float)
        with pytest.raises(ValueError, match="finite"):
            compute_pca(verts)

    def test_inf_values(self):
        verts = np.array([[1, 2, 3], [np.inf, 5, 6]], dtype=float)
        with pytest.raises(ValueError, match="finite"):
            compute_pca(verts)

    def test_neg_inf(self):
        verts = np.array([[1, 2, 3], [4, 5, -np.inf]], dtype=float)
        with pytest.raises(ValueError, match="finite"):
            compute_pca(verts)

    def test_non_numeric_string(self):
        with pytest.raises(TypeError):
            compute_pca([["a", "b", "c"], ["d", "e", "f"]])

    def test_none_input(self):
        with pytest.raises((TypeError, ValueError)):
            compute_pca(None)


# ---------------------------------------------------------------------------
# 10. Degenerate / repeated-eigenvalue cases
# ---------------------------------------------------------------------------

class TestDegenerateCases:

    def test_two_equal_eigenvalues(self):
        """Square cross-section: two eigenvalues should be equal."""
        verts = _cuboid_vertices(4.0, 2.0, 2.0)
        result = compute_pca(verts)

        # The two smaller eigenvalues should be equal.
        assert_allclose(result.eigenvalues[1], result.eigenvalues[2], atol=1e-12)
        # Axes should still be orthonormal.
        assert_allclose(result.axes.T @ result.axes, np.eye(3), atol=1e-14)

    def test_three_equal_eigenvalues(self):
        """Cube: all three eigenvalues identical."""
        verts = _cuboid_vertices(2.0, 2.0, 2.0)
        result = compute_pca(verts)

        assert_allclose(result.eigenvalues[0], result.eigenvalues[1], atol=1e-12)
        assert_allclose(result.eigenvalues[1], result.eigenvalues[2], atol=1e-12)
        # Still orthonormal and right-handed.
        assert_allclose(result.axes.T @ result.axes, np.eye(3), atol=1e-14)
        assert_allclose(np.linalg.det(result.axes), 1.0, atol=1e-14)

    def test_collinear_points(self):
        """All points on a line → two eigenvalues should be zero."""
        verts = np.array([[t, 0.0, 0.0] for t in range(10)], dtype=float)
        result = compute_pca(verts)

        assert result.eigenvalues[0] > 1e-10
        assert_allclose(result.eigenvalues[1], 0.0, atol=1e-14)
        assert_allclose(result.eigenvalues[2], 0.0, atol=1e-14)
        # Still orthonormal (the zero-eigenvalue directions are arbitrary
        # but the basis must remain valid).
        assert_allclose(result.axes.T @ result.axes, np.eye(3), atol=1e-14)

    def test_coplanar_points(self):
        """All points in the XY-plane → third eigenvalue should be zero."""
        rng = np.random.default_rng(123)
        xy = rng.standard_normal((20, 2))
        verts = np.column_stack([xy, np.zeros(20)])

        result = compute_pca(verts)
        assert result.eigenvalues[0] > 1e-6
        assert result.eigenvalues[1] > 1e-6
        assert_allclose(result.eigenvalues[2], 0.0, atol=1e-12)

    def test_two_vertices_minimum(self):
        """Two vertices is the minimum valid input."""
        verts = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
        result = compute_pca(verts)
        # Should produce one nonzero eigenvalue and two zeros.
        assert result.eigenvalues[0] > 0
        assert_allclose(result.eigenvalues[1], 0.0, atol=1e-14)
        assert_allclose(result.eigenvalues[2], 0.0, atol=1e-14)
        assert_allclose(result.axes.T @ result.axes, np.eye(3), atol=1e-14)


# ---------------------------------------------------------------------------
# Blender-specific smoke tests (skipped when bpy is unavailable)
# ---------------------------------------------------------------------------

class TestBlenderSmoke:
    """Integration tests requiring Blender's Python environment.

    These tests verify :func:`pca_obb.mesh_data.world_vertices_from_object`.
    They are automatically skipped when ``bpy`` cannot be imported, so the
    rest of the test suite remains fully usable in standard Python.
    """

    @pytest.fixture(autouse=True)
    def _require_bpy(self):
        pytest.importorskip("bpy")

    def test_import_mesh_data(self):
        from pca_obb.mesh_data import world_vertices_from_object  # noqa: F401

    def test_none_raises(self):
        from pca_obb.mesh_data import world_vertices_from_object

        with pytest.raises(TypeError):
            world_vertices_from_object(None)

