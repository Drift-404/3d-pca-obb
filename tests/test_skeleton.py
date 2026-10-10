"""Skeleton test — basic package-import smoke test."""

import pytest


def test_package_importable():
    """The pca_obb package should be importable."""
    import pca_obb  # noqa: F401

    assert hasattr(pca_obb, "compute_pca")
    assert hasattr(pca_obb, "PCAResult")

