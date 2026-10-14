
"""Member 4: Detailed mesh collision checking."""

import numpy as np
import trimesh
from pca_obb.obb_data import build_pca_obb
from obb_collision import obb_intersects



def detailed_mesh_collision(mesh_a, mesh_b):
    """
    Check whether two triangle meshes have intersecting surfaces.

    Parameters:
        mesh_a: First trimesh.Trimesh object.
        mesh_b: Second trimesh.Trimesh object.

    Returns:
        True if the chosen collision backend reports an intersection,
        False otherwise.
    """
    if not isinstance(mesh_a, trimesh.Trimesh):
        raise TypeError("mesh_a must be a trimesh.Trimesh object")

    if not isinstance(mesh_b, trimesh.Trimesh):
        raise TypeError("mesh_b must be a trimesh.Trimesh object")

    # FCL is a collision backend used by Trimesh for mesh queries.
    manager = trimesh.collision.CollisionManager()
    manager.add_object("mesh_a", mesh_a)

    return manager.in_collision_single(mesh_b)


def aabb_overlap(mesh_a, mesh_b):
    """Return True if the two meshes' axis-aligned bounding boxes overlap."""
    min_a, max_a = mesh_a.bounds
    min_b, max_b = mesh_b.bounds

    for axis in range(3):
        if max_a[axis] < min_b[axis] or max_b[axis] < min_a[axis]:
            return False

    return True


def check_collision_aabb(mesh_a, mesh_b):
    """Use AABB as a broad-phase filter before checking the meshes."""
    if not aabb_overlap(mesh_a, mesh_b):
        return {
            "collision": False,
            "broad_phase_overlap": False,
            "mesh_test_performed": False,
        }

    collision = detailed_mesh_collision(mesh_a, mesh_b)

    return {
        "collision": bool(collision),
        "broad_phase_overlap": True,
        "mesh_test_performed": True,
    }


def make_collision_obb(obb):
    """Convert our OBB into Member 3's expected dictionary format."""
    return {
        "center": np.asarray(obb.center, dtype=float),
        "axes": np.asarray(obb.axes, dtype=float).T,
        "half_extents": np.asarray(obb.half_extents, dtype=float),
    }


def check_collision_obb(mesh_a, mesh_b):
    """Use PCA-OBBs as a broad-phase filter before mesh collision."""
    # Construct an OBB around each mesh using its world-space vertices.
    obb_a = build_pca_obb(np.asarray(mesh_a.vertices, dtype=float))
    obb_b = build_pca_obb(np.asarray(mesh_b.vertices, dtype=float))

    # Convert to the dictionary format expected by Member 3.
    data_a = make_collision_obb(obb_a)
    data_b = make_collision_obb(obb_b)

    # If the boxes are separated, the enclosed meshes cannot intersect.
    if not obb_intersects(data_a, data_b):
        return {
            "collision": False,
            "broad_phase_overlap": False,
            "mesh_test_performed": False,
        }

    # The boxes overlap, so perform the detailed mesh test.
    collision = detailed_mesh_collision(mesh_a, mesh_b)

    return {
        "collision": bool(collision),
        "broad_phase_overlap": True,
        "mesh_test_performed": True,
    }
