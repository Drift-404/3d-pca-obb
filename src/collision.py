
"""Member 4: Detailed mesh collision checking."""

import trimesh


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
