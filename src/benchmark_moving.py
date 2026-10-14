

import time
import numpy as np
import trimesh

from pca_obb.obb_data import build_pca_obb
from collision import (
    make_collision_obb,
    check_collision_aabb,
    detailed_mesh_collision,
)
from obb_collision import obb_intersects


def make_bar(position):
    """Create a long, thin bar at the specified position."""
    mesh = trimesh.creation.box(extents=[6, 0.5, 0.5])
    mesh.apply_translation(position)
    return mesh


def make_obb(mesh):
    """Build a PCA-oriented bounding box for a mesh."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    return make_collision_obb(build_pca_obb(vertices))


def cached_obb_check(mesh_a, mesh_b, obb_a, obb_b):
    """
    Return (collision, mesh_test_performed).
    Reuse existing OBBs for the broad-phase check.
    """
    if not obb_intersects(obb_a, obb_b):
        return False, False

    collision = detailed_mesh_collision(mesh_a, mesh_b)
    return bool(collision), True


def rotate_about_center(mesh, degrees):
    """Rotate a mesh around its current center."""
    center = mesh.centroid.copy()
    mesh.apply_translation(-center)

    rotation = trimesh.transformations.rotation_matrix(
        np.radians(degrees), [0, 0, 1]
    )
    mesh.apply_transform(rotation)
    mesh.apply_translation(center)


def run_moving_benchmark(steps=100):
    # Create two bars. The second bar gradually moves and rotates.
    mesh_a = make_bar((0, 0, 0))
    mesh_b = make_bar((0, 3, 0))

    detailed_time = 0.0
    aabb_time = 0.0
    obb_update_time = 0.0
    obb_query_time = 0.0

    detailed_collisions = 0
    aabb_collisions = 0
    obb_collisions = 0

    aabb_mesh_tests = 0
    obb_mesh_tests = 0
    mismatches = 0

    for step in range(steps):
        # Simulate movement and rotation.
        mesh_b.apply_translation([0, -0.025, 0])
        rotate_about_center(mesh_b, 1.5)

        # 1. Detailed mesh baseline.
        start = time.perf_counter()
        detailed_result = detailed_mesh_collision(mesh_a, mesh_b)
        detailed_time += time.perf_counter() - start
        detailed_collisions += bool(detailed_result)

        # 2. AABB broad phase followed by detailed checking if needed.
        start = time.perf_counter()
        aabb_result = check_collision_aabb(mesh_a, mesh_b)
        aabb_time += time.perf_counter() - start

        aabb_collisions += bool(aabb_result["collision"])
        aabb_mesh_tests += bool(
            aabb_result["mesh_test_performed"]
        )

        # 3. Rebuild OBBs because the objects have moved or rotated.
        start = time.perf_counter()
        obb_a = make_obb(mesh_a)
        obb_b = make_obb(mesh_b)
        obb_update_time += time.perf_counter() - start

        # 4. Query using the newly computed OBBs.
        start = time.perf_counter()
        obb_result, mesh_test_performed = cached_obb_check(
            mesh_a, mesh_b, obb_a, obb_b
        )
        obb_query_time += time.perf_counter() - start

        obb_collisions += bool(obb_result)
        obb_mesh_tests += bool(mesh_test_performed)

        # Verify that all methods agree at each step.
        if (
            bool(detailed_result) != bool(aabb_result["collision"])
            or bool(detailed_result) != bool(obb_result)
        ):
            mismatches += 1
            print(f"WARNING: collision results differ at step {step}")

    # Convert seconds to milliseconds.
    detailed_ms = detailed_time * 1000
    aabb_ms = aabb_time * 1000
    obb_update_ms = obb_update_time * 1000
    obb_query_ms = obb_query_time * 1000
    obb_total_ms = obb_update_ms + obb_query_ms

    print(f"\n--- Moving-object benchmark ({steps} steps) ---")
    print(f"Detailed mesh:       {detailed_ms:.3f} ms total")
    print(f"AABB pipeline:       {aabb_ms:.3f} ms total")
    print(f"OBB update cost:     {obb_update_ms:.3f} ms total")
    print(f"OBB query cost:      {obb_query_ms:.3f} ms total")
    print(f"OBB update + query:  {obb_total_ms:.3f} ms total")

    print("\nCollision counts:")
    print("Detailed mesh:", detailed_collisions)
    print("AABB:", aabb_collisions)
    print("PCA-OBB:", obb_collisions)

    print("\nDetailed mesh tests performed:")
    print(f"AABB:    {aabb_mesh_tests} / {steps}")
    print(f"PCA-OBB: {obb_mesh_tests} / {steps}")

    print("\nCorrectness:")
    print("Collision-result mismatches:", mismatches)
    print("All methods agree:", mismatches == 0)

    print("\nAverage time per movement step:")
    print(f"Detailed mesh:      {detailed_ms / steps:.6f} ms")
    print(f"AABB pipeline:      {aabb_ms / steps:.6f} ms")
    print(f"PCA-OBB update + query: {obb_total_ms / steps:.6f} ms")


if __name__ == "__main__":
    run_moving_benchmark(steps=100)
