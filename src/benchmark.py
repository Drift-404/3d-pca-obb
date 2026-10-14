
import time
import numpy as np
import trimesh

from pca_obb.obb_data import build_pca_obb
from collision import (
    make_collision_obb,
    check_collision_aabb,
    check_collision_obb,
    detailed_mesh_collision,
)
from obb_collision import obb_intersects


def benchmark(function, mesh_a, mesh_b, iterations=1000):
    """Return average execution time in milliseconds."""
    for _ in range(20):
        function(mesh_a, mesh_b)

    start = time.perf_counter()
    for _ in range(iterations):
        function(mesh_a, mesh_b)

    elapsed = time.perf_counter() - start
    return elapsed * 1000 / iterations


def check_collision_obb_cached(mesh_a, mesh_b, obb_a, obb_b):
    """Check collision using previously computed OBBs."""
    if not obb_intersects(obb_a, obb_b):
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


def run_case(name, mesh_a, mesh_b, iterations=1000):
    # Calculate the OBBs once before timing the cached method.
    obb_a = make_collision_obb(
        build_pca_obb(np.asarray(mesh_a.vertices, dtype=float))
    )
    obb_b = make_collision_obb(
        build_pca_obb(np.asarray(mesh_b.vertices, dtype=float))
    )

    methods = {
        "Detailed mesh": detailed_mesh_collision,
        "AABB pipeline": check_collision_aabb,
        "PCA-OBB rebuilt": check_collision_obb,
        "PCA-OBB cached": lambda a, b: check_collision_obb_cached(
            a, b, obb_a, obb_b
        ),
    }

    print(f"\n--- {name} ---")
    results = {}

    for label, function in methods.items():
        average_ms = benchmark(function, mesh_a, mesh_b, iterations)
        results[label] = average_ms
        print(f"{label:20s}: {average_ms:.6f} ms")

    baseline = results["Detailed mesh"]
    for label in ("AABB pipeline", "PCA-OBB rebuilt", "PCA-OBB cached"):
        speedup = baseline / results[label]
        print(f"{label:20s} speedup: {speedup:.2f}x")

    aabb_result = check_collision_aabb(mesh_a, mesh_b)
    rebuilt_result = check_collision_obb(mesh_a, mesh_b)
    cached_result = check_collision_obb_cached(
        mesh_a, mesh_b, obb_a, obb_b
    )

    print("AABB collision:", aabb_result["collision"])
    print("Rebuilt OBB collision:", rebuilt_result["collision"])
    print("Cached OBB collision:", cached_result["collision"])

    print("AABB mesh test:", aabb_result["mesh_test_performed"])
    print("Rebuilt OBB mesh test:", rebuilt_result["mesh_test_performed"])
    print("Cached OBB mesh test:", cached_result["mesh_test_performed"])


def make_bar():
    """Create a long, thin rectangular mesh."""
    return trimesh.creation.box(extents=[6, 0.5, 0.5])


def rotate_mesh(mesh, degrees):
    rotation = trimesh.transformations.rotation_matrix(
        np.radians(degrees), [0, 0, 1]
    )
    mesh.apply_transform(rotation)
    return mesh


if __name__ == "__main__":
    iterations = 1000

    # Case 1: Overlapping cubes
    cube_a = trimesh.creation.box(extents=[2, 2, 2])
    cube_b = trimesh.creation.box(extents=[2, 2, 2])
    cube_b.apply_translation([1, 0, 0])
    run_case("Overlapping cubes", cube_a, cube_b, iterations)

    # Case 2: Separated cubes
    cube_c = trimesh.creation.box(extents=[2, 2, 2])
    cube_d = trimesh.creation.box(extents=[2, 2, 2])
    cube_d.apply_translation([5, 0, 0])
    run_case("Separated cubes", cube_c, cube_d, iterations)

    # Case 3: Rotated elongated bars
    bar_a = rotate_mesh(make_bar(), 45)
    bar_b = rotate_mesh(make_bar(), 45)
    bar_b.apply_translation([0, 3, 0])
    run_case("Rotated elongated bars", bar_a, bar_b, iterations)
