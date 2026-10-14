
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


def make_obb(mesh):
    vertices = np.asarray(mesh.vertices, dtype=float)
    return make_collision_obb(build_pca_obb(vertices))


def cached_obb_collision(mesh_a, mesh_b, obb_a, obb_b):
    """Cached OBB broad phase followed by detailed mesh checking."""
    if not obb_intersects(obb_a, obb_b):
        return {
            "collision": False,
            "broad_phase_overlap": False,
            "mesh_test_performed": False,
        }

    result = detailed_mesh_collision(mesh_a, mesh_b)
    return {
        "collision": bool(result),
        "broad_phase_overlap": True,
        "mesh_test_performed": True,
    }


def make_box(extents, angle=0, position=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)

    rotation = trimesh.transformations.rotation_matrix(
        np.radians(angle), [0, 0, 1]
    )
    mesh.apply_transform(rotation)
    mesh.apply_translation(position)

    return mesh


def run_case(name, mesh_a, mesh_b, iterations=500):
    # Precompute OBBs outside the repeated-query timing.
    build_start = time.perf_counter()
    obb_a = make_obb(mesh_a)
    obb_b = make_obb(mesh_b)
    build_ms = (time.perf_counter() - build_start) * 1000

    methods = {
        "Detailed mesh": lambda: detailed_mesh_collision(mesh_a, mesh_b),
        "AABB pipeline": lambda: check_collision_aabb(mesh_a, mesh_b),
        "PCA-OBB rebuilt": lambda: check_collision_obb(mesh_a, mesh_b),
        "PCA-OBB cached": lambda: cached_obb_collision(
            mesh_a, mesh_b, obb_a, obb_b
        ),
    }

    print(f"\n--- {name} ---")
    print(f"Cached OBB construction: {build_ms:.6f} ms")

    timings = {}
    outputs = {}

    for label, method in methods.items():
        # Warm-up calls
        for _ in range(10):
            method()

        start = time.perf_counter()
        for _ in range(iterations):
            result = method()
        elapsed = (time.perf_counter() - start) * 1000

        timings[label] = elapsed / iterations
        outputs[label] = result

        print(
            f"{label:20s}: {timings[label]:.6f} ms/query"
        )

    # Normalize result formats for a correctness comparison.
    collision_results = {
        "Detailed mesh": bool(outputs["Detailed mesh"]),
        "AABB pipeline": outputs["AABB pipeline"]["collision"],
        "PCA-OBB rebuilt": outputs["PCA-OBB rebuilt"]["collision"],
        "PCA-OBB cached": outputs["PCA-OBB cached"]["collision"],
    }

    print("Collision results:", collision_results)
    print(
        "All methods agree:",
        len(set(collision_results.values())) == 1,
    )

    print(
        "AABB detailed mesh checks:",
        outputs["AABB pipeline"]["mesh_test_performed"],
    )
    print(
        "Rebuilt OBB detailed mesh checks:",
        outputs["PCA-OBB rebuilt"]["mesh_test_performed"],
    )
    print(
        "Cached OBB detailed mesh checks:",
        outputs["PCA-OBB cached"]["mesh_test_performed"],
    )

    # Include the one-time cost for a single query's fair comparison.
    print(
        "Cached OBB cost including construction for one query:",
        f"{build_ms + timings['PCA-OBB cached']:.6f} ms",
    )


if __name__ == "__main__":
    iterations = 500

    # Scenario 1: Clearly separated cubes
    run_case(
        "Clearly separated cubes",
        make_box([2, 2, 2], position=(0, 0, 0)),
        make_box([2, 2, 2], position=(8, 0, 0)),
        iterations,
    )

    # Scenario 2: Long, thin bars at the same angle.
    # Their AABBs overlap, while their OBBs may separate them.
    run_case(
        "Rotated elongated bars",
        make_box([6, 0.5, 0.5], angle=45, position=(0, 0, 0)),
        make_box([6, 0.5, 0.5], angle=45, position=(0, 3, 0)),
        iterations,
    )

    # Scenario 3: Actually overlapping cubes
    run_case(
        "Overlapping cubes",
        make_box([2, 2, 2], position=(0, 0, 0)),
        make_box([2, 2, 2], position=(1, 0, 0)),
        iterations,
    )
