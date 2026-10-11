
import time
import trimesh

from collision import check_collision_aabb, detailed_mesh_collision


def benchmark(function, mesh_a, mesh_b, iterations=1000):
    start = time.perf_counter()

    for _ in range(iterations):
        function(mesh_a, mesh_b)

    return (time.perf_counter() - start) / iterations * 1000


def run_case(name, mesh_a, mesh_b):
    iterations = 1000

    aabb_result = check_collision_aabb(mesh_a, mesh_b)
    mesh_result = detailed_mesh_collision(mesh_a, mesh_b)

    aabb_time = benchmark(check_collision_aabb, mesh_a, mesh_b, iterations)
    mesh_time = benchmark(detailed_mesh_collision, mesh_a, mesh_b, iterations)

    print(f"\n{name}")
    print(f"Collision result: {aabb_result['collision']}")
    print(f"AABB pipeline: {aabb_time:.6f} ms")
    print(f"Detailed mesh check: {mesh_time:.6f} ms")

    if aabb_time > 0:
        print(f"Speedup: {mesh_time / aabb_time:.2f}x")


cube_a = trimesh.creation.box(extents=[2, 2, 2])

# Case 1: Overlapping cubes
overlapping_cube = trimesh.creation.box(extents=[2, 2, 2])
overlapping_cube.apply_translation([1, 0, 0])
run_case("OVERLAPPING CUBES", cube_a, overlapping_cube)

# Case 2: Separated cubes
separated_cube = trimesh.creation.box(extents=[2, 2, 2])
separated_cube.apply_translation([5, 0, 0])
run_case("SEPARATED CUBES", cube_a, separated_cube)
