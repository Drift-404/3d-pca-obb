
import trimesh

from collision import check_collision_obb


cube_a = trimesh.creation.box(extents=[2, 2, 2])

# Case 1: Overlapping cubes
cube_b = trimesh.creation.box(extents=[2, 2, 2])
cube_b.apply_translation([1, 0, 0])

print("OVERLAPPING:", check_collision_obb(cube_a, cube_b))

# Case 2: Separated cubes
cube_c = trimesh.creation.box(extents=[2, 2, 2])
cube_c.apply_translation([5, 0, 0])

print("SEPARATED:", check_collision_obb(cube_a, cube_c))
