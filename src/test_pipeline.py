
from collision import check_collision_aabb
import trimesh

# Create two cubes
cube_a = trimesh.creation.box(extents=[2, 2, 2])
cube_b = trimesh.creation.box(extents=[2, 2, 2])

# Case 1: The cubes overlap
cube_b.apply_translation([1, 0, 0])
print("Overlapping cubes:", check_collision_aabb(cube_a, cube_b))

# Case 2: Move cube B far away
cube_b.apply_translation([5, 0, 0])
print("Separated cubes:", check_collision_aabb(cube_a, cube_b))
