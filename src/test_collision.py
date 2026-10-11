
from collision import detailed_mesh_collision
import trimesh


# Create two cubes.
cube_a = trimesh.creation.box(extents=[2, 2, 2])
cube_b = trimesh.creation.box(extents=[2, 2, 2])

# Case 1: Cubes overlap.
cube_b.apply_translation([1, 0, 0])
print("Overlapping cubes:", detailed_mesh_collision(cube_a, cube_b))

# Case 2: Cubes are separated.
cube_b.apply_translation([5, 0, 0])
print("Separated cubes:", detailed_mesh_collision(cube_a, cube_b))
