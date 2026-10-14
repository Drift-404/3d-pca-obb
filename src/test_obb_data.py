
import numpy as np
import trimesh

from pca_obb.obb_data import build_pca_obb


mesh = trimesh.creation.box(extents=[4, 2, 1])

# Rotate the box to test PCA on a non-axis-aligned object.
rotation = trimesh.transformations.rotation_matrix(
    angle=np.pi / 4,
    direction=[0, 0, 1],
)
mesh.apply_transform(rotation)

vertices = mesh.vertices
obb = build_pca_obb(vertices)

# Check that every vertex is enclosed by the OBB.
projected = (vertices - obb.center) @ obb.axes
enclosed = np.all(
    np.abs(projected) <= obb.half_extents + 1e-6
)

print("OBB center:", obb.center)
print("OBB axes:\n", obb.axes)
print("Half-extents:", obb.half_extents)
print("All vertices enclosed:", enclosed)

assert enclosed, "Some mesh vertices lie outside the OBB!"
print("PCA-OBB test passed!")
