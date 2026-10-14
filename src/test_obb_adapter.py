
import numpy as np
from pca_obb.obb_data import build_pca_obb
from collision import make_collision_obb

# Create a simple point cloud
vertices = np.array([
    [-2, -1, -0.5],
    [ 2, -1, -0.5],
    [-2,  1,  0.5],
    [ 2,  1,  0.5],
    [ 0,  0,  0],
], dtype=float)

obb = build_pca_obb(vertices)
converted = make_collision_obb(obb)

print("Center shape:", converted["center"].shape)
print("Axes shape:", converted["axes"].shape)
print("Half-extents shape:", converted["half_extents"].shape)
print("Axes orthonormal:", np.allclose(
    converted["axes"] @ converted["axes"].T,
    np.eye(3),
    atol=1e-6,
))

assert converted["center"].shape == (3,)
assert converted["axes"].shape == (3, 3)
assert converted["half_extents"].shape == (3,)
assert np.allclose(
    converted["axes"] @ converted["axes"].T,
    np.eye(3),
    atol=1e-6,
)

print("OBB adapter test passed!")
