"""
obb_collision.py -- Member 3: are two OBBs separated or overlapping?

The overlap test is done by python-fcl (Flexible Collision Library).
We do NOT implement SAT ourselves; this file only checks the input and
converts our OBB format into what FCL expects.

Works inside Blender (no bpy needed) and in plain Python.
Run this file to see the tests:  python obb_collision.py
(In Blender: open it in the Text Editor and press Run Script.)

OBB format (a dict), all in WORLD coordinates:
    "center":       [x, y, z]            centre of the box
    "axes":         3x3, each ROW is one unit-length local axis
    "half_extents": [hx, hy, hz]         HALF the box length along each axis (> 0)

Result: True = overlapping (or touching), False = separated.
This is a yes/no answer only. It does NOT compute penetration depth.
"""
import numpy as np

try:
    import fcl
except ImportError:
    raise ImportError("python-fcl is not installed in this Python. See the install steps.")


def _read_obb(obb, name):
    """Check an OBB dict and return (center, axes, half_extents). FCL itself checks nothing."""
    try:
        c = np.asarray(obb["center"], dtype=float)
        A = np.asarray(obb["axes"], dtype=float)
        h = np.asarray(obb["half_extents"], dtype=float)
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{name}: needs numeric 'center', 'axes', 'half_extents'")
    if c.shape != (3,) or A.shape != (3, 3) or h.shape != (3,):
        raise ValueError(f"{name}: shapes must be center (3,), axes (3,3), half_extents (3,)")
    if not (np.isfinite(c).all() and np.isfinite(A).all() and np.isfinite(h).all()):
        raise ValueError(f"{name}: contains NaN or inf")
    if (h <= 0).any():
        raise ValueError(f"{name}: half_extents must all be > 0")
    if np.abs(A @ A.T - np.eye(3)).max() > 1e-6:
        raise ValueError(f"{name}: axes must be perpendicular unit vectors")
    return c, A, h


def _to_fcl(obb, name, margin):
    """Convert one OBB dict into an fcl.CollisionObject."""
    c, A, h = _read_obb(obb, name)
    R = A.T.copy()                      # FCL wants the axes as COLUMNS
    if np.linalg.det(R) < 0:            # left-handed axes: flip one axis (same box)
        R[:, 2] *= -1.0
    size = [float(2.0 * x + margin) for x in h]   # fcl.Box takes FULL lengths
    return fcl.CollisionObject(fcl.Box(*size), fcl.Transform(R, c))


def obb_intersects(obb_a, obb_b, margin=1e-6):
    """
    True  -> boxes overlap or touch  (meshes inside them MIGHT collide)
    False -> boxes are separated     (meshes inside them CANNOT collide)

    margin: boxes closer than about `margin` (scene units) count as touching.
            It absorbs floating-point noise. Use 0 for FCL's exact behaviour.
    """
    if not margin >= 0 or not np.isfinite(margin):
        raise ValueError("margin must be a finite number >= 0")
    a = _to_fcl(obb_a, "obb_a", margin)
    b = _to_fcl(obb_b, "obb_b", margin)
    result = fcl.CollisionResult()
    fcl.collide(a, b, fcl.CollisionRequest(), result)
    return bool(result.is_collision)


# --------------------------------------------------------------------------
# Tests (plain asserts-with-printing; no test framework needed)
# --------------------------------------------------------------------------
def _rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def _box(center, half=(1, 1, 1), rotation=None):
    """Helper for tests. `rotation` = normal rotation matrix; we store its transpose (rows)."""
    R = np.eye(3) if rotation is None else rotation
    return {"center": center, "axes": R.T, "half_extents": half}


def run_tests():
    r2 = np.sqrt(2.0)
    cases = [  # (description, box A, box B, expected)
        ("Far apart", _box([0, 0, 0]), _box([10, 0, 0]), False),
        ("Identical", _box([0, 0, 0]), _box([0, 0, 0]), True),
        ("B inside A", _box([0, 0, 0], (3, 3, 3)), _box([0.2, 0, 0], (0.5, 0.5, 0.5), _rot("z", 40)), True),
        ("Overlapping, B rotated 45 deg", _box([0, 0, 0]), _box([1.5, 0, 0], rotation=_rot("z", 45)), True),
        ("Separated, B rotated 45 deg", _box([0, 0, 0]), _box([3.0, 0, 0], rotation=_rot("z", 45)), False),
        ("Overlapping, 3D rotations", _box([0, 0, 0], (1, 2, .5), _rot("x", 15)),
         _box([1.2, .8, .3], (1, .7, 1.5), _rot("y", 35) @ _rot("z", 50)), True),
        ("Separated, 3D rotations", _box([0, 0, 0], (1, 2, .5), _rot("x", 15)),
         _box([6, 5, 4], (1, .7, 1.5), _rot("y", 35) @ _rot("z", 50)), False),
        ("Face touching", _box([0, 0, 0]), _box([2, 0, 0]), True),
        ("Edge touching", _box([0, 0, 0]), _box([2, 2, 0]), True),
        ("Corner touching", _box([0, 0, 0]), _box([2, 2, 2]), True),
        ("Rotated edge touching (45 deg)", _box([0, 0, 0]), _box([1 + r2, 1, 0], rotation=_rot("z", 45)), True),
        ("Gap 1e-9 (inside margin 1e-6)", _box([0, 0, 0]), _box([2 + 1e-9, 0, 0]), True),
        ("Gap 1e-3 (outside margin)", _box([0, 0, 0]), _box([2.001, 0, 0]), False),
        ("Nearly parallel, overlapping", _box([0, 0, 0]), _box([1.5, 0, 0], rotation=_rot("z", 1e-8)), True),
        ("Nearly parallel, separated", _box([0, 0, 0]), _box([2.5, 0, 0], rotation=_rot("z", 1e-8)), False),
    ]
    bad_inputs = [
        ("NaN centre", {**_box([0, 0, 0]), "center": [np.nan, 0, 0]}),
        ("Zero half-extent", _box([0, 0, 0], (1, 0, 1))),
        ("Non-orthonormal axes", {**_box([0, 0, 0]), "axes": 2 * np.eye(3)}),
        ("Missing key", {"center": [0, 0, 0], "axes": np.eye(3)}),
    ]

    failures = 0
    print(f"{'Test':<36}{'Expected':<12}{'Actual':<12}Result")
    print("-" * 64)
    for name, a, b, expected in cases:
        actual = obb_intersects(a, b)
        ok = actual == expected
        failures += not ok
        print(f"{name:<36}{str(expected):<12}{str(actual):<12}{'PASS' if ok else 'FAIL'}")
    for name, bad in bad_inputs:
        try:
            obb_intersects(_box([0, 0, 0]), bad)
            actual = "no error"
        except ValueError:
            actual = "ValueError"
        ok = actual == "ValueError"
        failures += not ok
        print(f"{'Invalid: ' + name:<36}{'ValueError':<12}{actual:<12}{'PASS' if ok else 'FAIL'}")
    print("-" * 64)
    total = len(cases) + len(bad_inputs)
    print(f"{total - failures}/{total} passed")
    return failures


if __name__ == "__main__":
    run_tests()
