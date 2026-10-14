"""Blender mesh-data extraction utilities.

This module isolates all Blender-specific code so that the pure
mathematical PCA module (:mod:`pca_obb.pca`) can be tested and used
without a Blender installation.

The only public function, :func:`world_vertices_from_object`, takes a
Blender object, evaluates its dependency graph (to account for enabled
modifiers), and returns the final vertex coordinates in **world space**
as a NumPy array.

.. note::

   ``import bpy`` is performed *inside* the function body rather than at
   module level.  This lets the rest of the package be imported in a
   standard Python environment (e.g. for testing), while still providing
   Blender integration when running inside Blender's embedded Python.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def world_vertices_from_object(obj: object) -> NDArray[np.floating]:
    """Return world-space vertex positions from a Blender mesh object.

    Parameters
    ----------
    obj : bpy.types.Object
        A Blender object whose ``type`` is ``'MESH'``.  The object is
        *not* modified — an evaluated copy is used to respect any
        enabled modifiers (Subdivision Surface, Mirror, etc.).

    Returns
    -------
    NDArray[np.floating]
        Vertex positions in world space, shape ``(N, 3)``,
        dtype ``float64``.

    Raises
    ------
    TypeError
        If *obj* is ``None`` or does not expose the expected Blender
        object interface.
    ValueError
        If *obj* is not a ``MESH`` type or produces a mesh with no
        vertices.

    Notes
    -----
    The evaluated mesh is obtained via the **dependency graph** so that
    modifiers and shape keys are applied.  The temporary mesh data block
    is freed after the vertex coordinates have been copied, avoiding any
    permanent side-effects on the scene.
    """
    # Late import — keeps the rest of the package independent of Blender.
    import bpy  # type: ignore[import-not-found]

    # ---- Validate input -----------------------------------------------------
    if obj is None:
        raise TypeError("obj must be a Blender object, got None")

    if not hasattr(obj, "type"):
        raise TypeError(
            f"obj does not appear to be a Blender object (type: {type(obj).__name__})"
        )

    if obj.type != "MESH":
        raise ValueError(
            f"Expected a MESH object, got object type '{obj.type}'"
        )

    # ---- Evaluate modifiers via the dependency graph ------------------------
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)

    # Obtain the evaluated mesh data.
    mesh = eval_obj.to_mesh()

    try:
        n_verts = len(mesh.vertices)
        if n_verts == 0:
            raise ValueError("Mesh has no vertices after evaluation")

        # ---- Extract local-space coordinates --------------------------------
        #  mesh.vertices.foreach_get is the fastest way to bulk-read vertex
        #  coordinates from Blender's C structures into a NumPy array.
        local_coords = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", local_coords)
        local_coords = local_coords.reshape((n_verts, 3))

        # ---- Transform to world space ---------------------------------------
        #  The world matrix is a 4×4 affine transform.  We convert it to a
        #  NumPy array, then apply it to every vertex using homogeneous
        #  coordinates.
        world_matrix = np.array(obj.matrix_world, dtype=np.float64)  # (4, 4)

        # Homogeneous coordinates: append a column of ones → (N, 4)
        ones = np.ones((n_verts, 1), dtype=np.float64)
        homogeneous = np.hstack((local_coords, ones))

        # Multiply: each row v → world_matrix @ v
        #  homogeneous @ world_matrix.T  gives (N, 4); take first three cols.
        world_coords = (homogeneous @ world_matrix.T)[:, :3]

    finally:
        # ---- Clean up the temporary evaluated mesh --------------------------
        eval_obj.to_mesh_clear()

    return world_coords

