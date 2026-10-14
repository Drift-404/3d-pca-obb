import sys
import os
import bpy
import numpy as np
from itertools import product
from mathutils import Matrix



from pathlib import Path

text_block = bpy.data.texts.get("obb.py")

if text_block and text_block.filepath:
    here = Path(bpy.path.abspath(text_block.filepath)).resolve().parent
elif bpy.data.filepath:
    here = Path(bpy.data.filepath).resolve().parent
else:
    raise RuntimeError("Save obb.py or the Blender project first.")

SRC = here / "src"

if not (SRC / "pca_obb" / "__init__.py").is_file():
    raise RuntimeError(
        f"Cannot find PCA package at: {SRC / 'pca_obb'}"
    )

SRC = str(SRC)

if SRC not in sys.path:
    sys.path.insert(0, SRC)

for name in list(sys.modules):
    if name == "pca_obb" or name.startswith("pca_obb."):
        del sys.modules[name]



from pca_obb.pca import compute_pca
from pca_obb.mesh_data import world_vertices_from_object


def build_obb(vertices, center, axes):
    projections = (vertices - center) @ axes

    minimum = projections.min(axis=0)
    maximum = projections.max(axis=0)

    midpoint = (minimum + maximum) / 2
    half_extents = (maximum - minimum) / 2

    box_center = center + axes @ midpoint

    corners = []

    for signs in product([-1, 1], repeat=3):
        signs = np.array(signs)
        corner = box_center + axes @ (signs * half_extents)
        corners.append(corner)

    return np.array(corners), box_center, half_extents


def get_obb_edges(corners):
    edges = []

    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                edges.append((corners[i], corners[j]))

    return edges


def make_lines(name, lines, color, thickness):
    curve = bpy.data.curves.new(name, type='CURVE')
    curve.dimensions = '3D'
    curve.resolution_u = 1
    curve.bevel_depth = thickness
    curve.bevel_resolution = 2

    for start, end in lines:
        spline = curve.splines.new('POLY')
        spline.points.add(1)
        spline.points[0].co = (*start, 1)
        spline.points[1].co = (*end, 1)

    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)

    material = bpy.data.materials.new(name + "_Material")
    material.diffuse_color = (*color, 1)
    curve.materials.append(material)

    return obj


def visualise_obb(corners, center, axes, half_extents, obj_name):
    box_name = f"{obj_name}_OBB"
    axes_name = f"{obj_name}_PCA_Axes"

    for name in (box_name, axes_name):
        old_obj = bpy.data.objects.get(name)

        if old_obj:
            bpy.data.objects.remove(old_obj, do_unlink=True)

    edges = get_obb_edges(corners)

    make_lines(
        box_name,
        edges,
        (0.0, 1.0, 0.2),
        0.015
    )

    length = max(float(np.max(half_extents)) * 1.5, 0.5)
    axis_lines = []

    for i in range(3):
        direction = axes[:, i] * length
        axis_lines.append((
            center - direction,
            center + direction
        ))

    make_lines(
        axes_name,
        axis_lines,
        (1.0, 0.2, 0.1),
        0.025
    )


def run_member2():
    obj = bpy.context.active_object

    if obj is None or obj.type != 'MESH':
        raise RuntimeError("Select a mesh object first.")

    vertices = np.asarray(
        world_vertices_from_object(obj),
        dtype=float
    )

    pca_result = compute_pca(vertices)

    center = np.asarray(pca_result.center)
    axes = np.asarray(pca_result.axes)
    eigenvalues = pca_result.eigenvalues

    corners, box_center, half_extents = build_obb(
        vertices,
        center,
        axes
    )

    visualise_obb(
        corners,
        box_center,
        axes,
        half_extents,
        obj.name
    )

    projected = (vertices - box_center) @ axes

    enclosed = np.all(
        np.abs(projected) <= half_extents + 1e-6
    )

    edges = get_obb_edges(corners)

    print("\n--- MEMBER 2: OBB RESULTS ---")
    print("Model:", obj.name)
    print("Centroid:", center)
    print("PCA axes:\n", axes)
    print("Eigenvalues:", eigenvalues)
    print("OBB center:", box_center)
    print("Half-extents:", half_extents)
    print("Number of corners:", len(corners))
    print("Number of edges:", len(edges))
    print("All vertices enclosed:", enclosed)


run_member2()
