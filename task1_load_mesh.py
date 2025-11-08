import trimesh
import numpy as np
import open3d as o3d

mesh_path = "data/branch.obj"
mesh = trimesh.load(mesh_path)

vertices = mesh.vertices
print("Loaded mesh from:", mesh_path)
print(f"Number of vertices: {len(vertices)}")

v_min = vertices.min(axis=0)
v_max = vertices.max(axis=0)
v_mean = vertices.mean(axis=0)
v_std = vertices.std(axis=0)

print(f"Min per axis: {v_min}")
print(f"Max per axis: {v_max}")
print(f"Mean per axis: {v_mean}")
print(f"Std per axis: {v_std}")

mesh_o3d = o3d.io.read_triangle_mesh(mesh_path)
mesh_o3d.compute_vertex_normals()

o3d.visualization.draw_geometries([mesh_o3d], window_name="Mesh Viewer")