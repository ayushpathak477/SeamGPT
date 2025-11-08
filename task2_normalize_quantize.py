import os
import numpy as np
import trimesh

# Get list of all .obj mesh files in the data directory
data_dir = "data"
obj_files = [f for f in os.listdir(data_dir) if f.endswith(".obj")]
n_bins = 1024

# Create output directory if it doesn't exist
os.makedirs("output", exist_ok=True)

for obj in obj_files:
    mesh_path = os.path.join(data_dir, obj)
    print(f"\n=== Processing: {obj} ===")
    mesh = trimesh.load(mesh_path)
    vertices = mesh.vertices

    # Apply Min-Max normalization to scale vertices to [0, 1] range
    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    normalized = (vertices - v_min) / (v_max - v_min)

    # Quantize normalized coordinates into discrete bins (0 to 1023)
    quantized = np.floor(normalized * (n_bins - 1)).astype(int)
    
    # Save quantized data and normalization parameters for later reconstruction
    np.save(f"output/{obj[:-4]}_minmax_quantized.npy", quantized)
    np.save(f"output/{obj[:-4]}_minmax_meta.npy", {'v_min': v_min, 'v_max': v_max})

    print(f"[Min-Max] Saved quantized data for {obj}")

    # Apply Unit Sphere normalization: center mesh and scale by max distance
    center = vertices.mean(axis=0)
    centered = vertices - center
    max_dist = np.linalg.norm(centered, axis=1).max()
    unit_sphere_normalized = centered / max_dist

    # Shift to [0, 1] range for quantization
    unit_sphere_min = unit_sphere_normalized.min(axis=0)
    unit_sphere_max = unit_sphere_normalized.max(axis=0)
    unit_sphere_shifted = (unit_sphere_normalized - unit_sphere_min) / (unit_sphere_max - unit_sphere_min)
    unit_quantized = np.floor(unit_sphere_shifted * (n_bins - 1)).astype(int)

    # Save Unit Sphere quantized data and parameters
    np.save(f"output/{obj[:-4]}_unitsphere_quantized.npy", unit_quantized)
    np.save(f"output/{obj[:-4]}_unitsphere_meta.npy", {
        'center': center, 'max_dist': max_dist,
        'unit_sphere_min': unit_sphere_min, 'unit_sphere_max': unit_sphere_max
    })

    print(f"[Unit Sphere] Saved quantized data for {obj}")

print("\nTask 2 complete. Quantized files saved in 'output/' folder.")

