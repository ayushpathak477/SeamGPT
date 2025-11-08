import os
import numpy as np
import matplotlib.pyplot as plt
import trimesh

# Get list of mesh names from saved quantized files
output_dir = "output"
obj_names = [f.replace("_minmax_quantized.npy", "") for f in os.listdir(output_dir) if f.endswith("_minmax_quantized.npy")]
os.makedirs("plots", exist_ok=True)

n_bins = 1024

for obj in obj_names:
    print(f"\n=== Reconstructing: {obj} ===")

    # Load original mesh vertices for comparison
    vertices = trimesh.load(f"data/{obj}.obj").vertices

    # Load Min-Max quantized data and normalization parameters
    quantized = np.load(f"{output_dir}/{obj}_minmax_quantized.npy")
    meta = np.load(f"{output_dir}/{obj}_minmax_meta.npy", allow_pickle=True).item()

    # Dequantize: convert integers back to [0, 1] range
    v_min, v_max = meta['v_min'], meta['v_max']
    dequantized = quantized / (n_bins - 1)
    
    # Denormalize: scale back to original coordinate range
    reconstructed = dequantized * (v_max - v_min) + v_min

    # Calculate reconstruction error for Min-Max method
    mse = np.mean((vertices - reconstructed) ** 2)
    mae = np.mean(np.abs(vertices - reconstructed))
    print(f"[Min-Max] MSE: {mse:.8f}, MAE: {mae:.8f}")

    # Load Unit Sphere quantized data and parameters
    quantized = np.load(f"{output_dir}/{obj}_unitsphere_quantized.npy")
    meta = np.load(f"{output_dir}/{obj}_unitsphere_meta.npy", allow_pickle=True).item()

    center = meta['center']
    max_dist = meta['max_dist']
    unit_sphere_min = meta['unit_sphere_min']
    unit_sphere_max = meta['unit_sphere_max']

    # Reverse the Unit Sphere normalization process
    unit_dequantized = quantized / (n_bins - 1)
    unit_reconstructed = unit_dequantized * (unit_sphere_max - unit_sphere_min) + unit_sphere_min
    unit_reconstructed = unit_reconstructed * max_dist + center

    # Calculate reconstruction error for Unit Sphere method
    mse_unit = np.mean((vertices - unit_reconstructed) ** 2)
    mae_unit = np.mean(np.abs(vertices - unit_reconstructed))
    print(f"[Unit Sphere] MSE: {mse_unit:.8f}, MAE: {mae_unit:.8f}")

    # Calculate per-axis errors for visualization
    axis_labels = ['X', 'Y', 'Z']
    axis_mse_minmax = np.mean((vertices - reconstructed) ** 2, axis=0)
    axis_mse_unit = np.mean((vertices - unit_reconstructed) ** 2, axis=0)

    # Create bar chart comparing errors across axes
    plt.figure(figsize=(8, 4))
    x = np.arange(3)
    plt.bar(x - 0.15, axis_mse_minmax, width=0.3, label='Min-Max')
    plt.bar(x + 0.15, axis_mse_unit, width=0.3, label='Unit Sphere')
    plt.xticks(x, axis_labels)
    plt.ylabel('Mean Squared Error')
    plt.title(f'Reconstruction Error per Axis: {obj}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/reconstruction_error_{obj}.png", dpi=200)
    plt.close()

print("\nTask 3 complete. Reconstruction error plots saved in 'plots/' folder.")
