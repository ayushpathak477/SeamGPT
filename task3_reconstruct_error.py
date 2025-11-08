import os
import numpy as np
import matplotlib.pyplot as plt
import trimesh

output_dir = "output"
obj_names = [f.replace("_minmax_quantized.npy", "") for f in os.listdir(output_dir) if f.endswith("_minmax_quantized.npy")]
os.makedirs("plots", exist_ok=True)

n_bins = 1024

for obj in obj_names:
    print(f"\n=== Reconstructing: {obj} ===")

    vertices = trimesh.load(f"data/{obj}.obj").vertices

    # Min-Max reconstruction
    quantized = np.load(f"{output_dir}/{obj}_minmax_quantized.npy")
    meta = np.load(f"{output_dir}/{obj}_minmax_meta.npy", allow_pickle=True).item()

    v_min, v_max = meta['v_min'], meta['v_max']
    dequantized = quantized / (n_bins - 1)
    reconstructed = dequantized * (v_max - v_min) + v_min

    mse = np.mean((vertices - reconstructed) ** 2)
    mae = np.mean(np.abs(vertices - reconstructed))
    print(f"[Min-Max] MSE: {mse:.8f}, MAE: {mae:.8f}")

    # Unit Sphere reconstruction
    quantized = np.load(f"{output_dir}/{obj}_unitsphere_quantized.npy")
    meta = np.load(f"{output_dir}/{obj}_unitsphere_meta.npy", allow_pickle=True).item()

    center = meta['center']
    max_dist = meta['max_dist']
    unit_sphere_min = meta['unit_sphere_min']
    unit_sphere_max = meta['unit_sphere_max']

    unit_dequantized = quantized / (n_bins - 1)
    unit_reconstructed = unit_dequantized * (unit_sphere_max - unit_sphere_min) + unit_sphere_min
    unit_reconstructed = unit_reconstructed * max_dist + center

    mse_unit = np.mean((vertices - unit_reconstructed) ** 2)
    mae_unit = np.mean(np.abs(vertices - unit_reconstructed))
    print(f"[Unit Sphere] MSE: {mse_unit:.8f}, MAE: {mae_unit:.8f}")

    axis_labels = ['X', 'Y', 'Z']
    axis_mse_minmax = np.mean((vertices - reconstructed) ** 2, axis=0)
    axis_mse_unit = np.mean((vertices - unit_reconstructed) ** 2, axis=0)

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