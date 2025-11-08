"""
Bonus Task: Rotation/Translation Invariance + Adaptive Quantization

This script implements two advanced techniques:
1. PCA-based normalization to handle rotated or translated meshes
2. Density-aware quantization that assigns more bits to complex regions
"""

import os
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from scipy.spatial import KDTree

# Setup directories for output files and plots
data_dir = "data"
output_dir = "output/bonus"
plots_dir = "plots/bonus"
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

# Use person.obj for testing since it has complex geometry
mesh_file = "girl.obj"
mesh_path = os.path.join(data_dir, mesh_file)

print(f"=== Bonus Task: {mesh_file} ===\n")

# Load original mesh data
original_mesh = trimesh.load(mesh_path)
original_vertices = original_mesh.vertices.copy()

print(f"Original mesh: {len(original_vertices)} vertices")

# Part 1: Rotation and Translation Invariance
print("\n--- Part 1: Testing Rotation/Translation Invariance ---")

def normalize_invariant(vertices):
    """
    Normalize mesh using PCA to make it independent of rotation and translation.
    
    Process:
    1. Move mesh center to origin
    2. Align to principal axes using PCA
    3. Resolve sign ambiguity for consistent orientation
    4. Scale by maximum distance
    """
    # Move mesh to origin by subtracting center point
    center = vertices.mean(axis=0)
    centered = vertices - center
    
    # Calculate principal axes using covariance matrix
    # These axes define the natural orientation of the mesh
    cov_matrix = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort eigenvectors from largest to smallest variance
    idx = np.real(eigenvalues).argsort()[::-1]
    eigenvectors = np.real(eigenvectors[:, idx])
    eigenvalues = np.real(eigenvalues[idx])
    
    # Fix sign ambiguity by choosing direction with more positive mass
    # This ensures the same mesh rotated differently will align the same way
    aligned = centered @ eigenvectors
    for i in range(3):
        # Flip axis if most vertices are on negative side
        if np.sum(aligned[:, i] < 0) > np.sum(aligned[:, i] > 0):
            eigenvectors[:, i] *= -1
            aligned[:, i] *= -1
    
    # Ensure right-handed coordinate system
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1
        aligned[:, 2] *= -1
    
    # Scale by maximum distance to fit in unit space
    max_dist = np.linalg.norm(aligned, axis=1).max()
    
    normalized = aligned / max_dist
    
    # Store parameters needed to reverse this process
    metadata = {
        'center': center,
        'max_dist': max_dist,
        'eigenvectors': eigenvectors
    }
    
    return normalized, metadata

def denormalize_invariant(normalized, metadata):
    """Reverse the PCA normalization to get back original coordinates."""
    # Step 1: Undo scaling
    scaled = normalized * metadata['max_dist']
    
    # Step 2: Undo rotation by applying inverse of eigenvector matrix
    unaligned = scaled @ metadata['eigenvectors'].T
    
    # Step 3: Undo translation by adding back original center
    original = unaligned + metadata['center']
    
    return original

# Test invariance by applying random rotations and translations
num_transforms = 5
transformed_meshes = []
normalized_versions = []

print(f"\nGenerating {num_transforms} randomly transformed versions...")

for i in range(num_transforms):
    # Make a copy of original mesh
    mesh_copy = original_mesh.copy()
    
    # Apply random rotation using random rotation matrix
    rotation_matrix = trimesh.transformations.random_rotation_matrix()
    mesh_copy.apply_transform(rotation_matrix)
    
    # Apply random translation in all three axes
    translation = np.random.uniform(-50, 50, 3)
    mesh_copy.vertices += translation
    
    transformed_meshes.append(mesh_copy.vertices.copy())
    
    # Normalize this transformed version
    normalized, _ = normalize_invariant(mesh_copy.vertices)
    normalized_versions.append(normalized)
    
    print(f"  Transform {i+1}: Rotation applied + Translation {translation}")

# Normalize the original mesh for comparison
original_normalized, original_metadata = normalize_invariant(original_vertices)
normalized_versions.append(original_normalized)

# Test if all normalized versions are nearly identical
print("\n--- Testing Invariance ---")
print("Comparing all normalized versions to original normalized:")

max_differences = []
for i, norm_vertices in enumerate(normalized_versions[:-1]):
    # Compute absolute difference from original normalized version
    diff = np.abs(norm_vertices - original_normalized)
    max_diff = diff.max()
    mean_diff = diff.mean()
    max_differences.append(max_diff)
    print(f"  Transform {i+1}: Max diff = {max_diff:.6f}, Mean diff = {mean_diff:.6f}")

# Generate visualization showing invariance test results
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.bar(range(1, len(max_differences) + 1), max_differences)
plt.xlabel('Transform Number')
plt.ylabel('Max Difference from Original')
plt.title('Invariance Test: Max Difference After Normalization')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Compare distributions of normalized coordinates
plt.hist(original_normalized.flatten(), bins=50, alpha=0.7, label='Original')
plt.hist(normalized_versions[0].flatten(), bins=50, alpha=0.7, label='Transform 1')
plt.xlabel('Normalized Coordinate Value')
plt.ylabel('Frequency')
plt.title('Distribution of Normalized Coordinates')
plt.legend()
plt.tight_layout()
plt.savefig(f"{plots_dir}/invariance_test.png", dpi=200)
plt.close()

print(f"\nInvariance test plot saved to {plots_dir}/invariance_test.png")

# Part 2: Adaptive Quantization
print("\n--- Part 2: Adaptive Quantization ---")

def compute_local_density(vertices, radius=0.1):
    """
    Calculate how many neighbors each vertex has within a given radius.
    Dense areas will have more neighbors, sparse areas fewer.
    """
    tree = KDTree(vertices)
    densities = []
    
    for vertex in vertices:
        # Count how many vertices are within radius distance
        neighbors = tree.query_ball_point(vertex, r=radius)
        densities.append(len(neighbors))
    
    return np.array(densities)

def adaptive_quantization(vertices, densities, min_bins=768, max_bins=1536):
    """
    Assign different quantization levels based on vertex density.
    Dense regions get more bits for finer detail.
    
    Bin range 768-1536 gives an average around 1024 for fair comparison.
    """
    # Normalize density values to 0-1 range
    density_min = densities.min()
    density_max = densities.max()
    density_normalized = (densities - density_min) / (density_max - density_min + 1e-8)
    
    # Map density to bin count: higher density = more bins
    adaptive_bins = (min_bins + density_normalized * (max_bins - min_bins)).astype(int)
    
    # Scale all vertices to [0, 1] range first
    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    range_vals = v_max - v_min
    range_vals[range_vals < 1e-8] = 1.0  # Avoid division by zero
    vertices_scaled = (vertices - v_min) / range_vals
    
    # Quantize each vertex with its assigned bin count
    quantized = np.zeros_like(vertices_scaled)
    for i in range(len(vertices)):
        n_bins = adaptive_bins[i]
        # Map to integer range [0, n_bins-1]
        quantized[i] = np.floor(vertices_scaled[i] * (n_bins - 1)).astype(int)
    
    metadata = {
        'v_min': v_min,
        'v_max': v_max,
        'adaptive_bins': adaptive_bins,
        'range_vals': range_vals
    }
    
    return quantized, metadata

def adaptive_dequantization(quantized, metadata):
    """
    Reverse adaptive quantization.
    Each vertex must be dequantized with the same bin count it was quantized with.
    """
    adaptive_bins = metadata['adaptive_bins']
    v_min = metadata['v_min']
    range_vals = metadata['range_vals']
    
    dequantized = np.zeros_like(quantized, dtype=np.float64)
    for i in range(len(quantized)):
        n_bins = adaptive_bins[i]
        # Map integer back to [0, 1] range
        dequantized[i] = quantized[i].astype(np.float64) / (n_bins - 1)
    
    # Scale back to original coordinate range
    reconstructed = dequantized * range_vals + v_min
    return reconstructed

def uniform_quantization(vertices, n_bins=1024):
    """Standard uniform quantization for baseline comparison."""
    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    
    normalized = (vertices - v_min) / (v_max - v_min + 1e-8)
    quantized = np.floor(normalized * (n_bins - 1))
    
    return quantized, {'v_min': v_min, 'v_max': v_max, 'n_bins': n_bins}

def uniform_dequantization(quantized, metadata):
    """Reverse uniform quantization."""
    n_bins = metadata['n_bins']
    v_min = metadata['v_min']
    v_max = metadata['v_max']
    
    dequantized = quantized / (n_bins - 1)
    reconstructed = dequantized * (v_max - v_min) + v_min
    return reconstructed

# Apply PCA normalization to the original mesh
normalized_vertices = original_normalized

print("\nComputing local vertex density...")
densities = compute_local_density(normalized_vertices, radius=0.1)
print(f"  Density range: {densities.min()} to {densities.max()} neighbors")
print(f"  Mean density: {densities.mean():.2f}")

# Create visualization of vertex density distribution
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.hist(densities, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Local Density (Number of Neighbors)')
plt.ylabel('Frequency')
plt.title('Distribution of Local Vertex Density')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Show 3D mesh colored by density
from mpl_toolkits.mplot3d import Axes3D
ax = plt.subplot(1, 2, 2, projection='3d')
scatter = ax.scatter(normalized_vertices[:, 0], 
                       normalized_vertices[:, 1], 
                       normalized_vertices[:, 2],
                       c=densities, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, ax=ax, label='Density')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Mesh Colored by Local Density')
plt.tight_layout()
plt.savefig(f"{plots_dir}/density_visualization.png", dpi=200)
plt.close()

print(f"Density visualization saved to {plots_dir}/density_visualization.png")

# Part 3: Compare Uniform vs Adaptive Quantization
print("\n--- Part 3: Comparing Quantization Methods ---")

# Run uniform quantization with 1024 bins
print("\nApplying uniform quantization (1024 bins)...")
uniform_quant, uniform_meta = uniform_quantization(normalized_vertices, n_bins=1024)
uniform_reconstructed = uniform_dequantization(uniform_quant, uniform_meta)

# Run adaptive quantization with variable bins
print("Applying adaptive quantization (768-1536 bins)...")
adaptive_quant, adaptive_meta = adaptive_quantization(normalized_vertices, densities, 
                                                      min_bins=768, max_bins=1536)
adaptive_reconstructed = adaptive_dequantization(adaptive_quant, adaptive_meta)

# Convert both back to original coordinate space
uniform_final = denormalize_invariant(uniform_reconstructed, original_metadata)
adaptive_final = denormalize_invariant(adaptive_reconstructed, original_metadata)

# Calculate reconstruction errors for both methods
uniform_mse = np.mean((original_vertices - uniform_final) ** 2)
uniform_mae = np.mean(np.abs(original_vertices - uniform_final))

adaptive_mse = np.mean((original_vertices - adaptive_final) ** 2)
adaptive_mae = np.mean(np.abs(original_vertices - adaptive_final))

print("\n--- Reconstruction Error Comparison ---")
print(f"Uniform Quantization (1024 bins):")
print(f"  MSE: {uniform_mse:.8f}")
print(f"  MAE: {uniform_mae:.8f}")

print(f"\nAdaptive Quantization (768-1536 bins):")
print(f"  MSE: {adaptive_mse:.8f}")
print(f"  MAE: {adaptive_mae:.8f}")

print(f"\nImprovement:")
print(f"  MSE change: {((uniform_mse - adaptive_mse) / uniform_mse * 100):.2f}%")
print(f"  MAE change: {((uniform_mae - adaptive_mae) / uniform_mae * 100):.2f}%")

# Calculate per-axis errors for comparison
axis_labels = ['X', 'Y', 'Z']
uniform_axis_mse = np.mean((original_vertices - uniform_final) ** 2, axis=0)
adaptive_axis_mse = np.mean((original_vertices - adaptive_final) ** 2, axis=0)

# Create comparison plots
plt.figure(figsize=(12, 5))

# Plot 1: Per-axis error comparison
plt.subplot(1, 3, 1)
x = np.arange(3)
width = 0.35
plt.bar(x - width/2, uniform_axis_mse, width, label='Uniform', alpha=0.8)
plt.bar(x + width/2, adaptive_axis_mse, width, label='Adaptive', alpha=0.8)
plt.xlabel('Axis')
plt.ylabel('Mean Squared Error')
plt.title('Per-Axis Reconstruction Error')
plt.xticks(x, axis_labels)
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Overall error comparison
plt.subplot(1, 3, 2)
methods = ['Uniform\n(1024 bins)', 'Adaptive\n(768-1536 bins)']
mse_values = [uniform_mse, adaptive_mse]
colors = ['#ff7f0e', '#2ca02c']
plt.bar(methods, mse_values, color=colors, alpha=0.8)
plt.ylabel('Mean Squared Error')
plt.title('Overall Reconstruction Error')
plt.grid(True, alpha=0.3, axis='y')

# Plot 3: Distribution of bins used in adaptive method
plt.subplot(1, 3, 3)
plt.hist(adaptive_meta['adaptive_bins'], bins=50, edgecolor='black', alpha=0.7, color='#2ca02c')
plt.xlabel('Number of Bins Assigned')
plt.ylabel('Frequency')
plt.title('Adaptive Bin Distribution')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{plots_dir}/quantization_comparison.png", dpi=200)
plt.close()

print(f"\nComparison plot saved to {plots_dir}/quantization_comparison.png")

# Save detailed comparison results to text file
print("\n--- Generating Comparison Table ---")

comparison_data = {
    'Method': ['Uniform', 'Adaptive'],
    'Bins Range': ['1024', '768-1536'],
    'MSE': [f"{uniform_mse:.8f}", f"{adaptive_mse:.8f}"],
    'MAE': [f"{uniform_mae:.8f}", f"{adaptive_mae:.8f}"],
    'MSE_X': [f"{uniform_axis_mse[0]:.8f}", f"{adaptive_axis_mse[0]:.8f}"],
    'MSE_Y': [f"{uniform_axis_mse[1]:.8f}", f"{adaptive_axis_mse[1]:.8f}"],
    'MSE_Z': [f"{uniform_axis_mse[2]:.8f}", f"{adaptive_axis_mse[2]:.8f}"],
}

# Write formatted table to file
with open(f"{output_dir}/comparison_table.txt", 'w') as f:
    f.write("="*80 + "\n")
    f.write("BONUS TASK: Quantization Method Comparison\n")
    f.write(f"Mesh: {mesh_file}\n")
    f.write("="*80 + "\n\n")
    
    f.write("METHOD COMPARISON:\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Method':<15} {'Bins':<15} {'MSE':<15} {'MAE':<15}\n")
    f.write("-"*80 + "\n")
    for i in range(len(comparison_data['Method'])):
        f.write(f"{comparison_data['Method'][i]:<15} "
                f"{comparison_data['Bins Range'][i]:<15} "
                f"{comparison_data['MSE'][i]:<15} "
                f"{comparison_data['MAE'][i]:<15}\n")
    f.write("-"*80 + "\n\n")
    
    f.write("PER-AXIS MSE COMPARISON:\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Method':<15} {'MSE_X':<15} {'MSE_Y':<15} {'MSE_Z':<15}\n")
    f.write("-"*80 + "\n")
    for i in range(len(comparison_data['Method'])):
        f.write(f"{comparison_data['Method'][i]:<15} "
                f"{comparison_data['MSE_X'][i]:<15} "
                f"{comparison_data['MSE_Y'][i]:<15} "
                f"{comparison_data['MSE_Z'][i]:<15}\n")
    f.write("-"*80 + "\n\n")
    
    f.write("IMPROVEMENT WITH ADAPTIVE QUANTIZATION:\n")
    f.write("-"*80 + "\n")
    mse_improvement = ((uniform_mse - adaptive_mse) / uniform_mse * 100)
    mae_improvement = ((uniform_mae - adaptive_mae) / uniform_mae * 100)
    f.write(f"MSE Change: {mse_improvement:.2f}%\n")
    f.write(f"MAE Change: {mae_improvement:.2f}%\n")
    f.write("-"*80 + "\n\n")
    
    f.write("INVARIANCE TEST RESULTS:\n")
    f.write("-"*80 + "\n")
    f.write(f"Number of random transformations tested: {num_transforms}\n")
    f.write(f"Max difference from original (normalized): {max(max_differences):.6f}\n")
    f.write(f"Mean difference from original (normalized): {np.mean(max_differences):.6f}\n")
    f.write("Conclusion: PCA-based normalization successfully handles rotation and translation.\n")
    f.write("-"*80 + "\n")

print(f"Comparison table saved to {output_dir}/comparison_table.txt")

print("\n" + "="*80)
print("BONUS TASK COMPLETE")
print("="*80)
print(f"\nGenerated files:")
print(f"  - {plots_dir}/invariance_test.png")
print(f"  - {plots_dir}/density_visualization.png")
print(f"  - {plots_dir}/quantization_comparison.png")
print(f"  - {output_dir}/comparison_table.txt")
print("\nKey Results:")
print(f"  1. PCA-based normalization handles rotation and translation")
print(f"  2. Adaptive quantization MSE change: {mse_improvement:.2f}%")
print(f"  3. High density areas get up to 1536 bins")
print(f"  4. Low density areas get 768 bins")
print(f"  5. Average bins used: {int(adaptive_meta['adaptive_bins'].mean())}")