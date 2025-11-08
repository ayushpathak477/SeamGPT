# SeamGPT - Mesh Normalization, Quantization, and Error Analysis

## Overview

3D mesh preprocessing pipeline covering normalization, quantization, and error analysis for the SeamGPT workflow.

**Total Marks: 100** (Tasks 1-3) + 30 (Bonus)

## Project Structure

```
SeamGPT/
├── data/                          # Input meshes (.obj)
├── plots/                         # Error analysis plots
│   └── bonus/                     
├── output/                        # Processed outputs (.npy)
│   └── bonus/                     
├── task1_load_mesh.py            
├── task2_normalize_quantize.py   
├── task3_reconstruct_error.py    
├── bonus_task_invariance_adaptive.py  
└── README.md                     
```

## Requirements

```bash
pip install trimesh numpy matplotlib open3d scipy
```

## Tasks

### Task 1: Load and Inspect (20 marks)

Loads `branch.obj` and displays basic stats + 3D visualization.

```bash
python task1_load_mesh.py
```

### Task 2: Normalize and Quantize (40 marks)

Applies two normalization methods to all meshes:
- **Min-Max**: Scales to [0,1]
- **Unit Sphere**: Centers and scales by max distance

Quantizes to 1024 bins and saves to `output/`.

```bash
python task2_normalize_quantize.py
```

### Task 3: Reconstruct and Measure Error (40 marks)

Reverses quantization, computes MSE/MAE, generates comparison plots.

```bash
python task3_reconstruct_error.py
```

### Bonus: Invariance + Adaptive Quantization (30 marks)

**Part 1:** PCA-based normalization for rotation/translation invariance  
**Part 2:** Density-aware adaptive quantization (768-1536 bins)

```bash
python bonus_task_invariance_adaptive.py
```

**Results:**
- Perfect invariance (0.000000 error across 5 random transforms)
- Adaptive quantization competitive but slightly worse on organic meshes
- girl.obj: -19.42% | person.obj: -5.59%

## Key Results

### Main Tasks
- Both methods achieve MSE < 10^-6
- Min-Max generally performs better
- Low information loss with 1024 bins

### Bonus Task
- Perfect geometric invariance via PCA
- Adaptive quantization is data-dependent (works best on high-variance meshes)
- Implementation validated across multiple meshes

## Usage

```bash
# Run everything in sequence
python task1_load_mesh.py
python task2_normalize_quantize.py
python task3_reconstruct_error.py
python bonus_task_invariance_adaptive.py
```

Check `plots/` for visualizations.

## Author

Ayush - SeamGPT Assignment