# Hybrid PointNet Transformer for 3D Medical Image Segmentation

**Zhao, Yiping and Liu, Yuqi**
*Hong Kong University of Science and Technology*

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A deep learning framework for 3D medical image segmentation using a novel Hybrid PointNet Transformer architecture. This project achieves **95.67% Dice score** and **91.48% mIoU** on liver segmentation from CT scans by combining the strengths of PointNet's hierarchical local feature extraction and Transformer's global attention mechanisms.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
- [Model Architecture Details](#model-architecture-details)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Results](#results)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## Overview

This project presents a hybrid deep learning architecture that combines:
- **PointNet** for hierarchical local feature extraction from 3D point clouds
- **Transformer** for capturing global context and long-range dependencies
- **Point Transformer** blocks for refined feature propagation in decoder

The model achieves state-of-the-art performance on 3D medical image segmentation tasks by effectively processing CT scans converted to point cloud representations.

## Architecture

### Model Overview

The Hybrid PointNetTransformer combines Set Abstraction layers, Transformer Blocks, Point Transformer modules, and Feature Propagation to achieve robust 3D medical segmentation.

![Model Overview](Model_Overview.png)

The architecture follows an encoder-decoder structure with skip connections across 4 hierarchical layers, enabling multi-scale feature extraction and precise point-wise segmentation.

### Detailed Component Structures

![Detailed Structure](detailed_structure.png)

**Key Encoder Components:**
- **(a) Learned Sampling**: Adaptively selects important points using MLP-based scoring and multinomial sampling
- **(b) Set Abstraction (SA)**: KNN grouping followed by MLP feature extraction and max pooling
- **(c) Transformer Block**: Multi-head attention with position encoding and feed-forward network for global context

### Point Transformer Block

![PointTransformer Block](PointTransformer_block.png)

The Point Transformer Block uses position-aware self-attention with local KNN grouping to capture geometric relationships and refine features during upsampling.

### Key Components

**Set Abstraction (SA) Module:**
```
Input Points → Learned Sampling → KNN Grouping → MLP → Max Pooling → Features
```

**Transformer Block:**
```
Features → Position Encoding → Multi-Head Attention → LayerNorm → FFN → Output
```

**Point Transformer Layer:**
```
Features → Q,K,V Projection → KNN Grouping → Position Encoding →
Attention Weights → Weighted Aggregation → Output
```

**Feature Propagation (FP) Module:**
```
Low-res Features + High-res Features → Interpolation → Concatenation → MLP → Output
```

## Features

- **Hybrid Architecture**: Combines PointNet's hierarchical feature extraction with Transformer's global attention
- **Learned Point Sampling**: Adaptive sampling based on feature importance
- **Position-aware Attention**: Point Transformer layers with geometric position encoding
- **Multi-scale Feature Fusion**: Skip connections with feature propagation for dense prediction
- **Comprehensive Training Pipeline**: Includes data augmentation, class weighting, and learning rate scheduling
- **Extensive Evaluation Metrics**: Accuracy, F1-score, Precision, Recall, mIoU, and Dice score
- **3D Visualization**: Tools for visualizing point clouds and segmentation results

## Installation

### Prerequisites
- Python 3.7+
- CUDA 10.2+ (for GPU support)

### Setup Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/hybrid-pointnet-transformer.git
cd hybrid-pointnet-transformer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```txt
torch>=1.9.0
numpy>=1.19.0
pandas>=1.2.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
nibabel>=3.2.0
scikit-image>=0.18.0
trimesh>=3.9.0
open3d>=0.13.0
plotly>=5.0.0
tqdm>=4.60.0
```

## Dataset Preparation

### Data Source
The project uses CT scan data from the [3D-IRCADb dataset](https://drive.google.com/drive/folders/1HqEgzS8BV2c7xYNrZdEAnrHk7osJJ--2).

### Data Format
- **Input**: NIfTI format CT scans (`.nii` or `.nii.gz`)
- **Labels**: NIfTI format segmentation masks with liver annotations

### Preprocessing Pipeline

1. **Convert CT scans to point clouds**:

```python
python "CT to pointcloud.py"
```

**Configuration parameters**:
```python
threshold = 200              # Intensity threshold for CT scan
num_points_scan = 2048      # Points sampled from CT scan
num_points_mask = 2048      # Points sampled from mask
scale = (1, 1, 2)           # Voxel spacing scale
train_ratio = 0.8           # Train/test split ratio
```

2. **Directory structure after preprocessing**:
```
data/
├── train/
│   ├── points/
│   │   ├── liver_001_points.csv
│   │   ├── liver_002_points.csv
│   │   └── ...
│   └── labels/
│       ├── liver_001_points_label.csv
│       ├── liver_002_points_label.csv
│       └── ...
└── test/
    ├── points/
    └── labels/
```

### Point Cloud Format

**Points CSV** (`*_points.csv`):
```csv
id,x,y,z
1,123.45,67.89,234.56
2,124.12,68.34,235.01
...
```

**Labels CSV** (`*_points_label.csv`):
```csv
id,label
1,0
2,1
...
```
- Label 0: Background/surrounding tissue
- Label 1: Target organ (liver)

## Usage

### Quick Start

```python
from Hybrid_PointNetTransformer import HybridPointNetTransformer
from Dataloader import get_dataloaders
from main_function import Trainer

# Initialize data loaders
data_root = "path/to/your/data"
train_loader, val_loader, test_loader = get_dataloaders(
    data_root,
    batch_size=8,
    num_workers=4
)

# Initialize model
model = HybridPointNetTransformer(num_classes=2)

# Initialize trainer
trainer = Trainer(
    model,
    train_loader,
    val_loader,
    test_loader,
    num_classes=2,
    device='cuda'
)

# Train the model
trainer.train(num_epochs=200, save_path='best_model.pt')

# Test the model
trainer.test(loader=test_loader, best_model_path='best_model.pt')
```

## Model Architecture Details

### Encoder Architecture

| Layer | Operation | Input | Output | K | Features |
|-------|-----------|-------|--------|---|----------|
| SA0 | Learned Sampling + KNN | 4096×3 | 2048×64 | 32 | 64 |
| TB0 | Transformer Block | 2048×64 | 2048×64 | - | 4 heads |
| SA1 | Learned Sampling + KNN | 2048×64 | 1024×64 | 32 | 64 |
| TB1 | Transformer Block | 1024×64 | 1024×64 | - | 4 heads |
| SA2 | Learned Sampling + KNN | 1024×64 | 512×128 | 32 | 128 |
| TB2 | Transformer Block | 512×128 | 512×128 | - | 8 heads |
| SA3 | Learned Sampling + KNN | 512×128 | 256×256 | 32 | 256 |
| TB3 | Transformer Block | 256×256 | 256×256 | - | 8 heads |
| SA4 | Learned Sampling + KNN | 256×256 | 128×512 | 32 | 512 |
| TB4 | Transformer Block | 128×512 | 128×512 | - | 8 heads |

### Decoder Architecture

| Layer | Operation | Skip Connection | Output | NSample |
|-------|-----------|----------------|--------|---------|
| FP5 | Interpolation | SA4→SA4 | 128×640 | - |
| PT5 | Point Transformer | - | 128×640 | 16 |
| FP4 | Interpolation | SA3→PT5 | 256×384 | - |
| PT4 | Point Transformer | - | 256×384 | 16 |
| FP3 | Interpolation | SA2→PT4 | 512×256 | - |
| PT3 | Point Transformer | - | 512×256 | 16 |
| FP2 | Interpolation | SA1→PT3 | 1024×192 | - |
| PT2 | Point Transformer | - | 1024×192 | 16 |
| FP1 | Interpolation | Input→PT2 | 2048×64 | - |
| PT1 | Point Transformer | - | 2048×64 | 16 |
| Head | Conv + Dropout | - | 4096×2 | - |

## Training

### Training Configuration

```python
# Hyperparameters
batch_size = 8
num_epochs = 200
learning_rate = 0.001
weight_decay = 1e-4
dropout = 0.5

# Learning rate scheduler
scheduler = StepLR(optimizer, step_size=20, gamma=0.7)

# Loss function
criterion = NLLLoss(weight=class_weights)  # Weighted cross-entropy
```

### Class Weighting

The model automatically computes class weights based on the training data distribution to handle class imbalance:

```python
weights = 1.0 / class_counts
normalized_weights = weights / weights.sum() * num_classes
```

### Training Metrics

The training loop monitors:
- Training loss
- Validation loss
- Validation accuracy
- Validation F1-score
- Validation precision
- Validation recall
- Validation mIoU (Jaccard score)
- Dice score

### Early Stopping

Best model is saved based on validation mIoU:
```python
if val_iou > best_val_iou:
    best_val_iou = val_iou
    torch.save(model.state_dict(), 'best_model.pt')
```

### Training Visualization

Training progress is automatically visualized with three subplots:
1. Training and validation loss curves
2. Accuracy and F1-score curves
3. Precision, recall, mIoU, and Dice score curves

## Evaluation

### Evaluation Metrics

The model is evaluated using comprehensive metrics:

- **Accuracy**: Overall point classification accuracy
- **Precision**: Positive predictive value
- **Recall**: Sensitivity/true positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **mIoU (Jaccard Score)**: Intersection over union
- **Dice Score**: 2×overlap / (|A| + |B|)

### Testing

```python
# Load best model and evaluate
trainer.test(loader=test_loader, best_model_path='best_model.pt')
```

### Inference Time

Measure inference speed:
```python
from main_function import measure_inference_time

example_input = torch.randn(1, 2048, 3).to("cuda")
inference_time = measure_inference_time(model, example_input)
```

## Visualization

### 3D Point Cloud Visualization

Use the provided visualization tool to view segmentation results:

```python
import pandas as pd
from Visualization_Tool import plot_predictions

# Load point cloud and predictions
points = pd.read_csv("path/to/points.csv")
labels = pd.read_csv("path/to/labels.csv")

# Visualize
plot_predictions(points.values, labels.values)
```

**Visualization features**:
- Alpha shape surface reconstruction for smooth organ visualization
- Iterative Laplacian smoothing for medical-grade quality
- Interactive 3D rotation and zoom
- Separate coloring for different anatomical structures

### Visualization Options

The tool supports:
- Point cloud scatter plots
- Alpha shape mesh reconstruction
- Smoothing iterations (adjustable)
- Custom colors and opacity
- Interactive Plotly interface

## Results

### Training Curves

![Training Curves](Training_Curves.png)

The training curves demonstrate stable convergence with consistent improvement across all metrics. The model achieves near-perfect performance after approximately 50 epochs, with validation metrics closely tracking training performance.

### Performance Metrics

**Hybrid PointNet Transformer - Test Results:**

| Metric | Value |
|--------|-------|
| Accuracy | 0.9555 (95.55%) |
| Precision | 0.9569 (95.69%) |
| Recall | 0.9555 (95.55%) |
| F1-Score | 0.9554 (95.54%) |
| mIoU (Jaccard Score) | 0.9148 (91.48%) |
| Dice Score | 0.9567 (95.67%) |
| Inference Time | 0.235s per sample |

### Comparison with Baseline

| Model | Accuracy | Precision | Recall | F1-Score | mIoU | Dice Score | Inference Time |
|-------|----------|-----------|--------|----------|------|------------|----------------|
| PointNet2 SSG | 0.7642 | 0.7523 | 0.7642 | 0.7572 | 0.6508 | 0.7652 | 4.426s |
| **Hybrid PointNet Transformer** | **0.9555** | **0.9569** | **0.9555** | **0.9554** | **0.9148** | **0.9567** | **0.235s** |
| **Improvement** | **+25.0%** | **+27.2%** | **+25.0%** | **+26.2%** | **+40.6%** | **+25.0%** | **18.8× faster** |

### Key Achievements

- **Superior Segmentation Accuracy**: Achieved 95.67% Dice score and 91.48% mIoU, significantly outperforming the baseline PointNet2 model
- **Robust Performance**: Consistent metrics across accuracy, precision, and recall demonstrate balanced performance
- **Dramatic Speed Improvement**: Reduced inference time from 4.426s to 0.235s (18.8× speedup), enabling real-time clinical applications
- **Stable Training**: Smooth convergence without overfitting, as evidenced by aligned training and validation curves

## File Structure

```
.
├── CT to pointcloud.py          # Convert NIfTI to point clouds
├── Dataloader.py                # Main data loader
├── Dataloader_utils.py          # Dataset class implementation
├── Hybrid_PointNetTransformer.py # Main model architecture
├── PointNet2ssg.py              # Baseline PointNet2 model
├── main_function.py             # Training and evaluation
├── Visualization_Tool.py        # 3D visualization utilities
├── Hybrid_PointNetTransformer.ipynb # Jupyter notebook demo
├── README.txt                   # Original instructions
└── README.md                    # This file
```

## Model Components

### Set Abstraction Module
- **Learned Sampling**: Adaptive point selection based on feature importance
- **KNN Grouping**: Local neighborhood aggregation
- **MLP Processing**: Feature transformation
- **Max Pooling**: Permutation-invariant aggregation

### Transformer Block
- **Multi-head Self-Attention**: Global context modeling
- **Position Encoding MLP**: Geometric position embedding
- **Feed-Forward Network**: Non-linear feature transformation
- **Layer Normalization**: Training stability

### Point Transformer Layer
- **Query-Key-Value Attention**: Position-aware attention mechanism
- **Local Grouping**: KNN-based neighborhood selection
- **Position Encoding**: Relative position embedding
- **Shared Weights**: Efficient attention computation

### Feature Propagation Module
- **Interpolation**: Inverse distance weighted interpolation
- **Skip Connections**: Multi-scale feature fusion
- **MLP Refinement**: Feature enhancement

## Customization

### Adjusting Model Capacity

To handle different point cloud sizes, modify the architecture:

```python
# For 8192 points
self.sa0 = SetAbstraction(npoint=4096, k=32, ...)

# For 2048 points
self.sa0 = SetAbstraction(npoint=1024, k=32, ...)
```

### Multi-class Segmentation

For more than 2 classes:

```python
num_classes = 4  # Example: background + 3 organs
model = HybridPointNetTransformer(num_classes=num_classes)
```

### Hyperparameter Tuning

Key hyperparameters to experiment with:
- `k`: Number of nearest neighbors (default: 32)
- `nsample`: Points per local region in Point Transformer (default: 16)
- `num_heads`: Transformer attention heads (default: 4-8)
- `d_model`: Feature dimensions (default: 64-512)

## Troubleshooting

### Common Issues

**1. Out of Memory (OOM)**
```python
# Reduce batch size
batch_size = 4

# Reduce number of points
num_points = 2048
```

**2. Dimension Mismatch**
- Ensure point clouds have exactly the specified number of points
- Check that feature dimensions match between encoder and decoder

**3. Slow Training**
- Enable pin_memory in DataLoader
- Use multiple workers for data loading
- Verify CUDA is properly installed

**4. Poor Convergence**
- Adjust learning rate
- Increase number of epochs
- Check class balance and adjust weights
- Verify data normalization

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{zhao2025hybrid,
  title={Hybrid PointNet Transformer for 3D Medical Image Segmentation},
  author={Zhao, Yiping and Liu, Yuqi},
  year={2025},
  institution={Hong Kong University of Science and Technology}
}
```

## References

1. Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas: "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space." arXiv:1706.02413
2. Hengshuang Zhao, Li Jiang, Jiaya Jia, Philip Torr, Vladlen Koltun: "Point Transformer." arXiv:2012.09164
3. Vaswani, A., et al. "Attention Is All You Need." NeurIPS 2017.
4. 3D-IRCADb Database: https://www.ircad.fr/research/3d-ircadb-01/

## Acknowledgments

- PointNet++ implementation inspired by the original paper (Qi et al., 2017)
- Point Transformer architecture adapted from Zhao et al. (2021)
- 3D-IRCADb dataset for providing CT scan data
- PyTorch team for the deep learning framework
- Hong Kong University of Science and Technology for research support

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Authors

**Zhao, Yiping** and **Liu, Yuqi**
Hong Kong University of Science and Technology

## Contact

For questions or collaborations, please open an issue on GitHub.

---

**Note**: This is a research project. Please ensure compliance with medical data regulations and ethics guidelines when using this code with clinical data.
