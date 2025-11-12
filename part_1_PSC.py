# PART 1: GI Polyp Classification Training (Kvasir) - With Fuzzy Ensemble, Uncertainty, Visualization
# Author: Kethan
# ---
# This file covers: Dataset loading, preprocessing, ensemble modeling, fuzzy aggregation, uncertainty estimation, hyperparameter tuning and extensive visualization.
# Libraries: PyTorch, torchvision, albumentations, scikit-learn, matplotlib, seaborn

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Dataset Download & Preprocessing
# Kvasir Polyp Dataset (Images & Masks)
# Download link (commented): https://datasets.simula.no/kvasir/
DATA_DIR = 'kvasir-dataset-path'  # Update to actual path or mount Google Drive

class PolypDataset(Dataset):
    """
    Custom Dataset for Kvasir Polyp images. Handles augmentations and returns image-label tensor pairs.
    """
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.images = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        self.labels = ... # Assign labels
        self.transform = transform
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        image = ... # Load image using PIL or cv2
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# Augmentation pipeline
train_transform = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(),
    A.RandomBrightnessContrast(),
    A.Normalize(),
    ToTensorV2()
])

# Load datasets
train_set = PolypDataset(DATA_DIR+'/images/train', transform=train_transform)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

# 2. Attention-based Model Definitions
# Example: ResNet50 + CBAM, DenseNet121 + CBAM, EfficientNet + CBAM, ViT with attention
# Use pretrained weights, replace last layers for polyp classification
class CBAM(nn.Module):
    # CBAM implementation
    def __init__(self, in_channels):
        super(CBAM, self).__init__()
        ... # Channel and Spatial Attention blocks
    def forward(self, x):
        ... # Sequence of channel and spatial attention
        return x

class ResNet50_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = models.resnet50(pretrained=True)
        # Replace final layer
        base.fc = nn.Linear(base.fc.in_features, num_classes)
        self.base = base
        self.cbam = CBAM(2048)
    def forward(self, x):
        x = self.base(x)
        x = self.cbam(x)
        return x

# Repeat similar for DenseNet, EfficientNet, ViT as needed

# Instantiate models
models_list = [ResNet50_CBAM(num_classes=2), ...]

# 3. Ensemble Training Loop With MC Dropout (Uncertainty)
def train_epoch(model, loader, optimizer, criterion):
    # Train for one epoch per model
    ... # Standard training loop

def validate(models_list, loader):
    # Validation loop with ensemble predictions
    ... # MC Dropout for uncertainty
    # Return probabilities and predictions

# 4. Fuzzy Minkowski Aggregation Function (Novelty)
def fuzzy_minkowski_fusion(probs_matrix, r=2):
    """
    Fuzzy ensemble fusion using Minkowski distance for improved uncertainty estimation.
    Args:
      probs_matrix: NxM matrix (N models, M samples)
      r: Distance parameter
    Returns: Ensemble fused probabilities
    """
    ... # Calculate fuzzy Minkowski fusion
    return fused_probs

# 5. Hyperparameter Grid (Tune dropout, learning rate, r)
hyperparams = {
    'dropout': [0.3, 0.5],
    'learning_rate': [1e-3, 5e-4],
    'r': [2, 3, 4]
    # Add more as needed
}

# 6. Visualization Utilities
# a. Accuracy/Loss curves
# b. Uncertainty distribution
# c. Individual model vs ensemble
# d. Confusion matrix, heatmap
# e. t-SNE/UMAP of features

def plot_metrics(...):
    ... # plt code for training history

def plot_uncertainty(...):
    ... # plt code for uncertainty distribution histogram

def plot_confusion_matrix(...):
    ... # plt/seaborn heatmap for confusion matrix

# 7. Main Training & Evaluation Loop (Multiple Runs for Best Results)
# Save best ensemble checkpoints & metrics. Avoid unnecessary print, use clear comments.

for run in range(5):  # 5 runs for robust results
    # Setup models, optimizer, train
    ... # Training logic
    # Validate and aggregate
    ... # Fuzzy ensemble & uncertainty
    # Visualize training stats, confusion matrix, uncertainty
    ... # Matplotlib and seaborn visualizations
    # Save weights (optional)
    ...

# End of Part 1
# ---
# Output: Saved model checkpoints, metrics, and plots for all stages (viewable in Colab or local notebook)
