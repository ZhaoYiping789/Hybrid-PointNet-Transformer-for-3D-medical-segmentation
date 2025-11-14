import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, random_split
from Dataloader_utils import CTPointCloudDataset
def get_dataloaders(data_root, batch_size=8, num_workers=0, val_split=0.15, num_points=2048):
    """
    Args:
        data_root (str): Root directory containing 'train' and 'test' folders.
        batch_size (int): How many samples per batch to load.
        num_workers (int): How many subprocesses to use for data loading.
        val_split (float): Proportion of training data to use for validation.
        num_points (int): Number of points to sample from each point cloud.

    Returns:
        train_loader, val_loader, test_loader
    """
    # Paths
    train_points = os.path.join(data_root, 'train', 'points')
    train_labels = os.path.join(data_root, 'train', 'labels')
    test_points = os.path.join(data_root, 'test', 'points')
    test_labels = os.path.join(data_root, 'test', 'labels')

    # Create datasets
    full_train_dataset = CTPointCloudDataset(train_points, train_labels, num_points=num_points)

    # Debugging: Print the total number of training samples
    print(f"[DEBUG] Total training samples: {len(full_train_dataset)}")

    # Calculate validation size
    total_train = len(full_train_dataset)
    val_size = int(total_train * val_split)
    train_size = total_train - val_size

    # Debugging: Print split sizes
    print(f"[DEBUG] Training size: {train_size}, Validation size: {val_size}")

    # Ensure that train_size and val_size are positive
    assert train_size > 0, f"Training size is {train_size}. Adjust 'val_split' or check dataset."
    assert val_size > 0, f"Validation size is {val_size}. Adjust 'val_split' or check dataset."

    # Split the dataset
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size],
                                            generator=torch.Generator().manual_seed(42))

    # Create test dataset with the same downsampling
    test_dataset = CTPointCloudDataset(test_points, test_labels, num_points=num_points)

    # Debugging: Print totals
    print(f"[DEBUG] Total test samples: {len(test_dataset)}")

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)

    return train_loader, val_loader, test_loader