import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd



class CTPointCloudDataset(Dataset):
    def __init__(self, points_dir, labels_dir, transform=None, num_points=2048):
        """
        Args:
            points_dir (str): Directory with all the point cloud CSV files.
            labels_dir (str): Directory with all the label CSV files.
            transform (callable, optional): Optional transform to be applied on a sample.
            num_points (int): Number of points to sample from each point cloud.
        """
        self.points_dir = points_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.num_points = num_points

        # List all point files
        self.point_files = sorted([f for f in os.listdir(points_dir) if f.endswith('_points.csv')])
        self.label_files = sorted([f for f in os.listdir(labels_dir) if f.endswith('_points_label.csv')])

        # Debugging: Print the number of files found
        print(f"[DEBUG] Number of point files in {points_dir}: {len(self.point_files)}")
        print(f"[DEBUG] Number of label files in {labels_dir}: {len(self.label_files)}")

        # Debugging: Print sample file names if available
        if self.point_files:
            print(f"[DEBUG] Sample point file: {self.point_files[0]}")
        if self.label_files:
            print(f"[DEBUG] Sample label file: {self.label_files[0]}")

        # Ensure that each point file has a corresponding label file
        assert len(self.point_files) == len(self.label_files), "Mismatch between points and labels files."

        for p_file, l_file in zip(self.point_files, self.label_files):
            # Update the replacement to match '_points_label.csv'
            p_sample = p_file.replace('_points.csv', '')
            l_sample = l_file.replace('_points_label.csv', '')
            assert p_sample == l_sample, \
                f"Mismatched file pair: {p_file} and {l_file}"

        if len(self.point_files) == 0:
            print("[WARNING] No files found in the dataset directories.")

    def __len__(self):
        return len(self.point_files)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        point_path = os.path.join(self.points_dir, self.point_files[idx])
        label_path = os.path.join(self.labels_dir, self.label_files[idx])

        # Load points
        points_df = pd.read_csv(point_path)
        labels_df = pd.read_csv(label_path)
        # Expecting columns: ['id', 'x', 'y', 'z']
        points = points_df[['x', 'y', 'z']].values  # Shape: [N, 3]
        labels = labels_df['label'].values  # Assuming labels are in the same CSV. Adjust if different.

        # Normalize the point cloud
        points = self.pc_normalize(points)

        # Downsample to self.num_points
        if points.shape[0] >= self.num_points:
            indices = np.random.choice(points.shape[0], self.num_points, replace=False)
        else:
            # If there are fewer points than desired, pad with duplicate points
            indices = np.random.choice(points.shape[0], self.num_points, replace=True)
            print(f"[WARNING] Sample {idx} has fewer points than {self.num_points}. Duplicating points.")

        points = points[indices]
        labels = labels[indices]

        # Convert to tensors
        points = torch.from_numpy(points).float()  # [num_points, 3]
        labels = torch.from_numpy(labels).long()    # [num_points,]

        sample = {'points': points, 'labels': labels}

        if self.transform:
            sample = self.transform(sample)

        return sample

    @staticmethod
    def pc_normalize(pc):
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        furthest_distance = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        pc = pc / furthest_distance
        return pc