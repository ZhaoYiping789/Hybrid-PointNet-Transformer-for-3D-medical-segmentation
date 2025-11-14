import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np



def square_distance(src, dst):
    """
    Calculate squared Euclidean distance between each two points.
    Args:
        src: Source points, [B, N, C]
        dst: Destination points, [B, M, C]
    Returns:
        dist: Pairwise squared distances, [B, N, M]
    """
    B, N, C = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.bmm(src, dst.permute(0, 2, 1))  # [B, N, M]
    dist += torch.sum(src ** 2, dim=-1).unsqueeze(-1)   # [B, N, 1]
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)   # [B, 1, M]
    return dist  # [B, N, M]

def index_points(points, idx):
    """
    Index points using batch-wise advanced indexing.

    Args:
        points: Input points data, [B, N, C]
        idx: Indices to index, [B, S] or [B, S, K]

    Returns:
        new_points: Indexed points data, [B, S, C] or [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    C = points.shape[2]

    if idx.dim() == 2:
        # idx: [B, S]
        S = idx.shape[1]
        # Create a batch index for each sample in the batch
        batch_indices = torch.arange(B, dtype=torch.long).to(device).view(B, 1).repeat(1, S)
        # Gather the points
        new_points = points[batch_indices, idx, :]  # [B, S, C]
    elif idx.dim() == 3:
        # idx: [B, S, K]
        S, K = idx.shape[1], idx.shape[2]
        # Create a batch index for each sample in the batch
        batch_indices = torch.arange(B, dtype=torch.long).to(device).view(B, 1, 1).repeat(1, S, K)
        # Gather the points
        new_points = points[batch_indices, idx, :]  # [B, S, K, C]
    else:
        raise IndexError("Index tensor must have 2 or 3 dimensions.")

    return new_points


def farthest_point_sample(xyz, npoint):
    """
    Farthest Point Sampling (FPS).
    Args:
        xyz: Point cloud data, [B, N, C]
        npoint: Number of points to sample
    Returns:
        centroids: Sampled point indices, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)  # Initial farthest point
    batch_indices = torch.arange(B, dtype=torch.long).to(device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)  # [B, 1, C]
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)  # [B, N]
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=1)[1]  # [B]

    return centroids  # [B, npoint]

def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Group points within a radius around each centroid.
    Args:
        radius: Radius for local region
        nsample: Maximum number of points in the local region
        xyz: All points, [B, N, C]
        new_xyz: Centroids, [B, S, C]
    Returns:
        group_idx: Grouped points indices, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    sqrdists = square_distance(new_xyz, xyz)  # [B, S, N]

    # Find points within the radius
    group_idx = sqrdists <= radius ** 2  # [B, S, N]

    # For each centroid, get the indices of points within the radius
    grouped_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat(B, S, 1)  # [B, S, N]
    group_idx = group_idx.float()
    group_idx[group_idx == 0] = N  # Placeholder for invalid points

    # Select the top `nsample` points (smallest distances)
    _, group_idx = torch.topk(group_idx, nsample, dim=-1, largest=False, sorted=False)  # [B, S, nsample]

    # Replace invalid indices (== N) with the first valid point
    group_first = group_idx[:, :, 0].unsqueeze(-1).repeat(1, 1, nsample)  # [B, S, nsample]
    mask = group_idx == N
    group_idx[mask] = group_first[mask]

    return group_idx  # [B, S, nsample]

def sample_and_group(npoint, radius, nsample, xyz, points, use_xyz=True):
    """
    Sample and group points for feature extraction.
    Args:
        npoint: Number of points to sample
        radius: Radius for local region
        nsample: Number of points to group in the local region
        xyz: Input points, [B, N, C]
        points: Input features, [B, D, N] or None
        use_xyz: Whether to include XYZ as additional features
    Returns:
        new_xyz: Sampled centroids, [B, S, C]
        new_points: Grouped and processed features, [B, C+D, nsample, S]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint)  # [B, S]
    new_xyz = index_points(xyz, fps_idx)  # [B, S, C]
    idx = query_ball_point(radius, nsample, xyz, new_xyz)  # [B, S, nsample]
    grouped_xyz = index_points(xyz, idx)  # [B, S, nsample, C]
    grouped_xyz -= new_xyz.unsqueeze(2)  # Normalize the grouped XYZ

    if points is not None:
        points = points.permute(0, 2, 1)  # [B, N, D] -> [B, D, N]
        grouped_points = index_points(points, idx)  # [B, S, nsample, D]
        new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)  # [B, S, nsample, C+D]
    else:
        new_points = grouped_xyz  # [B, S, nsample, C]

    # Permute to [B, C+D, nsample, S]
    new_points = new_points.permute(0, 3, 2, 1)

    return new_xyz, new_points  # [B, S, C], [B, C+D, nsample, S]

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all=False):
        """
        Set Abstraction Layer
        Args:
            npoint: Number of points to sample
            radius: Radius for local region
            nsample: Number of points to aggregate in each local region
            in_channel: Number of input channels (including XYZ if use_xyz=True)
            mlp: List of output sizes for MLP layers
            group_all: Whether to group all points
        """
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all

        if not self.group_all:
            self.mlp_convs = nn.ModuleList()
            self.mlp_bns = nn.ModuleList()
            last_channel = in_channel
            for out_channel in mlp:
                self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
                self.mlp_bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
        else:
            self.mlp_convs = nn.ModuleList()
            self.mlp_bns = nn.ModuleList()
            last_channel = in_channel
            for out_channel in mlp:
                self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
                self.mlp_bns.append(nn.BatchNorm1d(out_channel))
                last_channel = out_channel
                print(out_channel)
    def downsample(self, xyz):
        """
        Downsample the input point cloud using Farthest Point Sampling (FPS)
        Args:
            xyz: [B, C, N]
        Returns:
            new_xyz: [B, C, S]
        """
        # Implement FPS or any other downsampling technique
        # Placeholder: selecting first 'npoint' points
        new_xyz = xyz[:, :, :self.npoint]  # [B, C, S]
        return new_xyz

    def forward(self, xyz, points):
      """
    Forward pass for Set Abstraction Layer
    Args:
        xyz: [B, C, N] - Input point coordinates
        points: [B, C', N] or None - Input point features
    Returns:
        new_xyz: [B, C_new, S] - Downsampled point coordinates
        new_points: [B, C_new', S] - Aggregated features
      """
    # Reshape xyz for grouping
      grouped_xyz = xyz.view(xyz.shape[0], xyz.shape[2], xyz.shape[1])  # [B, C, N, 1]
      # print(f"grouped_xyz shape: {grouped_xyz.shape}")  # Debug

      if points is not None:
        points_reshaped = points  # [B, C', N, 1]
        # print(f"points_reshaped shape: {points_reshaped.shape}")  # Debug

        # Concatenate xyz and points along the channel dimension
        new_points = torch.cat([grouped_xyz, points_reshaped], dim=1)  # [B, C + C', N, 1]
        # print(f"new_points shape after concatenation: {new_points.shape}")  # Debug
      else:
        new_points = grouped_xyz  # [B, C, N, 1]
        # print(f"new_points shape (no concatenation): {new_points.shape}")  # Debug

    # --- Below this point, implement the downsampling and feature extraction ---
    # Example placeholder for downsampling (e.g., using FPS - Farthest Point Sampling)
    # new_xyz should be the downsampled coordinates, e.g., [B, C, S]
      new_xyz = self.downsample(xyz)  # Implement the downsampling logic as needed

    # Apply MLPs or other operations to new_points
      for conv, bn in zip(self.mlp_convs, self.mlp_bns):
        new_points = F.relu(bn(conv(new_points)))  # Apply Conv + BN + ReLU

    # Remove the last dimension if it's 1
      new_points = new_points.squeeze(-1)  # [B, C_new', S]

      return new_xyz, new_points


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        """
        Feature Propagation Layer
        Args:
            in_channel: Number of input channels (including concatenated features)
            mlp: List of output sizes for MLP layers
        """
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Forward pass
        Args:
            xyz1: Target points position data, [B, N, C]
            xyz2: Source points position data, [B, S, C]
            points1: Target points features, [B, D1, N]
            points2: Source points features, [B, D2, S]
        Returns:
            new_points: Updated target points features, [B, D', N]
        """
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, 1, N)  # [B, D2, N]
        else:
            # Compute distances between target and source points
            dists = square_distance(xyz1, xyz2)  # [B, N, S]
            _, idx = torch.topk(dists, 3, dim=-1, largest=False, sorted=False)  # [B, N, 3]
            dist = torch.gather(dists, 2, idx)  # [B, N, 3]
            dist_recip = 1.0 / (dist + 1e-8)  # [B, N, 3]
            norm = torch.sum(dist_recip, dim=2, keepdim=True)  # [B, N, 1]
            weight = dist_recip / norm  # [B, N, 3]

            # Expand dimensions for broadcasting
            weight = weight.unsqueeze(1)  # [B, 1, N, 3]

            # Permute points2 for gathering
            points2 = points2.permute(0, 1, 2)  # [B, S, D2] -> [B, D2, S]
            # print(points2.shape)
            # Gather the points2 features
            interpolated_points = torch.gather(
                points2.unsqueeze(3).repeat(1, 1, 1, N),
                2,
                idx.unsqueeze(1).repeat(1, points2.shape[1], 1, 1)
            )  # [B, D2, 3, N]

            # print(points1.shape)
            # Apply weights and sum
            interpolated_points = torch.sum(interpolated_points * weight, dim=1)  # [B, D2, N]

            interpolated_points = interpolated_points.permute(0,2,1)
            # print(interpolated_points.shape)
        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=1)  # [B, D1+D2, N]
        else:
            new_points = interpolated_points  # [B, D2, N]

        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))  # [B, out_channels, N]

        return new_points  # [B, D', N]


class PointNet2SSG(nn.Module):
    def __init__(self, num_classes):
        """
        PointNet2 Single-Scale Grouping (SSG) for semantic segmentation or classification
        Args:
            num_classes: Number of output classes
        """
        super(PointNet2SSG, self).__init__()
        # Set Abstraction layers
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channel=3,  # XYZ
            mlp=[32, 32, 64],
            group_all=True
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            radius=0.4,
            nsample=64,
            in_channel=64 + 3,  # Features from SA1 + XYZ
            mlp=[64, 64, 128],
            group_all=True
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,  # No downsampling, group all points
            radius=None,
            nsample=None,
            in_channel=128 + 3,  # Features from SA2 + XYZ
            mlp=[256, 512, 1024],
            group_all=True
        )

        # Feature Propagation layers
        self.fp3 = PointNetFeaturePropagation(
            in_channel=131,  # SA3: 1024 + SA2: 128
            mlp=[256, 256]
        )
        self.fp2 = PointNetFeaturePropagation(
            in_channel=67,    # FP3: 256 + SA1: 64
            mlp=[256, 256]
        )
        self.fp1 = PointNetFeaturePropagation(
            in_channel=3,     # FP2: 256 + Original XYZ: 3
            mlp=[256, 128, 128]
        )

        # Final classification layers
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        """
        Forward pass
        Args:
            xyz: Input points, [B, N, 3]
        Returns:
            x: Log-softmax output, [B, num_classes, N]
        """
        # Set Abstraction layers
        l1_xyz, l1_points = self.sa1(xyz, None)          # [B, 512, 3], [B, 64, 512]
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)  # [B, 128, 3], [B, 128, 128]
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)  # [B, 1, 3], [B, 1024, 1]

        # Feature Propagation layers
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        # print("l2shape" + str(l2_points.shape)  )
        # print(l1_points.shape)# [B, 256, 128]
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)  # [B, 256, 512]
        l0_points = self.fp1(xyz, l1_xyz, None, l1_points)          # [B, 128, N]
        # print(l0_points.shape)
        # Final classification layers
        x = self.conv1(l0_points)    # [B, 128, N]
        x = self.bn1(x)              # [B, 128, N]
        x = F.relu(x)                # [B, 128, N]
        x = self.dropout(x)          # [B, 128, N]
        x = self.conv2(x)
        print(x.shape)       # [B, num_classes, N]
        x = F.log_softmax(x, dim=1)  # [B, num_classes, N]
        return x

