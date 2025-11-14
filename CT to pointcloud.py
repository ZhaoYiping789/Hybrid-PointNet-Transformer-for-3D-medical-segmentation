import os
import nibabel as nib
import numpy as np
from skimage import measure
import trimesh
import pandas as pd
from tqdm import tqdm
import random


def assign_mask_labels(point_cloud_mask, mask_data, affine):
    """
    Assign labels to sampled mask points based on the mask data.
    """
    inv_affine = np.linalg.inv(affine)
    homog_points = np.hstack([point_cloud_mask, np.ones((point_cloud_mask.shape[0], 1))])
    voxel_coords = (homog_points @ inv_affine.T)[:, :3]
    voxel_coords = np.round(voxel_coords).astype(int)
    voxel_coords[:, 0] = np.clip(voxel_coords[:, 0], 0, mask_data.shape[0] - 1)
    voxel_coords[:, 1] = np.clip(voxel_coords[:, 1], 0, mask_data.shape[1] - 1)
    voxel_coords[:, 2] = np.clip(voxel_coords[:, 2], 0, mask_data.shape[2] - 1)

    labels = mask_data[voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]]
    return (labels > 0).astype(int)  # Convert all non-zero mask values to label 1.


def nifti_to_pointcloud_csv(
    ct_path,
    mask_path,
    points_output_dir,
    labels_output_dir,
    threshold=800,
    num_points_scan=1024,
    num_points_mask=1024,
    scale=(1, 1, 2)
):
    """
    Convert NIFTI CT scan and segmentation mask to separate CSV files for points and labels.
    """
    try:
        print(f"Loading CT scan: {ct_path}")
        ct_scan = nib.load(ct_path)
        print(f"Loading Mask: {mask_path}")
        mask_scan = nib.load(mask_path)

        ct_data = ct_scan.get_fdata()
        mask_data = mask_scan.get_fdata()

        if ct_data.ndim == 4:  # Handle possible multi-channel CT data
            ct_data = ct_data[..., 0]

        if ct_data.shape != mask_data.shape:
            raise ValueError("CT scan and mask dimensions must match.")

        affine = ct_scan.affine

        # CT scan processing
        segmented_ct = ct_data > threshold
        if not np.any(segmented_ct):
            raise ValueError("No points in CT scan above the threshold.")

        verts_ct, faces_ct, _, _ = measure.marching_cubes(segmented_ct, level=0)
        scaled_verts_ct = verts_ct * scale
        homog_verts_ct = np.hstack([scaled_verts_ct, np.ones((scaled_verts_ct.shape[0], 1))])
        world_verts_ct = (homog_verts_ct @ affine.T)[:, :3]
        mesh_ct = trimesh.Trimesh(vertices=world_verts_ct, faces=faces_ct, process=False)

        point_cloud_ct = mesh_ct.sample(num_points_scan)
        labels_ct = np.zeros(point_cloud_ct.shape[0], dtype=int)  # CT points have label 0.

        # Mask processing
        segmented_mask = mask_data > 0
        if np.any(segmented_mask):
            verts_mask, faces_mask, _, _ = measure.marching_cubes(segmented_mask, level=0)
            scaled_verts_mask = verts_mask * scale
            homog_verts_mask = np.hstack([scaled_verts_mask, np.ones((scaled_verts_mask.shape[0], 1))])
            world_verts_mask = (homog_verts_mask @ affine.T)[:, :3]
            mesh_mask = trimesh.Trimesh(vertices=world_verts_mask, faces=faces_mask, process=False)

            point_cloud_mask = mesh_mask.sample(num_points_mask)
            labels_mask = np.ones(point_cloud_mask.shape[0], dtype=int)  # Mask points have label 1.
        else:
            point_cloud_mask = np.empty((0, 3))
            labels_mask = np.empty((0,), dtype=int)

        # Combine points and shuffle
        combined_points = np.vstack([point_cloud_ct, point_cloud_mask]) if point_cloud_mask.size > 0 else point_cloud_ct
        combined_labels = np.hstack([labels_ct, labels_mask]) if point_cloud_mask.size > 0 else labels_ct

        indices = np.arange(combined_points.shape[0])
        np.random.shuffle(indices)
        combined_points = combined_points[indices]
        combined_labels = combined_labels[indices]

        ids = np.arange(1, combined_points.shape[0] + 1)

        base_filename = os.path.splitext(os.path.basename(ct_path))[0].replace('.nii.gz', '').replace('.nii', '')

        points_file_path = os.path.join(points_output_dir, f"{base_filename}_points.csv")
        labels_file_path = os.path.join(labels_output_dir, f"{base_filename}_points_label.csv")

        os.makedirs(points_output_dir, exist_ok=True)
        os.makedirs(labels_output_dir, exist_ok=True)

        pd.DataFrame(combined_points, columns=['x', 'y', 'z']).assign(id=ids).to_csv(points_file_path, index=False)
        pd.DataFrame({'id': ids, 'label': combined_labels}).to_csv(labels_file_path, index=False)

    except Exception as e:
        print(f"Error processing files {ct_path} and {mask_path}: {e}")


def main():
    ct_dir = "your ct dir"  # Set your CT directory
    mask_dir = "your mask dir"  # Set your Mask directory
    output_dir = "your dir"

    train_ratio = 0.8
    threshold = 200
    num_points_scan = 2048
    num_points_mask = 2048
    scale = (1, 1, 2)

    train_points_dir = os.path.join(output_dir, "train/points")
    train_labels_dir = os.path.join(output_dir, "train/labels")
    test_points_dir = os.path.join(output_dir, "test/points")
    test_labels_dir = os.path.join(output_dir, "test/labels")

    os.makedirs(train_points_dir, exist_ok=True)
    os.makedirs(train_labels_dir, exist_ok=True)
    os.makedirs(test_points_dir, exist_ok=True)
    os.makedirs(test_labels_dir, exist_ok=True)

    ct_files = sorted([f for f in os.listdir(ct_dir) if f.startswith("liver") and f.endswith(('.nii', '.nii.gz'))])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.startswith("liver") and f.endswith(('.nii', '.nii.gz'))])

    paired_files = [(os.path.join(ct_dir, ct_file),
                     os.path.join(mask_dir, mask_file)) for ct_file in ct_files for mask_file in mask_files
                    if os.path.splitext(ct_file)[0] in mask_file]

    random.shuffle(paired_files)
    train_files = paired_files[:int(train_ratio * len(paired_files))]
    test_files = paired_files[int(train_ratio * len(paired_files)):]

    for ct_path, mask_path in tqdm(train_files, desc="Processing Training Files"):
        nifti_to_pointcloud_csv(ct_path, mask_path, train_points_dir, train_labels_dir, threshold, num_points_scan, num_points_mask, scale)

    for ct_path, mask_path in tqdm(test_files, desc="Processing Testing Files"):
        nifti_to_pointcloud_csv(ct_path, mask_path, test_points_dir, test_labels_dir, threshold, num_points_scan, num_points_mask, scale)

    print("Processing complete.")


if __name__ == "__main__":
    main()
