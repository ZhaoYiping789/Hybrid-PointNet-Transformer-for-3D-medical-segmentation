import pandas as pd
import numpy as np
import plotly.graph_objs as go
from scipy.spatial import Delaunay
import open3d as o3d
import torch
"""
Visualization tool: takes in csv files of points and labels, and visualize using open3d

"""

def _create_alpha_shape(points, alpha=10, smooth_iterations=10, color="brown", opacity=1):
    """
    Generate Alpha Shape Surface Reconstruction using smoothing.

    Parameters:
        points (np.ndarray): Input 3D points [n, 3].
        alpha (float): Volume threshold for alpha shape.
        smooth_iterations (int): Number of smoothing iterations (default: 5 for medical data).
        color (str): Mesh color for visualization.
        opacity (float): Opacity for visualization.

    Returns:
        mesh (Plotly Mesh3d): Generated alpha shape mesh.
    """
    try:
        # Create Delaunay triangulation
        tri = Delaunay(points)

        # Calculate tetrahedron volumes based on determinant calculation
        tetrahedra = tri.points[tri.simplices]  # [n_tetra, 4, 3]
        vec = tetrahedra[:, 1:] - tetrahedra[:, 0, np.newaxis]  # Proper broadcasting
        vol = np.abs(np.linalg.det(vec)) / 6.0

        # Filter tetrahedra with volume below alpha threshold
        mask = vol < alpha
        filtered_tetra = tri.simplices[mask]

        # Extract faces from the filtered tetrahedra
        faces = np.concatenate([
            filtered_tetra[:, [0, 1, 2]],
            filtered_tetra[:, [0, 2, 3]],
            filtered_tetra[:, [0, 3, 1]],
            filtered_tetra[:, [1, 3, 2]]
        ])

        # Remove duplicates by sorting and extracting unique rows
        faces = np.sort(faces, axis=1)
        unique_faces = np.unique(faces, axis=0)

        # Convert faces and points into Open3D format
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(points)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(unique_faces)

        # Optional smoothing iterations
        if smooth_iterations > 0:
            mesh_o3d = mesh_o3d.filter_smooth_simple(number_of_iterations=smooth_iterations)

        # Extract vertices and triangles for Plotly visualization
        vertices = np.asarray(mesh_o3d.vertices)
        triangles = np.asarray(mesh_o3d.triangles)

        # Create Plotly Mesh3D object
        return go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color=color,
            opacity=opacity,
            lighting=dict(
                ambient=0.6,
                diffuse=0.8,
                specular=0.04,
                roughness=0.15
            ),
            flatshading=True,
            name="Alpha Shape with Smoothing"
        )

    except Exception as e:
        print(f"Alpha shape generation failed: {e}")
        return None


def plot_predictions(points, labels):
    """
    Plot liver segmentation and its surroundings using professional visualization.

    Parameters:
        points (np.ndarray): 3D points (from CSV file).
        labels (np.ndarray): Labels corresponding to each point.
    """
    try:
        # Separate points by their labels
        liver_filter = (labels == 1)  # Points labeled as liver
        surroundings_filter = (labels == 0)  # Points labeled as surroundings

        liver_points = points[liver+filter]
        # surroundings_points = points[surroundings_filter]

        # Generate alpha shape surfaces for liver points
        surfaces = [_create_alpha_shape(liver_points, color="brown", opacity=1)]

        # Create Plotly figure
        fig = go.Figure()

        # Add alpha shape surfaces
        for surface in surfaces:
            if surface:  # Ensure surface generation was successful
                fig.add_trace(surface)

        # Add surroundings points as scattered points
        fig.add_trace(go.Scatter3d(
            x=liver_points[:, 0],
            y=liver_points[:, 1],
            z=liver_points[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color='brown',  # Semi-transparent gray for surroundings
                line=dict(width=0.01)
            ),
            name='liver'
        ))

        # Add styling and visualization properties
        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                bgcolor='white',  # Dark background for contrast
                camera=dict(
                    eye=dict(x=1.25, y=-1.25, z=1.25),
                    up=dict(x=0, y=0, z=1),
                    projection=dict(type='orthographic')
                )
            ),
            margin=dict(l=0, r=0, b=0, t=0),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color="white")
            )
        )

        # Show the plot
        fig.show()

    except Exception as e:
        print(f"Plotting failed: {e}")


# Load the CSV data
# Load the CSV data
points = pd.read_csv("your points directory")
points = points.drop('id',axis = 1).values
labels = pd.read_csv("your label directory").values
points = torch.tensor(points)
labels = torch.tensor(labels)




# Plot predictions
plot_predictions(points)

