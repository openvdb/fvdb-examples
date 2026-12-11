# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Annotated

import fvdb.viz as fviz
import numpy as np
import torch
import tyro
from fvdb.types import to_Mat33fBatch, to_Mat44fBatch, to_Vec2iBatch
from fvdb_reality_capture import gaussian_splat_to_view_data
from fvdb_reality_capture.instance_segmentation import GARfVDB
from garfvdb.evaluation.clustering import (
    compute_cluster_labels,
    split_gaussians_into_clusters,
)
from garfvdb.splat_filters import (
    above_scale_mask,
    chain_masks,
    mean_percentile_mask,
    opacity_percentile_mask,
)
from tyro.conf import arg


@dataclass
class ViewCheckpoint:
    """Cluster a GARfVDB bundle's Gaussians at one scale and show each cluster in the viewer.

    Example:
        View the clusters of a trained GARfVDB bundle::

            python visualize_segmentation_clusters.py --segmentation-path ./safety_park.garfvdb
    """

    segmentation_path: Annotated[pathlib.Path, arg(aliases=["-s"])]
    """Path to the GARfVDB bundle (a ``.garfvdb`` directory)."""

    viewer_port: Annotated[int, arg(aliases=["-p"])] = 8080
    """Port to expose the viewer server on."""

    viewer_ip_address: Annotated[str, arg(aliases=["-ip"])] = "127.0.0.1"
    """IP address to expose the viewer server on."""

    verbose: Annotated[bool, arg(aliases=["-v"])] = False
    """Enable verbose logging."""

    device: str | torch.device = "cuda"
    """Device for computation (e.g., "cuda" or "cpu")."""

    scale: float = 0.1
    """Segmentation scale as a fraction of max scale."""

    filter_high_variance: bool = True
    """Remove clusters with high spatial variance (multi-center clusters)."""

    variance_threshold: float = 0.1
    """Clusters with normalized variance above this threshold are removed.
    Normalized variance = variance / extent^2. Typical values: ~0.03 (tight), ~0.08 (uniform), >0.1 (scattered)."""

    def execute(self) -> None:
        """Execute the viewer command."""
        log_level = logging.DEBUG if self.verbose else logging.INFO
        logging.basicConfig(level=log_level, format="%(levelname)s : %(message)s")
        logger = logging.getLogger(__name__)

        device = torch.device(self.device)

        if not self.segmentation_path.exists():
            raise FileNotFoundError(f"GARfVDB bundle {self.segmentation_path} does not exist.")
        logger.info(f"Loading GARfVDB bundle from {self.segmentation_path}")
        bundle = GARfVDB.load(self.segmentation_path, device=device)
        metadata = bundle.reconstruction_metadata
        max_scale = bundle.max_grouping_scale

        # Drop large, faint and outlying Gaussians before clustering. Filter with a mask so the
        # same rows can be dropped from the affinity features.
        keep = chain_masks(
            bundle.gaussians,
            [
                lambda splats: above_scale_mask(splats, 0.1),
                lambda splats: opacity_percentile_mask(splats, percentile=0.85),
                lambda splats: mean_percentile_mask(splats, percentile=[0.96, 0.96, 0.96, 0.96, 0.98, 0.99]),
            ],
        )
        gs_model = bundle.gaussians[keep]

        logger.info(f"Loaded {gs_model.num_gaussians:,} Gaussians")
        logger.info(f"Segmentation model max scale: {max_scale:.4f}")

        ## Segmentation and Clustering
        # Query per-gaussian features at a given scale
        scale = self.scale * max_scale
        mask_features_output = bundle.gaussian_affinities(scale)[keep]  # [N, 256]

        # Perform clustering
        cluster_labels, cluster_probs = compute_cluster_labels(mask_features_output, device=device)

        # Split gaussian scene into separate GaussianSplat3d instances per cluster
        cluster_splats, cluster_coherence, _ = split_gaussians_into_clusters(cluster_labels, cluster_probs, gs_model)

        ## Filtering
        # Filter clusters by spatial variance (remove multi-center clusters)
        if self.filter_high_variance:
            # Compute normalized spatial variance for filtering multi-center clusters
            cluster_norm_variance: dict[int, float] = {}
            for label, splat in cluster_splats.items():
                means = splat.means  # [N, 3]
                # Spatial extent: max range across any axis
                extent = (means.max(dim=0).values - means.min(dim=0).values).max().item()
                # Normalized variance: mean variance across axes / extent^2
                # High values indicate scattered points relative to the cluster size
                if extent > 1e-6:
                    variance = means.var(dim=0).mean().item()
                    cluster_norm_variance[label] = variance / (extent**2)
                else:
                    cluster_norm_variance[label] = 0.0

            # Log variance statistics to help with threshold tuning
            variance_values = list(cluster_norm_variance.values())
            if variance_values:
                logger.info(
                    f"Normalized variance stats: min={min(variance_values):.4f}, "
                    f"max={max(variance_values):.4f}, median={np.median(variance_values):.4f}"
                )

            removed_variance = [
                label for label in cluster_splats.keys() if cluster_norm_variance[label] > self.variance_threshold
            ]
            for label in removed_variance:
                logger.info(
                    f"  Removing cluster {label}: normalized variance {cluster_norm_variance[label]:.4f} "
                    f"above threshold {self.variance_threshold:.4f}"
                )
                del cluster_splats[label]
                del cluster_coherence[label]
            if removed_variance:
                logger.info(f"Removed {len(removed_variance)} spatially incoherent clusters")

            logger.info(f"Remaining clusters: {len(cluster_splats)}")

        ## Visualization
        # Initialize fvdb.viz
        logger.info(f"Starting viewer server on {self.viewer_ip_address}:{self.viewer_port}")
        fviz.init(ip_address=self.viewer_ip_address, port=self.viewer_port, verbose=self.verbose)
        viz_scene = fviz.get_scene("GarfVDB Segmentation Viewer")

        # Add the Gaussian splat models to the scene, sort by coherence
        sorted_clusters = sorted(cluster_splats.items(), key=lambda x: cluster_coherence[x[0]])
        for cluster_id, splat in sorted_clusters:
            viz_scene.add_gaussian_splat_3d(f"Cluster {cluster_id}", gaussian_splat_to_view_data(splat))

        # Set initial camera position
        scene_centroid = gs_model.means.mean(dim=0).cpu().numpy()
        cam_to_world_matrices = metadata.get("camera_to_world_matrices", None)
        if cam_to_world_matrices is not None:
            cam_to_world_matrices = to_Mat44fBatch(cam_to_world_matrices.detach()).cpu()
            initial_camera_position = cam_to_world_matrices[0, :3, 3].numpy()
        else:
            scene_radius = (gs_model.means.max(dim=0).values - gs_model.means.min(dim=0).values).max().item() / 2.0
            initial_camera_position = scene_centroid + np.ones(3) * scene_radius

        logger.info(f"Setting camera to {initial_camera_position} looking at {scene_centroid}")
        viz_scene.set_camera_lookat(
            eye=initial_camera_position,
            center=scene_centroid,
            up=[0, 0, 1],
        )

        # Add cameras to the scene if available
        projection_matrices = metadata.get("projection_matrices", None)
        image_sizes = metadata.get("image_sizes", None)
        if cam_to_world_matrices is not None and projection_matrices is not None:
            projection_matrices = to_Mat33fBatch(projection_matrices.detach()).cpu()
            if image_sizes is not None:
                image_sizes = to_Vec2iBatch(image_sizes.detach()).cpu()
            viz_scene.add_cameras(
                name="Training Cameras",
                camera_to_world_matrices=cam_to_world_matrices,
                projection_matrices=projection_matrices,
                image_sizes=image_sizes,
            )

        logger.info("=" * 60)
        logger.info("Viewer running... Ctrl+C to exit.")
        logger.info(f"Open your browser to http://{self.viewer_ip_address}:{self.viewer_port}")
        logger.info("")
        logger.info("Segmentation settings:")
        logger.info(f"  - Scale: {scale:.4f} (max: {max_scale:.4f})")

        logger.info("=" * 60)

        fviz.show()

        time.sleep(1000000)


def main():
    """Main entry point."""
    cmd = tyro.cli(ViewCheckpoint)
    cmd.execute()


if __name__ == "__main__":
    main()
