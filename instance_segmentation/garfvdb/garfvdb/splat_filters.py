# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""Boolean-mask versions of fvdb-reality-capture's Gaussian splat filters.

``fvdb_reality_capture.tools.filter_splats_*`` return a new :class:`GaussianSplat3d`. Clustering also
needs to drop the matching rows of the per-Gaussian affinity features, so these helpers return the
mask instead. Each one keeps exactly the Gaussians the corresponding filter keeps.
"""

from collections.abc import Callable, Sequence

import torch
from fvdb_reality_capture import GaussianSplat3d


def above_scale_mask(splats: GaussianSplat3d, prune_scale3d_threshold: float = 0.05) -> torch.Tensor:
    """Mask of Gaussians whose largest axis is below ``prune_scale3d_threshold`` times the scene scale.

    Matches :func:`fvdb_reality_capture.tools.filter_splats_above_scale`.
    """
    points = splats.means
    scene_center = torch.mean(points, dim=0)
    scene_scale = torch.max(torch.linalg.norm(points - scene_center, dim=1)) * 1.1
    return torch.exp(splats.log_scales).max(dim=-1).values < prune_scale3d_threshold * scene_scale


def opacity_percentile_mask(splats: GaussianSplat3d, percentile: float = 0.98, decimate: int = 4) -> torch.Tensor:
    """Mask of Gaussians above the ``1 - percentile`` quantile of logit opacity.

    Matches :func:`fvdb_reality_capture.tools.filter_splats_by_opacity_percentile`.
    """
    lower_bound = torch.quantile(splats.logit_opacities[::decimate], 1.0 - percentile)
    return splats.logit_opacities > lower_bound


def mean_percentile_mask(
    splats: GaussianSplat3d,
    percentile: Sequence[float] = (0.98, 0.98, 0.98, 0.98, 0.98, 0.98),
    decimate: int = 4,
) -> torch.Tensor:
    """Mask of Gaussians whose means fall inside per-axis percentile bounds.

    ``percentile`` is ordered ``(min x, max x, min y, max y, min z, max z)``. Matches
    :func:`fvdb_reality_capture.tools.filter_splats_by_mean_percentile`.
    """
    if len(percentile) != 6:
        raise ValueError(f"percentile must have 6 values (min/max for x, y, z), got {len(percentile)}")
    points = splats.means
    mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    for axis in range(3):
        lower = torch.quantile(points[::decimate, axis], 1.0 - percentile[2 * axis])
        upper = torch.quantile(points[::decimate, axis], percentile[2 * axis + 1])
        mask &= (points[:, axis] > lower) & (points[:, axis] < upper)
    return mask


def chain_masks(
    splats: GaussianSplat3d, filters: Sequence[Callable[[GaussianSplat3d], torch.Tensor]]
) -> torch.Tensor:
    """Apply mask filters one after another, each to the Gaussians the previous ones kept.

    This gives the same result as chaining the ``filter_splats_*`` functions: percentile bounds are
    computed over the surviving Gaussians, not the full set. Returns a mask over ``splats``.
    """
    keep = torch.ones(splats.num_gaussians, dtype=torch.bool, device=splats.means.device)
    for mask_fn in filters:
        kept_indices = keep.nonzero().squeeze(1)
        sub_mask = mask_fn(splats[keep])
        keep = torch.zeros_like(keep)
        keep[kept_indices[sub_mask]] = True
    return keep


__all__ = ["above_scale_mask", "chain_masks", "mean_percentile_mask", "opacity_percentile_mask"]
