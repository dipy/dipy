"""Utilities for calculating voxel adjacencies and neighbourhoods"""

import numpy as np
from scipy.spatial.distance import pdist, squareform

from dipy.utils.deprecator import warning_for_keywords


@warning_for_keywords()
def adjacency_calc(img_shape, *, mask=None, cutoff=1.99):
    """Create adjacency list for voxels, accounting for the mask.

    Parameters
    ----------

    img_shape : list
        Spatial shape of the image data.

    mask : array, optional
        A boolean array used to mark the coordinates in the data that
        should be analyzed that should have the same shape as the images.

    cutoff : float, optional
        Cutoff distance in voxel coordinates for finding adjacent voxels.
        e.g. cutoff=2 gives a 3x3 patch, cutoff=2.1 gives a 3x3 patch
        with additional 4 voxels above, below, left, right of this patch.

    Returns
    -------

    adj : list
        List, one entry per voxel, giving the indices of adjacent voxels.
        The list will correspond to the data array once masked and flattened.

    """

    # Image-space coordinates of voxels, flattened
    XYZ = np.meshgrid(*[range(ds) for ds in img_shape], indexing="ij")
    XYZ = np.column_stack([xyz.ravel() for xyz in XYZ])
    dists = squareform(pdist(XYZ))
    dists = dists < cutoff  # adjacency list contains current voxel
    adj = []
    if mask is not None:
        flat_mask = mask.reshape(-1)
        for idx in range(dists.shape[0]):
            if flat_mask[idx]:
                cond = dists[idx, :]
                cond = cond * flat_mask
                cond = cond[flat_mask == 1]  # so indices will match masked array
                adj.append(np.argwhere(cond).flatten().tolist())
    else:
        for idx in range(dists.shape[0]):
            cond = dists[idx, :]
            adj.append(np.argwhere(cond).flatten().tolist())

    return adj


_NEIGHBOR_OFFSETS = np.array(
    [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ],
    dtype=np.int64,
)


def neighbor_graph(mask, voxel_size):
    """Build the 26-neighborhood graph of the voxels of a 3D mask.

    Unlike :func:`adjacency_calc`, memory grows linearly with the number of
    voxels, and the graph carries what a colored Gauss-Seidel sweep needs.

    Parameters
    ----------
    mask : ndarray of bool (X, Y, Z)
        Voxels of the graph, numbered in C order.
    voxel_size : sequence of 3 floats
        Voxel dimensions, which set the neighbor directions and weights.

    Returns
    -------
    graph : dict
        ``nbr`` (V, 26) neighbor index or ``-1``, ``unit`` (26, 3) physical
        unit offset to each neighbor, ``weight`` (26,) inverse squared distance
        (1 for the closest neighbors), ``order`` (V,) voxels sorted by color
        and ``color_start`` (9,); voxels of one color are never neighbors.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"mask must be 3D, got {mask.ndim}D")
    voxel_size = np.asarray(voxel_size, dtype=np.float64)
    if voxel_size.shape != (3,) or not np.all(voxel_size > 0):
        raise ValueError(f"voxel_size must be 3 positive values, got {voxel_size}")
    coords = np.argwhere(mask)
    index = np.full(mask.shape, -1, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(len(coords))
    shape = np.array(mask.shape)
    nbr = np.full((len(coords), len(_NEIGHBOR_OFFSETS)), -1, dtype=np.int64)
    for k, offset in enumerate(_NEIGHBOR_OFFSETS):
        shifted = coords + offset
        inside = np.all((shifted >= 0) & (shifted < shape), axis=1)
        nbr[inside, k] = index[tuple(shifted[inside].T)]
    physical = _NEIGHBOR_OFFSETS * voxel_size
    dist2 = np.sum(physical**2, axis=1)
    color = (coords % 2) @ np.array([1, 2, 4])
    order = np.argsort(color, kind="stable").astype(np.int64)
    return {
        "nbr": nbr,
        "unit": np.ascontiguousarray(physical / np.sqrt(dist2)[:, None]),
        "weight": np.ascontiguousarray(dist2.min() / dist2),
        "order": order,
        "color_start": np.searchsorted(color[order], np.arange(9)).astype(np.int64),
    }
