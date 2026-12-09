"""Module for utility functions."""

import sys

import numpy as np

from dipy.core.gradients import mask_non_weighted_bvals
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti_data
from dipy.utils.convert import expand_range
from dipy.utils.logging import logger


def handle_vol_idx(vol_idx):
    """Handle user input for volume index.

    Parameters
    ----------
    vol_idx : int, str, list, tuple
        Volume index or range of volume indices.

    Returns
    -------
    vol_idx : list
        List of volume indices.
    """
    if vol_idx is not None:
        if isinstance(vol_idx, str):
            vol_idx = expand_range(vol_idx)
        elif isinstance(vol_idx, int):
            vol_idx = [vol_idx]
        elif isinstance(vol_idx, (list, tuple)):
            vol_idx = [int(idx) for idx in vol_idx]
    return vol_idx


def handle_b0_idx(b0_idx, bvals_file, *, b0_threshold=50):
    """Validate that a volume index is a b0, falling back to the first b0.

    When ``bvals_file`` is provided and ``b0_idx`` does not point to a
    non-diffusion-weighted volume, logs a warning and returns the index of
    the first b0 volume instead.

    Parameters
    ----------
    b0_idx : int
        Index of the volume to use as the b0.
    bvals_file : str, Path or None
        Path to the b-values file of the series. If None, ``b0_idx`` is not
        checked.
    b0_threshold : float, optional
        A volume is a b0 when its b-value is at most this.

    Returns
    -------
    int
        ``b0_idx`` if that volume is a b0 or the series has none, else the
        index of the first b0.

    See Also
    --------
    handle_vol_idx : Parse a string or sequence of volume indices.
    """
    if not bvals_file:
        return b0_idx
    bvals, _ = read_bvals_bvecs(str(bvals_file), None)
    is_b0 = mask_non_weighted_bvals(np.atleast_1d(bvals), b0_threshold)
    if -is_b0.size <= b0_idx < is_b0.size and is_b0[b0_idx]:
        return b0_idx
    if not is_b0.any():
        logger.warning(
            f"{bvals_file} has no b-value of {b0_threshold} or less: volume "
            f"{b0_idx} is used as the b0."
        )
        return b0_idx
    first = int(np.flatnonzero(is_b0)[0])
    logger.warning(
        f"Volume {b0_idx} is not a b0 according to {bvals_file}: volume {first}, "
        "the first b0, is used."
    )
    return first


def load_mask(mask_files, *, idx, data):
    """Load the mask of one input volume.

    Parameters
    ----------
    mask_files : list of Path or None
        One mask file per input volume.
    idx : int
        Index of the input volume.
    data : ndarray
        Input volume.

    Returns
    -------
    ndarray or None
        Boolean mask, or None when no mask files are given.
    """
    if mask_files is None:
        return None
    mask = load_nifti_data(mask_files[idx]).astype(bool)
    if mask.shape != data.shape[:3]:
        logger.error(
            f"Mask {mask_files[idx]} has shape {mask.shape}, expected {data.shape[:3]}."
        )
        sys.exit(1)
    return mask
