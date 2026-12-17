"""Module for utility functions."""

import sys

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
