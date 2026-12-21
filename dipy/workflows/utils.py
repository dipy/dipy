"""Module for utility functions."""

from pathlib import Path
import sys

import nibabel as nib
import numpy as np

from dipy.core.gradients import mask_non_weighted_bvals
from dipy.io.bids import phase_encoding_axis, read_sidecar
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


def sidecar_metadata(*, nifti_path):
    """Read JSON sidecar metadata for a NIfTI image in its parent folder.

    Uses ``Path.absolute()`` rather than ``Path.resolve()`` so symlinked
    (DataLad/git-annex) images still locate sidecars next to the link.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    dict
        Merged JSON sidecar metadata, empty if no applicable sidecar exists.

    See Also
    --------
    sidecar_pe_axis : Read the phase-encoding axis from a JSON sidecar.
    resolve_phase_encoding_axis : Resolve the phase-encoding axis for a pair.
    """
    # absolute, not resolve: annexed images are symlinks away from their JSON
    path = Path(nifti_path).absolute()
    return read_sidecar(root=path.parent, path=path)[1]


def sidecar_pe_axis(*, nifti_path):
    """Read the phase-encoding axis from the BIDS JSON sidecar of a NIfTI file.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    int or None
        Voxel axis index (0, 1, or 2), or None if no sidecar gives one.

    See Also
    --------
    sidecar_metadata : Read JSON sidecar metadata for a NIfTI image.
    resolve_phase_encoding_axis : Resolve the phase-encoding axis for a pair.
    """
    metadata = sidecar_metadata(nifti_path=nifti_path)
    # dcm2niix writes PhaseEncodingAxis when it cannot tell the polarity
    for key in ("PhaseEncodingDirection", "PhaseEncodingAxis"):
        if metadata.get(key):
            return phase_encoding_axis(direction=metadata[key])
    return None


def _header_pe_axis(*, nifti_path):
    """Read the phase-encoding axis from the NIfTI header ``dim_info`` field.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    int or None
        Phase-encoding dimension index (0, 1, or 2), or None if unset.
    """
    get_dim_info = getattr(nib.load(nifti_path).header, "get_dim_info", None)
    return None if get_dim_info is None else get_dim_info()[1]


def resolve_phase_encoding_axis(*, pe_axis, pe_direction, nifti_paths):
    """Resolve the phase-encoding axis of an image or an opposite-PE pair.

    Checks in order: ``pe_direction``, ``pe_axis``, the JSON sidecars of the
    images, and their NIfTI headers. Sidecars that give both images the same
    ``PhaseEncodingDirection`` are refused.

    Parameters
    ----------
    pe_axis : int or None
        Axis given by the user.
    pe_direction : str or None
        BIDS ``PhaseEncodingDirection`` given by the user.
    nifti_paths : sequence of str or Path
        One image, or the two images of an opposite-PE pair.

    Returns
    -------
    axis : int
        0, 1 or 2.
    source : str
        Description of where the axis was read from, for logging.

    Raises
    ------
    ValueError
        If the axis is not given and cannot be read, if the images
        disagree about it, or if their sidecars give the same polarity.

    See Also
    --------
    sidecar_metadata : Read JSON sidecar metadata for a NIfTI image.
    sidecar_pe_axis : Read the phase-encoding axis from a JSON sidecar.
    """
    names = " and ".join(str(p) for p in nifti_paths)
    directions = [
        sidecar_metadata(nifti_path=p).get("PhaseEncodingDirection")
        for p in nifti_paths
    ]
    plus_dir = directions[0]
    if len(directions) == 2 and plus_dir and plus_dir == directions[1]:
        raise ValueError(
            f"The sidecars of {names} give the same phase-encoding direction "
            f"{plus_dir!r}; SUCOR needs opposite polarities."
        )
    if pe_direction:
        return phase_encoding_axis(direction=pe_direction), "pe_direction"
    if pe_axis is not None:
        if pe_axis not in (0, 1, 2):
            raise ValueError(f"pe_axis must be 0, 1 or 2, not {pe_axis!r}")
        return int(pe_axis), "pe_axis"
    for source, read in (
        ("JSON sidecar", sidecar_pe_axis),
        ("NIfTI header", _header_pe_axis),
    ):
        found = [(p, read(nifti_path=p)) for p in nifti_paths]
        found = [(p, axis) for p, axis in found if axis is not None]
        if len({axis for _, axis in found}) > 1:
            raise ValueError(
                f"The {source}s of {names} give different phase-encoding axes "
                f"({', '.join(str(axis) for _, axis in found)}); an opposite-PE "
                "pair shares its axis. Give pe_axis or pe_direction."
            )
        if found:
            return int(found[0][1]), f"the {source} of {found[0][0]}"
    raise ValueError(
        f"The phase-encoding axis is in neither the JSON sidecars nor the NIfTI "
        f"headers of {names}. Give pe_axis or pe_direction."
    )
