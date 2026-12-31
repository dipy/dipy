"""Quality control of dipy_auto pipeline stages.

Each pipeline stage gets a QC result: a list of metrics, each carrying a
PASS / WARN / FAIL / INFO status derived from the heuristic thresholds in
``QC_THRESHOLDS``, and a list of figures encoded as base64 PNG data URIs so
the HTML pages built from them are self-contained.
"""

import base64
import contextlib
import functools
import glob
import inspect
import io
import math
import os
from pathlib import Path
import traceback

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.linalg import polar
from scipy.stats import median_abs_deviation
import trx.trx_file_memmap as tmm

from dipy.align.bundlemin import distance_matrix_mdf
from dipy.align.sucor_eddy import apply_eddy_correction, bvec_rotation
from dipy.core.geometry import decompose_matrix
from dipy.core.gradients import (
    get_bval_indices,
    gradient_table,
    reorient_bvecs,
    reorient_vectors,
    unique_bvals_tolerance,
)
from dipy.core.sphere import remove_similar_vertices
from dipy.io.bids import read_sidecar
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti
from dipy.io.streamline import load_tractogram
from dipy.reconst.dti import color_fa, tensor_prediction
from dipy.segment.mask import bounding_box, clean_cc_mask
from dipy.segment.threshold import otsu
from dipy.stats.qc import neighboring_dwi_correlation
from dipy.tracking.streamline import set_number_of_points
from dipy.tracking.utils import length
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.workflows.align import load_affines, load_eddy_transforms
from dipy.workflows.cli import cli_workflow_class
from dipy.workflows.denoise import choose_denoising_method
from dipy.workflows.qc_rules import check_rules

mpl_figure, has_mpl, _ = optional_package("matplotlib.figure")
mpl_collections, _, _ = optional_package("matplotlib.collections")

STATUS_LEVELS = ("INFO", "PASS", "WARN", "FAIL", "ERROR")
B0_THRESHOLD = 50

# Gradient file parameter names across the QC'd workflows, most common first:
# dipy_denoise_patch2self takes ``bval_files``, dipy_correct_biasfield
# ``bval`` / ``bvec``.
BVAL_PARAMS = ("bvalues_files", "bval_files", "bval")
BVEC_PARAMS = ("bvectors_files", "bvec_files", "bvec")

QC_THRESHOLDS = {
    "denoise_ssim": 0.90,
    "snr_drop_tolerance": 0.05,
    "gibbs_ssim": 0.95,
    "b0_intensity_cv": 0.10,
    "mask_fov_fraction": 0.60,
    "out_of_range_fraction": 0.01,
    "dti_residual_nrmse": 0.20,
    "short_streamline_mm": 10.0,
    "short_streamline_fraction": 0.30,
    "slr_scale": (0.7, 1.3),
    "min_bundle_streamlines": 10,
    "motion_rotation_deg": 2.0,
    "motion_mean_fd_mm": 0.5,
    "eddy_mean_fd_mm": 1.0,
    "motion_volume_fd_mm": 0.5,
    "volume_outlier_fraction": 0.03,
    "volume_outlier_ratio": 3.0,
    "motion_large_fd_mm": 2.0,
    "bvec_reorient_deg": 1.0,
    "long_streamline_mm": 50.0,
    "white_matter_fa": 0.4,
    "ndc": 0.4,
    "slice_outlier_z": 4.0,
    "slice_outlier_change": 0.2,
    "cc_snr_b0": 5.0,
}

# Radius, in mm, of the sphere on which rotations are turned into
# displacements for the framewise displacement of Power et al. (2012).
HEAD_RADIUS_MM = 50.0

DENOISING_LABELS = {
    "patch2self": "Patch2Self",
    "mppca": "MP-PCA",
    "lpca": "Local PCA",
    "nlmeans": "Non-local means",
}

TRACKING_LABELS = {
    "eudx": "EuDX (deterministic, on the fitted peaks)",
    "deterministic": "Deterministic (maximum of the ODF)",
    "det": "Deterministic (maximum of the ODF)",
    "probabilistic": "Probabilistic (ODF sampling)",
    "prob": "Probabilistic (ODF sampling)",
    "closestpeaks": "Closest peaks",
    "cp": "Closest peaks",
    "ptt": "Parallel Transport Tractography",
}

# Sidecar key, label, unit and scale factor of the acquisition parameters
# shown by the data information stage. BIDS stores times in seconds.
ACQUISITION_FIELDS = (
    ("Manufacturer", "Manufacturer", "", 1),
    ("ManufacturersModelName", "Scanner model", "", 1),
    ("MagneticFieldStrength", "Field strength", "T", 1),
    ("SeriesDescription", "Series description", "", 1),
    ("MRAcquisitionType", "Acquisition type", "", 1),
    ("EchoTime", "Echo time (TE)", "ms", 1000),
    ("RepetitionTime", "Repetition time (TR)", "s", 1),
    ("FlipAngle", "Flip angle", "deg", 1),
    ("PhaseEncodingDirection", "Phase encoding direction", "", 1),
    ("TotalReadoutTime", "Total readout time", "ms", 1000),
    ("EffectiveEchoSpacing", "Effective echo spacing", "ms", 1000),
    ("ParallelReductionFactorInPlane", "In-plane acceleration", "", 1),
    ("MultibandAccelerationFactor", "Multiband factor", "", 1),
    ("SliceThickness", "Slice thickness", "mm", 1),
    ("AcquisitionDuration", "Acquisition duration", "s", 1),
)

# Colors of the static and moved tractograms of the registration figure:
# both bright on the black background and far apart in hue.
ATLAS_COLOR = "#FFD400"
MOVED_COLOR = "#FF2BD6"

# Upper bounds are a little above free-water diffusivity at body temperature
# (3.0e-3 mm2/s), so that partial-volume CSF does not warn on every subject.
METRIC_RANGES = {
    "fa": (0.0, 1.0),
    "md": (0.0, 3.5e-3),
    "ad": (0.0, 3.5e-3),
    "rd": (0.0, 3.5e-3),
    "mk": (0.0, 3.0),
    "ak": (0.0, 3.0),
    "rk": (0.0, 3.0),
}

# Colormap of each scalar map in the mosaics. FA stays gray, the reference
# contrast readers know; diffusivities, kurtosis and error maps get a
# perceptually uniform map, read against the color bar of their row.
METRIC_COLORMAPS = {
    "fa": "gray",
    "md": "viridis",
    "ad": "viridis",
    "rd": "viridis",
    "mk": "magma",
    "ak": "magma",
    "rk": "magma",
    "uncertainty": "inferno",
    "ambiguity": "inferno",
    "nrmse": "inferno",
}

MASK_METHOD_LABELS = {
    "mindgrab": "MindGrab (deep learning, any modality)",
    "synthseg": "SynthSeg (deep learning, any modality)",
    "evac": "EVAC+ (deep learning, T1-weighted)",
    "median_otsu": "Median Otsu (intensity threshold on the b0)",
}

# Rotations of an affine about the x (left-right), y (posterior-anterior)
# and z (inferior-superior) axes, in the order decompose_matrix returns them.
ROTATION_NAMES = ("pitch", "roll", "yaw")


# =============================================================================
# Metric helpers
# =============================================================================


def ssim_3d(*, a, b, mask=None, sigma=1.5):
    """Structural similarity between two 3D volumes.

    Gaussian-window SSIM (Wang et al., 2004) averaged over ``mask``.

    Parameters
    ----------
    a, b : ndarray
        Volumes of identical shape.
    mask : ndarray of bool, optional
        Voxels over which the SSIM map is averaged. All voxels when ``None``.
    sigma : float, optional
        Standard deviation of the Gaussian window, in voxels.

    Returns
    -------
    float
        Mean SSIM, 1 for identical volumes.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    data_range = max(float(np.ptp(a)), np.finfo(float).eps)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_a = ndimage.gaussian_filter(a, sigma)
    mu_b = ndimage.gaussian_filter(b, sigma)
    var_a = ndimage.gaussian_filter(a * a, sigma) - mu_a**2
    var_b = ndimage.gaussian_filter(b * b, sigma) - mu_b**2
    cov = ndimage.gaussian_filter(a * b, sigma) - mu_a * mu_b

    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return float(ssim_map[mask].mean() if mask is not None else ssim_map.mean())


def foreground_mask(*, volume):
    """Otsu foreground of a 3D volume.

    Parameters
    ----------
    volume : ndarray
        3D volume.

    Returns
    -------
    ndarray of bool
        Foreground voxels; empty for a constant volume, which has no
        foreground to separate.
    """
    volume = np.nan_to_num(volume)
    if not np.ptp(volume):
        return np.zeros(volume.shape, dtype=bool)
    return volume > otsu(volume)


def flat_face_fraction(*, mask):
    """Largest flat face of a mask, relative to its largest cross-section.

    A brain narrows smoothly towards its edges, so the voxels leaving the
    mask between two consecutive slices are few. A mask cut by a plane, or
    ending at the field of view edge, leaves all its cross-section at once.

    Parameters
    ----------
    mask : ndarray of bool
        3D mask.

    Returns
    -------
    float
        Largest number of voxels leaving the mask between two consecutive
        slices along an axis, the field of view edges included, over the
        largest cross-section along that axis; 0 for an empty mask and 1 for
        a mask cut through its widest part. A brain gives lower values at
        finer resolutions, whose slices are thinner: about 0.13 at 1.5 mm and
        0.02 at 0.5 mm.
    """
    largest = 0.0
    for axis in range(3):
        slices = np.moveaxis(np.pad(mask, 1), axis, 0).reshape(mask.shape[axis] + 2, -1)
        area = slices.sum(axis=1).max()
        if not area:
            continue
        leaving = np.maximum(
            (slices[:-1] & ~slices[1:]).sum(axis=1),
            (slices[1:] & ~slices[:-1]).sum(axis=1),
        )
        largest = max(largest, float(leaving.max() / area))
    return largest


def snr(*, volume, mask):
    """Signal-to-noise ratio as mean foreground over background std.

    Parameters
    ----------
    volume : ndarray
        3D volume.
    mask : ndarray of bool
        Foreground voxels; the complement is the background.

    Returns
    -------
    float
        SNR, ``inf`` if the background is constant and ``nan`` if either
        region is empty. Callers must not compare non-finite values.
    """
    background, foreground = volume[~mask], volume[mask]
    if not (background.size and foreground.size):
        return float("nan")
    noise = float(np.std(background))
    if noise == 0:
        return float("inf")
    return float(np.mean(foreground)) / noise


def radial_amplitude_spectrum(*, volume, n_bins=64):
    """Radially averaged Fourier amplitude spectrum of a 3D volume.

    Parameters
    ----------
    volume : ndarray
        3D volume.
    n_bins : int, optional
        Number of spatial-frequency bins between 0 and 0.5 cycles/voxel.

    Returns
    -------
    freqs : ndarray
        Bin centers, in cycles/voxel.
    amplitude : ndarray
        Mean amplitude in each bin.
    """
    amplitude = np.abs(np.fft.fftn(volume - volume.mean()))
    grids = np.meshgrid(*[np.fft.fftfreq(n) for n in volume.shape], indexing="ij")
    radius = np.sqrt(sum(g**2 for g in grids))
    edges = np.linspace(0, 0.5, n_bins + 1)
    idx = np.digitize(radius.ravel(), edges) - 1
    valid = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[valid], weights=amplitude.ravel()[valid], minlength=n_bins)
    counts = np.bincount(idx[valid], minlength=n_bins)
    return 0.5 * (edges[1:] + edges[:-1]), sums / np.maximum(counts, 1)


def _plain(*, value, keep_non_finite=False):
    """Plain Python value, non-finite floats mapped to ``None`` or text.

    JSON has no representation for NaN and infinity, so they are not written
    as the non-standard ``NaN`` / ``Infinity``.

    Parameters
    ----------
    value : object
        Metric or measure value, possibly a NumPy scalar.
    keep_non_finite : bool, optional
        Keep a non-finite float as ``"nan"``, ``"inf"`` or ``"-inf"`` instead
        of ``None``. A non-finite measure was computed and breaks its rule,
        unlike a measure the QC could not compute (``None``).

    Returns
    -------
    object
        ``value`` as a built-in type; a non-finite float becomes ``None``, or
        its text with ``keep_non_finite``.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value) if keep_non_finite else None
    return value


def worst_status(statuses):
    """Most severe of QC statuses.

    Parameters
    ----------
    statuses : iterable of str
        Statuses from ``STATUS_LEVELS``.

    Returns
    -------
    str
        The status ranked last in ``STATUS_LEVELS``; ``"INFO"`` when
        ``statuses`` is empty.
    """
    return max(statuses, key=STATUS_LEVELS.index, default="INFO")


def _metric(
    *, name, value, unit="", ok=None, rule="", fail=False, help="", measures=None
):
    """Build one metric record.

    Parameters
    ----------
    name : str
        Metric label.
    value : float or int or str
        Metric value.
    unit : str, optional
        Unit shown next to the value.
    ok : bool, optional
        Threshold outcome. ``None`` marks an informative metric.
    rule : str, optional
        Human-readable threshold.
    fail : bool, optional
        If True, a failed check is a FAIL instead of a WARN.
    help : str, optional
        One-line plain-language explanation shown under the metric name.
    measures : dict, optional
        Raw values checked by the hard QC rules, ``measure -> value``; see
        ``dipy.workflows.qc_rules``. ``None`` values, measures the QC could
        not compute, are dropped; non-finite ones are kept as text.

    Returns
    -------
    dict
        Metric record.
    """
    if ok is None:
        status = "INFO"
    elif ok:
        status = "PASS"
    else:
        status = "FAIL" if fail else "WARN"
    record = {
        "name": name,
        "value": _plain(value=value),
        "unit": unit,
        "status": status,
        "rule": rule,
    }
    if help:
        record["help"] = help
    measures = {
        key: _plain(value=v, keep_non_finite=True)
        if not isinstance(v, (list, tuple, np.ndarray))
        else [_plain(value=x, keep_non_finite=True) for x in np.ravel(v).tolist()]
        for key, v in (measures or {}).items()
    }
    measures = {key: v for key, v in measures.items() if v is not None}
    if measures:
        record["measures"] = measures
    return record


def _fmt(*, values, precision=3):
    return ", ".join(f"{v:.{precision}g}" for v in np.ravel(values))


def _map_metrics(*, name, values, bounds):
    lo, hi = bounds
    p1, median, p99 = np.percentile(values, [1, 50, 99])
    outside = float(np.mean((values < lo) | (values > hi)))
    limit = QC_THRESHOLDS["out_of_range_fraction"]
    return [
        _metric(
            name=f"{name} median [p1, p99]",
            value=f"{median:.4g} [{p1:.4g}, {p99:.4g}]",
            measures={f"{name.lower()}_median": median},
        ),
        _metric(
            name=f"{name} voxels outside [{lo:g}, {hi:g}]",
            value=100 * outside,
            unit="%",
            ok=outside <= limit,
            rule=f"≤ {100 * limit:g} %",
            measures={f"{name.lower()}_outside": outside},
        ),
    ]


def qc_result(*, metrics=(), figures=(), error=None, status=None, summary=""):
    """Assemble a stage QC result.

    Parameters
    ----------
    metrics : sequence of dict, optional
        Metric records from ``_metric``.
    figures : sequence of dict, optional
        Figure records; ``None`` entries (figures skipped because matplotlib
        is missing) are dropped.
    error : str, optional
        Error message or traceback shown on the stage page.
    status : str, optional
        Overall status. The worst metric status when ``None``.
    summary : str, optional
        Plain-language findings shown above the metrics table.

    Returns
    -------
    dict
        ``{"status", "metrics", "figures", "error", "summary"}``.
    """
    metrics = list(metrics)
    if status is None:
        status = worst_status(m["status"] for m in metrics)
    return {
        "status": status,
        "metrics": metrics,
        "figures": [f for f in figures if f],
        "error": error,
        "summary": summary,
    }


# =============================================================================
# Loaders
# =============================================================================


def _first_path(*, value):
    """First existing file behind a path, a glob pattern or a list of them.

    An existing path is returned as is, so that a file whose name holds glob
    characters such as ``[`` is not taken for a pattern.
    """
    for item in value if isinstance(value, (list, tuple)) else [value]:
        if item and os.path.exists(str(item)):
            return str(item)
        matches = sorted(glob.glob(str(item)))
        if matches:
            return matches[0]
    return None


def _is_nifti(*, path):
    p = str(path)
    return p.endswith((".nii", ".nii.gz")) and os.path.exists(p)


def _load_volume(*, path, volumes=None):
    """Load a NIfTI file reoriented to RAS, as float32.

    Parameters
    ----------
    path : str
        NIfTI file, or anything accepted by ``_first_path``.
    volumes : sequence of int, optional
        Indices along the 4th axis to read. All when ``None``.

    Returns
    -------
    data : ndarray
        RAS-oriented data.
    affine : ndarray
        Matching 4x4 affine.
    """
    img = nib.load(_first_path(value=path))
    if volumes is None or img.ndim == 3:
        data = np.asarray(img.dataobj, dtype=np.float32)
    else:
        data = np.stack(
            [np.asarray(img.dataobj[..., i], dtype=np.float32) for i in volumes],
            axis=-1,
        )
    ornt = nib.orientations.io_orientation(img.affine)
    affine = img.affine @ nib.orientations.inv_ornt_aff(ornt, img.shape[:3])
    return nib.orientations.apply_orientation(data, ornt), affine


def _gradient_file(*, inputs, io_config, params, io_key):
    """Stage gradient file under any of its parameter names, else ``[io]``.

    Parameters
    ----------
    inputs : dict
        Resolved stage parameters.
    io_config : dict
        Pipeline ``[io]`` section.
    params : sequence of str
        Names the stage workflows give the file parameter, tried in order.
    io_key : str
        ``[io]`` entry used when the stage sets none of ``params``.

    Returns
    -------
    str or None
        First existing file, ``None`` when there is none.
    """
    value = next((inputs[p] for p in params if inputs.get(p)), None)
    return _first_path(value=value or io_config.get(io_key) or "")


def _bvals(*, inputs, io_config):
    """b-values and b0 threshold of a stage.

    The stage's own b-values (``bvalues_files``, or ``bval_files`` /
    ``bval`` depending on the workflow) and ``b0_threshold`` win over the
    pipeline ``[io]`` b-values and ``B0_THRESHOLD``, so the QC sees the same
    gradient table as the stage did.

    Parameters
    ----------
    inputs : dict
        Resolved stage parameters.
    io_config : dict
        Pipeline ``[io]`` section.

    Returns
    -------
    bvals : ndarray or None
        b-values, ``None`` when neither the stage nor ``[io]`` has any.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    """
    path = _gradient_file(
        inputs=inputs, io_config=io_config, params=BVAL_PARAMS, io_key="bvals"
    )
    bvals = read_bvals_bvecs(path, None)[0] if path else None
    return bvals, float(inputs.get("b0_threshold", B0_THRESHOLD))


def _gradients(*, inputs, io_config):
    """b-values, b-vectors and b0 threshold of a stage.

    See ``_bvals``; the stage b-vectors (``bvectors_files``, ``bvec_files``
    or ``bvec``) likewise win over ``[io]`` so that a stage fed
    motion-corrected b-vectors is checked against them.

    Parameters
    ----------
    inputs : dict
        Resolved stage parameters.
    io_config : dict
        Pipeline ``[io]`` section.

    Returns
    -------
    bvals : ndarray
        b-values.
    bvecs : ndarray
        b-vectors.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    """
    bvals, bvecs = read_bvals_bvecs(
        _gradient_file(
            inputs=inputs, io_config=io_config, params=BVAL_PARAMS, io_key="bvals"
        ),
        _gradient_file(
            inputs=inputs, io_config=io_config, params=BVEC_PARAMS, io_key="bvecs"
        ),
    )
    return bvals, bvecs, float(inputs.get("b0_threshold", B0_THRESHOLD))


def _b0_indices(*, bvals, n_volumes, threshold=B0_THRESHOLD):
    if bvals is None or len(bvals) != n_volumes:
        return np.array([0])
    idx = np.flatnonzero(bvals <= threshold)
    return idx if idx.size else np.array([0])


def _mean_b0(*, path, bvals, b0_threshold=B0_THRESHOLD):
    """Mean of the b0 volumes of a NIfTI file, reoriented to RAS.

    Only the b0 volumes are read. A 3D file is returned as is; the first
    volume stands in for the b0s when ``bvals`` is missing, does not match
    the number of volumes or holds no b0.

    Parameters
    ----------
    path : str
        3D or 4D NIfTI file, or anything accepted by ``_first_path``.
    bvals : ndarray or None
        b-values, one per volume.
    b0_threshold : float, optional
        b-value at or below which a volume counts as a b0.

    Returns
    -------
    volume : ndarray
        RAS-oriented mean b0, as float32.
    affine : ndarray
        Matching 4x4 affine.
    """
    img = nib.load(_first_path(value=path))
    if img.ndim == 3:
        return _load_volume(path=path)
    idx = _b0_indices(bvals=bvals, n_volumes=img.shape[3], threshold=b0_threshold)
    data, affine = _load_volume(path=path, volumes=idx)
    return data.mean(axis=-1), affine


def _load_mask(*, path):
    return _load_volume(path=path)[0] > 0


@contextlib.contextmanager
def _open_streamlines(*, path):
    """Streamlines of a tractogram, in RASMM space.

    ``.trx`` files are memory-mapped rather than read, since a whole-brain
    tractogram does not fit in memory comfortably. The mapping, and the
    temporary folder a compressed ``.trx`` is extracted to, are released on
    exit, so the streamlines must not be used outside the ``with`` block.

    Parameters
    ----------
    path : str
        Tractogram file.

    Yields
    ------
    nibabel.streamlines.ArraySequence
        Streamlines.
    """
    if str(path).endswith((".trk", ".tck")):
        # A .tck carries no reference image, which load_tractogram(..., "same")
        # needs; nibabel returns both formats in RASMM without one.
        yield nib.streamlines.load(str(path)).streamlines
        return
    if not str(path).endswith(".trx"):
        yield load_tractogram(str(path), "same", bbox_valid_check=False).streamlines
        return
    trx = tmm.load(str(path))
    try:
        yield trx.streamlines
    finally:
        trx.close()


def _lengths(*, streamlines):
    return np.asarray(list(length(streamlines)), dtype=float)


def _mean_min_mdf(*, a, b, n_points=20):
    """Symmetric mean of closest-streamline MDF distances, in mm."""
    d = distance_matrix_mdf(
        set_number_of_points(a, nb_points=n_points),
        set_number_of_points(b, nb_points=n_points),
    )
    return 0.5 * float(d.min(axis=0).mean() + d.min(axis=1).mean())


# =============================================================================
# Figures
# =============================================================================


def _optional_figure(func):
    """Skip a figure, rather than fail, when it cannot be drawn.

    A figure is dropped when matplotlib is missing and when drawing raises,
    so that a plotting problem never costs the metrics of a stage.
    """

    @functools.wraps(func)
    def wrapper(**kwargs):
        if not has_mpl:
            return None
        try:
            return func(**kwargs)
        except Exception:
            logger.warning(f"QC figure '{kwargs.get('title')}' failed to render.")
            logger.debug(traceback.format_exc())
            return None

    return wrapper


def _encode(*, title, fig, note=None):
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=100,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    figure = {"title": title, "data_uri": f"data:image/png;base64,{data}"}
    if note:
        figure["note"] = note
    return figure


def _window(*, volume):
    """Display range and colormap; signed volumes get a diverging map.

    A volume counts as signed only when a real share of it is negative, with
    magnitudes comparable to the positive side: an interpolated or denoised
    image undershoots a little on many background voxels, and those must not
    turn it into a difference map.
    """
    negative = volume[volume < 0]
    if negative.size > 0.05 * volume.size and np.percentile(
        -negative, 99
    ) > 0.1 * np.percentile(np.abs(volume), 99):
        vmax = float(np.percentile(np.abs(volume), 99)) or 1.0
        return -vmax, vmax, "RdBu_r"
    nonzero = volume[volume > 0]
    if not nonzero.size:
        return 0.0, 1.0, "gray"
    vmin, vmax = np.percentile(nonzero, [2, 98])
    if vmax - vmin < 1e-6:
        vmin, vmax = 0.0, float(nonzero.max())
    return float(vmin), float(vmax), "gray"


def _axial_cuts(*, reference, n_cuts):
    """Relative heights of axial cuts spread over the foreground of a volume."""
    z = np.flatnonzero(foreground_mask(volume=reference).any(axis=(0, 1)))
    lo, hi = (z[0], z[-1]) if z.size else (0, reference.shape[2] - 1)
    return np.linspace(lo, hi, n_cuts + 2)[1:-1] / max(reference.shape[2] - 1, 1)


def _unit_window(*, volume):
    """``volume`` scaled to [0, 1] by its display window."""
    vmin, vmax, _ = _window(volume=volume)
    return np.clip((volume - vmin) / ((vmax - vmin) or 1.0), 0, 1)


@_optional_figure
def _fusion_mosaic(*, title, static, moving, n_cuts=7, note=None):
    """Axial cuts of two co-registered volumes fused in green and magenta.

    The static volume goes to the green channel and the moving one to red
    and blue, so that matching structures come out gray or white and a
    misalignment shows as green or magenta fringes. The pair stays readable
    for the common forms of color blindness.
    """
    static = _unit_window(volume=np.nan_to_num(static))
    moving = _unit_window(volume=np.nan_to_num(moving))
    fractions = _axial_cuts(reference=static, n_cuts=n_cuts)
    fig = mpl_figure.Figure(figsize=(1.8 * n_cuts, 2.0), facecolor="black")
    axes = fig.subplots(1, n_cuts, squeeze=False)[0]
    for ax, frac in zip(axes, fractions):
        k = round(frac * (static.shape[2] - 1))
        rgb = np.stack([moving[..., k], static[..., k], moving[..., k]], axis=-1)
        ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", interpolation="nearest")
        ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    return _encode(title=title, fig=fig, note=note)


@_optional_figure
def _mosaic(*, title, volumes, labels, overlay=None, cmaps=None, n_cuts=7):
    """Axial cuts of several 3D volumes, one row per volume.

    Cuts are spread over the foreground extent of the first volume and taken
    at the same relative height in every row, so rows on different grids
    stay comparable. A 4D volume with three channels is shown as RGB.
    ``cmaps`` gives the colormap of each row, None letting ``_window``
    choose; a row in color gets a color bar.
    """
    volumes = [np.nan_to_num(v) for v in volumes]
    cmaps = cmaps or [None] * len(volumes)
    fractions = _axial_cuts(
        reference=volumes[0] if volumes[0].ndim == 3 else volumes[0].sum(-1),
        n_cuts=n_cuts,
    )

    fig = mpl_figure.Figure(
        figsize=(1.8 * n_cuts, 1.9 * len(volumes)), facecolor="black"
    )
    axes = fig.subplots(len(volumes), n_cuts, squeeze=False)
    for row, (volume, label, cmap) in enumerate(zip(volumes, labels, cmaps)):
        rgb = volume.ndim == 4
        if not rgb:
            vmin, vmax, auto = _window(volume=volume)
            cmap = cmap or auto
        for col, frac in enumerate(fractions):
            k = round(frac * (volume.shape[2] - 1))
            ax = axes[row, col]
            if rgb:
                image = ax.imshow(
                    np.clip(np.transpose(volume[:, :, k], (1, 0, 2)), 0, 1),
                    origin="lower",
                    interpolation="nearest",
                )
            else:
                cut = volume[..., k].T
                if cmap not in ("gray", "RdBu_r"):
                    # zero is the background left by the mask, not a value
                    cut = np.ma.masked_equal(cut, 0)
                    ax.set_facecolor("black")
                image = ax.imshow(
                    cut,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    origin="lower",
                    interpolation="nearest",
                )
            if overlay is not None and overlay[..., k].any():
                ax.contour(
                    overlay[..., k].T, levels=[0.5], colors="#E87722", linewidths=0.8
                )
            ax.set_axis_off()
        axes[row, 0].text(
            0.03,
            0.97,
            label,
            color="white",
            fontsize=8,
            va="top",
            transform=axes[row, 0].transAxes,
        )
        if not rgb and cmap not in ("gray", "RdBu_r"):
            cax = axes[row, -1].inset_axes([0.86, 0.1, 0.06, 0.8])
            bar = fig.colorbar(image, cax=cax)
            bar.ax.tick_params(labelsize=6, colors="white", length=2)
            bar.ax.yaxis.get_offset_text().set(color="white", fontsize=6)
            bar.outline.set_edgecolor("white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02, hspace=0.02)
    return _encode(title=title, fig=fig)


@_optional_figure
def _histograms(*, title, values, bins=100):
    fig = mpl_figure.Figure(figsize=(3.2 * len(values), 2.6))
    axes = fig.subplots(1, len(values), squeeze=False)[0]
    for ax, (name, vals) in zip(axes, values.items()):
        ax.hist(vals, bins=bins, color="#E87722")
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _encode(title=title, fig=fig)


@_optional_figure
def _spectrum_figure(*, title, curves):
    fig = mpl_figure.Figure(figsize=(5, 3))
    ax = fig.subplots()
    for label, (freqs, amplitude) in curves.items():
        ax.semilogy(freqs, amplitude, label=label)
    ax.set_xlabel("spatial frequency (cycles/voxel)")
    ax.set_ylabel("mean amplitude")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _encode(title=title, fig=fig)


@_optional_figure
def _streamlines_figure(
    *, title, groups, max_streamlines=3000, colors=None, balanced=False
):
    """Axial, coronal and sagittal projections of streamline groups.

    A single group is colored by streamline direction, several groups get
    one color each. At most about ``max_streamlines`` are drawn, shared
    between groups in proportion to their size, or equally with
    ``balanced``, and the figure carries a note when that is a subsample.
    Groups are drawn in turn a slice at a time, so that none of them hides
    the others.

    Parameters
    ----------
    title : str
        Figure title.
    groups : list of (str, sequence of ndarray)
        Label and streamlines of each group.
    max_streamlines : int, optional
        Approximate number of streamlines drawn over all groups.
    colors : sequence of str, optional
        One color per group. Matplotlib's cycle when ``None``.
    balanced : bool, optional
        Draw as many streamlines of every group, so that a small group stays
        visible next to a large one.

    Returns
    -------
    dict or None
        Figure record.
    """
    total = sum(len(s) for _, s in groups)
    rng = np.random.default_rng(0)
    fig = mpl_figure.Figure(figsize=(12, 4), facecolor="black")
    axes = fig.subplots(1, 3)
    n_shown, layers = 0, []
    for i, (label, streamlines) in enumerate(groups):
        if balanced:
            n_keep = max(1, max_streamlines // len(groups))
        else:
            n_keep = max(1, int(max_streamlines * len(streamlines) / total))
        keep = rng.choice(len(streamlines), min(n_keep, len(streamlines)), False)
        subset = [streamlines[k] for k in keep]
        n_shown += len(subset)
        if len(groups) == 1:
            color = [
                np.abs(s[-1] - s[0]) / (np.linalg.norm(s[-1] - s[0]) or 1)
                for s in subset
            ]
        elif colors is not None:
            color = colors[i]
        else:
            color = f"C{i % 10}"
        layers.append((label, subset, color))

    n_slices = 4 if len(groups) > 1 else 1
    for part in range(n_slices):
        for label, subset, color in layers:
            chunk = subset[part::n_slices]
            if isinstance(color, list):
                color = color[part::n_slices]
            for ax, dims in zip(axes, ([0, 1], [0, 2], [1, 2])):
                ax.add_collection(
                    mpl_collections.LineCollection(
                        [s[:, dims] for s in chunk],
                        colors=color,
                        linewidths=0.3,
                        alpha=0.6 if len(groups) > 1 else 0.7,
                        label=label if part == 0 else None,
                    )
                )
    for ax in axes:
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_axis_off()
    if 1 < len(groups) <= 15:
        legend = axes[-1].legend(
            fontsize=7, loc="upper right", framealpha=0.3, labelcolor="white"
        )
        handles = getattr(legend, "legend_handles", None) or legend.legendHandles
        for handle in handles:
            handle.set_linewidth(3)
            handle.set_alpha(1)
    fig.tight_layout()
    note = None
    if n_shown < total:
        share = "the same number from each group" if balanced else "in proportion"
        note = (
            f"Random sample of {n_shown:,} out of {total:,} streamlines ({share}), "
            "for display only. The saved tractograms hold all of them."
        )
    return _encode(title=title, fig=fig, note=note)


@_optional_figure
def _volume_bars(*, title, values, flagged, ylabel, threshold=None, note=None):
    """Bar chart of one value per volume, flagged volumes highlighted.

    ``threshold`` is one value, or one per volume drawn as a step line (NaN
    where a volume has none).
    """
    fig = mpl_figure.Figure(figsize=(max(5, 0.25 * len(values)), 2.8))
    ax = fig.subplots()
    index = np.arange(len(values))
    colors = np.where(flagged, "#D62728", "#7F8C9B")
    ax.bar(index, values, color=colors)
    if np.ndim(threshold):
        ax.step(index, threshold, where="mid", color="#D62728", linestyle="--")
    elif threshold is not None:
        ax.axhline(threshold, color="#D62728", linestyle="--", linewidth=1)
    ax.set_xlabel("volume index")
    ax.set_ylabel(ylabel)
    ax.set_xticks(index[:: max(1, len(index) // 30)])
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _encode(title=title, fig=fig, note=note)


@_optional_figure
def _motion_figure(*, title, translations, rotations, displacement, threshold):
    """Translations, rotations and framewise displacement along the volumes."""
    fig = mpl_figure.Figure(figsize=(9, 6.4))
    axes = fig.subplots(3, 1, sharex=True)
    index = np.arange(len(translations))
    for k, (axis, name) in enumerate(zip("xyz", ROTATION_NAMES)):
        axes[0].plot(index, translations[:, k], marker=".", label=axis)
        axes[1].plot(index, rotations[:, k], marker=".", label=f"{name} (about {axis})")
    axes[0].set_ylabel("translation (mm)")
    axes[0].set_title(
        "x: left-right, y: posterior-anterior, z: inferior-superior; pitch "
        "nods the head, roll tilts it to a shoulder, yaw turns it",
        fontsize=8,
    )
    axes[1].set_ylabel("rotation (deg)")
    axes[2].bar(
        index,
        displacement,
        color=np.where(displacement > threshold, "#D62728", "#7F8C9B"),
    )
    axes[2].axhline(threshold, color="#D62728", linestyle="--", linewidth=1)
    axes[2].set_ylabel("framewise\ndisplacement (mm)")
    axes[2].set_xlabel("volume index")
    for ax in axes[:2]:
        ax.axhline(0, color="#999999", linewidth=0.5)
        ax.legend(fontsize=7, loc="upper right", ncols=3)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _encode(title=title, fig=fig)


@_optional_figure
def _gradient_figure(*, title, bvals, bvecs, shells, tol):
    """b-value of every volume and directions of the gradient scheme."""
    fig = mpl_figure.Figure(figsize=(10, 3.6))
    ax = fig.add_subplot(1, 2, 1)
    ax.stem(np.arange(len(bvals)), bvals, basefmt=" ")
    ax.set_xlabel("volume index")
    ax.set_ylabel("b-value (s/mm²)")
    ax.tick_params(labelsize=7)
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    for i, shell in enumerate(shells):
        idx = get_bval_indices(bvals, shell, tol=tol)
        vecs = bvecs[idx]
        vecs = vecs[np.linalg.norm(vecs, axis=1) > 0]
        if not len(vecs):
            continue
        both = np.vstack([vecs, -vecs])
        ax3d.scatter(*both.T, s=8, color=f"C{i % 10}", label=f"b={shell:g}")
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlim(-1, 1)
    ax3d.set_ylim(-1, 1)
    ax3d.set_zlim(-1, 1)
    ax3d.tick_params(labelsize=6)
    ax3d.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return _encode(
        title=title,
        fig=fig,
        note="Each direction is drawn with its antipode: the scheme should cover "
        "the sphere evenly.",
    )


@_optional_figure
def _profiles_figure(*, title, profiles, n_cols=4):
    n_rows = int(np.ceil(len(profiles) / n_cols))
    fig = mpl_figure.Figure(figsize=(3.2 * n_cols, 2.4 * n_rows))
    axes = fig.subplots(n_rows, n_cols, squeeze=False).ravel()
    for ax, (bundle, metrics) in zip(axes, sorted(profiles.items())):
        for metric, profile in sorted(metrics.items()):
            z = (profile - np.nanmean(profile)) / (np.nanstd(profile) or 1)
            ax.plot(z / (np.nanmax(np.abs(z)) or 1), label=metric, linewidth=1)
        ax.set_title(bundle, fontsize=9)
        ax.set_ylim(-1, 1)
        ax.tick_params(labelsize=7)
    for ax in axes[len(profiles) :]:
        ax.set_axis_off()
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    return _encode(title=title, fig=fig)


# =============================================================================
# Stage QC functions:
# (*, outputs, inputs, io_config) -> (metrics, figures[, summary])
# =============================================================================


def _nonfinite_metric(*, path):
    """Count of NaN and infinite voxels of an image.

    The image is read in one pass: reading a gzipped volume by volume inflates
    the file again from its start for every volume.

    Parameters
    ----------
    path : str
        NIfTI image.

    Returns
    -------
    dict
        Metric record, a FAIL when any voxel is not finite.
    """
    img = nib.load(_first_path(value=path))
    count = 0
    if np.issubdtype(img.get_data_dtype(), np.floating):
        count = int(np.count_nonzero(~np.isfinite(np.asanyarray(img.dataobj))))
    return _metric(
        name="Non-finite voxels (NaN or infinite)",
        value=count,
        ok=count == 0,
        rule="= 0",
        fail=True,
        measures={"nonfinite_voxels": count},
    )


def _before_after(*, before_path, after_path, inputs, io_config, ssim_min):
    """Shared before/after comparison on the mean b0 of two DWI files."""
    bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
    before = _mean_b0(path=before_path, bvals=bvals, b0_threshold=b0_threshold)[0]
    after = _mean_b0(path=after_path, bvals=bvals, b0_threshold=b0_threshold)[0]
    mask = foreground_mask(volume=before)
    ssim = ssim_3d(a=before, b=after, mask=mask)
    metrics = [
        _metric(
            name="SSIM before/after (mean b0)",
            value=ssim,
            ok=ssim >= ssim_min,
            rule=f"≥ {ssim_min}",
            measures={"ssim": ssim},
        ),
        _nonfinite_metric(path=after_path),
    ]
    figure = _mosaic(
        title="Mean b0: before, after, difference (before − after)",
        volumes=[before, after, before - after],
        labels=["before", "after", "difference"],
    )
    return before, after, mask, metrics, [figure]


def _denoising_method(*, inputs):
    """Method ``dipy_denoise`` applied, recomputed from the stage inputs.

    Only the stage's own b-values are used, as ``dipy_denoise`` does, so
    that the choice matches the one of the run.
    """
    method = str(inputs.get("method", "auto"))
    if method.lower() != "auto":
        return choose_denoising_method(data=None, bvals=None, method=method)
    data, _ = load_nifti(_first_path(value=inputs["input_files"]))
    bval_path = _first_path(value=inputs.get("bvalues_files") or "")
    bvals = read_bvals_bvecs(bval_path, None)[0] if bval_path else None
    if bvals is not None and data.ndim == 4 and len(bvals) != data.shape[-1]:
        bvals = None
    options = {
        k: inputs[k]
        for k in ("min_volumes", "min_directions", "min_snr", "b0_threshold")
        if k in inputs
    }
    return choose_denoising_method(data=data, bvals=bvals, method=method, **options)


def qc_denoise(*, outputs, inputs, io_config, method=None):
    """Algorithm, SNR gain, SSIM and residual of denoising.

    The SNR comparison is skipped (INFO) when either SNR is not finite, as
    happens on synthetic data with a constant background.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_denoised``.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files``, ``b0_threshold``, ``method`` and the method
        selection thresholds.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.
    method : str, optional
        Method of a single-method workflow such as ``dipy_denoise_mppca``.
        ``None`` recomputes the choice of ``dipy_denoise``.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Algorithm used and why.
    """
    if method is None:
        method, reason = _denoising_method(inputs=inputs)
    else:
        reason = "the only method of this workflow"
    label = DENOISING_LABELS.get(method, method)
    summary = f"Denoised with {label} ({reason})."
    before, after, mask, metrics, figures = _before_after(
        before_path=inputs["input_files"],
        after_path=outputs["out_denoised"],
        inputs=inputs,
        io_config=io_config,
        ssim_min=QC_THRESHOLDS["denoise_ssim"],
    )
    snr_before = snr(volume=before, mask=mask)
    snr_after = snr(volume=after, mask=mask)
    tolerance = QC_THRESHOLDS["snr_drop_tolerance"]
    ok, ratio = None, None
    if math.isfinite(snr_before) and math.isfinite(snr_after):
        ok = snr_after >= (1 - tolerance) * snr_before
        ratio = snr_after / snr_before if snr_before > 0 else None
    metrics += [
        _metric(name="SNR before (mean b0)", value=snr_before),
        _metric(
            name="SNR after (mean b0)",
            value=snr_after,
            ok=ok,
            rule=f"≥ SNR before − {100 * tolerance:g} %",
            measures={"snr_ratio": ratio},
        ),
    ]
    metrics.insert(
        0, _metric(name="Denoising algorithm", value=label, help=f"Chosen: {reason}.")
    )
    return metrics, figures, summary


def qc_gibbs(*, outputs, inputs, io_config):
    """SSIM and difference image of Gibbs unringing.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_unring``.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    *_, metrics, figures = _before_after(
        before_path=inputs["input_files"],
        after_path=outputs["out_unring"],
        inputs=inputs,
        io_config=io_config,
        ssim_min=QC_THRESHOLDS["gibbs_ssim"],
    )
    return metrics, figures


def qc_bias_correction(*, outputs, inputs, io_config):
    """Intensity uniformity and Fourier spectrum before/after bias correction.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_corrected`` and,
        when it exists, ``out_bias_field``.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
    before = _mean_b0(
        path=inputs["input_files"], bvals=bvals, b0_threshold=b0_threshold
    )[0]
    after = _mean_b0(
        path=outputs["out_corrected"], bvals=bvals, b0_threshold=b0_threshold
    )[0]
    mask = foreground_mask(volume=before)
    cv_before = float(np.std(before[mask]) / np.mean(before[mask]))
    cv_after = float(np.std(after[mask]) / np.mean(after[mask]))
    metrics = [
        _metric(name="Intensity CV before (foreground)", value=cv_before),
        _metric(
            name="Intensity CV after (foreground)",
            value=cv_after,
            ok=cv_after <= cv_before,
            rule="≤ CV before",
            measures={"cv_ratio": cv_after / cv_before if cv_before > 0 else None},
        ),
        _nonfinite_metric(path=outputs["out_corrected"]),
    ]
    volumes, labels = [before, after], ["before", "after"]
    if _is_nifti(path=outputs.get("out_bias_field", "")):
        field = _load_volume(path=outputs["out_bias_field"])[0]
        while field.ndim > 3:
            field = field[..., 0]
        volumes.append(field)
        labels.append("bias field")
        inside = np.abs(field[mask & np.isfinite(field)])
        low, high = np.percentile(inside, [1, 99]) if inside.size else (0, 0)
        if low > 0:
            metrics.append(
                _metric(
                    name="Bias field range (foreground)",
                    value=float(high / low),
                    help="How much the estimated bias changes the intensity "
                    "across the head: its 99th over its 1st percentile, so "
                    "that a few voxels at the edge of the head do not set it; "
                    "1 means no correction.",
                    measures={"bias_range": float(high / low)},
                )
            )
    figures = [
        _mosaic(
            title="Mean b0 and estimated bias field", volumes=volumes, labels=labels
        ),
        _spectrum_figure(
            title="Radial Fourier amplitude spectrum of the mean b0",
            curves={
                "before": radial_amplitude_spectrum(volume=before),
                "after": radial_amplitude_spectrum(volume=after),
            },
        ),
    ]
    return metrics, figures


def _fov_center(*, img):
    """World coordinates of the field-of-view center of a NIfTI image."""
    return (img.affine @ np.append((np.array(img.shape[:3]) - 1) / 2, 1))[:3]


def qc_reslice(*, outputs, inputs, io_config):
    """Grid change and field-of-view preservation of reslicing.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_resliced``.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
    img_before = nib.load(_first_path(value=inputs["input_files"]))
    img_after = nib.load(_first_path(value=outputs["out_resliced"]))
    zooms_before = img_before.header.get_zooms()[:3]
    zooms_after = img_after.header.get_zooms()[:3]
    shift = float(
        np.linalg.norm(_fov_center(img=img_after) - _fov_center(img=img_before))
    )
    metrics = [
        _metric(
            name="Voxel size before → after",
            value=f"{_fmt(values=zooms_before)} → {_fmt(values=zooms_after)}",
            unit="mm",
        ),
        _metric(
            name="Shape before → after",
            value=f"{img_before.shape[:3]} → {img_after.shape[:3]}",
        ),
        _metric(
            name="Field-of-view center shift",
            value=shift,
            unit="mm",
            ok=shift <= max(zooms_before),
            rule="≤ 1 original voxel",
            measures={"fov_shift_voxels": shift / max(zooms_before)},
        ),
        _nonfinite_metric(path=outputs["out_resliced"]),
    ]
    figures = [
        _mosaic(
            title="Mean b0 before and after reslicing",
            volumes=[
                _mean_b0(
                    path=inputs["input_files"],
                    bvals=bvals,
                    b0_threshold=b0_threshold,
                )[0],
                _mean_b0(
                    path=outputs["out_resliced"],
                    bvals=bvals,
                    b0_threshold=b0_threshold,
                )[0],
            ],
            labels=["before", "after"],
        )
    ]
    return metrics, figures


def qc_b0_extraction(*, outputs, inputs, io_config, max_rows=8):
    """b0 indices and consistency of the b0 volumes.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; unused, the b0 volumes are
        read from the stage input.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.
    max_rows : int, optional
        Maximum number of b0 volumes shown in the mosaic.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    bvals, threshold = _bvals(inputs=inputs, io_config=io_config)
    idx = np.flatnonzero(bvals <= threshold)
    metrics = [
        _metric(name="b0 indices", value=", ".join(map(str, idx))),
        _metric(
            name="b0 volumes",
            value=int(idx.size),
            ok=idx.size > 0,
            rule="> 0",
            fail=True,
            measures={"b0_volumes": int(idx.size)},
        ),
    ]
    if not idx.size:
        return metrics, []
    b0s, _ = _load_volume(path=inputs["input_files"], volumes=idx)
    if b0s.ndim == 3:
        b0s = b0s[..., None]
    mask = foreground_mask(volume=b0s.mean(axis=-1))
    means = b0s[mask].mean(axis=0)
    cv = float(np.std(means) / np.mean(means))
    metrics.append(
        _metric(
            name="CV of b0 mean intensity",
            value=cv,
            ok=cv <= QC_THRESHOLDS["b0_intensity_cv"],
            rule=f"≤ {QC_THRESHOLDS['b0_intensity_cv']}",
            measures={"b0_cv": cv},
        )
    )
    shown = idx[:max_rows]
    figures = [
        _mosaic(
            title=f"b0 volumes (first {shown.size} of {idx.size})",
            volumes=[b0s[..., i] for i in range(shown.size)],
            labels=[f"volume {i}" for i in shown],
            n_cuts=4,
        )
    ]
    return metrics, figures


def qc_brain_mask(*, outputs, inputs, io_config, cli="dipy_brain_mask"):
    """Masking method, volume, connectivity and coverage of the brain mask.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_mask``.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.
    cli : str, optional
        CLI of the stage, which tells the masking method: ``dipy_median_otsu``
        or ``dipy_brain_mask``, read for its ``method``.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    method = (
        "median_otsu"
        if cli == "dipy_median_otsu"
        else str(_stage_option(inputs=inputs, cli=cli, name="method")).lower()
    )
    bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
    mask, affine = _load_volume(path=outputs["out_mask"])
    mask = mask > 0
    labels, n_components = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    largest = float(sizes.max() / sizes.sum()) if sizes.size else 0.0
    fraction = float(mask.mean())
    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    volume_ml = float(mask.sum() * voxel_volume / 1000)
    flat_face = flat_face_fraction(mask=mask)
    fov_max = QC_THRESHOLDS["mask_fov_fraction"]
    metrics = [
        _metric(
            name="Masking method",
            value=MASK_METHOD_LABELS.get(method, method),
            help="Method that computed the brain mask, set by the 'method' "
            "option of dipy_brain_mask.",
        ),
        _metric(
            name="Mask voxels",
            value=int(mask.sum()),
            ok=bool(mask.any()),
            rule="> 0",
            fail=True,
        ),
        _metric(
            name="Mask volume",
            value=volume_ml,
            unit="mL",
            help="An adult brain is about 1100 to 1700 mL.",
            measures={"volume_ml": volume_ml},
        ),
        _metric(
            name="Connected components",
            value=int(n_components),
            ok=n_components == 1,
            rule="= 1",
        ),
        _metric(
            name="Share of the mask in its largest component",
            value=100 * largest,
            unit="%",
            measures={"largest_component": largest},
        ),
        _metric(
            name="Largest flat face",
            value=100 * flat_face,
            unit="%",
            help="Share of the widest brain section left at once by the mask "
            "between two neighboring slices. A brain narrows smoothly, about "
            "5 to 15 %; a mask truncated by a plane, or a brain cut by the "
            "field of view, reaches 100 %.",
            measures={"flat_face": flat_face},
        ),
        _metric(
            name="Fraction of field of view",
            value=100 * fraction,
            unit="%",
            ok=fraction < fov_max,
            rule=f"< {100 * fov_max:g} %",
            measures={"fov_fraction": fraction},
        ),
    ]
    background = (
        "mean b0"
        if nib.load(_first_path(value=inputs["input_files"])).ndim == 4
        else "input image"
    )
    figures = [
        _mosaic(
            title=f"Brain mask contour over the {background}",
            volumes=[
                _mean_b0(
                    path=inputs["input_files"],
                    bvals=bvals,
                    b0_threshold=b0_threshold,
                )[0]
            ],
            labels=[background],
            overlay=mask,
        )
    ]
    return metrics, figures


def _nonfinite_maps_metric(*, counts, n_voxels):
    """Brain voxels where a scalar map is NaN or infinite.

    Parameters
    ----------
    counts : dict
        ``map name -> count`` of non-finite voxels inside the brain mask.
    n_voxels : int
        Voxels of the brain mask.

    Returns
    -------
    dict
        Metric record, measuring the fraction of the brain mask for the
        worst map.
    """
    worst = max(counts.values())
    return _metric(
        name="Brain voxels with NaN or infinite map values",
        value=", ".join(f"{name} {count}" for name, count in counts.items()),
        ok=worst == 0,
        rule="= 0",
        help="Voxels where the model fit failed. Range checks and "
        "histograms leave them out, and they propagate through later "
        "stages.",
        measures={"nonfinite_fraction": worst / n_voxels if n_voxels else 0.0},
    )


def _maps_qc(*, outputs, mask, keys):
    """Range metrics, histograms and mosaic of scalar diffusion maps."""
    metrics, values, volumes, nonfinite = [], {}, {}, {}
    for key in keys:
        path = outputs.get(f"out_{key}", "")
        if not _is_nifti(path=path):
            continue
        data, _ = _load_volume(path=path)
        finite = np.isfinite(data)
        nonfinite[key.upper()] = int(np.count_nonzero(mask & ~finite))
        vals = data[mask & finite]
        if not vals.size:
            continue
        values[key.upper()] = vals
        volumes[key.upper()] = np.nan_to_num(data * mask)
        metrics += _map_metrics(
            name=key.upper(), values=vals, bounds=METRIC_RANGES[key]
        )
    if nonfinite:
        metrics.append(
            _nonfinite_maps_metric(
                counts=nonfinite, n_voxels=int(np.count_nonzero(mask))
            )
        )
    if not values:
        return metrics, []
    figures = [
        _histograms(title="Metric distributions inside the brain mask", values=values),
        _mosaic(
            title="Metric maps",
            volumes=list(volumes.values()),
            labels=list(volumes.keys()),
            cmaps=[METRIC_COLORMAPS.get(k.lower()) for k in volumes],
        ),
    ]
    return metrics, figures


def _signal_nrmse(*, measured, predicted, bvals, b0_threshold=B0_THRESHOLD):
    """Per-voxel NRMSE between measured and predicted signals.

    Both signals are divided by their own mean b0 so that absolute and
    S0-normalised predictions compare alike.

    Parameters
    ----------
    measured, predicted : ndarray, shape (n_voxels, n_volumes)
        Signals of the voxels to evaluate.
    bvals : ndarray
        b-values, used to find the b0 volumes.
    b0_threshold : float, optional
        b-value at or below which a volume counts as a b0.

    Returns
    -------
    ndarray, shape (n_voxels,)
        NRMSE of each voxel.
    """
    b0 = _b0_indices(bvals=bvals, n_volumes=measured.shape[-1], threshold=b0_threshold)
    measured = measured / np.maximum(measured[:, b0].mean(-1, keepdims=True), 1e-6)
    model = predicted / np.maximum(predicted[:, b0].mean(-1, keepdims=True), 1e-6)
    return np.sqrt(np.mean((model - measured) ** 2, axis=-1)) / np.maximum(
        measured.mean(axis=-1), 1e-6
    )


def _scatter(*, values, mask):
    """3D map holding ``values`` in ``mask`` and zero elsewhere."""
    volume = np.zeros(mask.shape, dtype=np.float32)
    volume[mask] = values
    return volume


def _corpus_callosum(*, rgb, mask):
    """Corpus callosum: left-right fibers in the middle of the brain.

    As in the DIPY example on SNR in the corpus callosum, the voxels of the
    central half of the brain-mask bounding box whose color FA is mostly
    red (R ≥ 0.6, G and B ≤ 0.1), reduced to their largest connected
    component.

    Parameters
    ----------
    rgb : ndarray
        Color FA, the last axis holding R, G and B.
    mask : ndarray of bool
        Brain mask.

    Returns
    -------
    ndarray of bool
        Corpus callosum voxels, empty when none is found.
    """
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    mins, maxs = (np.array(bound) for bound in bounding_box(mask))
    quarter = (maxs - mins) // 4
    box = np.zeros(mask.shape, dtype=bool)
    box[tuple(slice(lo, hi) for lo, hi in zip(mins + quarter, maxs - quarter))] = True
    left_right = (
        box & mask & (rgb[..., 0] >= 0.6) & (rgb[..., 1] <= 0.1) & (rgb[..., 2] <= 0.1)
    )
    if not left_right.any():
        return left_right
    return clean_cc_mask(left_right) > 0


def _cc_snr_metrics(*, signal, bvals, bvecs, b0_threshold, shell_tol=100):
    """SNR of the b0 and of each shell in the corpus callosum, as MRIQC.

    The noise is the robust spread (normalized median absolute deviation)
    of the mean b0 across the corpus callosum, a white matter region of
    nearly uniform signal. A shell has its worst SNR along the gradient
    closest to left-right, which the callosal fibers attenuate most, and
    its best along the gradient furthest from it.

    Parameters
    ----------
    signal : ndarray (n_voxels, n_volumes)
        Signal of the corpus callosum voxels.
    bvals : ndarray
        b-values.
    bvecs : ndarray
        b-vectors.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    shell_tol : float
        b-values closer than this belong to the same shell.

    Returns
    -------
    list of dict
        Metric records, empty when the corpus callosum is too small or
        its b0 has no spread.
    """
    if signal.shape[0] < 10:
        return []
    b0 = _b0_indices(bvals=bvals, n_volumes=signal.shape[1], threshold=b0_threshold)
    mean_b0 = signal[:, b0].mean(axis=1)
    sigma = float(median_abs_deviation(mean_b0, scale="normal"))
    if not sigma > 0:
        return []
    snr_b0 = float(mean_b0.mean()) / sigma
    limit = QC_THRESHOLDS["cc_snr_b0"]
    metrics = [
        _metric(
            name="b0 SNR in the corpus callosum",
            value=snr_b0,
            ok=snr_b0 >= limit,
            rule=f"≥ {limit:g}",
            help=f"Mean b0 signal of the {signal.shape[0]} corpus callosum "
            "voxels over the spread of that signal across them. A low value "
            "means noisy data, which biases FA upward and makes peaks noisy.",
            measures={"snr_cc_b0": snr_b0},
        )
    ]
    weighted = bvals > b0_threshold
    if not weighted.any():
        return metrics
    norms = np.linalg.norm(bvecs, axis=1)
    lateral = np.abs(bvecs[:, 0]) / np.where(norms > 0, norms, 1)
    ranges = []
    for shell in unique_bvals_tolerance(bvals[weighted], tol=shell_tol):
        idx = get_bval_indices(bvals, shell, tol=shell_tol)
        idx = idx[weighted[idx]]
        means = signal[:, idx].mean(axis=0) / sigma
        order = np.argsort(lateral[idx])
        ranges.append(f"b={shell:g}: {means[order[-1]]:.1f} – {means[order[0]]:.1f}")
    metrics.append(
        _metric(
            name="Diffusion-weighted SNR in the corpus callosum (worst – best)",
            value="; ".join(ranges),
            help="Per shell, the SNR along the gradient closest to left-right, "
            "where the callosal fibers attenuate the signal most, and furthest "
            "from it. Under about 2 the signal reaches the noise floor, which "
            "is expected at high b-values for the worst direction.",
        )
    )
    return metrics


def qc_dti(*, outputs, inputs, io_config):
    """DTI metric ranges, tensor fit residual and badly fitting volumes.

    The residual is computed on the brain-mask voxels only, so that neither
    the predicted signal nor the tensor parameters are held for the whole
    field of view.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_fa``, ``out_md``,
        ``out_ad``, ``out_rd`` and, for the residual, ``out_eval``,
        ``out_evec`` and ``out_s0`` when they exist.
    inputs : dict
        Resolved stage parameters; reads ``mask_files``, ``input_files``
        and, when present, ``bvalues_files``, ``bvectors_files``,
        ``b0_threshold`` and ``fit_method``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the gradients.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Volumes that do not fit the tensor model, if any. Empty when the
        residual cannot be computed.
    """
    mask = _load_mask(path=inputs["mask_files"])
    metrics, figures = _maps_qc(
        outputs=outputs, mask=mask, keys=["fa", "md", "ad", "rd"]
    )

    evals_path, evecs_path = outputs.get("out_eval", ""), outputs.get("out_evec", "")
    fa_path = outputs.get("out_fa", "")
    rgb = None
    if _is_nifti(path=fa_path) and _is_nifti(path=evecs_path):
        fa = np.clip(np.nan_to_num(_load_volume(path=fa_path)[0]), 0, 1) * mask
        rgb = color_fa(fa, _load_volume(path=evecs_path)[0])
        rgb = np.abs(
            reorient_vectors(
                rgb,
                nib.orientations.io_orientation(
                    nib.load(_first_path(value=evecs_path)).affine
                ),
                "RAS",
                axis=-1,
            )
        )
        bright = np.percentile(rgb.max(-1)[mask], 95) if mask.any() else 1.0
        figures.append(
            _mosaic(
                title="Direction-encoded color FA (red: left-right, green: "
                "anterior-posterior, blue: inferior-superior)",
                volumes=[np.clip(rgb / (bright or 1.0), 0, 1)],
                labels=["color FA"],
            )
        )
    if not (_is_nifti(path=evals_path) and _is_nifti(path=evecs_path)):
        return metrics, figures
    bvals, bvecs, b0_threshold = _gradients(inputs=inputs, io_config=io_config)
    measured = _load_volume(path=inputs["input_files"])[0][mask]
    if rgb is not None:
        cc = _corpus_callosum(rgb=rgb, mask=mask)
        metrics += _cc_snr_metrics(
            signal=measured[cc[mask]],
            bvals=bvals,
            bvecs=reorient_vectors(
                bvecs,
                nib.orientations.io_orientation(
                    nib.load(_first_path(value=inputs["input_files"])).affine
                ),
                "RAS",
                axis=-1,
            ),
            b0_threshold=b0_threshold,
        )
    evals = _load_volume(path=evals_path)[0][mask]
    evecs = _load_volume(path=evecs_path)[0][mask]
    if _is_nifti(path=outputs.get("out_s0", "")):
        s0 = _load_volume(path=outputs["out_s0"])[0][mask]
    else:
        b0 = _b0_indices(
            bvals=bvals, n_volumes=measured.shape[-1], threshold=b0_threshold
        )
        s0 = measured[:, b0].mean(-1)
    params = np.concatenate([evals, evecs.reshape(-1, 9)], axis=-1)
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=b0_threshold)
    predicted = tensor_prediction(params, gtab, s0).astype(measured.dtype)

    nrmse = _signal_nrmse(
        measured=measured, predicted=predicted, bvals=bvals, b0_threshold=b0_threshold
    )
    median = float(np.nanmedian(nrmse))
    limit = QC_THRESHOLDS["dti_residual_nrmse"]
    metrics.append(
        _metric(
            name="Tensor fit residual (median NRMSE)",
            value=median,
            ok=median <= limit,
            rule=f"≤ {limit}; if not, consider fit_method='RESTORE'",
            measures={"residual_nrmse": median},
        )
    )
    figures.append(
        _mosaic(
            title="Tensor fit residual (NRMSE)",
            volumes=[_scatter(values=nrmse, mask=mask)],
            labels=["NRMSE"],
            cmaps=[METRIC_COLORMAPS["nrmse"]],
        )
    )
    outlier_metrics, outlier_figures, summary = _volume_outliers(
        measured=measured,
        predicted=predicted,
        bvals=bvals,
        b0_threshold=b0_threshold,
        fit_method=str(inputs.get("fit_method", "WLS")),
    )
    return metrics + outlier_metrics, figures + outlier_figures, summary


def _volume_outliers(
    *, measured, predicted, bvals, b0_threshold, fit_method, shell_tol=100
):
    """Volumes the tensor model does not explain, by the RESTORE outlier rule.

    RESTORE treats a measurement as an outlier when it lies more than three
    noise standard deviations from the model prediction. The noise level is
    the robust (median absolute deviation) spread of the residuals of each
    shell, and each volume is compared with the others of its shell: a low
    b-value keeps more signal, hence larger residuals, and the tensor fits
    a high b-value worse. A volume corrupted as a whole, by motion during
    the readout, signal dropout or table vibration, holds far more outliers
    than the others of its shell.

    Parameters
    ----------
    measured, predicted : ndarray (n_voxels, n_volumes)
        Signal in the brain mask and its tensor prediction.
    bvals : ndarray
        b-values.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    fit_method : str
        Fit method of the stage, to word the advice.
    shell_tol : float, optional
        b-values closer than this belong to the same shell.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Plain-language verdict naming the volumes to consider removing.
    """
    residual = measured - predicted
    dwi = bvals > b0_threshold
    if not dwi.any():
        return [], [], ""
    fraction = np.zeros(bvals.size)
    limits = np.full(bvals.size, np.inf)
    typical = {}
    for shell in unique_bvals_tolerance(bvals[dwi], tol=shell_tol):
        idx = get_bval_indices(bvals, shell, tol=shell_tol)
        spread = residual[:, idx]
        sigma = float(median_abs_deviation(spread, axis=None, scale="normal"))
        if not sigma > 0:
            continue
        fraction[idx] = np.mean(np.abs(spread) > 3 * sigma, axis=0)
        typical[int(round(shell))] = float(np.median(fraction[idx]))
        limits[idx] = max(
            QC_THRESHOLDS["volume_outlier_fraction"],
            QC_THRESHOLDS["volume_outlier_ratio"] * typical[int(round(shell))],
        )
    if not typical:
        return [], [], ""
    flagged = dwi & (fraction > limits)
    bad = np.flatnonzero(flagged)
    listing = ", ".join(f"{i} ({100 * fraction[i]:.0f} %)" for i in bad) or "none"
    shares = ", ".join(f"b={b} {100 * t:.1f} %" for b, t in typical.items())
    limit = float(limits[np.isfinite(limits)].max())
    metrics = [
        _metric(
            name="Volumes that do not fit the tensor model",
            value=listing,
            ok=not bad.size,
            rule=f"outlier share ≤ {100 * limit:.0f} % of brain voxels",
            help="Per volume, the share of brain voxels whose signal lies more "
            "than 3 noise SD from the tensor prediction (the RESTORE outlier "
            "rule), compared with the other volumes of its shell: the noise "
            "and the tensor misfit grow with the b-value. Typical share per "
            f"shell here: {shares}.",
            measures={"outlier_volumes": bad.size / int(dwi.sum())},
        )
    ]
    restore = fit_method.upper() == "RESTORE"
    if bad.size:
        names = ", ".join(str(i) for i in bad)
        summary = (
            f"Volume{'s' if bad.size > 1 else ''} {names} "
            f"{'do' if bad.size > 1 else 'does'} not fit the tensor model: "
            "too many brain voxels are outliers compared with the other "
            f"volumes. Inspect {'them' if bad.size > 1 else 'it'} in Skyline; "
            "if it shows signal dropout, motion artifacts or striping, remove "
            f"{'them' if bad.size > 1 else 'it'} from the DWI file and from the "
            "b-values and b-vectors before fitting"
            + (
                ". RESTORE already down-weights their outlying voxels in this fit."
                if restore
                else ", or fit with fit_method='RESTORE', which down-weights "
                "outlying measurements."
            )
        )
    else:
        summary = (
            "Every diffusion-weighted volume fits the tensor model about as well "
            "as the others: no volume needs to be removed."
        )
    figures = [
        _volume_bars(
            title="Share of brain voxels that are tensor-fit outliers, per volume",
            values=100 * fraction,
            flagged=flagged,
            ylabel="outlier voxels (%)",
            threshold=100 * np.where(np.isfinite(limits), limits, np.nan),
            note="Red bars are above the dashed limit of their shell: candidate "
            "volumes to remove.",
        )
    ]
    return metrics, figures, summary


def qc_force(*, outputs, inputs, io_config):
    """FORCE metric ranges, match uncertainty and signal matching error.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads the scalar maps
        (``out_fa``, ``out_md``, ``out_rd``, ``out_mk``, ``out_ak``,
        ``out_rk``), ``out_uncertainty``, ``out_ambiguity``,
        ``out_num_fibers`` and ``out_predicted_signal`` when they exist.
    inputs : dict
        Resolved stage parameters; reads ``mask_files``, ``input_files`` and,
        when present, ``bvalues_files`` and ``b0_threshold``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the b-values.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    mask = _load_mask(path=inputs["mask_files"])
    metrics, figures = _maps_qc(
        outputs=outputs, mask=mask, keys=["fa", "md", "rd", "mk", "ak", "rk"]
    )
    volumes, labels = [], []
    for key in ("uncertainty", "ambiguity"):
        path = outputs.get(f"out_{key}", "")
        if not _is_nifti(path=path):
            continue
        data, _ = _load_volume(path=path)
        metrics.append(
            _metric(name=f"Median {key}", value=float(np.nanmedian(data[mask])))
        )
        volumes.append(np.nan_to_num(data * mask))
        labels.append(key)
    if volumes:
        figures.append(
            _mosaic(
                title="Match uncertainty and ambiguity",
                volumes=volumes,
                labels=labels,
                cmaps=[METRIC_COLORMAPS[label] for label in labels],
            )
        )
    fibers_path, fa_path = outputs.get("out_num_fibers", ""), outputs.get("out_fa", "")
    if _is_nifti(path=fibers_path) and _is_nifti(path=fa_path):
        fa_min = QC_THRESHOLDS["white_matter_fa"]
        white = mask & (_load_volume(path=fa_path)[0] > fa_min)
        if white.any():
            multi = float(np.mean(_load_volume(path=fibers_path)[0][white] >= 2))
            metrics.append(
                _metric(
                    name=f"White matter voxels (FA > {fa_min:g}) with 2+ fibers",
                    value=100 * multi,
                    unit="%",
                    help="Crossings are common in white matter, but a large "
                    "share in its most anisotropic voxels points at spurious "
                    "peaks, which make peak-following tracking stop early.",
                    measures={"multi_fiber_fraction": multi},
                )
            )

    if _is_nifti(path=outputs.get("out_predicted_signal", "")):
        bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
        predicted, _ = _load_volume(path=outputs["out_predicted_signal"])
        shape, predicted = predicted.shape, predicted[mask]
        data, _ = _load_volume(path=inputs["input_files"])
        if data.shape == shape:
            nrmse = _signal_nrmse(
                measured=data[mask],
                predicted=predicted,
                bvals=bvals,
                b0_threshold=b0_threshold,
            )
            metrics.append(
                _metric(
                    name="Signal matching error (median NRMSE)",
                    value=float(np.nanmedian(nrmse)),
                    measures={"matching_nrmse": float(np.nanmedian(nrmse))},
                )
            )
            figures.append(
                _mosaic(
                    title="Signal matching error (NRMSE)",
                    volumes=[_scatter(values=nrmse, mask=mask)],
                    labels=["NRMSE"],
                    cmaps=[METRIC_COLORMAPS["nrmse"]],
                )
            )
    return metrics, figures


def qc_tracking(*, outputs, inputs, io_config):
    """Streamline count and length distribution.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_tractogram``.
    inputs : dict
        Resolved stage parameters; reads ``tracking_method``, ``step_size``
        and ``seed_density``, the ``dipy_track`` defaults otherwise.
    io_config : dict
        Pipeline ``[io]`` section; unused.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Tracking method used.
    """
    method = str(_stage_option(inputs=inputs, cli="dipy_track", name="tracking_method"))
    label = TRACKING_LABELS.get(method.lower(), method)
    settings = [
        _metric(name="Tracking method", value=label),
        _metric(
            name="Step size",
            value=_stage_option(inputs=inputs, cli="dipy_track", name="step_size"),
            unit="mm",
        ),
        _metric(
            name="Seeds per voxel",
            value=int(
                _stage_option(inputs=inputs, cli="dipy_track", name="seed_density")
            )
            ** 3,
        ),
    ]
    with _open_streamlines(path=outputs["out_tractogram"]) as streamlines:
        metrics = settings + [
            _metric(
                name="Streamlines",
                value=len(streamlines),
                ok=len(streamlines) > 0,
                rule="> 0",
                fail=True,
                measures={"streamlines": len(streamlines)},
            )
        ]
        if not len(streamlines):
            return metrics, [], f"Tracking method: {label}."
        lengths = _lengths(streamlines=streamlines)
        figure = _streamlines_figure(
            title="Tractogram", groups=[("tractogram", streamlines)]
        )
    short_mm = QC_THRESHOLDS["short_streamline_mm"]
    short_max = QC_THRESHOLDS["short_streamline_fraction"]
    long_mm = QC_THRESHOLDS["long_streamline_mm"]
    short = float(np.mean(lengths < short_mm))
    long = float(np.mean(lengths > long_mm))
    metrics += [
        _metric(
            name="Length min / mean / median / max",
            value=_fmt(
                values=[
                    lengths.min(),
                    lengths.mean(),
                    np.median(lengths),
                    lengths.max(),
                ]
            ),
            unit="mm",
            measures={"median_length_mm": float(np.median(lengths))},
        ),
        _metric(
            name=f"Streamlines shorter than {short_mm:g} mm",
            value=100 * short,
            unit="%",
            ok=short <= short_max,
            rule=f"≤ {100 * short_max:g} %",
            measures={"short_fraction": short},
        ),
        _metric(
            name=f"Streamlines longer than {long_mm:g} mm",
            value=100 * long,
            unit="%",
            help="Long-range streamlines are those the bundle segmentation "
            "needs; almost none means tracking stops too early.",
            measures={"long_fraction": long},
        ),
    ]
    figures = [
        _histograms(title="Streamline length", values={"length (mm)": lengths}),
        figure,
    ]
    return metrics, figures, f"Tracking method: {label}."


def _affine_metrics(
    *, affine, named_angles=False, translation_measure=False, scale_range=None
):
    """Translation, rotation and, optionally, scale of an affine.

    Parameters
    ----------
    affine : ndarray, shape (4, 4)
        Affine transform.
    named_angles : bool, optional
        Label the rotation angles pitch, roll and yaw, and explain them.
    translation_measure : bool, optional
        Name the translation metric ``Translation (x, y, z)`` and give it
        the ``translation_mm`` measure, its norm.
    scale_range : tuple of float, optional
        Plausible ``(low, high)`` range of each scale factor. If given, a
        ``Scale`` metric with the ``scale`` measure is added.

    Returns
    -------
    list of dict
        Metric records; the rotation carries the ``rotation_deg`` measure,
        its largest absolute angle.
    """
    scale, _, angles, translate, _ = decompose_matrix(affine)
    degrees = np.degrees(angles)
    metrics = [
        _metric(
            name="Translation (x, y, z)" if translation_measure else "Translation",
            value=_fmt(values=translate),
            unit="mm",
            measures={"translation_mm": float(np.linalg.norm(translate))}
            if translation_measure
            else None,
        ),
        _metric(
            name="Rotation",
            value=", ".join(
                f"{name} {angle:.3g}" for name, angle in zip(ROTATION_NAMES, degrees)
            )
            if named_angles
            else _fmt(values=degrees),
            unit="deg",
            help="Pitch nods the head (about the left-right axis), roll "
            "tilts it to a shoulder (about the front-back axis), yaw turns "
            "it (about the up-down axis)."
            if named_angles
            else "",
            measures={"rotation_deg": float(np.abs(degrees).max())},
        ),
    ]
    if scale_range is not None:
        lo, hi = scale_range
        metrics.append(
            _metric(
                name="Scale",
                value=_fmt(values=scale),
                ok=bool(np.all((np.asarray(scale) >= lo) & (np.asarray(scale) <= hi))),
                rule=f"each in [{lo}, {hi}]",
                measures={"scale": scale},
            )
        )
    return metrics


def qc_register(*, outputs, inputs, io_config):
    """Affine plausibility and centroid distance of streamline registration.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_affine``,
        ``out_moved`` and, when they all exist, ``out_stat_centroids``,
        ``out_moving_centroids`` and ``out_moved_centroids``.
    inputs : dict
        Resolved stage parameters; reads ``static_files`` when present.
    io_config : dict
        Pipeline ``[io]`` section; unused.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    affine = np.loadtxt(outputs["out_affine"])
    metrics = [
        _metric(name="Affine", value=np.array2string(affine, precision=3)),
        *_affine_metrics(affine=affine, scale_range=QC_THRESHOLDS["slr_scale"]),
    ]
    centroid_paths = [
        outputs.get(key, "")
        for key in ("out_stat_centroids", "out_moving_centroids", "out_moved_centroids")
    ]
    centroid_figure = None
    with contextlib.ExitStack() as stack:
        if all(os.path.exists(p) for p in centroid_paths):
            static, moving, moved = (
                stack.enter_context(_open_streamlines(path=p)) for p in centroid_paths
            )
            before = _mean_min_mdf(a=static, b=moving)
            after = _mean_min_mdf(a=static, b=moved)
            centroid_figure = _streamlines_figure(
                title="Atlas centroids (yellow) and registered subject centroids "
                "(magenta)",
                groups=[("atlas", static), ("subject, registered", moved)],
                colors=[ATLAS_COLOR, MOVED_COLOR],
                balanced=True,
            )
            metrics += [
                _metric(name="Centroid distance before", value=before, unit="mm"),
                _metric(
                    name="Centroid distance after",
                    value=after,
                    unit="mm",
                    ok=after <= before,
                    rule="≤ distance before",
                    measures={
                        "centroid_distance_mm": after,
                        "centroid_ratio": after / before if before > 0 else None,
                    },
                ),
            ]
        moved = stack.enter_context(_open_streamlines(path=outputs["out_moved"]))
        metrics.append(_metric(name="Moved streamlines", value=len(moved)))
        groups = [("subject, registered", moved)]
        atlas = _first_path(value=inputs.get("static_files", ""))
        if atlas:
            groups.insert(
                0, ("atlas", stack.enter_context(_open_streamlines(path=atlas)))
            )
        figures = [
            _streamlines_figure(
                title="Atlas (yellow) and registered subject (magenta) tractograms",
                groups=groups,
                colors=[ATLAS_COLOR, MOVED_COLOR][-len(groups) :],
                balanced=True,
            ),
            centroid_figure,
        ]
    return metrics, figures


def _bundle_name(*, path, stem, known):
    """Bundle name of a mixed-name output file, matched against atlas names."""
    base = Path(path).name.split(".")[0].removesuffix(stem).rstrip("_")
    matches = [k for k in known if f"_{k}_" in f"_{base}_"]
    return max(matches, key=len) if matches else base


def _bundles_qc(*, out_dir, stem, io_config):
    """Per-bundle streamline counts and a colored projection.

    Bundles are globbed from ``out_dir`` rather than read from the stage
    outputs, which only carry the first of the recognized bundles.

    Parameters
    ----------
    out_dir : str
        Directory holding one tractogram per recognized bundle.
    stem : str
        Trailing part of the bundle file names, before the extension.
    io_config : dict
        Pipeline ``[io]`` section, read for ``bundle_atlas_dir``.

    Returns
    -------
    metrics : list of dict
        One record per bundle.
    figures : list of dict
        Projection of all bundles, colored per bundle.
    """
    files = sorted(Path(out_dir).glob(f"*{stem}.tr[xk]"))
    atlas_dir = io_config.get("bundle_atlas_dir", "")
    known = (
        [p.name.split(".")[0] for p in Path(atlas_dir).glob("*.tr[xk]")]
        if atlas_dir
        else []
    )
    min_count = QC_THRESHOLDS["min_bundle_streamlines"]

    metrics, groups, found = [], [], []
    with contextlib.ExitStack() as stack:
        for f in files:
            name = _bundle_name(path=f, stem=stem, known=known)
            streamlines = stack.enter_context(_open_streamlines(path=f))
            mean_length = (
                _lengths(streamlines=streamlines).mean() if len(streamlines) else 0.0
            )
            metrics.append(
                _metric(
                    name=f"{name} (mean length {mean_length:.0f} mm)",
                    value=len(streamlines),
                    unit="streamlines",
                    ok=len(streamlines) >= min_count,
                    rule=f"≥ {min_count}",
                )
            )
            if len(streamlines):
                groups.append((name, streamlines))
            if len(streamlines) >= min_count:
                found.append(name)
        figures = (
            [_streamlines_figure(title="Bundles", groups=groups)] if groups else []
        )
    expected = len(known) or len(files)
    metrics.insert(
        0,
        _metric(
            name=f"Bundles with at least {min_count} streamlines",
            value=f"{len(found)} of {expected}",
            ok=bool(found),
            rule="> 0",
            fail=True,
            measures={
                "bundle_fraction": len(found) / expected if expected else 0.0,
                "bundles": found,
                "bundle_count": len(found),
            },
        ),
    )
    return metrics, figures


def qc_segment_bundles(*, outputs, inputs, io_config):
    """Streamline count of each RecoBundles bundle, in atlas space.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_dir``.
    inputs : dict
        Resolved stage parameters; unused.
    io_config : dict
        Pipeline ``[io]`` section, read for ``bundle_atlas_dir``.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    return _bundles_qc(
        out_dir=outputs["out_dir"], stem="recognized", io_config=io_config
    )


def qc_label_bundles(*, outputs, inputs, io_config):
    """Streamline count of each bundle, in native space.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_dir``.
    inputs : dict
        Resolved stage parameters; reads ``labels_files``, the streamline
        indices of the bundles RecoBundles recognized.
    io_config : dict
        Pipeline ``[io]`` section, read for ``bundle_atlas_dir``.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    metrics, figures = _bundles_qc(
        out_dir=outputs["out_dir"], stem="recognized_orig", io_config=io_config
    )
    labels = [
        f
        for pattern in np.ravel([inputs.get("labels_files") or []]).tolist()
        for f in sorted(glob.glob(str(pattern)))
    ]
    min_count = QC_THRESHOLDS["min_bundle_streamlines"]
    recognized = sum(len(np.load(f)) >= min_count for f in labels)
    if labels:
        missing = max(recognized - metrics[0]["measures"]["bundle_count"], 0)
        metrics.insert(
            1,
            _metric(
                name="Recognized bundles lost in native space",
                value=int(missing),
                ok=missing == 0,
                rule="= 0",
                help=f"Bundles RecoBundles found ({recognized}) that have fewer "
                f"than {min_count} streamlines once mapped back to the subject.",
                measures={"missing_bundles": int(missing)},
            ),
        )
    return metrics, figures


def qc_buan_profiles(*, outputs, inputs, io_config):
    """Completeness and plot of BUAN along-tract profiles.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_dir``.
    inputs : dict
        Resolved stage parameters; unused.
    io_config : dict
        Pipeline ``[io]`` section; unused.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    files = sorted(Path(outputs["out_dir"]).glob("*_profile.npy"))
    profiles = {}
    for f in files:
        bundle, _, metric = f.stem.removesuffix("_profile").rpartition("_")
        profiles.setdefault(bundle, {})[metric] = np.load(f).astype(float)
    values = [p for metrics in profiles.values() for p in metrics.values()]
    nan_fraction = float(np.mean(np.isnan(np.concatenate(values)))) if values else 0.0
    metrics = [
        _metric(
            name="Profiles",
            value=len(files),
            ok=bool(files),
            rule="> 0",
            fail=True,
            measures={"profiles": len(files)},
        ),
        _metric(
            name="Profile points that are NaN",
            value=100 * nan_fraction,
            unit="%",
            ok=nan_fraction == 0,
            rule="= 0 %",
            measures={"nan_fraction": nan_fraction},
        ),
    ]
    figures = []
    if profiles:
        figures.append(
            _profiles_figure(
                title="Along-tract profiles (normalized z-score)", profiles=profiles
            )
        )
    return metrics, figures


def _stage_option(*, inputs, cli, name):
    """Value a stage ran with: its own setting, else the workflow default."""
    if name in inputs:
        return inputs[name]
    run = cli_workflow_class(cli=cli).run
    return inspect.signature(run).parameters[name].default


def _info_files(*, inputs, io_config):
    """DWI, b-values and b-vectors files among the inputs of ``dipy_info``.

    Files are told apart as ``dipy_info`` does, by extension and by ``bval``
    or ``bvec`` in their name; the ``[io]`` section fills in what is missing.
    """
    found = {"dwi": None, "bvals": None, "bvecs": None}
    values = inputs.get("input_files") or []
    for value in values if isinstance(values, (list, tuple)) else [values]:
        path = _first_path(value=value)
        if path is None:
            continue
        name = Path(path).name.lower()
        key = (
            "bvals"
            if "bval" in name
            else "bvecs"
            if "bvec" in name
            else "dwi"
            if _is_nifti(path=path)
            else None
        )
        if key and found[key] is None:
            found[key] = path
    return tuple(
        path or _first_path(value=io_config.get(key) or "")
        for key, path in found.items()
    )


def _acquisition_metadata(*, dwi_path, io_config):
    """JSON sidecar of the DWI, by BIDS inheritance.

    The walk stops at the BIDS root when known, else at the DWI folder.

    Returns
    -------
    sidecar : str or None
        Nearest JSON file.
    metadata : dict
        Acquisition parameters, empty without a sidecar.
    """
    root = io_config.get("bids_folder") or Path(dwi_path).parent
    try:
        return read_sidecar(root=root, path=dwi_path)
    except (OSError, ValueError):
        return None, {}


def _trace_volumes(*, bvals, bvecs, b0_threshold):
    """Trace-weighted volumes: diffusion weighting without a direction.

    Parameters
    ----------
    bvals : ndarray
        b-values, one per volume.
    bvecs : ndarray
        b-vectors, one per volume.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.

    Returns
    -------
    ndarray of bool
        Volumes above ``b0_threshold`` with a zero b-vector, such as the
        trace image GE scanners append to the series.
    """
    return (np.asarray(bvals) > b0_threshold) & ~np.any(bvecs, axis=1)


def _ndc(*, data, mask, bvals, bvecs, b0_threshold):
    """Neighboring DWI correlation of a DWI inside its head foreground.

    The b-vectors are normalized first: DSI schemes scale them by the
    q-space radius, which ``gradient_table`` rejects, while the b-values
    already carry that radius. Trace-weighted volumes, which have no
    direction, are left out.

    Parameters
    ----------
    data : ndarray
        4D DWI.
    mask : ndarray of bool
        Head foreground.
    bvals : ndarray
        b-values, one per volume.
    bvecs : ndarray
        b-vectors, one per volume.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.

    Returns
    -------
    float or None
        Mean correlation of each diffusion-weighted volume with its
        nearest q-space neighbor, NaN when it is undefined (constant data),
        ``None`` when there are fewer than two diffusion-weighted volumes or
        head voxels.
    """
    norms = np.linalg.norm(bvecs, axis=1)
    if np.count_nonzero((bvals > b0_threshold) & (norms > 0)) < 2:
        return None
    unit = bvecs / np.where(norms > 0, norms, 1)[:, None]
    bvals = np.where(norms > 0, bvals, 0)
    gtab = gradient_table(bvals, bvecs=unit, b0_threshold=b0_threshold)
    if np.count_nonzero(mask) < 2:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(neighboring_dwi_correlation(data, gtab, mask=mask))


def _slice_axis(*, metadata):
    """Voxel axis of the slices, from ``SliceEncodingDirection``; 2 without it."""
    direction = str(metadata.get("SliceEncodingDirection", "k"))[:1]
    return "ijk".index(direction) if direction in ("i", "j", "k") else 2


def _slice_outliers(*, values, slice_index, bvals, shell_tol, excluded):
    """Slices whose mean signal departs from the other volumes of the shell.

    Within a shell, the mean signal of a slice barely changes from one
    gradient direction to the next. Following the slice-wise outlier
    replacement of FSL eddy, a slice of a volume is an outlier when its
    mean lies more than ``QC_THRESHOLDS["slice_outlier_z"]`` robust
    standard deviations from the shell median of that slice. It must also
    differ from it by more than ``QC_THRESHOLDS["slice_outlier_change"]``,
    so that the tight spread of clean data does not flag small changes.
    Darker slices are signal dropout, brighter ones spikes.

    Parameters
    ----------
    values : ndarray, shape (n_voxels, n_volumes)
        DWI signal of the head voxels.
    slice_index : ndarray of int, shape (n_voxels,)
        Acquisition slice of each voxel.
    bvals : ndarray
        b-values, one per volume.
    shell_tol : float
        b-values closer than this belong to the same shell.
    excluded : ndarray of bool
        Volumes left out of their shell, such as trace-weighted ones.

    Returns
    -------
    slices : ndarray of int
        Indices of the slices holding enough of the head to be checked.
    flagged : ndarray of bool, shape (n_slices, n_volumes)
        Outlier slices.
    checked : ndarray of bool, shape (n_volumes,)
        Volumes compared with their shell; those of shells with fewer than
        three volumes are not, and are never flagged.
    """
    counts = np.bincount(slice_index)
    slices = np.flatnonzero(counts >= max(20, 0.1 * counts.max(initial=0)))
    means = (
        np.stack(
            [
                np.bincount(slice_index, weights=values[:, v], minlength=counts.size)
                for v in range(values.shape[1])
            ],
            axis=1,
        )[slices]
        / counts[slices, None]
    )
    flagged = np.zeros(means.shape, dtype=bool)
    checked = np.zeros(means.shape[1], dtype=bool)
    for shell in unique_bvals_tolerance(bvals, tol=shell_tol):
        idx = get_bval_indices(bvals, shell, tol=shell_tol)
        idx = idx[~excluded[idx]]
        if idx.size < 3:
            continue
        checked[idx] = True
        shell_means = means[:, idx]
        median = np.median(shell_means, axis=1, keepdims=True)
        spread = median_abs_deviation(shell_means, axis=1, scale="normal")[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.abs(shell_means - median) / spread
            change = np.abs(shell_means / median - 1)
        flagged[:, idx] = (z > QC_THRESHOLDS["slice_outlier_z"]) & (
            change > QC_THRESHOLDS["slice_outlier_change"]
        )
    return slices, flagged, checked


def _raw_dwi_metrics(*, path, bvals, bvecs, b0_threshold, shell_tol, metadata):
    """NDC and slice outliers of the raw DWI, read once.

    Parameters
    ----------
    path : str
        4D DWI.
    bvals : ndarray
        b-values, one per volume.
    bvecs : ndarray
        b-vectors, one per volume.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    shell_tol : float
        b-values closer than this belong to the same shell.
    metadata : dict
        JSON sidecar, read for ``SliceEncodingDirection``.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    data = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    idx = _b0_indices(bvals=bvals, n_volumes=data.shape[-1], threshold=b0_threshold)
    mask = foreground_mask(volume=data[..., idx].mean(axis=-1))
    metrics, figures = [], []

    ndc = _ndc(
        data=data, mask=mask, bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold
    )
    if ndc is not None:
        ndc_min = QC_THRESHOLDS["ndc"]
        metrics.append(
            _metric(
                name="Neighboring DWI correlation (NDC)",
                value=ndc,
                ok=ndc >= ndc_min,
                rule=f"≥ {ndc_min:g}",
                help="Mean correlation, inside the head, between each "
                "diffusion-weighted volume and the one of nearest gradient. "
                "Motion, signal dropout and vibration lower it; under 0.4 "
                "points at poor data (Yeh et al. 2019). It is also lower for "
                "high b-values, whose signal is closer to the noise.",
                measures={"ndc": ndc},
            )
        )

    slices, flagged, checked = _slice_outliers(
        values=data[mask],
        slice_index=np.nonzero(mask)[_slice_axis(metadata=metadata)],
        bvals=bvals,
        shell_tol=shell_tol,
        excluded=_trace_volumes(bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold),
    )
    if slices.size and checked.any():
        bad = np.flatnonzero(flagged.any(axis=0))
        listing = (
            "; ".join(
                f"{v} (slice{'s' if flagged[:, v].sum() > 1 else ''} "
                f"{', '.join(str(s) for s in slices[flagged[:, v]])})"
                for v in bad
            )
            or "none"
        )
        z_max = QC_THRESHOLDS["slice_outlier_z"]
        change = QC_THRESHOLDS["slice_outlier_change"]
        metrics.append(
            _metric(
                name="Volumes with outlier slices (dropout or spikes)",
                value=listing,
                ok=not bad.size,
                rule="none",
                help="Slices whose mean signal lies more than "
                f"{z_max:g} robust SD and {100 * change:g} % away from the same "
                "slice in the other volumes of the shell. A dark slice is signal "
                "dropout, usually motion during the diffusion encoding; a bright "
                "one is a spike. Inspect the volume and consider removing it.",
                measures={"slice_outlier_fraction": float(flagged[:, checked].mean())},
            )
        )
        if bad.size:
            figures.append(
                _volume_bars(
                    title="Outlier slices per volume",
                    values=flagged.sum(axis=0),
                    flagged=flagged.any(axis=0),
                    ylabel="outlier slices",
                )
            )
    return metrics, figures


def qc_info(*, outputs, inputs, io_config):
    """Image, gradient scheme and acquisition parameters of the input data.

    The same checks as ``dipy_info`` on the DWI, b-values and b-vectors,
    kept in the report rather than only in the log, plus the number of
    distinct gradient directions, the acquisition parameters of the JSON
    sidecar when there is one and, on the raw DWI, its neighboring DWI
    correlation (NDC) and the volumes with outlier slices. Trace-weighted
    volumes, diffusion-weighted without a direction, are counted apart and
    left out of every other check.

    Parameters
    ----------
    outputs : dict
        Stage outputs; unused.
    inputs : dict
        Resolved stage parameters; reads ``input_files`` and, when present,
        ``b0_threshold``, ``bvecs_tol`` and ``bshell_thr``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the input files and the
        BIDS root used to find the sidecar.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        One-paragraph description of the data.
    """
    dwi, bval_path, bvec_path = _info_files(inputs=inputs, io_config=io_config)
    b0_threshold = float(inputs.get("b0_threshold", B0_THRESHOLD))
    bvecs_tol = float(inputs.get("bvecs_tol", 0.01))
    shell_tol = float(inputs.get("bshell_thr", 100))
    metrics, figures, sentences = [], [], []
    sidecar, metadata = (
        _acquisition_metadata(dwi_path=dwi, io_config=io_config) if dwi else (None, {})
    )

    n_volumes = None
    if dwi:
        img = nib.load(dwi)
        n_volumes = img.shape[3] if img.ndim == 4 else 1
        zooms = img.header.get_zooms()[:3]
        metrics += [
            _metric(name="DWI file", value=Path(dwi).name),
            _metric(name="Dimensions", value=" × ".join(str(n) for n in img.shape)),
            _metric(name="Voxel size", value=_fmt(values=zooms), unit="mm"),
            _metric(name="Orientation", value="".join(nib.aff2axcodes(img.affine))),
            _metric(name="Data type", value=str(img.get_data_dtype())),
        ]
        sentences.append(
            f"{n_volumes} volumes of {' × '.join(str(n) for n in img.shape[:3])} "
            f"voxels ({_fmt(values=zooms)} mm)"
        )

    bvals = read_bvals_bvecs(bval_path, None)[0] if bval_path else None
    bvecs = (
        np.asarray(read_bvals_bvecs(None, bvec_path)[1], dtype=float)
        if bvec_path
        else None
    )
    paired = bvals is not None and bvecs is not None and len(bvals) == len(bvecs)
    trace = (
        _trace_volumes(bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold)
        if paired
        else np.zeros(0 if bvals is None else len(bvals), dtype=bool)
    )
    n_trace = int(trace.sum())

    if bvals is not None:
        shells = unique_bvals_tolerance(bvals[~trace], tol=shell_tol)
        counts = [
            len(get_bval_indices(bvals[~trace], b, tol=shell_tol)) for b in shells
        ]
        n_b0 = int(np.sum(bvals <= b0_threshold))
        layout = ", ".join(f"b={b:g} × {c}" for b, c in zip(shells, counts))
        metrics += [
            _metric(
                name="b-values",
                value=len(bvals),
                ok=n_volumes is None or len(bvals) == n_volumes,
                rule="= number of volumes",
                fail=True,
                measures={
                    "bvals_match_volumes": n_volumes is None or len(bvals) == n_volumes
                },
            ),
            _metric(
                name="Shells",
                value=layout,
                help="Distinct b-values (s/mm²) and how many volumes use each.",
            ),
            _metric(
                name="b0 volumes",
                value=n_b0,
                ok=n_b0 > 0,
                rule=f"> 0 (b ≤ {b0_threshold:g})",
                fail=True,
                measures={"b0_volumes": n_b0},
                help="Volumes without diffusion weighting, the reference "
                "signal of every model.",
            ),
        ]
        n_dwi = len(bvals) - n_b0 - n_trace
        if n_trace:
            metrics.append(
                _metric(
                    name="Trace-weighted volumes",
                    value=n_trace,
                    help="Diffusion-weighted volumes without a gradient "
                    "direction: the average over directions that GE scanners "
                    "append to the series. They are left out of the other "
                    "checks.",
                    measures={"trace_volumes": n_trace},
                )
            )
            sentences.append(
                f"{n_b0} b0, {n_dwi} diffusion-weighted and {n_trace} "
                f"trace-weighted ({layout})"
            )
        else:
            sentences.append(f"{n_b0} b0 and {n_dwi} diffusion-weighted ({layout})")

    if bvecs is not None:
        norms = np.linalg.norm(bvecs, axis=1)
        weighted = (bvals > b0_threshold) & ~trace if paired else norms > 0
        non_unit = int(np.sum(np.abs(norms[weighted] - 1) > bvecs_tol))
        directions = bvecs[weighted & (norms > 0)] / norms[weighted & (norms > 0), None]
        n_dirs = (
            len(remove_similar_vertices(np.ascontiguousarray(directions), theta=1.0))
            if len(directions)
            else 0
        )
        metrics += [
            _metric(
                name="b-vectors",
                value=len(bvecs),
                ok=n_volumes is None or len(bvecs) == n_volumes,
                rule="= number of volumes",
                fail=True,
                measures={
                    "bvecs_match_volumes": n_volumes is None or len(bvecs) == n_volumes
                },
            ),
            _metric(
                name="Non-unit b-vectors (diffusion-weighted)",
                value=non_unit,
                ok=non_unit == 0,
                rule=f"norm = 1 ± {bvecs_tol:g}",
                measures={"non_unit_bvecs": non_unit},
            ),
            _metric(
                name="Distinct gradient directions",
                value=n_dirs,
                measures={"directions": n_dirs},
                help="Antipodal directions are the same measurement and count once.",
            ),
        ]
        sentences.append(f"{n_dirs} distinct gradient directions")
        if (
            dwi
            and n_volumes > 1
            and bvals is not None
            and len(bvals) == len(bvecs) == n_volumes
        ):
            raw_metrics, raw_figures = _raw_dwi_metrics(
                path=dwi,
                bvals=bvals,
                bvecs=bvecs,
                b0_threshold=b0_threshold,
                shell_tol=shell_tol,
                metadata=metadata,
            )
            metrics += raw_metrics
            figures += raw_figures
        if paired:
            figures.append(
                _gradient_figure(
                    title="Gradient scheme",
                    bvals=bvals,
                    bvecs=bvecs,
                    shells=unique_bvals_tolerance(bvals, tol=shell_tol),
                    tol=shell_tol,
                )
            )

    if dwi:
        acquired = []
        for key, label, unit, scale in ACQUISITION_FIELDS:
            value = metadata.get(key)
            if value is None or isinstance(value, (list, dict)):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = round(value * scale, 4)
            metrics.append(
                _metric(name=f"Acquisition: {label}", value=value, unit=unit)
            )
            acquired.append((key, value, unit))
        if sidecar:
            metrics.append(_metric(name="Acquisition sidecar", value=sidecar))
        values = {key: (value, unit) for key, value, unit in acquired}
        scanner = " ".join(
            str(values[k][0])
            for k in ("Manufacturer", "ManufacturersModelName")
            if k in values
        )
        if "MagneticFieldStrength" in values:
            scanner += f" {values['MagneticFieldStrength'][0]:g} T"
        timing = ", ".join(
            f"{name} {values[k][0]:g} {values[k][1]}"
            for k, name in (("EchoTime", "TE"), ("RepetitionTime", "TR"))
            if k in values and isinstance(values[k][0], (int, float))
        )
        if scanner.strip() or timing:
            sentences.append(
                "acquired on "
                + (scanner.strip() or "an unknown scanner")
                + (f" ({timing})" if timing else "")
            )
    summary = ("; ".join(sentences) + ".") if sentences else ""
    return metrics, figures, summary[:1].upper() + summary[1:]


def _bvecs_reoriented_metric(*, affines, inputs, io_config, out_bvecs, grid=None):
    """Check that the saved b-vectors follow the rotation of each volume.

    Parameters
    ----------
    affines : ndarray, shape (n, 4, 4)
        Per-volume affines of the motion correction.
    inputs : dict
        Resolved stage parameters, read for the input b-values, b-vectors,
        ``b0_threshold`` and ``bvecs_tol``.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the gradients.
    out_bvecs : str
        b-vectors written by the motion correction.
    grid : ndarray, shape (4, 4), optional
        Voxel-to-world affine of the series. If given, the b-vectors are
        rotated in the frame of ``.bvec`` files, as
        :func:`dipy.align.sucor_eddy.bvec_rotation` does; otherwise in world
        coordinates, as :func:`dipy.core.gradients.reorient_bvecs` does.

    Returns
    -------
    list of dict
        One metric record, measure ``bvecs_reoriented``, or none when the
        gradients or the written b-vectors cannot be read.
    """
    if not Path(out_bvecs or "").is_file():
        return []
    bvals, bvecs, b0_threshold = _gradients(inputs=inputs, io_config=io_config)
    if bvals is None or bvecs is None:
        return []
    written = np.loadtxt(out_bvecs, ndmin=2)
    written = written.T if written.shape[0] == 3 else written
    if not len(bvals) == len(bvecs) == len(written) == len(affines):
        return []
    gtab = gradient_table(
        bvals,
        bvecs=bvecs,
        b0_threshold=b0_threshold,
        atol=float(inputs.get("bvecs_tol", 0.01)),
    )
    dwi = ~gtab.b0s_mask
    if grid is None:
        expected = reorient_bvecs(
            gtab,
            np.moveaxis(affines[dwi], 0, -1),
            atol=float(inputs.get("bvecs_tol", 0.01)),
        ).bvecs[dwi]
    else:
        to_voxels = np.linalg.inv(grid)
        expected = np.array(
            [
                bvec_rotation(to_voxels @ affine @ grid, grid) @ bvec
                for affine, bvec in zip(affines[dwi], gtab.bvecs[dwi])
            ]
        )
    got = written[dwi]
    error = np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(got, expected), axis=1),
            np.abs(np.sum(got * expected, axis=1)),
        )
    )
    tol = QC_THRESHOLDS["bvec_reorient_deg"]
    worst = float(error.max()) if error.size else 0.0
    return [
        _metric(
            name="b-vectors follow the head rotation",
            value=worst,
            unit="deg",
            ok=worst <= tol,
            rule=f"≤ {tol:g} deg from the rotated input b-vectors",
            help="Largest angle between a saved b-vector and the input "
            "b-vector rotated like its volume. Unrotated b-vectors bias FA, "
            "fiber directions and tractography once the head has turned.",
            measures={"bvecs_reoriented": worst <= tol},
        )
    ]


def qc_motion(
    *,
    outputs,
    inputs,
    io_config,
    bvec_file_frame=False,
    mean_fd_key="motion_mean_fd_mm",
):
    """Head motion estimated by the motion correction, in plain terms.

    ``dipy_correct_motion`` registers the b0 volumes to the first b0 and
    the diffusion-weighted ones to the mean of the registered b0s. Each
    affine also absorbs eddy-current scaling and shear, which are not head
    motion and grow with the distance to the magnet isocenter, the world
    origin. Head motion is therefore its rigid part, the rotation of its
    polar decomposition and its translation: the rotation, and the
    displacement this rigid part gives the head centroid, the centroid of
    the Otsu foreground of the moved mean b0 (the grid center when there is
    no foreground). The volume-to-volume movement is summarized by the
    framewise displacement of Power et al. (2012): the sum of the absolute
    changes of the three translations and of the three rotations, the latter
    turned into millimeters on a 50 mm sphere, the size of a head.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_affine``,
        ``out_moved`` and ``out_bvecs``.
    inputs : dict
        Resolved stage parameters, read for the input gradients.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the gradients.
    bvec_file_frame : bool, optional
        The b-vectors were rotated in the frame of ``.bvec`` files, on the
        grid of ``out_moved``, rather than in world coordinates.
    mean_fd_key : str, optional
        ``QC_THRESHOLDS`` key of the mean framewise displacement above which
        the motion is flagged.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Plain-language verdict on the head motion.
    """
    affines = np.moveaxis(load_affines(outputs["out_affine"]), -1, 0)
    rounded = np.allclose(affines, np.round(affines, 2)) and not np.allclose(
        affines, np.eye(4)
    )
    voxel, center, grid = 2.0, np.zeros(3), None
    moved = outputs.get("out_moved", "")
    if _is_nifti(path=moved):
        img = nib.load(moved)
        voxel = float(max(img.header.get_zooms()[:3]))
        grid = img.affine if bvec_file_frame else None
        bvals, b0_threshold = _bvals(inputs=inputs, io_config=io_config)
        b0, b0_affine = _mean_b0(path=moved, bvals=bvals, b0_threshold=b0_threshold)
        head = foreground_mask(volume=b0)
        center = (
            nib.affines.apply_affine(b0_affine, np.argwhere(head).mean(axis=0))
            if head.any()
            else nib.affines.apply_affine(img.affine, (np.array(img.shape[:3]) - 1) / 2)
        )
    scales = np.array([decompose_matrix(a)[0] for a in affines])
    rigid = np.tile(np.eye(4), (len(affines), 1, 1))
    rigid[:, :3, :3] = [polar(a[:3, :3])[0] for a in affines]
    rotations = np.degrees(np.array([decompose_matrix(r)[2] for r in rigid]))
    translations = rigid[:, :3, :3] @ center + affines[:, :3, 3] - center
    steps = np.abs(np.diff(translations, axis=0)).sum(1) + HEAD_RADIUS_MM * np.abs(
        np.radians(np.diff(rotations, axis=0))
    ).sum(1)
    displacement = np.concatenate([[0.0], steps])
    shift = np.linalg.norm(translations, axis=1)
    turn = np.abs(rotations).max(1)
    rot_max = QC_THRESHOLDS["motion_rotation_deg"]
    fd_mean_max = QC_THRESHOLDS[mean_fd_key]
    fd_max = QC_THRESHOLDS["motion_volume_fd_mm"]
    jumps = np.flatnonzero(displacement > fd_max) if not rounded else np.array([])
    large_fd = QC_THRESHOLDS["motion_large_fd_mm"]
    large_share = (
        float(np.mean(displacement[1:] > large_fd))
        if len(displacement) > 1 and not rounded
        else None
    )
    mean_fd = float(displacement[1:].mean()) if len(displacement) > 1 else 0.0
    worst_shift, worst_turn = int(np.argmax(shift)), int(np.argmax(turn))
    metrics = [
        _metric(
            name="Largest head shift",
            value=f"{shift[worst_shift]:.2f} (volume {worst_shift})",
            unit="mm",
            ok=bool(shift[worst_shift] <= voxel),
            rule=f"≤ 1 voxel ({voxel:g} mm)",
            help="How far the head moved from where it was in the first "
            "volume, for the volume that moved most.",
            measures={"shift_mm": float(shift[worst_shift])},
        ),
        _metric(
            name="Largest head rotation",
            value=f"{turn[worst_turn]:.2f} "
            f"({ROTATION_NAMES[int(np.argmax(np.abs(rotations[worst_turn])))]}, "
            f"volume {worst_turn})",
            unit="deg",
            ok=bool(turn[worst_turn] <= rot_max),
            rule=f"≤ {rot_max:g} deg",
            help="Largest rotation of the head relative to the first volume: "
            "pitch nods it (about the left-right axis), roll tilts it to a "
            "shoulder (about the front-back axis), yaw turns it (about the "
            "up-down axis).",
            measures={"rotation_deg": float(turn[worst_turn])},
        ),
        _metric(
            name="Mean framewise displacement",
            value=mean_fd,
            unit="mm",
            ok=None if rounded else bool(mean_fd <= fd_mean_max),
            rule=f"≤ {fd_mean_max:g} mm",
            help="Average movement from one volume to the next, rotations "
            "counted as the motion of a point on a 50 mm sphere (Power et al. "
            f"2012). Under {fd_mean_max:g} mm is considered low motion here.",
            measures={"mean_fd_mm": None if rounded else mean_fd},
        ),
        _metric(
            name=f"Volumes that moved more than {fd_max:g} mm",
            value="not computed"
            if rounded
            else ", ".join(str(i) for i in jumps) or "none",
            ok=None if rounded else not jumps.size,
            rule="none",
            help="Volumes with a sudden movement since the previous one; check "
            "them for blurring or signal loss.",
        ),
        _metric(
            name=f"Share of volumes that moved more than {large_fd:g} mm",
            value="not computed" if large_share is None else 100 * large_share,
            unit="" if large_share is None else "%",
            help="Sudden movements this large blur the volume beyond what "
            "realignment can recover.",
            measures={"large_fd_fraction": large_share},
        ),
        _metric(
            name="Scaling range (eddy currents)",
            value=f"{scales.min():.3f} – {scales.max():.3f}",
            measures={"scale": [float(scales.min()), float(scales.max())]},
            help="The affine also absorbs the stretch caused by eddy currents. "
            "1 means no stretch; a few percent is common between b0 and "
            "diffusion-weighted volumes.",
        ),
    ]
    metrics += _bvecs_reoriented_metric(
        affines=affines,
        inputs=inputs,
        io_config=io_config,
        out_bvecs=outputs.get("out_bvecs", ""),
        grid=grid,
    )
    if jumps.size:
        summary = (
            f"Volume{'s' if jumps.size > 1 else ''} "
            f"{', '.join(str(i) for i in jumps)} moved more than {fd_max:g} mm "
            "since the previous volume. Motion correction realigned them, but "
            "they may still be blurred or lose signal: check them, and consider "
            "removing them if the tensor fit flags them too."
        )
    elif shift[worst_shift] > voxel or turn[worst_turn] > rot_max:
        summary = (
            "The head drifted slowly during the scan (largest shift "
            f"{shift[worst_shift]:.2f} mm, rotation {turn[worst_turn]:.2f} deg). "
            "Motion correction realigned the volumes."
        )
    else:
        summary = (
            f"Head motion is low: the head moved at most {shift[worst_shift]:.2f} "
            f"mm and {turn[worst_turn]:.2f} deg from the first volume, and no "
            f"volume moved more than {fd_max:g} mm from the previous one."
        )
    if rounded:
        summary += (
            " Caution: these affines were saved with two decimals, which rounds "
            "rotations to steps of about 0.6 deg: the framewise displacement is "
            "left unchecked. Motion correction now saves six decimals."
        )
    figures = [
        _motion_figure(
            title="Head motion per volume, relative to the first volume",
            translations=translations,
            rotations=rotations,
            displacement=displacement,
            threshold=fd_max,
        )
    ]
    return metrics, figures, summary


def _normalized_mutual_information(*, a, b, mask, bins=64):
    """Studholme's normalized mutual information (H(a) + H(b)) / H(a, b).

    1 for independent images, 2 for images that are one-to-one functions of
    each other. ``None`` when undefined: an empty mask, or both images
    constant in it.
    """
    if not np.any(mask):
        return None
    joint, _, _ = np.histogram2d(a[mask], b[mask], bins=bins)
    joint = joint / joint.sum()

    def entropy(p):
        p = p[p > 0]
        return -float(np.sum(p * np.log(p)))

    joint_entropy = entropy(joint)
    if joint_entropy == 0:
        return None
    return (entropy(joint.sum(1)) + entropy(joint.sum(0))) / joint_entropy


def qc_align(*, outputs, inputs, io_config):
    """Overlap of a registered image with its static image.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_moved`` and,
        when present, ``out_affine``.
    inputs : dict
        Resolved stage parameters; reads ``static_image_files`` and
        ``moving_image_files``. A moving file named after a T1 (``t1`` in
        its name) gets a note on the opposite contrasts of a b0 and a T1.
    io_config : dict
        Pipeline ``[io]`` section; unused.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    static, _ = _load_volume(path=inputs["static_image_files"])
    moved, _ = _load_volume(path=outputs["out_moved"])
    while static.ndim > 3:
        static = static[..., 0]
    while moved.ndim > 3:
        moved = moved[..., 0]
    metrics = []
    affine_path = outputs.get("out_affine", "")
    if affine_path and os.path.exists(affine_path):
        metrics += _affine_metrics(
            affine=np.loadtxt(affine_path), named_angles=True, translation_measure=True
        )
    static_name = Path(_first_path(value=inputs["static_image_files"])).name
    moving_name = Path(
        _first_path(value=inputs.get("moving_image_files", "")) or outputs["out_moved"]
    ).name
    if static.shape != moved.shape:
        metrics.append(
            _metric(
                name="Grid of the moved image",
                value=f"{moved.shape} ≠ static {static.shape}",
                ok=False,
                rule="= static grid",
                measures={"same_grid": False},
            )
        )
        return metrics, [
            _mosaic(
                title="Static and moved images",
                volumes=[static],
                labels=[static_name],
            )
        ]
    mask = foreground_mask(volume=static)
    metrics.append(
        _metric(
            name="Grid of the moved image",
            value="same as the static image",
            measures={"same_grid": True},
        )
    )
    nmi = _normalized_mutual_information(a=static, b=moved, mask=mask)
    metrics.append(
        _metric(
            name="Normalized mutual information",
            value="not measured: no head signal in the static image"
            if nmi is None
            else nmi,
            help="Shared information between the two images in the head: 1 "
            "when unrelated, higher when better aligned. Compare between "
            "subjects of the same study rather than to a fixed value.",
        )
    )
    figures = [
        _fusion_mosaic(
            title=f"{static_name} (green) and {moving_name} after alignment (magenta)",
            static=static,
            moving=moved,
            note="The two images have opposite contrasts: fluid is bright on "
            "the b0 and dark on the T1. With a good alignment the green "
            "ventricles and sulci sit exactly in the dark gaps of the magenta "
            "brain, with no shift along the brain outline."
            if "t1" in moving_name.lower()
            else "With a good alignment the edges of the green and magenta "
            "images coincide, with no shift along the brain outline.",
        ),
        _mosaic(
            title=f"{static_name} with the tissue boundaries of the aligned "
            f"{moving_name} (orange)",
            volumes=[np.clip(static, 0, None)],
            labels=[static_name],
            overlay=_tissue_boundary(volume=moved),
        ),
    ]
    return metrics, figures


def _tissue_boundary(*, volume):
    """Tissue of a structural image, without the dark fluid and bone.

    Its outline follows the ventricles, the sulci and the surface of the
    brain, edges that a b0 image shows too, with the opposite contrast.
    """
    smooth = ndimage.gaussian_filter(volume, 1.0)
    head = foreground_mask(volume=smooth)
    if not head.any():
        return head
    tissue = smooth > 0.5 * otsu(smooth[head])
    return ndimage.binary_opening(tissue, iterations=1)


def qc_generic(*, outputs, inputs, io_config, max_outputs=6):
    """Non-finite voxel count and mosaic of each NIfTI output.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; every existing NIfTI image
        of 3 or more dimensions but ``out_dir`` is checked, not a matrix
        saved as NIfTI, such as the ``B`` of ``dipy_fit_csd``.
    inputs : dict
        Resolved stage parameters; unused.
    io_config : dict
        Pipeline ``[io]`` section; unused.
    max_outputs : int, optional
        Maximum number of NIfTI outputs checked.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    """
    metrics, figures = [], []
    niftis = [
        (k, p)
        for k, p in outputs.items()
        if k != "out_dir"
        and _is_nifti(path=p)
        and len(nib.load(_first_path(value=p)).shape) >= 3
    ]
    for key, path in niftis[:max_outputs]:
        data, _ = _load_volume(path=path)
        bad = int(np.count_nonzero(~np.isfinite(data)))
        metrics.append(
            _metric(
                name=f"{key}: non-finite voxels", value=bad, ok=bad == 0, rule="= 0"
            )
        )
        while data.ndim > 3:
            data = data[..., data.shape[-1] // 2]
        figures.append(
            _mosaic(
                title=f"{key}: {os.path.basename(path)}",
                volumes=[np.nan_to_num(data)],
                labels=[key],
            )
        )
    return metrics, figures


def qc_eddy(*, outputs, inputs, io_config):
    """Head motion estimated by the eddy-current correction.

    The QC of :func:`qc_motion`, on the transforms of ``dipy_correct_eddy``,
    which rotates the b-vectors in the frame of ``.bvec`` files. Its mean
    framewise displacement is flagged above 1 mm rather than 0.5 mm: on
    clinical data with few volumes, subjects with all bundles found still
    move 0.5 to 1 mm between volumes.

    Parameters
    ----------
    outputs : dict
        Stage outputs, ``out_<param> -> path``; reads ``out_affine``,
        ``out_corrected`` and ``out_bvecs``.
    inputs : dict
        Resolved stage parameters, read for the input gradients.
    io_config : dict
        Pipeline ``[io]`` section, the fallback for the gradients.

    Returns
    -------
    metrics : list of dict
        Metric records.
    figures : list of dict
        Figure records.
    summary : str
        Plain-language verdict on the head motion.
    """
    moved = {"out_moved": outputs.get("out_corrected", "")}
    metrics, figures, summary = qc_motion(
        outputs={**outputs, **moved},
        inputs=inputs,
        io_config=io_config,
        bvec_file_frame=True,
        mean_fd_key="eddy_mean_fd_mm",
    )
    metrics += _raw_after_eddy_metrics(
        outputs=outputs, inputs=inputs, io_config=io_config
    )
    return metrics, figures, summary


def _shell_snr_cnr(*, values, bvals, b0_threshold, shell_tol, excluded):
    """Median SNR and CNR of each diffusion-weighted shell.

    The noise is the median, over the head, of the standard deviation of
    the b0 volumes. The SNR of a shell is the median of its mean signal over
    that noise, its CNR the median of its standard deviation across
    directions, the diffusion contrast, over that noise.

    Parameters
    ----------
    values : ndarray, shape (n_voxels, n_volumes)
        DWI signal of the head voxels.
    bvals : ndarray
        b-values, one per volume.
    b0_threshold : float
        b-value at or below which a volume counts as a b0.
    shell_tol : float
        b-values closer than this belong to the same shell.
    excluded : ndarray of bool
        Volumes left out of their shell, such as trace-weighted ones.

    Returns
    -------
    dict
        ``shell b-value -> (SNR, CNR)``; empty with fewer than two b0s.
    """
    b0 = np.flatnonzero(np.asarray(bvals) <= b0_threshold)
    if b0.size < 2:
        return {}
    noise = float(np.median(np.std(values[:, b0], axis=1, ddof=1)))
    if noise <= 0:
        return {}
    weighted = (np.asarray(bvals) > b0_threshold) & ~excluded
    found = {}
    for shell in unique_bvals_tolerance(bvals[weighted], tol=shell_tol):
        idx = get_bval_indices(bvals, shell, tol=shell_tol)
        idx = idx[weighted[idx]]
        if idx.size < 2:
            continue
        shell_values = values[:, idx]
        found[float(shell)] = (
            float(np.median(shell_values.mean(axis=1))) / noise,
            float(np.median(shell_values.std(axis=1, ddof=1))) / noise,
        )
    return found


def _raw_after_eddy_metrics(*, outputs, inputs, io_config, shell_tol=100):
    """NDC, SNR, CNR and outlier slices of the raw DWI after eddy correction.

    The eddy-current correction runs on denoised data, and denoising raises
    the NDC. Its transforms are applied here to the raw DWI of the
    ``[io]`` section instead, so that the NDC can be compared with the one
    of the raw DWI. Nothing is measured when the stage reads the raw DWI,
    a series of another grid, or has no ``out_eddy_params``.

    Parameters
    ----------
    outputs : dict
        Stage outputs; reads ``out_affine``, ``out_eddy_params`` and
        ``out_bvecs``.
    inputs : dict
        Resolved stage parameters of ``dipy_correct_eddy``.
    io_config : dict
        Pipeline ``[io]`` section; reads ``dwi``.
    shell_tol : float, optional
        b-values closer than this belong to the same shell.

    Returns
    -------
    list of dict
        Metric records.
    """
    raw = _first_path(value=io_config.get("dwi") or "")
    series = _first_path(value=inputs.get("input_files") or "")
    params = outputs.get("out_eddy_params") or ""
    if not (raw and series and Path(params).is_file()):
        return []
    if Path(raw).resolve() == Path(series).resolve():
        return []
    img = nib.load(raw)
    if img.shape != nib.load(series).shape:
        return []
    pe_axis = inputs.get("pe_axis")
    field, axis, affines, coefs = load_eddy_transforms(
        dwi_file=series,
        affine_file=outputs["out_affine"],
        params_file=params,
        field_file=inputs.get("field_file") or None,
        field_units=inputs.get("field_units") or "mm",
        pe_axis=None if pe_axis in (None, "") else int(pe_axis),
        pe_direction=inputs.get("pe_direction") or None,
    )
    bvals, bvecs, b0_threshold = _gradients(inputs=inputs, io_config=io_config)
    rotated = read_bvals_bvecs(None, outputs["out_bvecs"])[1]
    data = np.asarray(img.dataobj)
    idx = _b0_indices(bvals=bvals, n_volumes=data.shape[-1], threshold=b0_threshold)
    mask = foreground_mask(volume=data[..., idx].mean(axis=-1))
    if np.count_nonzero(mask) < 2:
        return []
    corrected = apply_eddy_correction(
        data, field, axis, affines, coefs, affine=img.affine, mask=mask
    )
    head = np.ones(len(corrected), dtype=bool)
    ndc_raw = _ndc(
        data=data[mask], mask=head, bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold
    )
    del data
    ndc = _ndc(
        data=corrected, mask=head, bvals=bvals, bvecs=rotated, b0_threshold=b0_threshold
    )
    excluded = _trace_volumes(bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold)
    metrics = []
    if ndc is not None:
        ndc_min = QC_THRESHOLDS["ndc"]
        metrics.append(
            _metric(
                name="NDC of the raw DWI after eddy correction",
                value=ndc,
                ok=ndc >= ndc_min,
                rule=f"≥ {ndc_min:g}",
                help="Neighboring DWI correlation of the raw, not denoised, "
                "DWI corrected with the transforms of this stage. Denoising "
                "raises the NDC, so this one is comparable to the NDC of the "
                "raw DWI: higher means that the correction aligned the volumes."
                + ("" if ndc_raw is None else f" Raw DWI: {ndc_raw:.3g}."),
                measures={"eddy_raw_ndc": ndc},
            )
        )
    shells = _shell_snr_cnr(
        values=corrected,
        bvals=bvals,
        b0_threshold=b0_threshold,
        shell_tol=shell_tol,
        excluded=excluded,
    )
    if shells:
        metrics.append(
            _metric(
                name="SNR and CNR per shell (raw DWI after eddy correction)",
                value="; ".join(
                    f"b={b:g}: SNR {snr:.1f}, CNR {cnr:.1f}"
                    for b, (snr, cnr) in shells.items()
                ),
                help="Median over the head of the mean signal (SNR) and of its "
                "spread across directions (CNR) of each shell, over the noise "
                "of the b0 volumes. Both drop with the b-value; compare them "
                "between subjects of the same protocol.",
                measures={
                    "min_shell_snr": min(snr for snr, _ in shells.values()),
                    "min_shell_cnr": min(cnr for _, cnr in shells.values()),
                },
            )
        )
    _, metadata = _acquisition_metadata(dwi_path=raw, io_config=io_config)
    slices, flagged, checked = _slice_outliers(
        values=corrected,
        slice_index=np.nonzero(mask)[_slice_axis(metadata=metadata)],
        bvals=bvals,
        shell_tol=shell_tol,
        excluded=excluded,
    )
    if slices.size and checked.any():
        fraction = float(flagged[:, checked].mean())
        metrics.append(
            _metric(
                name="Outlier slices after eddy correction",
                value=f"{100 * fraction:.2f} % of the slices, in "
                f"{np.count_nonzero(flagged.any(axis=0))} volume(s)",
                help="Slices of the corrected raw DWI whose mean signal departs "
                "from the same slice in the other volumes of the shell, as "
                "for the raw DWI. Dropout left after the correction.",
                measures={"eddy_slice_outlier_fraction": fraction},
            )
        )
    return metrics


QC_FUNCS = {
    "dipy_info": qc_info,
    "dipy_denoise": qc_denoise,
    "dipy_denoise_patch2self": functools.partial(qc_denoise, method="patch2self"),
    "dipy_denoise_mppca": functools.partial(qc_denoise, method="mppca"),
    "dipy_denoise_lpca": functools.partial(qc_denoise, method="lpca"),
    "dipy_denoise_nlmeans": functools.partial(qc_denoise, method="nlmeans"),
    "dipy_gibbs_ringing": qc_gibbs,
    "dipy_correct_motion": qc_motion,
    "dipy_correct_eddy": qc_eddy,
    "dipy_align_affine": qc_align,
    "dipy_correct_biasfield": qc_bias_correction,
    "dipy_reslice": qc_reslice,
    "dipy_extract_b0": qc_b0_extraction,
    "dipy_brain_mask": qc_brain_mask,
    "dipy_median_otsu": functools.partial(qc_brain_mask, cli="dipy_median_otsu"),
    "dipy_fit_dti": qc_dti,
    "dipy_fit_force": qc_force,
    "dipy_track": qc_tracking,
    "dipy_slr": qc_register,
    "dipy_recobundles": qc_segment_bundles,
    "dipy_labelsbundles": qc_label_bundles,
    "dipy_buan_profiles": qc_buan_profiles,
}


def run_stage_qc(*, cli, outputs, inputs, io_config):
    """Run the QC matching a stage CLI, never raising.

    Parameters
    ----------
    cli : str
        Stage CLI name, used to pick the QC function. Unknown CLIs get
        ``qc_generic``.
    outputs : dict
        Stage outputs, ``out_<param> -> path``.
    inputs : dict
        Resolved stage parameters, ``param -> value``.
    io_config : dict
        Pipeline ``[io]`` section.

    Returns
    -------
    dict
        QC result from ``qc_result``. Status is ERROR if the QC itself failed.
    """
    func = QC_FUNCS.get(cli, qc_generic)
    try:
        metrics, figures, *summary = func(
            outputs=outputs, inputs=inputs, io_config=io_config
        )
    except Exception:
        logger.warning(f"QC for '{cli}' failed:\n{traceback.format_exc()}")
        return qc_result(error=traceback.format_exc(), status="ERROR")
    return qc_result(
        metrics=metrics, figures=figures, summary=summary[0] if summary else ""
    )


def apply_rules(*, qc, rules):
    """Check a stage QC result against its hard rules.

    The status is recomputed from the metrics, so that a result read back
    from an earlier run follows the rules of this run. A broken rule makes
    the status FAIL. A stage with rules whose QC failed to run (status
    ERROR) breaks ``qc_completed``, since none of its rules can be checked.

    Parameters
    ----------
    qc : dict
        QC result from ``qc_result``, possibly loaded from an earlier run.
    rules : dict
        ``rule -> limit``, from ``dipy.workflows.qc_rules.stage_rules``.

    Returns
    -------
    dict
        Copy of ``qc`` with ``rules``, one record per rule from
        ``check_rules``, and ``broken``, the records of the broken rules.
    """
    measures = {}
    for metric in qc.get("metrics", []):
        measures.update(metric.get("measures", {}))
    if rules and qc["status"] == "ERROR":
        results = [{"rule": "qc_completed", "value": False, "limit": True, "ok": False}]
    else:
        results = check_rules(rules=rules, measures=measures) if measures else []
    broken = [r for r in results if r["ok"] is False]
    status = qc["status"]
    if qc.get("metrics") and not qc.get("error"):
        status = worst_status(m["status"] for m in qc["metrics"])
    if broken:
        status = worst_status([status, "FAIL"])
    return {**qc, "status": status, "rules": results, "broken": broken}
