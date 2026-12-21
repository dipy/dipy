"""
=======================================================
Susceptibility distortion correction of fMRI with SUCOR
=======================================================

Functional MRI (fMRI) is typically acquired with gradient-echo echo-planar
imaging (EPI) in a single phase-encoding (PE) polarity, which is displaced
along PE near air-tissue interfaces such as the frontal sinuses and temporal
poles :footcite:p:`Chang1992`, :footcite:p:`Andersson2003`. Unlike opposite-PE
diffusion MRI, where both polarities are acquired across the whole series,
fMRI protocols usually collect a short opposite-PE **spin-echo** fieldmap pair
(for example, AP and PA) on the same voxel grid and apply the estimated
displacement field to the BOLD time series.

:func:`dipy.align.sucor.sucor_bold` handles this workflow in one call:

1. Estimates the susceptibility displacement field from the opposite-PE
   spin-echo fieldmap pair (removing rigid head motion and smooth intensity
   differences between the two fieldmap arms).
2. Rescales the field by ``field_scale = bold_readout / fmap_readout`` when
   the BOLD series and the spin-echo fieldmaps have different EPI total
   readout times, keeping the rescaled field invertible.
3. Unwarps the BOLD volume or time series along its PE polarity
   (``bold_pe_direction="plus"`` or ``"minus"``) without Jacobian intensity
   modulation by default (``jacobian_modulation=False``), because
   gradient-echo BOLD suffers from T2* signal dropout and does not conserve
   signal sum along PE the way spin-echo images do. (Pass
   ``jacobian_modulation=True`` for spin-echo BOLD.)

In this example we download a small real gradient-echo BOLD scan and its
matched opposite-PE spin-echo fieldmap pair from the BOLD5000 dataset
:footcite:p:`Chang2019` (OpenNeuro ``ds001499``), estimate the displacement
field from the spin-echo pair and apply it to the BOLD scan with
:func:`dipy.align.sucor.sucor_bold`, and inspect the result against the
undistorted spin-echo anatomy.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from dipy.align.sucor import apply_field, field_jacobian, minus_to_plus, sucor_bold
from dipy.data import get_fnames
from dipy.io.bids import phase_encoding_axis
from dipy.io.image import load_nifti
from dipy.segment.mask import median_otsu

###############################################################################
# Loading the BOLD5000 fMRI and spin-echo fieldmap data
# =====================================================
#
# ``get_fnames(name="bold5000_fmri")`` fetches a 3-volume gradient-echo BOLD
# EPI scan (PA, ``TE = 30 ms``, ``TR = 2 s``) together with a matched AP/PA
# spin-echo fieldmap pair (3 volumes per polarity, 2 mm isotropic) and their
# BIDS JSON sidecars.

bold_fname, fmap_ap_fname, fmap_pa_fname = get_fnames(name="bold5000_fmri")
bold, affine, voxel_size = load_nifti(bold_fname, return_voxsize=True)
fmap_ap, _ = load_nifti(fmap_ap_fname)
fmap_pa, _ = load_nifti(fmap_pa_fname)

print(f"BOLD shape:    {bold.shape}")
print(f"Fmap AP shape: {fmap_ap.shape}, PA shape: {fmap_pa.shape}")
print(f"Voxel size (mm): {np.round(voxel_size, 2)}")

###############################################################################
# Reading PE direction and readout times from BIDS sidecars
# =========================================================
#
# We read ``PhaseEncodingDirection`` and ``TotalReadoutTime`` from the JSON
# sidecars next to each NIfTI file. Comparing the BOLD polarity against the
# first fieldmap determines ``bold_pe_direction`` (``"plus"`` if it matches
# ``fmap_ap``, ``"minus"`` if it matches ``fmap_pa``), and the ratio of readout
# times gives ``field_scale``.


def read_sidecar(nii_path):
    with open(nii_path.with_suffix("").with_suffix(".json")) as f:
        return json.load(f)


bold_meta = read_sidecar(bold_fname)
ap_meta = read_sidecar(fmap_ap_fname)
pa_meta = read_sidecar(fmap_pa_fname)

ap_dir = ap_meta["PhaseEncodingDirection"]
pa_dir = pa_meta["PhaseEncodingDirection"]
bold_dir = bold_meta["PhaseEncodingDirection"]
pe_axis = phase_encoding_axis(direction=ap_dir)
bold_pe_direction = "plus" if bold_dir == ap_dir else "minus"
field_scale = bold_meta["TotalReadoutTime"] / ap_meta["TotalReadoutTime"]

print(
    f"PE axis: {pe_axis} (fmap AP={ap_dir}, PA={pa_dir}, "
    f"BOLD={bold_dir} -> '{bold_pe_direction}')"
)
print(
    f"TotalReadoutTime: fmap={ap_meta['TotalReadoutTime']:.5f} s, "
    f"BOLD={bold_meta['TotalReadoutTime']:.5f} s "
    f"(field_scale={field_scale:.3f})"
)

###############################################################################
# Estimating the field and correcting the BOLD series
# ===================================================
#
# Averaging the repeated volumes of each spin-echo fieldmap increases SNR
# before estimating the displacement field. :func:`dipy.align.sucor.sucor_bold`
# estimates the field from the spin-echo pair, applies any readout-time
# scaling, and unwarps all volumes of ``bold`` in one call.

fmap_ap_mean = fmap_ap.mean(-1)
fmap_pa_mean = fmap_pa.mean(-1)

bold_corrected, field, info = sucor_bold(
    bold,
    fmap_ap_mean,
    fmap_pa_mean,
    voxel_size,
    pe_axis=pe_axis,
    bold_pe_direction=bold_pe_direction,
    field_scale=field_scale,
    return_info=True,
)

###############################################################################
# Inspecting the spin-echo fieldmap estimation
# ============================================
#
# First we check the field estimated from the spin-echo AP/PA pair itself.
# Because ``field_scale`` is 1.0 here, we can apply the estimated fields
# directly with :func:`dipy.align.sucor.apply_field` (and align the corrected
# PA volume onto the AP grid with :func:`dipy.align.sucor.minus_to_plus` when
# inter-arm motion was detected) to verify that the opposite-PE spin-echo
# images agree after unwarping.

se_ap_corr = apply_field(
    fmap_ap_mean, info["field_plus"], pe_axis=pe_axis, pe_direction="plus"
)
se_pa_corr = apply_field(
    fmap_pa_mean, field, pe_axis=pe_axis, pe_direction=bold_pe_direction
)
minus_affine = info.get("minus_affine")
if minus_affine is not None:
    se_pa_corr_on_ap = minus_to_plus(se_pa_corr, minus_affine, voxel_size)
else:
    se_pa_corr_on_ap = se_pa_corr

_, mask_ap = median_otsu(se_ap_corr, median_radius=4, numpass=4)
_, mask = median_otsu(se_pa_corr, median_radius=4, numpass=4)

se_r_before = np.corrcoef(fmap_ap_mean[mask_ap], fmap_pa_mean[mask_ap])[0, 1]
se_r_after = np.corrcoef(se_ap_corr[mask_ap], se_pa_corr_on_ap[mask_ap])[0, 1]
motion = info["arm_alignment"]
print(
    f"Motion between AP and PA fieldmaps: {motion['total_trans_mm']:.2f} mm, "
    f"{motion['total_rot_deg']:.2f} degrees"
)
print(f"Spin-echo AP vs PA correlation:     {se_r_before:.3f} -> {se_r_after:.3f}")

x = bold.shape[0] // 2
vmax_se = np.percentile(se_pa_corr, 99.2)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
se_panels = [
    (fmap_ap_mean[x], "Raw SE AP", "gray", 0, vmax_se),
    (fmap_pa_mean[x], "Raw SE PA", "gray", 0, vmax_se),
    (se_pa_corr[x], "Corrected SE PA", "gray", 0, vmax_se),
    (field[x], "Estimated field (voxels)", "RdBu_r", -8, 8),
]
for ax, (sl, title, cmap, vmin, vmax) in zip(axes, se_panels):
    im = ax.imshow(np.rot90(sl), cmap=cmap, vmin=vmin, vmax=vmax)
    if cmap != "gray":
        fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
fig.savefig("sucor_bold5000_fieldmap.png")

###############################################################################
# .. rst-class:: centered small fst-italic fw-semibold
#
# Spin-echo fieldmap estimation on a midline sagittal slice: raw AP and PA
# spin-echo images distorted in opposite directions near the frontal sinuses,
# the unwarped spin-echo image, and the estimated displacement field (in
# voxels along PE).
#
#
# Evaluating BOLD alignment against the undistorted spin-echo anatomy
# ===================================================================
#
# ``se_pa_corr`` shares the BOLD series' PA head pose and voxel grid, giving an
# undistorted anatomical reference for the BOLD volumes. We check the
# correction Jacobian (which stays positive wherever the field is invertible)
# and compare the mean BOLD image against ``se_pa_corr`` before and after
# correction.

jacobian = field_jacobian(field, pe_axis=pe_axis)
if bold_pe_direction == "minus":
    jacobian = 2.0 - jacobian

abs_field = np.abs(field[mask])
print(
    f"BOLD field in brain mask (voxels): [{field[mask].min():.2f}, "
    f"{field[mask].max():.2f}], 99th pct |u|={np.percentile(abs_field, 99):.2f} "
    f"({np.percentile(abs_field, 99) * voxel_size[pe_axis]:.1f} mm)"
)
print(f"Folded voxels in brain mask: {(jacobian[mask] <= 0).sum()}")

bold_raw_mean = bold.mean(-1)
bold_corr_mean = bold_corrected.mean(-1)
r_before = np.corrcoef(bold_raw_mean[mask], se_pa_corr[mask])[0, 1]
r_after = np.corrcoef(bold_corr_mean[mask], se_pa_corr[mask])[0, 1]
print(f"BOLD vs undistorted SE correlation: {r_before:.3f} -> {r_after:.3f}")

###############################################################################
# Now inspect the BOLD correction on a midline sagittal slice and two axial
# slices (one lower through the temporal poles and eyes, and one higher through
# the frontal pole), overlaying the undistorted spin-echo brain boundary in
# green. In the raw PA BOLD image, the anterior frontal lobe and temporal poles
# are visibly pulled inward behind the true brain boundary; after correction
# they align cleanly with the undistorted contour.

z_low = int(bold.shape[2] * 0.30)
z_high = int(bold.shape[2] * 0.42)
vmax_bold = np.percentile(bold_raw_mean, 99.2)
diff_bold = bold_corr_mean - bold_raw_mean
vdiff = 0.4 * vmax_bold

fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
slice_specs = [
    ("sag", mask[x], se_pa_corr[x], bold_raw_mean[x], bold_corr_mean[x], diff_bold[x]),
    (
        "temporal axial",
        mask[:, :, z_low],
        se_pa_corr[:, :, z_low],
        bold_raw_mean[:, :, z_low],
        bold_corr_mean[:, :, z_low],
        diff_bold[:, :, z_low],
    ),
    (
        "frontal axial",
        mask[:, :, z_high],
        se_pa_corr[:, :, z_high],
        bold_raw_mean[:, :, z_high],
        bold_corr_mean[:, :, z_high],
        diff_bold[:, :, z_high],
    ),
]

for row_axes, (label, m_sl, se_sl, raw_sl, corr_sl, diff_sl) in zip(axes, slice_specs):
    mask_rot = np.rot90(m_sl)
    panels = [
        (se_sl, f"Undistorted SE ({label})", "gray", 0, vmax_se, True),
        (raw_sl, f"Raw BOLD PA ({label})", "gray", 0, vmax_bold, True),
        (corr_sl, f"Corrected BOLD PA ({label})", "gray", 0, vmax_bold, True),
        (diff_sl, f"Corrected - Raw ({label})", "RdBu_r", -vdiff, vdiff, False),
    ]
    for ax, (sl, title, cmap, vmin, vmax, show_contour) in zip(row_axes, panels):
        im = ax.imshow(np.rot90(sl), cmap=cmap, vmin=vmin, vmax=vmax)
        if show_contour:
            ax.contour(mask_rot, levels=[0.5], colors="lime", linewidths=1.0)
        if cmap != "gray":
            fig.colorbar(im, ax=ax, fraction=0.04)
        ax.set_title(title)
        ax.axis("off")

fig.tight_layout()
fig.savefig("sucor_bold5000_fmri.png")

###############################################################################
# .. rst-class:: centered small fst-italic fw-semibold
#
# BOLD distortion correction across a midline sagittal slice (top), a lower
# axial slice through the temporal poles and eyes (middle), and an upper axial
# slice through the frontal pole (bottom). Green contours mark the undistorted
# spin-echo brain boundary; the rightmost column shows ``Corrected - Raw``.
#
#
# Command line
# ============
#
# The same fMRI workflow is available on the command line via
# ``dipy_correct_sucor`` with ``--bold_file``, which reads
# ``PhaseEncodingDirection`` and ``TotalReadoutTime`` automatically from the
# BIDS JSON sidecars downloaded with ``dipy_fetch bold5000_fmri``; see
# :ref:`sucor_flow`::
#
#     dipy_correct_sucor \
#         ~/.dipy/bold5000_fmri/sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.nii.gz \
#         ~/.dipy/bold5000_fmri/sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.nii.gz \
#         --bold_file ~/.dipy/bold5000_fmri/sub-CSI1_ses-01_acq-PA_epi.nii.gz \
#         --out_dir sucor_fmri_output
#
# References
# ----------
#
# .. footbibliography::
#
