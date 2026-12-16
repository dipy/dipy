"""
=====================================================================
Susceptibility, eddy-current, and motion correction with SUCOR
=====================================================================

Echo-planar images (EPI), the workhorse of diffusion and functional MRI, are
distorted along the phase-encoding (PE) direction wherever the main magnetic
field is inhomogeneous: near the sinuses and the ear canals, the difference in
magnetic susceptibility between air and tissue displaces the signal by several
voxels and piles it up or stretches it out. The displacement flips sign with
the polarity of the PE gradient, so two images acquired with opposite PE
polarity ("blip-up" and "blip-down", such as AP and PA) are distorted in
opposite directions, and the field that explains both can be estimated from the
pair :footcite:p:`Chang1992`, :footcite:p:`Andersson2003`.

SUCOR estimates that field in closed form. Along every PE column, the two
images are treated as 1-D mass distributions, and the displacement that maps
both onto a common midpoint is given by optimal transport. The raw field is
then regularized with an edge-preserving penalty, refined so that the two
corrected images agree, and applied with a mass-conserving pullback, which
moves signal back to where it belongs and undoes the pile-up. Before that,
SUCOR removes the rigid head motion between the two acquisitions (which the
shared-field model cannot represent) and the smooth intensity difference
between them.

Diffusion-weighted volumes also suffer from eddy-current distortions (driven by
the diffusion gradients) and head motion across volumes.
:func:`dipy.align.sucor_eddy.eddy_correct_pair` extends SUCOR by predicting
each volume from the others with a Gaussian process over the gradient table,
estimating per-volume rigid motion and a low-order eddy field along PE, and
applying susceptibility, eddy-current, and motion corrections in a single
composed interpolation.

In this example we download a small real opposite-PE multi-shell diffusion MRI
pair from the Queensland Twin Adolescent Brain (QTAB) dataset
:footcite:p:`Strike2023` (OpenNeuro ``ds004146``), estimate and remove its
susceptibility distortion with :func:`dipy.align.sucor.sucor`, and then run
joint susceptibility, eddy-current, and motion correction with
:func:`dipy.align.sucor_eddy.eddy_correct_pair`.
"""

import matplotlib.pyplot as plt
import numpy as np

from dipy.align.sucor import apply_field, field_jacobian, minus_to_plus, sucor
from dipy.align.sucor_eddy import eddy_correct_pair, mean_b0_pair
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti
from dipy.segment.mask import median_otsu

###############################################################################
# Loading an opposite-PE diffusion pair
# =====================================
#
# ``get_fnames(name="qtab_dwi")`` fetches an AP/PA multi-shell pair (23 volumes
# per polarity: 3 b0, 5 b=1000, and 15 b=3000 s/mm\ :sup:`2`, at 2 mm isotropic
# resolution) together with their BIDS JSON sidecars. Both series share the
# same voxel grid and readout time, with anterior-posterior phase encoding
# along axis 1 (``PhaseEncodingDirection`` ``j-`` for AP and ``j`` for PA).

ap_fname, ap_bval, ap_bvec, pa_fname, pa_bval, pa_bvec = get_fnames(name="qtab_dwi")
data_ap, affine, voxel_size = load_nifti(ap_fname, return_voxsize=True)
data_pa, _ = load_nifti(pa_fname)
bvals_ap, bvecs_ap = read_bvals_bvecs(ap_bval, ap_bvec)
bvals_pa, bvecs_pa = read_bvals_bvecs(pa_bval, pa_bvec)

print(f"AP shape: {data_ap.shape}, PA shape: {data_pa.shape}")
print(f"Voxel size (mm): {np.round(voxel_size, 2)}")

###############################################################################
# We average the b0 volumes of each polarity with
# :func:`dipy.align.sucor_eddy.mean_b0_pair` and compute a brain mask for
# quantitative summaries.

b0_ap, b0_pa = mean_b0_pair(data_ap, data_pa, bvals_ap, bvals_pa)
_, mask = median_otsu(0.5 * (b0_ap + b0_pa), median_radius=4, numpass=4)

###############################################################################
# Estimating and correcting susceptibility distortion
# ===================================================
#
# :func:`dipy.align.sucor.sucor` takes the two images (3-D, or 4-D series whose
# volume ``b0_ref`` is used to estimate the field), the voxel sizes, and the PE
# axis. It returns the two corrected images and the displacement field (in
# voxels along PE). With ``return_info=True`` it also returns diagnostics,
# including the rigid motion found between the two acquisitions.
# :func:`dipy.align.sucor.field_jacobian` gives the Jacobian of the correction,
# which stays positive wherever the field is invertible.

pe_axis = 1
corrected_ap, corrected_pa, field, info = sucor(
    b0_ap, b0_pa, voxel_size, pe_axis=pe_axis, return_info=True
)
jacobian = field_jacobian(field, pe_axis=pe_axis)
motion = info["arm_alignment"]
print(
    f"Motion between AP and PA: {motion['total_trans_mm']:.2f} mm, "
    f"{motion['total_rot_deg']:.2f} degrees"
)
print(
    f"Field in brain mask (voxels): [{field[mask].min():.2f}, {field[mask].max():.2f}]"
)
print(f"Folded voxels in brain mask: {(jacobian[mask] <= 0).sum()}")

###############################################################################
# When head motion is detected between the two acquisitions, ``corrected_pa``
# stays in the PA run's frame so that it is interpolated only once.
# :func:`dipy.align.sucor.minus_to_plus` resamples it onto the AP grid so that
# the two corrected b0 images can be compared directly.

minus_affine = info.get("minus_affine")
if minus_affine is not None:
    corrected_pa_on_ap = minus_to_plus(corrected_pa, minus_affine, voxel_size)
else:
    corrected_pa_on_ap = corrected_pa


def nrmse(a, b):
    return np.sqrt(np.mean((a[mask] - b[mask]) ** 2)) / np.mean(
        0.5 * (a[mask] + b[mask])
    )


r_before = np.corrcoef(b0_ap[mask], b0_pa[mask])[0, 1]
r_after = np.corrcoef(corrected_ap[mask], corrected_pa_on_ap[mask])[0, 1]
print(f"AP vs PA b0 correlation: {r_before:.3f} -> {r_after:.3f}")
print(
    f"AP vs PA b0 NRMSE:       {nrmse(b0_ap, b0_pa):.3f} -> "
    f"{nrmse(corrected_ap, corrected_pa_on_ap):.3f}"
)

###############################################################################
# Let's inspect a midline sagittal slice through the frontal sinuses, where the
# susceptibility displacement is largest.

x = b0_ap.shape[0] // 2
vmax = np.percentile(corrected_ap, 99.5)
panels = [
    (b0_ap, "Raw AP b0", "gray", vmax),
    (b0_pa, "Raw PA b0", "gray", vmax),
    (corrected_ap, "Corrected AP b0", "gray", vmax),
    (corrected_pa_on_ap, "Corrected PA b0", "gray", vmax),
    (b0_ap - b0_pa, "Raw AP - PA", "RdBu_r", 0.5 * vmax),
    (
        corrected_ap - corrected_pa_on_ap,
        "Corrected AP - PA",
        "RdBu_r",
        0.5 * vmax,
    ),
    (field, "Estimated field (voxels)", "RdBu_r", 6),
    (jacobian, "Correction Jacobian", "viridis", 2),
]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (img, title, cmap, vlim) in zip(axes.ravel(), panels):
    vmin = 0 if cmap in ("gray", "viridis") else -vlim
    im = ax.imshow(np.rot90(img[x]), cmap=cmap, vmin=vmin, vmax=vlim)
    if cmap != "gray":
        fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
fig.savefig("sucor_qtab_b0.png")

###############################################################################
# .. rst-class:: centered small fst-italic fw-semibold
#
# Top: raw and SUCOR-corrected AP and PA mean b0 images on a midline sagittal
# slice. Bottom: AP minus PA difference before and after correction, the
# estimated susceptibility displacement field (in voxels), and its Jacobian.
#
#
# Eddy-current and motion correction
# ==================================
#
# With both full DWI series and their gradient tables,
# :func:`dipy.align.sucor_eddy.eddy_correct_pair` estimates per-volume rigid
# head motion and linear eddy-current fields along PE, composes them with the
# susceptibility field and inter-arm alignment into one interpolation per
# volume, and rotates the b-vectors accordingly.

eddy_ap, eddy_pa, bvecs_ap_rot, bvecs_pa_rot = eddy_correct_pair(
    data_ap,
    data_pa,
    bvals_ap,
    bvecs_ap,
    bvals_pa,
    bvecs_pa,
    field,
    pe_axis,
    affine=affine,
    voxel_size=voxel_size,
    minus_affine=minus_affine,
    n_iter=2,
)

###############################################################################
# Compare the AP and PA series shell by shell before correction, after
# susceptibility correction alone, and after joint susceptibility, eddy, and
# motion correction. Note that the AP and PA runs sample different gradient
# directions on the b=1000 and b=3000 shells, so the shell-wise agreement also
# reflects directional contrast, yet still improves at every shell.

susc_ap = apply_field(
    data_ap.astype(np.float32), field, pe_axis=pe_axis, pe_direction="plus"
)
susc_pa_m = apply_field(
    data_pa.astype(np.float32),
    info.get("field_minus", field),
    pe_axis=pe_axis,
    pe_direction="minus",
)
if minus_affine is not None:
    susc_pa = minus_to_plus(susc_pa_m, minus_affine, voxel_size)
else:
    susc_pa = susc_pa_m

for shell in (0, 1000, 3000):
    idx = np.flatnonzero(np.abs(bvals_ap - shell) < 100)
    raw_n = np.mean([nrmse(data_ap[..., i], data_pa[..., i]) for i in idx])
    susc_n = np.mean([nrmse(susc_ap[..., i], susc_pa[..., i]) for i in idx])
    eddy_n = np.mean([nrmse(eddy_ap[..., i], eddy_pa[..., i]) for i in idx])
    print(
        f"b={shell:4d} (n={len(idx):2d}) NRMSE: "
        f"raw {raw_n:.3f} -> susc {susc_n:.3f} -> susc+eddy {eddy_n:.3f}"
    )


def max_bvec_rotation_deg(orig, rotated):
    orig_t = orig.T
    norms = np.linalg.norm(orig_t, axis=0)
    valid = norms > 0.1
    dots = np.sum(orig_t[:, valid] * rotated[:, valid], axis=0) / (
        norms[valid] * np.linalg.norm(rotated[:, valid], axis=0)
    )
    return float(np.degrees(np.arccos(np.clip(dots, -1.0, 1.0))).max())


print(
    f"Max b-vector rotation: AP {max_bvec_rotation_deg(bvecs_ap, bvecs_ap_rot):.2f} deg, "
    f"PA {max_bvec_rotation_deg(bvecs_pa, bvecs_pa_rot):.2f} deg"
)

###############################################################################
# Functional MRI and the command line
# ===================================
#
# In fMRI, the field is usually estimated from a spin-echo fieldmap pair and
# applied to a BOLD series acquired with one PE polarity. Estimate the field
# from the fieldmap pair and apply it to the BOLD series with
# :func:`dipy.align.sucor.apply_field`. If the readout times of the two
# acquisitions differ, rescale the field first::
#
#     from dipy.align.sucor import apply_field, rescale_field, sucor
#
#     _, _, field = sucor(fmap_ap, fmap_pa, voxel_size, pe_axis=1)
#     field = rescale_field(field, bold_readout / fmap_readout, pe_axis=1)
#     bold_corrected = apply_field(
#         bold, field, pe_axis=1, pe_direction="plus", jacobian_modulation=False
#     )
#
# Both the susceptibility correction and the ``--eddy`` mode are available on
# the command line as ``dipy_correct_sucor`` (which also reads
# ``PhaseEncodingDirection`` and ``TotalReadoutTime`` automatically from the
# BIDS JSON sidecars downloaded with ``dipy_fetch qtab_dwi``); see
# :ref:`sucor_flow`.
#
# References
# ----------
#
# .. footbibliography::
#
