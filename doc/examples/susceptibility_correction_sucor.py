"""
=====================================================================
Susceptibility distortion correction with reversed phase encoding
=====================================================================

Echo-planar images (EPI), the workhorse of diffusion and functional MRI, are
distorted along the phase-encoding (PE) direction wherever the main magnetic
field is inhomogeneous: near the sinuses and the ear canals, the difference in
magnetic susceptibility between air and tissue displaces the signal by several
voxels and piles it up or stretches it out. The displacement flips sign with
the polarity of the PE gradient, so two images acquired with opposite PE
polarity ("blip-up" and "blip-down") are distorted in opposite directions,
and the field that explains both can be estimated from the pair
:footcite:p:`Chang1992`, :footcite:p:`Andersson2003`.

SuCor estimates that field in closed form. Along every PE column, the two
images are treated as 1-D mass distributions, and the displacement that maps
both onto a common midpoint is given by optimal transport. The raw field is
then regularized with an edge-preserving penalty, refined so that the two
corrected images agree, and applied with a mass-conserving pullback, which
moves signal back to where it belongs and undoes the pile-up. Before that,
SuCor removes the rigid head motion between the two acquisitions (which the
shared-field model cannot represent) and the smooth intensity difference
between them.

In this example we simulate a reversed-PE pair with a known field, correct it,
and compare the result with the ground truth. The stages run on PyTorch, an
optional dependency of DIPY.
"""

import matplotlib.pyplot as plt
import numpy as np

from dipy.align.sucor import apply_field, field_jacobian, sucor
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti
from dipy.segment.mask import median_otsu

###############################################################################
# Simulating a reversed-PE pair
# =============================
#
# We use the mean b0 of the Stanford HARDI dataset as the undistorted anatomy.
# (The image was itself acquired with EPI, so it is not free of distortion,
# but that does not matter for a simulation: it is the "truth" here.)

hardi_fname, hardi_bval_fname, hardi_bvec_fname = get_fnames(name="stanford_hardi")
data, affine, voxel_size = load_nifti(hardi_fname, return_voxsize=True)
bvals, bvecs = read_bvals_bvecs(hardi_bval_fname, hardi_bvec_fname)
gtab = gradient_table(bvals, bvecs=bvecs)
truth = data[..., gtab.b0s_mask].mean(-1)
_, mask = median_otsu(truth, median_radius=2, numpass=1)

###############################################################################
# The displacement field, in voxels along PE, is smooth: a lobe of up to six
# voxels in the inferior frontal lobe, above where the sinuses would be, on top
# of a gentle gradient. We take the anterior-posterior axis (axis 1) as the PE
# axis.

pe_axis = 1
i, j, k = np.meshgrid(*[np.arange(n, dtype=float) for n in truth.shape], indexing="ij")
center = np.array(truth.shape) * [0.5, 0.72, 0.45]
lobe = np.exp(
    -(
        (i - center[0]) ** 2 / 200
        + (j - center[1]) ** 2 / 120
        + (k - center[2]) ** 2 / 80
    )
)
true_field = 6.0 * lobe + 1.0 * (k / truth.shape[2] - 0.5)

###############################################################################
# SuCor corrects the image acquired with the PE+ polarity by pulling it back
# along ``+field``, and the PE- image along ``-field``. The inverse of a
# pullback is the pullback with the opposite sign, so the distorted PE+ image
# is the "minus" correction of the truth, and vice versa. A little noise is
# added to each.

rng = np.random.default_rng(42)
sigma = 0.02 * truth[mask].mean()
plus = apply_field(truth, true_field, pe_axis=pe_axis, pe_direction="minus")
minus = apply_field(truth, true_field, pe_axis=pe_axis, pe_direction="plus")
plus = np.abs(plus + rng.normal(0, sigma, plus.shape))
minus = np.abs(minus + rng.normal(0, sigma, minus.shape))

###############################################################################
# Note that the simulation uses the same mass-conserving model SuCor inverts,
# so it shows how the method works and checks that it recovers a known field;
# it is not evidence of its accuracy on real data.
#
# Correcting the pair
# ===================
#
# ``sucor`` takes the two images (3-D, or 4-D series whose volume ``b0_ref``
# is used to estimate the field), the voxel sizes and the PE axis. It returns
# the two corrected images and the field (in voxels along PE). With
# ``return_info=True`` it also returns diagnostics, such as the motion found
# between the two acquisitions. ``field_jacobian`` gives the Jacobian of the
# correction, which is positive wherever the field is invertible.

corrected_plus, corrected_minus, field, info = sucor(
    plus, minus, voxel_size, pe_axis=pe_axis, return_info=True
)
jacobian = field_jacobian(field, pe_axis=pe_axis)
motion = info["arm_alignment"]
print(
    f"Motion between the arms: {motion['total_trans_mm']:.2f} mm, "
    f"{motion['total_rot_deg']:.2f} degrees"
)
print(f"Folded voxels: {(jacobian[mask] <= 0).sum()}")

###############################################################################
# There is no motion in this simulation, so the motion reported is the error
# of the motion estimate on this pair. Motion below 0.3 mm and 0.15 degrees is
# not removed.

###############################################################################
# Comparing with the ground truth
# ===============================
#
# The field is only identifiable where there is signal, so we compare inside
# the brain mask. A constant offset of the field along PE cannot be told apart
# from a shift of the anatomy (TOPUP fixes it the same way), which is why the
# error is reported after removing the median difference.


def nrmse(a, b):
    return np.sqrt(np.mean((a[mask] - b[mask]) ** 2)) / np.mean(b[mask])


offset = np.median(field[mask] - true_field[mask])
field_error = field - true_field - offset
r = np.corrcoef(field[mask], true_field[mask])[0, 1]
print(f"Field: r = {r:.3f}, RMS error = {np.sqrt(np.mean(field_error[mask] ** 2)):.2f}")
print(
    f"PE+ image NRMSE: {nrmse(plus, truth):.3f} -> {nrmse(corrected_plus, truth):.3f}"
)
print(
    f"PE- image NRMSE: {nrmse(minus, truth):.3f} -> {nrmse(corrected_minus, truth):.3f}"
)

###############################################################################
# The corrected images cannot match the truth exactly, even with the true
# field: the noise stays, and the pullback interpolates the signal within each
# column. Correcting with the true field gives the floor to compare with.

oracle = apply_field(plus, true_field, pe_axis=pe_axis, pe_direction="plus")
print(f"PE+ image NRMSE with the true field: {nrmse(oracle, truth):.3f}")

###############################################################################
# Let's look at a sagittal slice through the lobe.

x = int(center[0])
vmax = np.percentile(truth, 99.5)
panels = [
    (plus, "Distorted PE+", "gray", vmax),
    (minus, "Distorted PE-", "gray", vmax),
    (corrected_plus, "Corrected PE+", "gray", vmax),
    (corrected_minus, "Corrected PE-", "gray", vmax),
    (plus - truth, "PE+ minus truth", "RdBu_r", 0.5 * vmax),
    (corrected_plus - truth, "Corrected PE+ minus truth", "RdBu_r", 0.5 * vmax),
    (true_field, "True field (voxels)", "RdBu_r", 6),
    (field, "Estimated field (voxels)", "RdBu_r", 6),
]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (img, title, cmap, vlim) in zip(axes.ravel(), panels):
    vmin = 0 if cmap == "gray" else -vlim
    im = ax.imshow(np.rot90(img[x]), cmap=cmap, vmin=vmin, vmax=vlim)
    if cmap != "gray":
        fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
fig.savefig("sucor_simulation.png")

###############################################################################
# .. rst-class:: centered small fst-italic fw-semibold
#
# Top: the two distorted images and their corrections. Bottom: the difference
# between the PE+ image and the truth before and after correction, the true
# field, and the field SuCor estimated.
#
#
# Correcting your own data
# ========================
#
# DIPY does not distribute an opposite-PE dataset, so this section is not run
# here. With your own pair, load both series and pass them to ``sucor``; the
# field is estimated from volume ``b0_ref`` (default 0) and both series are
# corrected::
#
#     from dipy.io.image import load_nifti, save_nifti
#
#     data_ap, affine, voxel_size = load_nifti("dwi_AP.nii.gz", return_voxsize=True)
#     data_pa = load_nifti("dwi_PA.nii.gz")[0]
#     corrected_ap, corrected_pa, field = sucor(
#         data_ap, data_pa, voxel_size, pe_axis=1
#     )
#     save_nifti("dwi_AP_corrected.nii.gz", corrected_ap, affine)
#
# The PE axis is the axis of the voxel array along which the PE gradient was
# applied (``PhaseEncodingDirection`` in the BIDS sidecar: ``i`` is axis 0,
# ``j`` axis 1, ``k`` axis 2). "Plus" and "minus" only need to be opposite:
# swapping them flips the sign of the field.
#
# With head motion between the two acquisitions, the PE- output is returned in
# its own frame, so that it is interpolated only once.
# :func:`dipy.align.sucor.minus_to_plus` moves it onto the PE+ grid to compare
# or combine the two.
#
# In fMRI, the field is usually estimated from a spin-echo fieldmap pair and
# applied to a BOLD series acquired with one PE polarity. Estimate the field
# from the fieldmap pair and apply it to the BOLD series with
# :func:`dipy.align.sucor.apply_field`. If the readout times of the two
# acquisitions differ, rescale the field first::
#
#     from dipy.align.sucor import rescale_field
#
#     _, _, field = sucor(fmap_ap, fmap_pa, voxel_size, pe_axis=1)
#     field = rescale_field(field, bold_readout / fmap_readout, pe_axis=1)
#     bold_corrected = apply_field(bold, field, pe_axis=1, pe_direction="plus")
#
# The same correction is available on the command line as
# ``dipy_correct_sucor``; see :ref:`sucor_flow`.
#
# References
# ----------
#
# .. footbibliography::
#
