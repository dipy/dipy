.. _sucor_flow:

===============================================================
Susceptibility Distortion Correction with Reversed PE (SUCOR)
===============================================================

This tutorial walks through the correction of susceptibility-induced
distortion in echo-planar images with ``dipy_correct_sucor``.

EPI images are displaced along the phase-encoding (PE) direction wherever
the main magnetic field is inhomogeneous, most visibly near the sinuses and
the ear canals. The displacement flips sign with the polarity of the PE
gradient, so a pair of images acquired with opposite PE polarity
("blip-up"/"blip-down", for example AP and PA) determines the field
:footcite:p:`Chang1992`, :footcite:p:`Andersson2003`. SUCOR
:footcite:p:`Chigurupati2026` estimates that field from one volume pair with
column-wise optimal transport, an edge-preserving regularization and a
refinement, after removing the rigid motion and the smooth intensity
difference between the two acquisitions, and corrects the data with a
mass-conserving pullback. The field is kept invertible for both acquisitions.
See
:ref:`sphx_glr_examples_built_preprocessing_susceptibility_correction_sucor.py`
for a Python walkthrough on real data.

To try the commands below right away on a small opposite-PE multi-shell DWI
pair (~36 MB, 23 volumes per polarity, with BIDS JSON sidecars from OpenNeuro
``ds004146`` :footcite:p:`Strike2023`), fetch the ``qtab_dwi`` sample dataset::

    dipy_fetch qtab_dwi

The files are placed in ``~/.dipy/qtab_dwi/`` (or ``$DIPY_HOME/qtab_dwi/``).

---------------
Diffusion MRI
---------------

Give the two DWI series, acquired with opposite PE polarity. The field is
estimated from volume ``b0_ref`` (default 0, which should be a b0 in both
series) and both series are corrected. Because ``qtab_dwi`` includes BIDS JSON
sidecars next to the NIfTI files, ``dipy_correct_sucor`` reads the
phase-encoding axis automatically::

    dipy_correct_sucor \
        ~/.dipy/qtab_dwi/sub-0001_ses-01_dir-AP_run-01_dwi.nii.gz \
        ~/.dipy/qtab_dwi/sub-0001_ses-01_dir-PA_run-01_dwi.nii.gz \
        --out_dir sucor_output

With ``--bvalues_files_plus`` or ``--bvalues_files_minus``, the command checks
that volume ``b0_ref`` of that series is a b0, and takes the first b0 of the
series if it is not.

The PE axis is the axis of the voxel array along which the PE gradient was
applied: ``PhaseEncodingDirection`` ``i``, ``j`` or ``k`` in the BIDS sidecar
is axis 0, 1 or 2. ``--pe_direction`` takes that BIDS value directly (``j-``
for example) in place of ``--pe_axis``. Without either option, the axis is
read from the JSON sidecars next to the two inputs and, if they do not give
it, from the phase dimension in the NIfTI headers. The command stops with an
error if the axis is in none of these. The two inputs only need to be
opposite; swapping them flips the sign of the field.

The second input can also be a single b0 volume acquired with the opposite
phase encoding. The series is then corrected with the field estimated from
its volume ``b0_ref`` and that b0.

Eddy currents and motion
-------------------------

With two full series, ``--eddy`` also corrects the eddy-current distortion and
the motion of every volume. Matching ``.bval`` and ``.bvec`` files next to the
input NIfTIs are discovered automatically (or can be passed explicitly with
``--bvalues_files_*`` / ``--bvectors_files_*``)::

    dipy_correct_sucor \
        ~/.dipy/qtab_dwi/sub-0001_ses-01_dir-AP_run-01_dwi.nii.gz \
        ~/.dipy/qtab_dwi/sub-0001_ses-01_dir-PA_run-01_dwi.nii.gz \
        --eddy \
        --out_dir sucor_output

The susceptibility field is estimated from the mean b0 of each series. Then
every volume is predicted from all the others by a Gaussian process over the
gradient directions and b-values, and registered to its prediction: a rigid
motion, and a displacement field along PE for the eddy currents that is linear
in space. The raw volume is corrected for the eddy field, the motion and the
susceptibility field in one interpolation, modulated by the Jacobians of the
two PE displacements. Prediction and correction are repeated
``--eddy_iters`` times (default 2), since corrected volumes give better
predictions.

With ``--eddy``, the fully corrected series are written to ``sucor_plus.nii.gz``
and ``sucor_minus.nii.gz``, both on the grid of the first input, with their
rotated b-vectors and matching b-values in ``sucor_plus.bvec`` /
``sucor_plus.bval`` and ``sucor_minus.bvec`` / ``sucor_minus.bval``. The
b-vectors of a volume are rotated by the inverse
of the rotation found in it, as :func:`dipy.core.gradients.reorient_bvecs`
does, and those of the second series also for the motion between the two
acquisitions. The b-vectors are read and written in the convention of ``.bvec``
files: along the voxel axes of the image, with the first component negated
when the determinant of the image affine is positive. The volumes are corrected in parallel processes,
``--num_threads`` of them.

Without an opposite-PE series
-----------------------------

``dipy_correct_eddy`` runs the same eddy-current and motion correction
:footcite:p:`Chigurupati2026` on a single series, with a susceptibility field
estimated elsewhere, again in one interpolation. With a T1-weighted image,
estimate the field with ``dipy_correct_synb0_syn``
:footcite:p:`Schilling2019`, :footcite:p:`Schilling2020`,
:footcite:p:`Chigurupati2024`, which saves it in mm along PE, then apply it
with the eddy correction::

    dipy_correct_synb0_syn dwi.nii.gz t1.nii.gz --pe_direction j- \
        --bvalues_files dwi.bval --out_dir synb0_output
    dipy_correct_eddy dwi.nii.gz dwi.bval dwi.bvec \
        --field_file synb0_output/field.nii.gz --pe_direction j- \
        --out_dir eddy_output

A field of ``dipy_correct_sucor``, in voxels, takes ``--field_units voxels``.
Without ``--field_file``, only eddy currents and motion are corrected. The
phase-encoding axis is read as ``dipy_correct_sucor`` reads it. The outputs
are the corrected series ``eddy_corrected.nii.gz``, its rotated b-vectors and
b-values ``eddy_corrected.bvec`` / ``eddy_corrected.bval``, and
``eddy_affine.txt``, the rigid transform of each volume in the layout of
``dipy_correct_motion``.

With ``--field_only``, ``dipy_correct_synb0_syn`` saves the field without
correcting the series, and ``--field_units voxels`` saves it in voxels, as
``dipy_correct_sucor`` does.

The ``preprocessing`` and ``full`` pipelines of ``dipy_auto`` work this way:
the field comes from ``dipy_correct_sucor`` when an opposite-PE image is given,
from ``dipy_correct_synb0_syn`` when only a T1 image is, and
``dipy_correct_eddy`` applies it with the eddy-current and motion correction.

The outputs are:

- ``sucor_plus.nii.gz`` and ``sucor_minus.nii.gz``: the two corrected series.
  With head motion between the two acquisitions, the corrected PE- series
  stays in the frame of its own run (it is interpolated only once), and is
  saved with that run's affine.
- ``sucor_field.nii.gz``: the displacement field, in voxels along PE. With a
  ``minus`` BOLD series, the PE- frame field that was applied, and the
  Jacobian is ``1 - du/dx``.
- ``sucor_jacobian.nii.gz``: the Jacobian ``1 + du/dx`` of the PE+
  correction; values at or below 0 mark folding. The Jacobian of the PE-
  correction is ``2 - J``.
- With ``--uncertainty``: ``sucor_compression.nii.gz``,
  ``sucor_pileup_mask.nii.gz`` (compression at or above 0.85),
  ``sucor_misfit.nii.gz``, and ``sucor_field_sd.nii.gz`` (field standard
  deviation over 8 noise-perturbed runs). For custom thresholds or sample
  counts, use :func:`dipy.align.sucor.estimate_uncertainty` in Python.

The two inputs, and the BOLD series, must share one voxel grid: their voxel
positions may differ by at most 0.1 mm, and their affines must be in mm.
Corrected series keep the header, such as the repetition time and on-disk data
type, of their input.
The compression and pile-up maps describe the field that was applied; the
misfit and field standard deviation are in the frame of the first input.

---------------
Functional MRI
---------------

In fMRI, the field is usually estimated from a spin-echo fieldmap pair and
applied to a BOLD series acquired with one PE polarity, on the same grid.
Give the fieldmap pair and the BOLD series. The PE polarity of the BOLD series
(``plus`` if it matches the first input) is read from the sidecars, ``plus``
without them, unless given::

    dipy_correct_sucor fmap_AP.nii.gz fmap_PA.nii.gz --bold_file bold_AP.nii.gz \
        --bold_pe_direction plus --pe_axis 1 --out_dir sucor_output

This writes ``sucor_bold.nii.gz``, together with the field applied to the
BOLD series and its Jacobian. The BOLD series is taken to be in the head pose
of the input of its polarity.

The BOLD series is resampled without the Jacobian factor: gradient-echo signal
is not conserved under the distortion, so each output voxel is the mean of the
signal it is drawn from. For a spin-echo BOLD series add ``--bold_jacobian``,
which conserves the signal sum along PE.

The displacement scales with the total readout time of the EPI acquisition.
When the fieldmap pair and the BOLD series have different readout times, the
field is rescaled by their ratio. The readout times are read from the
``TotalReadoutTime`` entries of the BIDS JSON sidecars next to the inputs, or
can be given with ``--estimate_readout`` and ``--apply_readout`` (seconds).
With neither, the field is not rescaled.

Without a BOLD series the field corrects the pair it is estimated from, and
is not rescaled. Give ``--apply_readout`` to rescale it before it is applied
to the two input series, including with ``--eddy``, when the volumes the field
is estimated from were acquired with another readout time than the data to
correct.

-------
Options
-------

The main options are:

- ``--tau``: edge knee of the field regularization, in units of the
  field noise (default 1.5). Lower values give a sharper, noisier field.
- ``--skip_refine``: skip the refinement (faster, less polished correction).
- ``--skip_align_arms``: skip the removal of head motion between the two
  acquisitions.
- ``--skip_harmonize_gain``: skip the removal of the smooth intensity
  difference between the two acquisitions.
- ``--interpolation cubic``: a sharper interpolation of the correction along PE.
  Like the default, it conserves the signal sum along each PE line, except
  signal displaced past the field of view.
- ``--device webgpu``: run the field refinement on a GPU through WebGPU. This
  needs the ``wgpu`` package (``pip install "dipy[webgpu]"``) and works with
  the GPUs of all vendors. ``--device auto`` uses the GPU where one is found.
  Results on a GPU agree with the CPU's to rounding.
- ``--num_threads``: number of CPU threads (results do not depend on it).

Use ``dipy_correct_sucor -h`` for the full list.

----------
References
----------

.. footbibliography::
