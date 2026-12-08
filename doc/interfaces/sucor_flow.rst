.. _sucor_flow:

===============================================================
Susceptibility Distortion Correction with Reversed PE (SuCor)
===============================================================

This tutorial walks through the correction of susceptibility-induced
distortion in echo-planar images with ``dipy_correct_sucor``.

EPI images are displaced along the phase-encoding (PE) direction wherever
the main magnetic field is inhomogeneous, most visibly near the sinuses and
the ear canals. The displacement flips sign with the polarity of the PE
gradient, so a pair of images acquired with opposite PE polarity
("blip-up"/"blip-down", for example AP and PA) determines the field
:footcite:p:`Chang1992`, :footcite:p:`Andersson2003`. SuCor estimates that
field from one volume pair with column-wise optimal transport, an
edge-preserving regularization and a refinement, after removing the rigid
motion and the smooth intensity difference between the two acquisitions,
and corrects the data with a mass-conserving pullback. The field is kept
invertible for both acquisitions. See
:ref:`sphx_glr_examples_built_preprocessing_susceptibility_correction_sucor.py`
for the method on simulated data.

DIPY does not distribute an opposite-PE dataset, so the commands below use
placeholder file names: use your own data.

---------------
Diffusion MRI
---------------

Give the two DWI series, acquired with opposite PE polarity. The field is
estimated from volume ``b0_ref`` (default 0, which should be a b0 in both
series) and both series are corrected::

    dipy_correct_sucor dwi_AP.nii.gz dwi_PA.nii.gz --pe_axis 1 --out_dir sucor_output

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
the motion of every volume. Give the b-values and b-vectors of each series::

    dipy_correct_sucor dwi_AP.nii.gz dwi_PA.nii.gz --pe_axis 1 --eddy \
        --bvalues_files_plus AP.bval --bvectors_files_plus AP.bvec \
        --bvalues_files_minus PA.bval --bvectors_files_minus PA.bvec \
        --out_dir sucor_output

The susceptibility field is estimated from the mean b0 of each series. Then
every volume is predicted from all the others by a Gaussian process over the
gradient directions and b-values, and registered to its prediction: a rigid
motion, and a displacement field along PE for the eddy currents that is linear
in space. The raw volume is corrected for the susceptibility field and the
motion in one interpolation, and then for the eddy field by a second resampling
along PE that conserves the signal. Prediction and correction are repeated
``--eddy_iters`` times (default 2), since corrected volumes give better
predictions.

With ``--eddy``, ``sucor_plus.nii.gz`` and ``sucor_minus.nii.gz`` are the
corrected mean b0 of each series. The corrected series are
``sucor_eddy_plus.nii.gz`` and ``sucor_eddy_minus.nii.gz``, both on the grid of
the first input, with their rotated b-vectors in ``sucor_eddy_plus.bvec`` and
``sucor_eddy_minus.bvec``. The b-vectors of a volume are rotated by the inverse
of the rotation found in it, as :func:`dipy.core.gradients.reorient_bvecs`
does, and those of the second series also for the motion between the two
acquisitions. The b-vectors are read and written in the convention of ``.bvec``
files: along the voxel axes of the image, with the first component negated
when the determinant of the image affine is positive. The volumes are corrected in parallel processes,
``--num_threads`` of them.

The ``preprocessing`` and ``full`` pipelines of ``dipy_auto`` run the
susceptibility correction, without ``--eddy``, when an opposite-PE image is
given, and ``dipy_correct_synb0_syn`` when only a T1 image is. For data without one,
``dipy_correct_synb0_syn`` corrects the distortion from a T1-weighted image.

The outputs are:

- ``sucor_plus.nii.gz`` and ``sucor_minus.nii.gz``: the two corrected series.
  With head motion between the two acquisitions, the corrected PE- series
  stays in the frame of its own run (it is interpolated only once), and is
  saved with that run's affine.
- ``sucor_field.nii.gz``: the displacement field, in voxels along PE.
- ``sucor_jacobian.nii.gz``: the Jacobian ``1 + du/dx`` of the PE+
  correction; values at or below 0 mark folding. The Jacobian of the PE-
  correction is ``2 - J``.

---------------
Functional MRI
---------------

In fMRI, the field is usually estimated from a spin-echo fieldmap pair and
applied to a BOLD series acquired with one PE polarity, on the same grid.
Give the fieldmap pair and the BOLD series, and the PE polarity of the BOLD
series (``plus`` if it matches the first input)::

    dipy_correct_sucor fmap_AP.nii.gz fmap_PA.nii.gz --bold_file bold_AP.nii.gz \
        --bold_pe_direction plus --pe_axis 1 --out_dir sucor_output

This writes ``sucor_bold.nii.gz``, together with the field applied to the
BOLD series and its Jacobian.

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

The defaults reproduce the method as published. The main options are:

- ``--tau``: edge knee of the field regularization, in units of the
  field noise (default 1.5). Lower values give a sharper, noisier field.
- ``--skip_refine``: skip the refinement (faster, less polished correction).
- ``--skip_align_arms``: skip the removal of head motion between the two
  acquisitions.
- ``--skip_harmonize_gain``: skip the removal of the smooth intensity
  difference between the two acquisitions.
- ``--interpolation cubic``: a sharper interpolation of the correction along PE.
  Like the default, it conserves the signal sum along each PE line.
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
