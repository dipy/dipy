============
API changes
============

Here we provide information about functions or classes that have been removed,
renamed or are deprecated (not recommended) during different release circles.

DIPY 1.13.0 changes
-------------------

**General**

- Every parameter carrying a default value is now keyword-only (PEP 3102), and a
  pre-commit hook (``tools/check_pep3102.py``) keeps it that way. Calls that passed
  such an argument positionally keep working and warn until 2.0.0; pass the argument
  by name to silence the warning. ``dipy/workflows/`` is exempt: its ``run``
  parameters are turned into a CLI by ``IntrospectiveArgumentParser``, which needs
  them positional-or-keyword.

- ``warning_for_keywords`` now lives in ``dipy.utils.deprecator`` rather than
  ``dipy.testing.decorators``, so library code no longer imports from a testing
  module. ``dipy.testing.decorators.warning_for_keywords`` still resolves, but
  using it raises a ``DeprecationWarning`` and it is removed in 2.0.0::

      from dipy.testing.decorators import warning_for_keywords  # deprecated

  becomes::

      from dipy.utils.deprecator import warning_for_keywords

- ``dipy.utils.parallel``, ``dipy.utils.multiproc`` and ``dipy.utils.omp`` moved
  to ``dipy.accel.parallel``, ``dipy.accel.multiproc`` and ``dipy.accel.omp``.
  Their public functions still resolve from the old modules, but using them raises
  a ``DeprecationWarning`` and the old modules are removed in 1.15. Cython code
  must ``cimport`` ``set_num_threads`` and ``restore_default_num_threads`` from
  ``dipy.accel.omp``::

      from dipy.utils.parallel import paramap  # deprecated

  becomes::

      from dipy.accel.parallel import paramap

- ``dipy.viz`` requires FURY 2.2.0 or later (it accepted FURY 0.10 to 0.12 before).
  ``dipy.viz.actor`` re-exports FURY's ``actor`` module and ``dipy.viz.colormap``
  re-exports the public functions of ``fury.colormap``, so use FURY's ``scalar_bar``,
  ``create_colormap(hsv_range=)`` and ``contour_from_roi``. ``contour_from_roi`` draws
  the blocky voxel surface unless you pass ``iterations`` (for example
  ``iterations=20``) to smooth it.

- ``dipy.accel.multiproc.determine_num_processes`` now uses
  ``get_usable_cpu_affinity`` rather than ``multiprocessing.cpu_count`` when
  ``num_processes`` is ``None`` or negative. Processes constrained by CPU
  affinity, containers, cgroups, or job schedulers (such as SLURM) now default
  to the number of usable cores instead of the host's total core count.

**Align**

- ``dipy.align.reslice.reslice`` now takes ``new_zooms`` as an optional
  keyword-only argument. If omitted, an isotropic voxel size that preserves the
  original voxel volume is picked by the new
  ``dipy.align.reslice.isotropic_voxel_size``. Passing ``new_zooms`` positionally
  keeps working and warns until 2.0.0::

      reslice(data, affine, zooms, (2, 2, 2))  # warns

  becomes::

      reslice(data, affine, zooms, new_zooms=(2, 2, 2))

- ``dipy.align.motion_correction`` and ``dipy.align.register_dwi_series`` (and so
  ``dipy_correct_motion``) now estimate a rigid transform starting from the
  identity, instead of running ``["center_of_mass", "translation", "rigid",
  "affine"]``. Head motion is rigid, the volumes share the scanner grid, and the
  center of mass of a diffusion-weighted volume is biased by its contrast. Pass
  the previous pipeline to keep the old behavior::

      motion_correction(data, gtab, affine=affine,
                        pipeline=["center_of_mass", "translation", "rigid", "affine"])

  ``dipy.align.register_series`` keeps the four-step pipeline as its default.

- ``dipy.align.imaffine.AffineRegistration`` no longer sets the ``static_ss``
  attribute during ``optimize``. The static scale space is built by the new
  ``AffineRegistration.prepare_static``, whose output can be passed to
  ``optimize`` as ``static_levels`` to register several images to the same
  static image.

**Denoise**

- ``genpca``, ``localpca`` and ``mppca`` take a new ``num_threads`` keyword. The
  default ``'eig'`` method on real-valued data runs a multithreaded kernel.

- With a ``mask``, every patch overlapping the mask is processed, so voxels inside
  the mask get the same values as without a mask. Results near the mask border
  differ from previous releases. Any non-zero mask value counts as inside.

- ``genpca``, ``localpca`` and ``mppca`` raise a ``ValueError`` when ``mask``
  does not match the spatial shape of ``arr``. Previous releases failed later
  with an ``IndexError`` or silently used a mask of the wrong shape.

- The multithreaded kernel computes the eigenvalues with LAPACK routines other
  than those behind ``scipy.linalg.eigh``, so denoised values and estimated
  noise differ from previous releases by floating-point round-off. Negative
  eigenvalues, which are round-off, are treated as zeros when estimating the
  noise variance.

- ``threadpoolctl>=3.5.0`` is a new required dependency. It limits BLAS to one
  thread inside the multithreaded kernel.

- ``gibbs_removal`` processes stacks of slices at once, and ``num_processes``
  now sets a number of threads instead of child processes. Results do not depend
  on ``num_processes``; with some SciPy builds they differ from previous releases
  by floating-point round-off. It no longer sets the global ``multiprocessing``
  start method to ``'spawn'``.

- ``gibbs_removal`` corrects unsigned integer data (e.g. ``uint16``) in floating
  point. Previous releases computed its differences in unsigned arithmetic, which
  wrapped around and returned corrupted values.

- ``gibbs_removal`` raises ``ValueError`` when an image is smaller than
  ``n_points + 1`` along an in-plane axis. Previous releases failed with an
  ``IndexError`` or, for 2-pixel images, ran without error.

- ``gibbs_removal`` takes a ``device`` keyword: ``'auto'`` (default), ``'cpu'``
  or ``'webgpu'``. ``'auto'`` runs the correction on the GPU through WebGPU when
  the ``wgpu`` package finds one and the images are real with at most 512 voxels
  per side, in single precision. Results then differ slightly from previous
  releases: float32 rounding can change the sub-voxel shift picked for a few
  voxels. Pass ``device='cpu'`` for the previous results.

**Workflows**

- ``dipy_denoise_mppca``, ``dipy_denoise_lpca`` and ``dipy_denoise`` take
  ``--mask_files`` and ``--num_threads``. Voxels outside the mask keep their
  original values. The workflow exits with an error when the number of mask
  files differs from the number of input volumes, or when a mask does not match
  the spatial shape of its input volume.

- ``dipy_gibbs_ringing`` takes ``--device`` (``auto``, ``cpu`` or ``webgpu``),
  as ``gibbs_removal``. The default ``auto`` uses a GPU when one is available;
  pass ``--device cpu`` for the results of previous releases.

- ``dipy_reslice`` (``ResliceFlow``) changed how it picks the voxel size when
  ``--new_vox_size`` is not given. The old rule interpolated between the two
  largest voxel edges and halved any result above 2 mm, which could upsample
  isotropic data (2.5 mm became 1.25 mm, 8x more voxels). The new rule keeps the
  original voxel volume: 1x1x3 mm gives 1.5 mm, 0.1x0.1x0.2 mm gives 0.125 mm and
  isotropic input is left untouched. Outputs of scripts relying on the automatic
  size will differ; pass ``--new_vox_size`` to keep a fixed resolution.

- The ``vox_factor`` parameter of ``ResliceFlow.run`` (``--vox_factor``) is
  deprecated since 1.13.0, ignored, and removed in 1.15.0.

- ``dipy_fit_force`` (``ReconstForceFlow``) saves an S0 map, ``s0.nii.gz``, by
  default when the data has b0 volumes. Rename it with ``--out_s0``; pass
  ``--save_metrics`` without ``s0`` to skip it.

- ``dipy_convert_tensors`` (``ConvertTensorsFlow``) now reorients the tensors
  with the image affine: MRtrix3 tensors are in world space, DIPY and ANTs
  tensors in the voxel frame, FSL tensors in the voxel frame with the first axis
  flipped when the affine determinant is positive. Outputs differ from previous
  releases for ``mrtrix`` with oblique or non-RAS images, and for ``fsl`` with a
  positive affine determinant.

- ``ResliceFlow.run`` options after ``input_files`` are now keyword-only. Passing
  them positionally from Python keeps working and warns until 2.0.0. The command
  line is unchanged.

- The ``out_`` prefix is now reserved for output paths in every workflow: a
  parameter that is not a path must not use it. Consequently, ``out_extension``
  of ``ConcatenateTractogramFlow.run`` (``dipy_concatenate_tractograms
  --out_extension``) is renamed to ``extension``. The old name keeps working
  until 1.15.0: called from Python it warns with ``ArgsDeprecationWarning``, and on
  the command line it logs a deprecation warning to the console naming the new
  option::

      dipy_concatenate_tractograms t1.trk t2.trk --out_extension trk

  becomes::

      dipy_concatenate_tractograms t1.trk t2.trk --extension trk

  ``ConcatenateTractogramFlow.last_generated_outputs`` no longer reports an
  ``out_extension`` entry holding a path that is never written, and its
  overwrite check now looks at the tractogram it really writes,
  ``<out_tractogram>.<extension>``. Previously the check guarded the
  extension-less name, so an existing output was overwritten without
  ``--force``.

- ``IntrospectiveArgumentParser.add_workflow`` gained the keyword-only parameter
  ``pinned=None``, the argument values a command line fixes, such as ``method`` for
  ``dipy_fit_opdt``. The ``-h`` epilog of every ``dipy_*`` command now lists the
  references cited by the library code the workflow uses, in place of the raw
  ``.. footbibliography::`` directive; ``pinned`` leaves out the references of the
  branches those values rule out. Existing calls keep working unchanged. The Methods
  section of the ``dipy_auto`` report lists the same references for the stages run.

- ``dipy_lmm`` (``LinearMixedModelsFlow``) no longer uses ``statsmodels``. The
  model ``metric ~ group + (1 | subject)`` is now fitted by
  ``dipy.stats.analysis.lmm_group_pvalues``, a REML solver that converges further
  than the default ``statsmodels`` ``MixedLM.fit()``, so the saved p-values change
  slightly (up to 0.4 in -log10 p on flat likelihoods). It raises ``ValueError``
  when a disk has fewer than two subjects in either group, where ``statsmodels``
  returned 0 or NaN. Points with a NaN value are still dropped. A disk where
  the metric has no residual variance (e.g. a constant metric) gets a NaN
  p-value, and the other disks are still fitted. When the subject variance is estimated at zero and the joint Hessian is not positive
  definite, the standard error of the group effect comes from the fixed
  effects alone: ``statsmodels`` could return p-values such as 1e-40 there.

- ``dipy_BS`` (``BundleShapeAnalysis``) clusters each bundle once. Its matrices
  are exactly symmetric, with a diagonal of 1 for non-empty bundles and rows and
  columns of 0 for empty bundles, and they are no longer recomputed with a new
  random clustering for every pair.

- HDF5 files written by ``dipy_ba`` (``save_buan_profiles_hdf5``) have no
  PyTables column indexes and use zlib level 1 compression. ``where=`` queries
  still work.

**Stats**

- ``dipy.stats.analysis.buan_profile`` takes a new keyword-only ``assignment``
  argument: the ``(dist, indx)`` output of ``assignment_map``, to reuse the same
  assignment for several metrics. Without it, the assignment is computed as
  before.

- New ``dipy.stats.analysis.lmm_group_pvalues`` and
  ``dipy.segment.bundles.bundle_shape_similarity_matrix``.

- ``dipy.segment.bundles.check_range`` takes ``gt`` and ``lt`` as keyword-only
  arguments. Passing them positionally keeps working and warns until 2.0.0.

**Reconstruction**

- Models whose options moved after ``*args`` in 1.12.0 now report the old positional
  spelling instead of silently ignoring it. ``TensorModel(gtab, "OLS")`` has selected
  no fit method since 1.12.0 -- ``"OLS"`` lands in ``*args`` and ``fit_method`` keeps
  its default -- and ``*args`` makes the two spellings impossible to tell apart, so
  the call cannot be repaired automatically. Pass the option by name::

      TensorModel(gtab, fit_method="OLS")

  This covers ``TensorModel``, ``FreeWaterTensorModel``, ``DiffusionKurtosisModel``,
  ``KurtosisMicrostructureModel``, ``CorrelationTensorModel``,
  ``MeanDiffusionKurtosisModel`` and the fit methods wrapped by ``iter_fit_tensor``.

- ``dipy.reconst.dki.ls_fit_dki`` and ``dipy.reconst.dki.params_to_dki_params`` now
  accept stacked voxels with shape ``(..., g)`` and ``(..., 22)``. Stacked WLS and
  OLS fits solve all voxels at once and agree with the per-voxel pseudo-inverse to
  about 1e-9 relative; single-voxel calls are unchanged.
  ``generate_force_simulations`` uses this for ``compute_dki=True``, so its AK, RK,
  MK and KFA values can differ from earlier libraries by about 1e-7 relative.
- ``FORCEModel.fit`` no longer searches the library for voxels whose signal is zero
  in every volume; all their parameters are zero. They used to get the parameters
  of an arbitrary library entry, because a zero signal matches every entry equally.

- ``FORCEFit.S0_hat`` gives S0: the matched (or posterior-mean) library signal scaled
  to the voxel by least squares, read at the b0 volumes. It is ``None`` when the
  gradient table has no b0 volumes. Other ``FORCEFit`` values are unchanged.

**Core**

- The ``use_logging`` parameter of ``dipy.core.gradients.GradientTable.info`` was
  removed. ``info`` is a property, so the parameter was never reachable and the
  summary was always printed to stdout; the behaviour is unchanged.

- ``dipy.core.graph`` is deprecated and is removed in 2.0.0. Nothing in DIPY uses
  its ``Graph`` class; instantiating it now raises a ``DeprecationWarning``. Use
  ``networkx`` for graph manipulation instead.

- ``dipy.core.profile`` is deprecated and is removed in 2.0.0. Its ``Profiler``
  class is replaced by the ``spin profile`` developer command, which profiles a
  script or a ``module:callable`` with cProfile from a source checkout::

      spin profile my_script.py
      spin profile dipy.core.geometry:sphere2cart 1 0.5 0.3 -n 30

- ``histeq`` moved from ``dipy.core.histeq`` to ``dipy.utils.histeq``. The old
  location still resolves, calling it warns, and it is removed in 2.0.0::

      from dipy.core.histeq import histeq  # deprecated

  becomes::

      from dipy.utils.histeq import histeq

**Data**

- ``dipy.data.load_sdp_constraints`` now returns a list of
  ``scipy.sparse.csr_array`` instead of ``scipy.sparse.csr_matrix``, since SciPy
  2.0 deprecates the sparse matrix classes. The same objects are exposed as
  ``sdp_constraints`` on ``DiffusionKurtosisModel`` and ``MapmriModel`` when
  positivity constraints are used. Code that uses these matrices directly is
  affected: ``*`` is now elementwise and ``.todense()`` returns an ``ndarray``.
  Use ``@`` for matrix products::

      A * x  # matrix product with csr_matrix, elementwise with csr_array

  becomes::

      A @ x

**Testing**

- ``dipy.testing.memory.get_type_refcount`` is deprecated and is removed in 2.0.0
  without replacement.

**IO**

- ``dipy.io.image.load_nifti`` and ``load_nifti_data`` now unpack structured
  RGB/RGBA data into numeric channel arrays and emit a ``UserWarning``.
  ``as_ndarray=False`` returns the raw proxy silently. Returned images remain
  structured; use ``img.dataobj``, not ``img.get_fdata()``, for their data.

- ``dipy.io.utils.decfa`` and ``dipy.io.image.save_nifti`` now ignore
  ``scale=True`` for integer color data. Floating-point scaling is unchanged.

- ``dipy.io.stateful_tractogram.StatefulTractogram.__iadd__`` (``a += b``) now
  mutates ``a`` in place and returns ``self`` instead of returning a new
  ``StatefulTractogram`` object.

**Workflows / CLI**

- Color FA outputs from ``dipy_fit_dti``, ``dipy_fit_dki``, and ``dipy_fit_fwdti``
  use 3D ``DT_RGB24`` on disk; both DIPY loaders return ``(X, Y, Z, 3)`` arrays
  by default. ``dipy_info`` reports raw image metadata and labels RGB/RGBA data.

- Skyline ``load_files()["images"]`` now returns ``(img, affine, filename)``
  tuples with nibabel images, preserving metadata and RGB detection. Direct
  viewer inputs still accept ndarrays.

- ``dipy_brain_mask`` (``BrainMaskFlow``) gains the ``mindgrab`` method, which
  is now the default instead of ``synthseg``. MindGrab runs on the CPU without
  PyTorch; pass ``--method synthseg`` to keep the previous behavior. Its new
  ``--device`` option runs it on any GPU through WebGPU when the optional
  ``wgpu`` package is installed.

- ``dipy_correct_biasfield --method n4`` (``BiasFieldCorrectionFlow``) no
  longer needs PyTorch or TensorFlow. Its new ``--device`` and
  ``--num_threads`` options choose where DeepN4 runs. With the default
  ``--device auto``, DeepN4 runs on CUDA when PyTorch finds an NVIDIA GPU,
  where it previously ran on the CPU unless ``--use_cuda`` was given.
  ``--use_cuda`` is deprecated in favor of ``--device cuda``.

- ``dipy_evac_plus`` (``EVACPlusFlow``) and ``dipy_brain_mask --method evac``
  (``BrainMaskFlow``) no longer need PyTorch or TensorFlow. ``dipy_evac_plus``
  gains the ``--device`` and ``--num_threads`` options, and
  ``dipy_brain_mask`` now passes its ``--device`` and ``--num_threads``
  options to EVAC+. With the default ``--device auto``, EVAC+ runs on CUDA
  when PyTorch finds an NVIDIA GPU. It previously always ran on the CPU with
  ``dipy_evac_plus``, and on the CPU unless ``--use_cuda`` was given with
  ``dipy_brain_mask``.

**Neural Networks**

- ``dipy.nn.synb0`` no longer depends on a deep learning framework: ``Synb0``
  runs on the CPU with a compiled kernel and reads the PyTorch weights without
  PyTorch, which is only used to run it on CUDA (``device="cuda"``). The
  ``DIPY_NN_BACKEND`` environment variable no longer switches it to the
  TensorFlow version, which stays available in ``dipy.nn.tf.synb0``.
- ``dipy.nn.utils.load_state_dict`` also reads the files saved in the legacy
  format of PyTorch < 1.6.
- ``dipy.nn.deepn4`` no longer depends on a deep learning framework:
  ``DeepN4`` runs on the CPU with a compiled kernel and reads the PyTorch
  weights without PyTorch, which is only used to run it on a GPU
  (``device="cuda"``). The module moves from ``dipy.nn.torch.deepn4`` to
  ``dipy.nn.deepn4``; the old location is deprecated and will be removed in
  DIPY 1.15. The ``DIPY_NN_BACKEND`` environment variable no longer
  switches it to the TensorFlow version, which stays available in
  ``dipy.nn.tf.deepn4``. ``DeepN4.load_resample`` returns a NumPy array
  instead of a PyTorch tensor.
- ``DeepN4`` gains the ``device`` and ``num_threads`` parameters. The default
  ``device="auto"`` runs it on CUDA when PyTorch finds an NVIDIA GPU, where
  it previously ran on the CPU unless ``use_cuda=True`` was given.
  ``use_cuda`` is deprecated in favor of ``device="cuda"`` and will be
  removed in DIPY 1.15. It now also falls back on the Apple MPS GPU, and
  raises an error with ``device="cpu"``.
- ``DeepN4`` loads its default weights when it is created, which downloads
  them on first use. Calling ``fetch_default_weights`` afterwards is no longer
  needed.
- ``dipy.nn.evac`` no longer depends on a deep learning framework:
  ``EVACPlus`` runs on the CPU with a compiled kernel and reads the PyTorch
  weights without PyTorch, which is only used to run it on a GPU
  (``device="cuda"``). The module moves from ``dipy.nn.torch.evac`` to
  ``dipy.nn.evac`` and the PyTorch network to ``dipy.nn.torch.vnet3d``; the
  old location is deprecated and will be removed in DIPY 1.15. The
  ``DIPY_NN_BACKEND`` environment variable no longer switches it to the
  TensorFlow version, which stays available in ``dipy.nn.tf.evac``.
- ``EVACPlus`` gains the ``device`` and ``num_threads`` parameters, with the
  same meaning as for ``DeepN4``. ``use_cuda`` is deprecated in favor of
  ``device="cuda"`` and will be removed in DIPY 1.15. ``EVACPlus.init_model``
  is removed and the network is stored in ``EVACPlus.network`` instead of
  ``EVACPlus.model``. ``prepare_img`` returns NumPy arrays instead of PyTorch
  tensors.
- ``EVACPlus.predict`` with several images now processes every
  ``batch_size`` pass correctly. Previously, the result of the last pass
  overwrote those of the earlier ones, or raised an error when ``batch_size``
  was larger than 1.

DIPY 1.12.0 changes
-------------------

**General**

- Dropped support for Python 3.10. Python 3.11 is now the minimum supported version.
- Added Python 3.14 nightly wheel support.

**IO**

- ``dipy.io.utils.split_name_with_gz`` was removed. Use ``pathlib.Path(fname).suffix``
  / ``pathlib.Path(fname).stem`` or ``dipy.io.utils.split_filename_extension`` instead.

- ``dipy.io.peaks.load_peaks`` and ``dipy.io.peaks.save_peaks`` have been fully removed
  (deprecated since 1.10.0). Use ``dipy.io.peaks.load_pam`` and
  ``dipy.io.peaks.save_pam`` instead.

**Segment**

- The ``autocrop`` parameter of ``dipy.segment.mask.median_otsu`` is deprecated since
  1.11.0 and will be removed in 1.13.0. Remove ``autocrop=True`` from your calls; if
  you need cropping, call ``bounding_box()`` and ``crop()`` manually afterwards.

**Denoising**

- ``dipy.denoise.nlmeans.nlmeans`` gained a new keyword-only ``method`` parameter
  (``"blockwise"`` or ``"classic"``). **The default changed to** ``"blockwise"``,
  which uses an improved algorithm with better memory efficiency and statistical
  pre-filtering. Results may differ from prior releases. To restore the previous
  behaviour pass ``method="classic"``. The ``block_radius`` default also changed:
  it is now ``2`` for ``"blockwise"`` and ``5`` for ``"classic"`` (previously always
  ``5``).

**Align**

- ``dipy.align.reslice.reslice`` gained a new optional keyword-only ``new_shape``
  parameter. When ``None`` (default) the output shape is computed as before.

**Tracking**

- Using ``EuDXDirectionGetter``-based objects (e.g., ``PeaksAndMetrics``) as the
  ``direction_getter`` argument of ``LocalTracking`` is deprecated since 1.12.0 and
  will be removed in 2.0.0. Use ``dipy.tracking.tracker.eudx_tracking`` instead::

      # old
      LocalTracking(pam, stopping_criterion, seeds, affine, step_size)

      # new
      from dipy.tracking.tracker import eudx_tracking
      eudx_tracking(seeds, stopping_criterion, affine, pam=pam, step_size=step_size)

- New high-level tracking functions are available in ``dipy.tracking.tracker``:
  ``eudx_tracking``, ``deterministic_tracking``, ``probabilistic_tracking``,
  ``closestpeak_tracking``, ``pft_tracking``, ``ptt_tracking``. They accept
  ``min_len`` / ``max_len`` in **mm** (not number of points) and support a
  ``nbr_threads`` keyword for parallelism.

**Workflows / CLI**

- The default output tractogram format changed from ``.trk`` to ``.trx`` across all
  tracking and segmentation workflows (``dipy_track``, ``dipy_track_pft``,
  ``dipy_slr``, ``dipy_recobundles``, etc.). Pass an explicit
  ``--out_tractogram`` argument ending in ``.trk`` to keep the old format.

- ``dipy_sh_convert_mrtrix`` is deprecated since 1.11.0. Use ``dipy_convert_sh``
  instead.

- New CLI commands: ``dipy_fit_msmtcsd``, ``dipy_brain_mask``,
  ``dipy_cluster_streamlines``, ``dipy_fit_powermap``, ``dipy_fit_fwdti``.

**Utils**

- ``dipy.utils.optpkg.optional_package`` gained a new keyword-only ``max_version``
  parameter to enforce an upper version bound on optional dependencies.


DIPY 1.10.0 changes
-------------------

**General**

- PEP 3102 (Keyword-only arguments) has been implemented in the codebase. This means
  that all the functions/classes that have keyword-only arguments will raise a warning
  if the user tries to call them with positional arguments.

- Standardized the symbols for the spherical harmonic concepts of order and phase
  factor with ``l_value`` and ``m_value``, respectively. In case these are arrays,
  we use ``l_values`` and ``m_values`` to be more informative of the type of the
  variable. For a spherical harmonic 𝑌ℓ𝑚, ℓ is referred to as the order and 𝑚 as
  phase factor. The parameter ``sh_order`` in the codebase became ``sh_order_max``.


**Align**

- The ``alpha`` parameter in the BundleWarp method has been updated to provide better
  result for the bundle warping. The default value of ``alpha`` has been changed
  from 0.3 to 0.5.

**IO**

- The ``dipy.io.peaks.save_peaks`` and ``dipy.io.peaks.load_peaks`` functions have been deprecated.
  Please Use the ``dipy.io.peaks.save_pam`` and ``dipy.io.peaks.load_pam`` functions instead.

**Reconstruction**

- Applied the change of the default ``cvxpy`` solver from ``ECOS`` to ``CLARABEL``.
  Starting in CXVPY 1.6.0, ECOS will no longer be installed by default with
  CVXPY. Since we do not want to add an explicit dependency on ECOS, we
  switched to the new default solver, Clarabel.

**Workflows**

- The ``vol_idx`` parameter datatype from ``dipy_median_otsu`` has been changed from ``variable int`` to ``str``.
  this change allows user to provide a range of values for the ``vol_idx`` parameter. e.g: ``--vol_idx 0,1,2`` or ``--vol_idx 4,5,12-20,22``.

- The ``odf_to_sh_order`` parameter has been removed from multiple workflows. The parameter
  was not being used and was causing confusion with the ``sh_order_order`` parameter.

**NN**

- A new backend has been added: PyTorch. This backend is becoming the default backend
  for the ``NN`` module. Tensorflow backend is still available but deprecated.


DIPY 1.9.0 changes
------------------

**General**

- The module ``dipy.boots.resampling`` has moved to ``dipy.stats.resampling``.
- The package ``dipy.boots`` has been removed.
- FURY minimum version is 0.10.0.
- Multiple deprecated parameters have been removed from the codebase.

**IO**

- ``dipy.io.bvectxt`` module is removed

DIPY 1.8.0 changes
------------------
**Gradients**

- Change in ``dipy.core.gradients``, function ``reorient_bvecs`` now requires the affine to have a shape of (4, 4, n) or (3, 3, n)

**Direction**

- Change in ``dipy.direction.bootstrap_direction_getter``.
    - The parent class was changes from ``PmfGenDirectionGetter`` to ``DirectionGetter``. The ``BootPmfGen`` functions were merged in ``BootDirectionGetter``.
    - The class constructor parameter `pmfgen` was removed. Parameters `data`, `model` and `sh_order=0` were added.
    - The class method `BootDirectionGetter.from_data()` was not changed.
- Change in ``dipy.direction.pmf``. The class ``BootPmfGen`` was removed; its functions were merged in ``BootDirectionGetter``.

DIPY 1.7.0 changes
------------------

**Denoising**

- Change in ``dipy.denoise.localpca``, function ``genpca`` can use fewer images than patch voxels.
- Change in ``dipy.denoise.pca_noise_estimate``, function ``pca_noise_estimate`` has new argument ``images_as_samples``

DIPY 1.6.0 changes
------------------


DIPY 1.5.0 changes
------------------
**General**

- FURY minimum version is 0.8.0
- Distutils has been dropped
- ``dipy.io.bvectxt`` module is deprecated and will be removed

**Denoising**

- The default option in the command line for Patch2Self 'ridge' -> 'ols'

**Tracking**

- Change in ``dipy.tracking.pmf``
    - The parent class ``PmfGen`` has new mandatory parameter ``sphere``. The sphere vertices correspond to the spherical distribution of the pmf values.
    - The parent class ``PmfGen`` has new function ``get_pmf_value(point, xyz)`` which return the pmf value at location ``point`` and orientation ``xyz``.

**Segment**

- The deprecated ``from dipy.segment.metric import ResampleFeature`` was removed and replaced by ``from dipy.segment.featurespeed import ResampleFeature``.


DIPY 1.4.1 changes
------------------

**General**

- The name of the argument for the number of cores/threads has been standardized to:
    - ``num_threads`` for OpenMP parallelization.
    - ``num_processes`` for parallelization using multiprocessing package.
- Change in the parallelization logic when using OpenMP:
    - If ``num_threads = None`` the value of ``OMP_NUM_THREADS`` environment variable is used. If it is not set then all available threads are used.
    - If ``num_threads > 0`` that number is used as the number of threads.
    - If ``num_threads < 0`` the maximum between ``1`` and ``num_cpu_cores - |num_threads + 1|`` is selected. If ``-1`` then all available threads are used.
    - If ``num_threads = 0`` an error is raised.
- Change in the parallelization logic when using multiprocessing package:
    - The same as with OpenMP with the difference that ``num_processes = None`` uses all cores directly.

**Tracking**

- Change in DirectionGetters:
    - The deprecated ``dipy.direction.closest_peak_direction_getter.BaseDirectionGetter`` was removed and replaced by ``dipy.direction.closest_peak_direction_getter.BasePmfDirectionGetter``.
    - The deprecated ``dipy.reconst.EuDXDirectionGetter`` was removed and replaced by ``dipy.reconst.eudx_direction_getter.EuDXDirectionGetter``.

DIPY 1.4.0 changes
------------------

- Migration from Tavis to Azure

DIPY 1.3.0 changes
------------------

- new dependency added: tqdm

**Registration**

- The argument ``interp`` of the method ``dipy.align.imaffine.AffineMap.transform``  has been renamed ``interpolation``.
- The argument ``interp`` of the method ``dipy.align.imaffine.AffineMap.transform_inverse``  has been renamed ``interpolation``.

**Segmentation**

- The tissue segmentation method ``dipy.segment.TissueClassifierHMRF`` now checks the tolerance-based stopping criterion at every iteration (previously it was only checked every 10th iteration). This may result in earlier termination of iterations than with previous releases.

DIPY 1.2.0 changes
------------------

**Reconstruction**

The ``dipy.reconst.csdeconv.auto_response`` has been renamed
``dipy.reconst.csdeconv.auto_response_ssst``.

The ``dipy.reconst.csdeconv.response_from_mask`` has been renamed
``dipy.reconst.csdeconv.response_from_mask_ssst``.

The ``dipy.sims.voxel.multi_shell_fiber_response`` has been moved to
``dipy.reconst.mcsd.multi_shell_fiber_response``.

**Segmentation**

In prior releases, for users with SciPy < 1.5, a memory overlap bug occurs in
``multi_median``, causing an overly smooth output. This has now been fixed,
regardless of the user's installed SciPy version. Users of this function via
``median_otsu`` thresholding should check the output of their image processing
pipelines after the 1.2.0 release to make sure thresholding is still operating
as expected (if not, try readjusting the ``median_radius`` parameter).

**Tracking**

The ``dipy.reconst.peak_direction_getter.EuDXDirectionGetter`` has
been renamed ``dipy.reconst.eudx_direction_getter.EuDXDirectionGetter``.

The command line ``dipy_track_local`` has been renamed ``dipy_track``.


**Others**

The ``dipy.core.gradients.unique_bvals`` has been renamed
``dipy.core.gradients.unique_bvals_magnitude``.


**Visualization**

- Use ``window.Scene()`` instead of ``window.Renderer()``.
- Use ``scene.clear()`` instead of ``window.rm_all(scene)``.
- Use ``scene.clear()`` instead of ``window.clear(scene)``.


DIPY 1.1.1 changes
------------------

**IO**

``img.get_data()`` is deprecated since Nibabel 3.0.0. Using ``np.asanyarray(img.dataobj)`` instead of ``img.get_data()``.

**Tractogram**

``dipy.io.streamlines.StatefulTractogram`` can be created by another one.

**Workflows**

``dipy_nlmeans`` command lines have been renamed ``dipy_denoise_nlmeans``.

**Others**

``get_data`` has been deprecated by Nibabel and replaced by ``get_fdata``. This modification has been
applied to all the codebase. The default datatype is now float64.


DIPY 1.0.0 changes
------------------
Some of the changes introduced in the 1.0 release will break backward
compatibility with previous versions. This release is compatible with Python 3.5+

**Reconstruction**

The spherical harmonics bases ``mrtrix`` and ``fibernav`` have been renamed to
``tournier07`` and ``descoteaux07`` after the deprecation cycle started in the
0.15 release.

We changed ``dipy.data.default_sphere`` from symmetric724 to repulsion724 which is
more evenly distributed.

**Segmentation**

The API of ``dipy.segment.mask.median_otsu`` has changed in the following ways:
if you are providing a 4D volume, ``vol_idx`` is now a required argument.
The order of parameters has also changed.

**Tractogram loading and saving**

The API of ``dipy.io.streamlines.load_tractogram`` and
``dipy.io.streamlines.save_tractogram`` has changed in the following ways:
When loading trk, tck, vtk, fib, or dpy) a reference nifti file is needed to
guarantee proper spatial transformation handling.

**Spatial transformation handling**

Functions from ``dipy.tracking.streamlines`` were modified to enforce the
affine parameter and uniform docstrings. ``deform_streamlines``
``select_by_rois``, ``orient_by_rois``, ``_extract_vals``
and ``values_from_volume``.

Functions from ``dipy.tracking.utils`` were modified to enforce the
affine parameter and uniform docstring. ``density_map``
``connectivity_matrix``, ``seeds_from_mask``, ``random_seeds_from_mask``,
``target``, ``target_line_based``, ``near_roi``, ``length`` and
``path_length`` were all modified.

The function ``affine_for_trackvis``, ``move_streamlines``,
``flexi_tvis_affine`` and ``get_flexi_tvis_affine`` were deleted.

Functions from ``dipy.tracking.life`` were modified to enforce the
affine parameter and uniform docstring. ``voxel2streamline``,
``setup`` and ``fit`` from class ``FiberModel`` were all modified.

``afq_profile`` from ``dipy.stats.analysis`` was modified similarly.

**Simulations**

- ``dipy.sims.voxel.SingleTensor`` has been replaced by ``dipy.sims.voxel.single_tensor``
- ``dipy.sims.voxel.MultiTensor`` has been replaced by ``dipy.sims.voxel.multi_tensor``
- ``dipy.sims.voxel.SticksAndBall`` has been replaced by ``dipy.sims.voxel.sticks_and_ball``

**Interpolation**

All interpolation functions have been moved to a new module name ``dipy.core.interpolation``

**Tracking**

The ``voxel_size`` parameter has been removed from the following function:

- ``dipy.tracking.utils.connectivity_matrix``
- ``dipy.tracking.utils.density_map``
- ``dipy.tracking.utils.stremline_mapping``
- ``dipy.tracking._util._mapping_to_voxel``

The ``dipy.reconst.peak_direction_getter.PeaksAndMetricsDirectionGetter`` has
been renamed ``dipy.reconst.peak_direction_getter.EuDXDirectionGetter``.

The ``LocalTracking`` and ``ParticleFilteringTracking`` functions were moved from
``dipy.tracking.local.localtracking`` to ``dipy.tracking.local_tracking``.
They now need to be imported from ``dipy.tracking.local_tracking``.

- functions argument ``tissue_classifier`` were renamed ``stopping_criterion``

The ``TissueClassifier`` were renamed ``StoppingCriterion`` and moved from
``dipy.tracking.local.tissue_classifier`` to ``dipy.tracking.stopping_criterion``.
They now need to be imported from ``dipy.tracking.stopping_criterion``.

- ``TissueClassifier`` -> ``StoppingCriterion``
- ``BinaryTissueClassifier`` -> ``BinaryStoppingCriterion``
- ``ThresholdTissueClassifier`` -> ``ThresholdStoppingCriterion``
- ``ConstrainedTissueClassifier`` -> ``AnatomicalStoppingCriterion``
- ``ActTissueClassifier`` -> ``ActStoppingCriterion``
- ``CmcTissueClassifier`` -> ``CmcStoppingCriterion``

The ``dipy.tracking.local.tissue_classifier.TissueClass`` was renamed
``dipy.tracking.stopping_criterion.StreamlineStatus``.

The ``EuDX`` tracking function has been removed. EuDX tractography can be
performed using ``dipy.tracking.local_tracking`` using
``dipy.reconst.peak_direction_getter.EuDXDirectionGetter``.

**Streamlines**

``dipy.io.trackvis`` has been removed. Use ``dipy.io.streamline`` instead.

**Other**

- ``dipy.external`` package has been removed.
- ``dipy.fixes`` package has been removed.
- ``dipy.segment.quickbundes`` module has been removed.
- ``dipy.reconst.peaks`` module has been removed.
- Compatibility with Python 2.7 has been removed.

DIPY 0.16 Changes
-----------------

**Stats**

Welcome to the new module ``dipy.viz.stats``. This module will be used to integrate various analyses.

**Tracking**

- New option to adjust the number of threads for SLR in Recobundles
- The tracking algorithm excludes the stop point inside the mask during the tracking process.

**Notes**

- Replacement of Nose by Pytest


DIPY 0.15 Changes
-----------------

**IO**

``load_tck`` and ``save_tck`` from ``dipy.io.streamline`` have been added. They are highly recommended for managing streamlines.

**Gradient Table**

The default value of ``b0_threshold`` has been changed(from 0 to 50). This change can impact your algorithm.
If you want to assure that your code runs in exactly the same manner as before, please initialize your gradient table with the keyword argument ``b0_threshold`` set to 0.

**Visualization**

``dipy.viz.fvtk`` module has been removed. Use ``dipy.viz.*`` instead. This implies the following important changes:
- Use ``from dipy.viz import window, actor`` instead of ``from dipy.viz import fvtk`.
- Use ``window.Renderer()`` instead of ``fvtk.ren()``.
- All available actors are in ``dipy.viz.actor`` instead of ``dipy.fvtk.actor``.
- UI elements are available in ``dipy.viz.ui``.

``dipy.viz`` depends on the FURY package. To learn more about FURY, go to https://fury.gl


DIPY 0.14 Changes
-----------------

**Streamlines**

``dipy.io.trackvis`` module is deprecated. Use ``dipy.io.streamline`` instead. Furthermore,
``load_trk`` and ``save_trk`` from ``dipy.io.streamline`` is highly recommended for managing streamlines.
When you create streamlines, you should use ``from dipy.tracking.streamlines import Streamlines``. This new
object uses much less memory and it is easier to process.

**Visualization**

``dipy.viz.fvtk`` module is deprecated. Use ``dipy.viz.*`` instead. This implies the following important changes:
- Use ``from dipy.viz import window, actor`` instead of ``from dipy.viz import fvtk`.
- Use ``window.Renderer()`` instead of ``fvtk.ren()``.
- All available actors are in ``dipy.viz.actor`` instead of ``dipy.fvtk.actor``.
- UI elements are available in ``dipy.viz.ui``.


DIPY 0.13 Changes
-----------------

No major API changes.

**Notes**

``dipy.io.trackvis`` module will be deprecated on release 0.14. Use ``dipy.io.streamline`` instead.
``dipy.viz.fvtk`` module will be deprecated on release 0.14. Use ``dipy.viz.ui`` instead.


DIPY 0.12 Changes
-----------------
**Dropped support for Python 2.6***

It has been 6 years since the release of Python 2.7, and multiple other
versions have been released since. As far as we know, DIPY still works well
on Python 2.6, but we no longer test on this version, and we recommend that
users upgrade to Python 2.7 or newer to use DIPY.


**Tracking**

``probabilistic_direction_getter.ProbabilisticDirectionGetter`` input parameters
have changed. Now the optional parameter ``pmf_threshold=0.1`` (previously fixed
to 0.0) removes directions with probability lower than ``pmf_threshold`` from
the probability mass function (pmf) when selecting the tracking direction.

**DKI**

The default of DKI model fitting was changed from "OLS" to "WLS".

The default max_kurtosis of the functions axial_kurtosis, mean_kurtosis,
radial_kurotis was changed from 3 to 10.

**Visualization**

Prefer using the UI elements in ``dipy.viz.ui`` rather than
``dipy.viz.widgets``.

**IO**

Use the module ``nibabel.streamlines`` for saving trk files and not
``nibabel.trackvis``. Requires upgrading to nibabel 2+.

DIPY 0.10 Changes
-----------------

**New visualization module**

``fvtk.slicer`` input parameters have changed. Now the slicer function is
more powerful and supports RGB images too. See tutorial ``viz_slice.py`` for
more information.

**Interpolation**
The default behavior of the function ``core.sphere.interp_rbf`` has changed.
The default smoothing parameter is now set to 0.1 (previously 0). In addition,
the default norm is now ``angle`` (was previously ``euclidean_norm``). Note that
the use of ``euclidean_norm`` is discouraged, and this norm will be deprecated
in the 0.11 release cycle.

**Registration**

The following utility functions from ``vector_fields`` module were renamed:

``warp_2d_affine`` is now ``transform_2d_affine``
``warp_2d_affine_nn`` is now ``transform_2d_affine_nn``
``warp_3d_affine`` is now ``transform_3d_affine``
``warp_3d_affine_nn`` is now ``transform_3d_affine_nn``


DIPY 0.9 Changes
----------------

**GQI integration length**

The calculation of integration length in GQI2 now matches the calculation in the
'standard' method. Using values of 1-1.3 for either is recommended (see
docs and references therein).


DIPY 0.8 Changes
----------------

**Peaks**

The module ``peaks`` is now available from ``dipy.direction`` and it can still
be accessed from ``dipy.reconst`` but it will be completely removed in version
0.10.

**Resample**

The function ``resample`` from ``dipy.align.aniso2iso`` is deprecated. Please,
use instead ``reslice`` from ``dipy.align.reslice``. The module ``aniso2iso``
will be completely removed in version 0.10.


Changes between 0.7.1 and 0.6
------------------------------

**Peaks_from_model**

The function ``peaks_from_model`` is now available from ``dipy.reconst.peaks``
. Please replace all imports like::

    from dipy.reconst.odf import peaks_from_model

with::

    from dipy.reconst.peaks import peaks_from_model

**Target**

The function ``target`` from ``dipy.tracking.utils`` now takes an affine
transform instead of a voxel sizes array. Please update all code using
``target`` in a way similar to this::

    img = nib.load(anat)
    voxel_dim = img.header['pixdim'][1:4]
    streamlines = utils.target(streamlines, img.get_data(), voxel_dim)

to something similar to::

    img = nib.load(anat)
    streamlines = utils.target(streamlines, img.get_data(), img.affine)
