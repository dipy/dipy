.. _spectra_flow:

====================================================
SPECTRA statistics for group comparisons of bundles
====================================================

SPECTRA (Spatial Inference for Tractometry) :footcite:p:`Feng2026SPECTRA`
compares groups of subjects along a bundle and across it. Each bundle is
divided into a grid of along-tract segments and radial bins, a mixed model is
fitted in each cell of the grid, and the results are corrected for multiple
comparisons with a hierarchical false discovery rate (FDR) procedure that takes
the spatial correlation of the bundle into account.

For the method itself, see the tutorial
:ref:`sphx_glr_examples_built_streamline_analysis_spectra_statistics.py`.
This page shows how to run it on a study from the command line.

---------------
Order of steps
---------------

The statistics are run in three steps:

1. ``dipy_spectra_profile``: once for each subject. It computes the SPECTRA
   profiles of the bundles of the subject.
2. ``dipy_spectra_lmm``: once for each bundle. It fits a mixed model in each
   cell of the grid, using the profiles of all the subjects.
3. ``dipy_spectra_fdr``: once for the whole study. It corrects the results of
   all the bundles together.

If the statistics of each cell were computed with another software (for
example a mixed model in R), use ``dipy_spectra_hfdr_external`` instead of
steps 2 and 3.

All the commands build the grid of each bundle from its model bundle. Use the
same model bundles, ``--segment_length``, ``--radial_length`` and
``--robust_method`` in every step, so that all the steps use the same grid.

--------------------
What you need
--------------------

* The model (atlas) bundles, for example the 30 bundles of the atlas used in
  :ref:`buan_flow`.
* For each subject, its bundles in the space of the model bundles (for example
  the bundles found by RecoBundles), the same bundles in the native space of
  the subject, and its metric volumes (for example FA). The two sets of bundles
  must have the same streamlines, in the same order.
* A CSV file with one row per subject, for example::

    subject,dx,age,sex,site
    001,CN,71,F,A
    002,AD,68,M,A
    003,CN,74,M,B
    ...

  The subject names are read as text, so ``001`` stays ``001``.

------------------------------
Step 1: profiles of a subject
------------------------------

Run ``dipy_spectra_profile`` for each subject, with ``--out_dir`` set to
``<profile folder>/<subject>``::

    dipy_spectra_profile atlas/bundles/ subjects/001/rec_bundles/ \
        subjects/001/org_bundles/ "subjects/001/anatomical_measures/*.nii.gz" \
        --out_dir profiles/001

This writes one file per bundle and metric, for example
``profiles/001/AF_L/fa.npz``. Each file holds the 2D profile (segments ×
radial bins) and the 1D profile along the tract.

The model, registered and native bundles are matched in the sorted order of
their file names, so the three folders must hold the same bundles.

---------------------------------
Step 2: mixed models of a bundle
---------------------------------

Run ``dipy_spectra_lmm`` on the profiles of all the subjects::

    dipy_spectra_lmm subjects.csv profiles/ atlas/bundles/AF_L.trk \
        --metric fa --mode 2d --target_col dx --target_case AD --target_ref CN \
        --group_col site --covariates age sex --continuous age \
        --out_dir lmm

This fits, in each cell, the model ``fa ~ dx + age + sex`` with a random
intercept for each site, and writes ``lmm/AF_L.npz``. Give one model bundle
per run to fit the bundles in parallel jobs, or a folder to fit them all in one
run.

Useful options:

* ``--mode``: ``1d`` for the along-tract profile, ``2d`` for the grid.
* ``--target_case`` and ``--target_ref``: give both for a group comparison.
  Leave them out to use the target as a number (for example a score).
* ``--group_col None``: no random effect (ordinary least squares).
* ``--min_prop`` and ``--min_subjects``: cells with fewer subjects are not
  tested.
* ``--edge_mask``: number of cells left out at each end of the tract.

Subjects without a profile for the bundle are left out, and the command lists
them in a warning.

-----------------------------------------------
Step 3: correction for multiple comparisons
-----------------------------------------------

Run ``dipy_spectra_fdr`` on the results of all the bundles::

    dipy_spectra_fdr lmm/ atlas/bundles/ --out_dir results

``--stats_mode`` chooses the correction:

* ``hfdr_resel`` (default): hierarchical FDR with blocks of about one RESEL
  (the size of the spatial correlation of the residuals). It needs the length
  scales that ``dipy_spectra_lmm`` estimates with its default
  ``--stats_mode hfdr_resel``.
* ``hfdr_bundle``: hierarchical FDR with one block per bundle.
* ``fdr``: Benjamini-Hochberg over all the cells.

The hierarchical FDR first tests the blocks (``--alpha_block``), then the cells
inside the significant blocks. ``--alpha_cell`` gives one or more levels for
the cells, each with its own column of significant cells.

-------
Outputs
-------

``dipy_spectra_fdr`` and ``dipy_spectra_hfdr_external`` write three CSV files:

* ``spectra_stats.csv``: one row per tested cell, with the bundle, segment and
  radial bin, the statistics of the model, the corrected p-value (``p_hfdr`` or
  ``p_fdr``) and whether the cell is significant at each level (for example
  ``significant_ac15`` for 0.15).
* ``spectra_blocks.csv``: the blocks of the hierarchical FDR, with their
  combined p-value and whether they are significant.
* ``spectra_summary.csv``: for each bundle, the number of tested and
  significant cells, the number of blocks and the length scales.

Existing files are kept. Add ``--force`` to replace them.

----------------------------------
Statistics from another software
----------------------------------

``dipy_spectra_hfdr_external`` reads a CSV file with the columns
``grid_name``, ``s_idx``, ``r_idx``, ``t_stat`` and ``p_value``, one row per
tested cell, where ``grid_name`` is the name of the model bundle::

    dipy_spectra_hfdr_external stats.csv atlas/bundles/ \
        --residuals_folder residuals/ --out_dir results

The blocks of about one RESEL need the residuals of the model without the
target, in ``residuals/<grid_name>_residuals.csv`` with the columns ``s_idx``,
``r_idx``, ``subject_id`` and ``residual``. Without them, use
``--no_resel_blocks`` to have one block per bundle.

For all the options of a command, run it with ``--help``.

If you are using these commands, please cite the relevant paper.

----------
References
----------

.. footbibliography::
