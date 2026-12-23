.. _auto_flow:

=====================
Automatic Pipelines
=====================

``dipy_auto`` runs a whole diffusion pipeline from a single command. A pipeline
is a list of stages described in a TOML file; each stage names a DIPY command
line workflow and how its inputs connect to the outputs of the stages before
it. Four pipelines ship with DIPY, from preprocessing alone to a full
preprocessing, reconstruction, tracking and bundle segmentation chain.

====================== ======================================================
Name                   Stages
====================== ======================================================
``preprocessing``      Denoising, Gibbs unringing, eddy-current, motion and
                       susceptibility distortion correction (field from SUCOR
                       with an opposite phase-encoding image, from Synb0-SyN
                       with a T1 image), bias field correction, reslicing, b0
                       extraction, brain mask: the preprocessing of ``full``
``dti_only``           Denoising, brain mask, DTI fit and tensor metrics
``tractography``       Denoising, brain mask, DTI and CSD fits, tracking
``full``               Full preprocessing with eddy-current, motion and
                       susceptibility distortion correction, T1
                       registration to the b0, DTI and FORCE fits, tracking,
                       SLR to an atlas, RecoBundles, bundle labelling, BUAN
                       profiles
====================== ======================================================

Every pipeline denoises with ``dipy_denoise``, which picks Patch2Self,
MP-PCA or NLMeans from the number of volumes, of diffusion directions and
the SNR of the data.

``full`` runs when neither ``--pipeline_type`` nor a configuration file is
given. ``dipy_auto --list_pipelines`` lists the pipelines with their
description; it shows ``full`` only, unless it is run with
``--log_level DEBUG``.

-------------------
One set of images
-------------------

Pass the diffusion image and its gradient table; the file types are recognised
from their extensions, and b-value and b-vector files without extension are
recognised by their names (``bval``/``bvec``, ``bvals``/``bvecs``)::

    dipy_auto dwi.nii.gz dwi.bval dwi.bvec --pipeline_type preprocessing \
        --out_dir results --register_skyline

Add the companion images the pipeline needs::

    dipy_auto dwi.nii.gz dwi.bval dwi.bvec --t1_file t1.nii.gz \
        --mask_file brain_mask.nii.gz --out_dir results --register_skyline

In ``full``, the T1 image is registered rigidly to the mean b0, giving
``t1w_dwispace.nii.gz`` and its transform ``t1w_to_dwi_affine.txt``; without
``--t1_file`` that stage is skipped and the rest of the pipeline runs as usual.
A mask given with ``--mask_file`` must be binary and cover at least a quarter
of the volume, on the grid of the DWI. It replaces the output of every stage
that computes a brain mask of the diffusion data, and those stages are skipped;
a stage reading their skull-stripped data reads the data times the mask. The
brain mask of the T1 image is still computed. Pipelines with ``dipy_slr`` or
``dipy_recobundles`` stages download the HCP 30-bundle atlas on their first
run, unless ``--atlas_tractogram`` and ``--bundle_atlas_dir`` point at another
atlas.

``--dry_run`` prints the execution plan, the stage order and an estimate of the
disk space the run needs, without executing anything. The run stops before the
first stage if the output directory lacks that space.

A stage whose outputs are all already on disk is skipped, so re-running a
command after a failure picks up where it stopped. ``--force`` runs every stage
again and overwrites its outputs. ``--start <stage>`` skips the stages before
``<stage>`` and reads their outputs from disk; use it to re-run the later
stages of a pipeline with different parameters. An earlier stage still runs
when ``<stage>`` or a later stage reads one of its outputs that is missing
from disk.

``--interactive_mode`` inspects the b-values, suggests a pipeline and offers to
build one stage by stage.

Each run writes, into ``--out_dir``:

- ``<timestamp>_<pipeline>_pipeline.toml``, the exact configuration that ran,
  unless the run was started from a configuration file;
- ``<timestamp>_dipy_auto.log``, the full log;
- ``<timestamp>_pipeline_report.html``, the final report;
- ``reports/NN_<stage>.html`` and ``reports/index.html``, the per-stage QC
  pages, refreshed as soon as each stage finishes.

Reopen a report, with its images served so the QC buttons work::

    dipy_auto results/20260929_120000_pipeline_report.html --register_skyline

``--register_skyline`` also registers Skyline as a desktop application, so that
the *Open in Skyline* buttons of a report work when it is opened by
double-click; leave it out on clusters and headless machines.

-----------------
Hard QC rules
-----------------

After each stage, ``dipy_auto`` checks the stage QC against hard rules, such
as a minimum neighboring DWI correlation of the raw data or a maximum mean
framewise displacement after motion correction. When a stage breaks a rule,
the stages that depend on it are not computed and are marked *Not Computed* in
the reports, the other stages still run, and ``dipy_auto`` exits with an error
at the end. The report lists the broken rules and the table of all rules of
each stage. A stage whose QC could not run at all breaks the ``qc_completed``
rule, since none of its rules could be checked. Input checks such as
``dipy_info`` write no file; a rule they break stops every later stage that
reads one of their inputs.

``--continue_on_error`` computes the dependent stages anyway, and the run then
succeeds; the reports still show the broken rules. In BIDS mode, an
acquisition that breaks a rule is marked as failed in the batch summary, at
the stage that broke it.

Each command has default rules. There are four kinds:

- ``min_<x>`` and ``max_<x>`` bound a measure; a measure holding several
  values is judged on its worst one, and a NaN or infinite measure breaks the
  rule;
- ``<x> = true`` requires a check to pass;
- ``required_<x>`` lists names that must be found, such as bundles;
- setting a rule to ``false`` turns it off.

A rule whose measure cannot be computed on the data, such as the neighboring
DWI correlation of a scan with a single diffusion-weighted volume, is shown as
not measured and does not stop the run.

Override the defaults of a command for every stage running it with a
``[qc_rules.<cli>]`` table, or those of one stage with its own ``qc_rules``::

    [qc_rules.dipy_info]
    min_ndc = 0.25

    [[pipeline]]
    name = "denoise"
    cli = "dipy_denoise"
    input_files = "${io.dwi}"
    qc_rules = { min_ssim = 0.7 }

A stage's own ``qc_rules`` wins over the table of its command. An unknown rule
or a limit of the wrong type stops the run before the first stage, and every
rule set to a limit other than the default is logged as a warning. The
configurations ``dipy_auto`` writes list the default rules of their stages
commented out, so a configuration follows the defaults of the DIPY version
that runs it unless a rule is uncommented.

--------------------
Writing a pipeline
--------------------

Start from the configuration a run wrote, or from scratch. A configuration has
an optional ``[General]`` table, an ``[io]`` table of input paths and one
``[[pipeline]]`` table per stage::

    [General]
    name = "my_dti"

    [io]
    dwi = ""
    bvals = ""
    bvecs = ""
    out_dir = "."

    [[pipeline]]
    name = "denoise"
    cli = "dipy_denoise"
    input_files = "${io.dwi}"
    bvalues_files = "${io.bvals}"

    [[pipeline]]
    name = "brain_mask"
    cli = "dipy_median_otsu"
    input_files = "${denoise.out_denoised}"
    bvalues_files = "${io.bvals}"
    save_masked = true

    [[pipeline]]
    name = "dti_fit"
    cli = "dipy_fit_dti"
    input_files = "${denoise.out_denoised}"
    bvalues_files = "${io.bvals}"
    bvectors_files = "${io.bvecs}"
    mask_files = "${brain_mask.out_mask}"
    out_dir = "${io.out_dir}/dti"

Every key of a stage other than ``name`` and ``cli`` is an argument of the
workflow behind ``cli``, under the same name as its command line option.
``${io.<key>}`` reads the ``[io]`` table, and ``${<stage>.<output>}`` reads the
file a previous stage wrote for one of its ``out_*`` arguments, or its
``out_dir``. These references alone set the execution order: stages run in
dependency order, whatever their order in the file.

``dipy_median_otsu`` computes the mask from the b0 volumes it finds with
``bvalues_files``. Without b-values it needs ``vol_idx``, the indices of the
volumes to use, as a 4D image has no single volume to segment.

A stage with ``optional = true`` runs only when every ``[io]`` entry it
references has a value. Otherwise it is skipped, shown as such in the reports,
and so is every optional stage that reads its outputs; a stage that is not
optional and reads them stops the run before it starts. This is how ``full``
registers the T1 image only when one is given::

    [[pipeline]]
    name = "t1_registration"
    cli = "dipy_align_affine"
    static_image_files = "${b0_extraction.out_b0}"
    moving_image_files = "${io.t1w}"
    transform = "rigid"
    optional = true

An optional stage in the middle of a chain can name a ``fallback``: what its
outputs stand for when it is skipped. The stages after it then run on the
fallback, as if the stage had been left out, and need not be optional. A
skipped stage whose fallback reads the output of a stage that broke a hard QC
rule is not computed either, nor are the stages after it. An
optional stage can also name, with ``unless``, ``[io]`` entries that make it
unnecessary: it is skipped when all of them have a value.

This is how ``preprocessing`` and ``full`` correct eddy currents, head motion
and susceptibility distortion. A field is estimated first: with an image
acquired with the opposite phase encoding, ``dipy_correct_sucor`` estimates it
from the pair; without one, ``dipy_correct_synb0_syn`` estimates it from the T1
image (``field_only`` skips its own correction of the series).
``dipy_correct_eddy`` then corrects every volume for its eddy field, its
motion and that field in one interpolation. With neither image, the fallbacks
hand it no field, and it corrects eddy currents and motion only.
``dipy_correct_motion`` is not part of these pipelines::

    [[pipeline]]
    name = "synb0_correction"
    cli = "dipy_correct_synb0_syn"
    dwi_files = "${gibbs.out_unring}"
    t1_files = "${io.t1w}"
    bvalues_files = "${io.bvals}"
    pe_direction = "${io.pe_dir}"
    field_only = true
    field_units = "voxels"
    out_field = "synb0_field.nii.gz"
    optional = true
    unless = "${io.dwi_opp_phase}"
    fallback = { out_field = "" }

    [[pipeline]]
    name = "distortion_correction"
    cli = "dipy_correct_sucor"
    input_files_plus = "${gibbs.out_unring}"
    input_files_minus = "${io.dwi_opp_phase}"
    bvalues_files_plus = "${io.bvals}"
    pe_direction = "${io.pe_dir}"
    optional = true
    fallback = { out_field = "${synb0_correction.out_field}" }

    [[pipeline]]
    name = "eddy_correction"
    cli = "dipy_correct_eddy"
    input_files = "${gibbs.out_unring}"
    bvalues_files = "${io.bvals}"
    bvectors_files = "${io.bvecs}"
    field_file = "${distortion_correction.out_field}"
    field_units = "voxels"
    pe_direction = "${io.pe_dir}"

    [[pipeline]]
    name = "bias_correction"
    cli = "dipy_correct_biasfield"
    input_files = "${eddy_correction.out_corrected}"

The three corrections work along the phase-encoding axis, ``${io.pe_dir}``.
With ``--bids`` it comes from the dataset; otherwise it is taken from ``pe_dir``
in the ``[io]`` section of a configuration file. Without a value there, it is
read from the JSON sidecar of the DWI file (``PhaseEncodingDirection`` or
``PhaseEncodingAxis``), from the sidecar of the opposite-PE image, and from the
NIfTI headers. Found nowhere, ``j`` (anterior-posterior, the axis of most axial
acquisitions) is assumed, with a warning in the terminal and at the top of the
report: set ``pe_dir`` if the data were acquired along another axis. SUCOR and
Synb0-SyN also need their image, given with ``--dwi_opp_phase_file`` and
``--t1_file`` or found in the BIDS dataset. The b-values tell each correction
which volume is a b0: the first b0 is used when volume 0 is not one. The
opposite-PE image can be a single b0 volume and has to be on the grid of the
DWI. The two fields are estimated on the series ``dipy_correct_eddy`` corrects,
so they are on its grid.

Run it with::

    dipy_auto my_dti.toml dwi.nii.gz dwi.bval dwi.bvec --out_dir results \
        --register_skyline

The files on the command line fill the ``[io]`` table, so one configuration
serves many subjects. Before any stage runs, ``dipy_auto`` stops on an input
file that does not exist, then on an unknown command, a misspelled or missing
argument, a reference to a stage or output that does not exist, or a dependency
cycle, listing every problem of the configuration at once. When several stages
would write a file of the same name in the same directory, each of those
outputs is renamed after its stage, for instance ``pam_csd_fit.pam5``, and the
configuration is saved with the new names.

-------------------------
A whole BIDS dataset
-------------------------

With ``--bids``, ``dipy_auto`` follows the BIDS-App argument convention and
runs the pipeline on every diffusion acquisition of a dataset::

    dipy_auto /data/ds001 /data/ds001/derivatives/dipy participant --bids \
        --pipeline_type preprocessing

The positional arguments are the dataset root, the output directory (optional)
and the analysis level (optional; only ``participant`` is implemented). When
the output directory is omitted, the results go to
``<bids_dir>/derivatives/dipy``. ``--bids_folder`` passes the dataset root as
an option instead, which is convenient together with a TOML configuration::

    dipy_auto my_pipeline.toml --bids --bids_folder /data/ds001

Restrict what runs with the entity filters, which accept labels with or
without their prefix::

    dipy_auto /data/ds001 --bids --participant_label 01 02 --session_label 1
    dipy_auto /data/ds001 --bids --acquisition_label b1000 --run_label 1

For every acquisition, ``dipy_auto`` resolves from the dataset:

- the b-value and b-vector files and the JSON sidecar, following the BIDS
  inheritance principle, so that metadata placed at the dataset, subject or
  session level applies to the files below it;
- the T1w image of the subject, preferring the same session;
- the EPI fieldmap acquired with the opposite phase encoding, by
  ``IntendedFor``, then by an opposite ``dir-`` entity, then by an opposite
  ``PhaseEncodingDirection``;
- ``PhaseEncodingDirection``, ``TotalReadoutTime``, ``EffectiveEchoSpacing``,
  ``EchoTime`` and ``RepetitionTime``, which are logged and stored in the
  ``[io]`` section of the generated configuration as ``${io.pe_dir}``,
  ``${io.total_readout_time}``, ``${io.effective_echo_spacing}``,
  ``${io.echo_time}`` and ``${io.repetition_time}``.

Everything that was inferred is reported in the log, so a run can be checked
against what the dataset actually contains.

Output layout
=============

The output is a BIDS-Derivatives dataset::

    derivatives/dipy/
        dataset_description.json
        <timestamp>_batch_summary.html
        <timestamp>_batch_summary.json
        <timestamp>_dipy_auto.log
        sub-01/
            dwi/
                <timestamp>_<pipeline>_pipeline.toml
                <timestamp>_pipeline_report.html
                reports/index.html
                dwi_denoised.nii.gz
                sub-01_desc-denoised_dwi.nii.gz
                sub-01_desc-denoised_dwi.json
        sub-02/
            ses-1/
                dwi/
                    acq-b1000_dir-AP_run-1/
                    acq-b1000_dir-AP_run-2/

Every acquisition gets its own directory, so the per-stage QC reports and the
resume logic work per acquisition exactly as they do for a single subject. When
one session holds several acquisitions they would share a datatype directory
and overwrite each other, so each one is given a subdirectory named after the
entities that tell them apart.

Headline outputs — FA, MD, RD and AD maps, the denoised DWI, the brain mask and
tractograms — are additionally exposed at the datatype level under BIDS-style
names such as ``sub-01_desc-FA_dwimap.nii.gz``, each with a JSON sidecar
recording the stage and the source files. These are links to the stage outputs,
which are left where the pipeline wrote them.

The batch summary lists every acquisition with its status, duration, the stage
it failed at if it failed, and a link to its report. A failing acquisition does
not stop the batch — ``dipy_auto`` reports it, carries on, and exits non-zero
at the end. ``--stop_on_error`` stops at the first failure instead.

Validation
==========

``dipy_auto`` refuses to guess. A dataset root passed without ``--bids`` is an
error naming the command to use instead, and single-subject inputs such as a
positional DWI file or ``--t1_file`` cannot be combined with ``--bids``, since
they would be ambiguous over a whole dataset.

If `pybids <https://bids-standard.github.io/pybids/>`_ is installed, the file
names of the discovered acquisitions are checked against the BIDS validator and
any non-compliant name is reported as a warning. The discovery itself never
depends on pybids, so the BIDS mode works without it.
