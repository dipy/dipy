from copy import deepcopy
from pathlib import Path
import time

import nibabel as nib
from nibabel.streamlines import detect_format
from nibabel.streamlines.tractogram import Tractogram
import numpy as np
from tqdm import tqdm
import trx.trx_file_memmap as tmm

from dipy.io.dpy import Dpy
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.io.utils import (
    Origin,
    Space,
    create_tractogram_header,
    is_header_compatible,
    split_filename_extension,
)
from dipy.tracking.streamline import transform_streamlines
from dipy.utils.deprecator import warning_for_keywords
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package

px, have_polyxios, setup_module = optional_package("polyxios", min_version="0.2.0")

if have_polyxios:
    from polyxios._element_types import ELEMENT_TYPES


def _polyxios_format(filename):
    """Name the codec for a suffix polyxios does not register, else None.

    A ``.fib`` file is a legacy VTK file that tractography tools happen to
    name differently. polyxios picks its codec from the extension and only
    registers ``.vtk``, so that one has to be asked for by name.
    """
    return ".vtk" if Path(filename).suffix.lower() == ".fib" else None


def convert_to_polydata_lines(lines):
    """Convert a list of lines to a polyxios PolyData.

    Parameters
    ----------
    lines : list
        list of 2D arrays or ArraySequence, each of shape (n_points, 3).

    Returns
    -------
    polydata : polyxios.PolyData
        One ``poly_line`` element per input line, in the order given.
    """
    lines = [np.asarray(line, dtype=np.float64) for line in lines]
    lengths = np.array([len(line) for line in lines], dtype=np.int64)

    if len(lines):
        vertices = np.concatenate(lines, axis=0)
    else:
        vertices = np.empty((0, 3), dtype=np.float64)

    idx_dtype = np.int64 if len(vertices) >= 2**31 else np.int32
    offsets = np.zeros(len(lengths) + 1, dtype=idx_dtype)
    offsets[1:] = np.cumsum(lengths)

    return px.PolyData(
        vertices=vertices,
        connectivity=np.arange(len(vertices), dtype=idx_dtype),
        offsets=offsets,
        element_types=np.full(len(lengths), ELEMENT_TYPES["poly_line"], dtype=np.uint8),
    )


def get_polydata_lines(polydata):
    """Get the lines of a polyxios PolyData as a list of coordinate arrays.

    Parameters
    ----------
    polydata : polyxios.PolyData

    Returns
    -------
    lines : list of numpy.ndarray
        One array of shape (n_points, 3) per line.

    Notes
    -----
    A PolyData holding no line element falls back to its raw connectivity,
    which is what keeps a tractogram saved as ``.vtp`` readable: the polyxios
    VTP writer files every element under ``Polys``.

    """
    vertices = polydata.vertices
    indices = polydata.lines
    if indices is None:
        offsets = polydata.offsets
        indices = [
            polydata.connectivity[offsets[i] : offsets[i + 1]]
            for i in range(len(polydata.element_types))
        ]
    return [vertices[idx] for idx in indices]


@warning_for_keywords()
def save_vtk_streamlines(streamlines, filename, *, to_lps=True, binary=False):
    """Save streamlines as polydata to a supported format file.

    File formats can be VTK, VTP and FIB.

    Parameters
    ----------
    streamlines : list
        list of 2D arrays or ArraySequence
    filename : string or Path
        output filename (.vtk, .vtp or .fib)
    to_lps : bool
        Default to True, will follow the vtk file convention for streamlines
        Will be supported by MITKDiffusion and MI-Brain
    binary : bool
        save the file as binary

    """
    if to_lps:
        to_lps = np.eye(4)
        to_lps[0, 0] = -1
        to_lps[1, 1] = -1
        streamlines = transform_streamlines(streamlines, to_lps)

    fmt = _polyxios_format(filename)
    opts = {"binary": binary}
    if (fmt or Path(filename).suffix.lower()) == ".vtk":
        opts["vtk_version"] = "4.2"

    px.write(convert_to_polydata_lines(streamlines), str(filename), fmt=fmt, **opts)


@warning_for_keywords()
def load_vtk_streamlines(filename, *, to_lps=True):
    """Load streamlines from polydata.

    Load formats can be VTK, VTP and FIB.

    Parameters
    ----------
    filename : string or Path
        input filename (.vtk, .vtp or .fib)
    to_lps : bool
        Default to True, will follow the vtk file convention for streamlines
        Will be supported by MITK-Diffusion and MI-Brain

    Returns
    -------
    output :  list
         list of 2D arrays

    """
    polydata = px.read(str(filename), fmt=_polyxios_format(filename))
    lines = get_polydata_lines(polydata)
    if to_lps:
        to_lps = np.eye(4)
        to_lps[0, 0] = -1
        to_lps[1, 1] = -1
        return transform_streamlines(lines, to_lps)

    return lines


def save_trx_from_generator(
    sl_generator,
    reference,
    *,
    filename=None,
    chunked=False,
    nb_streamlines_estimate=None,
    nb_vertices_estimate=None,
    offset_dtype=np.uint64,
    data_dtype=np.float32,
    batch_size=10000,
):
    """
    Build a TRX file on disk from a streamline generator, without ever
    holding the whole tractogram in memory.

    Parameters
    ----------
    sl_generator : iterable
        Output of a DIPY tracking function (streamlines in world space): one
        streamline ``(N, 3)`` (or ``(streamline, seed)``) at a time, or, with
        ``chunked=True``, chunks ``(points, lengths)`` /
        ``(points, lengths, seeds)``. Chunks are written in bulk and are much
        faster.
    reference : Nifti1Image, str, Path or dict
        Reference for the TRX header (e.g. the seeding or stopping image).
    filename : str or Path, optional
        If given, write the ``.trx`` file there.
    chunked : bool, optional
        True if ``sl_generator`` yields chunks (tracking functions called
        with ``chunked=True``).
    nb_streamlines_estimate : int, optional
        Estimated total number of streamlines, used to preallocate the TRX
        file on disk.
    nb_vertices_estimate : int, optional
        Estimated total number of vertices, used to preallocate the TRX
        file on disk. If None, ``nb_streamlines_estimate * 100`` is used.
    offset_dtype : data-type, optional
        Data type for the offsets array in the TRX file.
    data_dtype : data-type, optional
        Data type for the data array in the TRX file. ``np.float16`` halves
        the file size but rounds world coordinates to about 0.06 mm at
        100 mm from the origin.
    batch_size : int, optional
        Number of single streamlines to buffer before writing them.

    Returns
    -------
    trx_file : trx.trx_file_memmap.TrxFile
        The (resized) TRX object, with seeds in ``data_per_streamline["seeds"]``
        when the generator provides them. It is backed by a temporary folder
        as large as the tractogram: call ``trx_file.close()`` when done.
    """
    if nb_streamlines_estimate is None:
        nb_streamlines_estimate = int(1e6)
    if nb_vertices_estimate is None:
        nb_vertices_estimate = nb_streamlines_estimate * 100
    if isinstance(reference, Path):
        reference = str(reference)

    trx_reference = tmm.TrxFile(reference=reference)
    trx_reference.streamlines._data = trx_reference.streamlines._data.astype(data_dtype)
    trx_reference.streamlines._offsets = trx_reference.streamlines._offsets.astype(
        offset_dtype
    )
    trx_file = tmm.TrxFile(
        nb_streamlines=nb_streamlines_estimate,
        nb_vertices=nb_vertices_estimate,
        init_as=trx_reference,
    )
    trx_reference.close()

    chunks = sl_generator if chunked else _batch_streamlines(sl_generator, batch_size)
    sl_idx = 0
    data_idx = 0
    seeds = []
    try:
        with tqdm(total=nb_streamlines_estimate) as pbar:
            for chunk in chunks:
                points, lengths = chunk[0], np.asarray(chunk[1])
                n_sl = len(lengths)
                n_pts = len(points)
                if (
                    sl_idx + n_sl > trx_file.header["NB_STREAMLINES"]
                    or data_idx + n_pts > trx_file.header["NB_VERTICES"]
                ):
                    logger.info("TRX resizing...")
                    trx_file.resize(
                        nb_streamlines=(sl_idx + n_sl) * 2,
                        nb_vertices=(data_idx + n_pts) * 2,
                    )
                trx_file.streamlines._data[data_idx : data_idx + n_pts] = points
                trx_file.streamlines._offsets[sl_idx : sl_idx + n_sl] = (
                    data_idx + np.cumsum(lengths) - lengths
                )
                trx_file.streamlines._lengths[sl_idx : sl_idx + n_sl] = lengths
                if len(chunk) > 2 and chunk[2] is not None:
                    seeds.append(np.asarray(chunk[2], dtype=np.float32))
                sl_idx += n_sl
                data_idx += n_pts
                pbar.update(n_sl)

        trx_file.resize(nb_streamlines=sl_idx, nb_vertices=data_idx)
        if seeds:
            trx_file.data_per_streamline["seeds"] = np.concatenate(seeds)
        if filename is not None:
            tmm.save(trx_file, str(filename))
    except BaseException:
        trx_file.close()
        raise
    return trx_file


def _batch_streamlines(sl_generator, batch_size):
    """Group single streamlines into ``(points, lengths, seeds)`` chunks.

    Parameters
    ----------
    sl_generator : iterable
        Yields streamlines ``(N, 3)`` or ``(streamline, seed)`` pairs.
    batch_size : int
        Number of streamlines per chunk.

    Yields
    ------
    chunk : tuple
        ``(points, lengths, seeds)``, with ``seeds`` None when the generator
        yields bare streamlines.
    """
    sls, seeds = [], []
    for item in sl_generator:
        if isinstance(item, tuple):
            seeds.append(item[1])
            item = item[0]
        sls.append(np.asarray(item))
        if len(sls) >= batch_size:
            yield _flush_streamlines(sls, seeds)
            sls, seeds = [], []
    if sls:
        yield _flush_streamlines(sls, seeds)


def _flush_streamlines(sls, seeds):
    lengths = np.array([len(sl) for sl in sls])
    return np.concatenate(sls), lengths, (np.array(seeds) if seeds else None)


@warning_for_keywords()
def save_tractogram(
    sft,
    filename,
    *,
    bbox_valid_check=True,
    to_space=Space.RASMM,
    to_origin=Origin.NIFTI,
):
    """Save the stateful tractogram in any format (trx/trk/tck/vtk/vtp/fib/dpy)

    Parameters
    ----------
    sft : StatefulTractogram
        The stateful tractogram to save
    filename : string or Path
        Filename with valid extension
    bbox_valid_check : bool
        Verification for negative voxel coordinates or values above the
        volume dimensions. Default is True, to enforce valid file.
    to_space : Enum (dipy.io.utils.Space)
        Space to which the streamlines will be transformed before saving
    to_origin : Enum (dipy.io.utils.Origin)
        Origin to which the streamlines will be transformed before saving
            NIFTI standard, default (center of the voxel)
            TRACKVIS standard (corner of the voxel)
    """

    _, extension = split_filename_extension(filename)
    if extension not in [".trk", ".tck", ".trx", ".vtk", ".vtp", ".fib", ".dpy"]:
        raise TypeError("Output filename is not one of the supported format.")

    if to_space not in Space:
        raise ValueError(
            f"Space MUST be one of the {len(Space)} choices:"
            f" {list(Space.__members__.keys())}."
        )

    if to_origin not in Origin:
        raise ValueError(
            f"Origin MUST be one of the {len(Origin)} choices:"
            f" {list(Origin.__members__.keys())}."
        )

    if bbox_valid_check and not sft.is_bbox_in_vox_valid():
        raise ValueError(
            "Bounding box is not valid in voxel space, cannot "
            "load a valid file if some coordinates are invalid.\n"
            "Please set bbox_valid_check to False and then use "
            "the function remove_invalid_streamlines to discard "
            "invalid streamlines."
        )

    old_space = deepcopy(sft.space)
    old_origin = deepcopy(sft.origin)

    timer = time.time()
    if extension in [".trk", ".tck", ".trx"] and not (
        to_origin == Origin.NIFTI and to_space == Space.RASMM
    ):
        to_origin = Origin.NIFTI
        to_space = Space.RASMM
        logger.warning(
            "to_space and to_origin are ignored when saving .trk or .tck or .trx files."
        )
    sft.to_space(to_space)
    sft.to_origin(to_origin)
    if extension in [".trk", ".tck"]:
        tractogram_type = detect_format(str(filename))
        header = create_tractogram_header(tractogram_type, *sft.space_attributes)
        new_tractogram = Tractogram(sft.streamlines, affine_to_rasmm=np.eye(4))

        if extension == ".trk":
            new_tractogram.data_per_point = sft.data_per_point
            new_tractogram.data_per_streamline = sft.data_per_streamline

        fileobj = tractogram_type(new_tractogram, header=header)
        nib.streamlines.save(fileobj, str(filename))

    elif extension in [".vtk", ".vtp", ".fib"]:
        binary = extension in [".vtk", ".fib"]
        save_vtk_streamlines(sft.streamlines, filename, binary=binary, to_lps=False)
        logger.warning(
            "StatefulTractogram was previously saving  in LPSMM space.\n"
            "Now use to_space=Space.LPSMM to match the previous behavior."
        )
    elif extension in [".dpy"]:
        dpy_obj = Dpy(filename, mode="w")
        dpy_obj.write_tracks(sft.streamlines)
        dpy_obj.close()
    elif extension in [".trx"]:
        offsets = sft.streamlines._offsets
        restore_offsets = offsets.dtype not in (np.uint32, np.uint64)
        if restore_offsets:
            if offsets.size == 0:
                target_dtype = np.uint64
            else:
                if not np.issubdtype(offsets.dtype, np.integer):
                    raise ValueError(
                        f"TRX requires integer offsets, got {offsets.dtype}."
                    )
                if offsets.min() < 0:
                    raise ValueError("TRX offsets cannot contain negative values.")
                target_dtype = np.uint64 if offsets.dtype.itemsize > 4 else np.uint32
                if offsets.max() > np.iinfo(target_dtype).max:
                    target_dtype = np.uint64
            logger.warning(
                "TRX requires uint32/uint64 offsets; casting %s to %s.",
                offsets.dtype,
                target_dtype.__name__,
            )
            sft.streamlines._offsets = offsets.astype(target_dtype)
        try:
            trx = tmm.TrxFile.from_sft(sft)
        finally:
            if restore_offsets:
                sft.streamlines._offsets = offsets
        tmm.save(trx, str(filename))
        trx.close()

    logger.debug(
        "Save %s with %s streamlines in %s seconds.",
        filename,
        len(sft),
        round(time.time() - timer, 3),
    )

    sft.to_space(old_space)
    sft.to_origin(old_origin)


@warning_for_keywords()
def load_tractogram(
    filename,
    reference,
    *,
    to_space=Space.RASMM,
    to_origin=Origin.NIFTI,
    bbox_valid_check=True,
    from_space=None,
    from_origin=None,
    trk_header_check=True,
):
    """Load the stateful tractogram from any format (trx/trk/tck/vtk/vtp/fib/dpy)

    Parameters
    ----------
    filename : string or Path
        Filename with valid extension
    reference : Nifti or Trk filename, Nifti1Image or TrkFile, Nifti1Header or
        trk.header (dict), or 'same' if the input is a trk file.
        Reference that provides the spatial attribute.
        Typically a nifti-related object from the native diffusion used for
        streamlines generation
    to_space : Enum (dipy.io.utils.Space)
        Space to which the streamlines will be transformed after loading
    to_origin : Enum (dipy.io.utils.Origin)
        Origin to which the streamlines will be transformed after loading
            NIFTI standard, default (center of the voxel)
            TRACKVIS standard (corner of the voxel)
    bbox_valid_check : bool
        Verification for negative voxel coordinates or values above the
        volume dimensions. Default is True, to enforce valid file.
    from_space : Enum (dipy.io.utils.Space)
        Space to which the tractogram was transformed before saving.
        Help for software compatibility. If None, assumes RASMM.
    from_origin : Enum (dipy.io.utils.Origin)
        Origin to which the tractogram was transformed before saving.
        Help for software compatibility. If None, assumes NIFTI.
    gifti_in_freesurfer : bool
    trk_header_check : bool
        Verification that the reference has the same header as the spatial
        attributes as the input tractogram when a Trk is loaded

    Returns
    -------
    output : StatefulTractogram
        The tractogram to load (must have been saved properly)
    """
    _, extension = split_filename_extension(filename)
    if extension not in [".trk", ".tck", ".trx", ".vtk", ".vtp", ".fib", ".dpy"]:
        logger.error("Output filename is not one of the supported format.")
        return False

    if to_space not in Space:
        logger.error("Space MUST be one of the 3 choices (Enum).")
        return False

    if reference == "same":
        if extension in [".trk", ".trx"]:
            reference = filename
        else:
            logger.error(
                'Reference must be provided, "same" is only available for Trk file.'
            )
            return False

    if trk_header_check and extension == ".trk":
        if not is_header_compatible(filename, reference):
            logger.error("Trk file header does not match the provided reference.")
            return False

    timer = time.time()
    data_per_point = None
    data_per_streamline = None
    if extension in [".trk", ".tck", ".trx"] and (
        from_space is not None or from_origin is not None
    ):
        from_space = None
        from_origin = None
        logger.warning(
            "from_space and from_origin are ignored when loading "
            ".trk or .tck or .trx files."
        )

    if extension in [".trk", ".tck"]:
        tractogram_obj = nib.streamlines.load(filename).tractogram
        streamlines = tractogram_obj.streamlines
        if extension == ".trk":
            data_per_point = tractogram_obj.data_per_point
            data_per_streamline = tractogram_obj.data_per_streamline

    elif extension in [".vtk", ".vtp", ".fib"]:
        streamlines = load_vtk_streamlines(filename, to_lps=False)
        logger.warning(
            "StatefulTractogram was previously saving in LPSMM space.\n"
            "Use from_space=Space.LPSMM to load older files."
        )
    elif extension in [".dpy"]:
        dpy_obj = Dpy(filename, mode="r")
        streamlines = list(dpy_obj.read_tracks())
        dpy_obj.close()

    from_space = Space.RASMM if from_space is None else from_space
    from_origin = Origin.NIFTI if from_origin is None else from_origin

    if extension in [".trx"]:
        trx_obj = tmm.load(filename)
        sft = trx_obj.to_sft()
        trx_obj.close()
    else:
        # Attach loaded streamlines directly to avoid an extra full copy.
        sft = StatefulTractogram([], reference, from_space, origin=from_origin)
        sft._tractogram = Tractogram(
            streamlines,
            data_per_point=data_per_point,
            data_per_streamline=data_per_streamline,
        )

    logger.debug(
        "Load %s with %s streamlines in %s seconds.",
        filename,
        len(sft),
        round(time.time() - timer, 3),
    )

    if bbox_valid_check and not sft.is_bbox_in_vox_valid():
        raise ValueError(
            "Bounding box is not valid in voxel space, cannot "
            "load a valid file if some coordinates are invalid.\n"
            "Please set bbox_valid_check to False and then use "
            "the function remove_invalid_streamlines to discard "
            "invalid streamlines."
        )

    sft.to_space(to_space)
    sft.to_origin(to_origin)

    return sft


def load_generator(ttype):
    """Generate a loading function that performs a file extension
    check to restrict the user to a single file format.

    Parameters
    ----------
    ttype : string
        Extension of the file format that requires a loader

    Returns
    -------
    output : function
        Function (load_tractogram) that handle only one file format
    """

    @warning_for_keywords()
    def f_gen(
        filename,
        reference,
        *,
        to_space=Space.RASMM,
        to_origin=Origin.NIFTI,
        bbox_valid_check=True,
        trk_header_check=True,
        from_space=None,
        from_origin=None,
    ):
        _, extension = split_filename_extension(filename)
        if not extension == ttype:
            msg = f"This function can only load {ttype} files, "
            msg += "for a more general purpose, use load_tractogram instead."
            raise ValueError(msg)

        sft = load_tractogram(
            filename,
            reference,
            to_space=to_space,
            to_origin=to_origin,
            bbox_valid_check=bbox_valid_check,
            trk_header_check=trk_header_check,
            from_space=from_space,
            from_origin=from_origin,
        )
        return sft

    f_gen.__doc__ = load_tractogram.__doc__.replace(
        "from any format (trk/tck/vtk/vtp/fib/dpy)", f"of the {ttype} format"
    )
    return f_gen


def save_generator(ttype):
    """Generate a saving function that performs a file extension
    check to restrict the user to a single file format.

    Parameters
    ----------
    ttype : string
        Extension of the file format that requires a saver

    Returns
    -------
    output : function
        Function (save_tractogram) that handle only one file format
    """

    @warning_for_keywords(from_version="1.13.0")
    def f_gen(sft, filename, *, bbox_valid_check=True):
        _, extension = split_filename_extension(filename)
        if not extension == ttype:
            msg = f"This function can only save {ttype} file, "
            msg += "for more general cases, use save_tractogram instead."
            raise ValueError(msg)
        save_tractogram(sft, filename, bbox_valid_check=bbox_valid_check)

    f_gen.__doc__ = save_tractogram.__doc__.replace(
        "in any format (trk/tck/vtk/vtp/fib/dpy)", f"of the {ttype} format"
    )
    return f_gen


load_trk = load_generator(".trk")
load_tck = load_generator(".tck")
load_trx = load_generator(".trx")
load_vtk = load_generator(".vtk")
load_vtp = load_generator(".vtp")
load_fib = load_generator(".fib")
load_dpy = load_generator(".dpy")
save_trk = save_generator(".trk")
save_tck = save_generator(".tck")
save_trx = save_generator(".trx")
save_vtk = save_generator(".vtk")
save_vtp = save_generator(".vtp")
save_fib = save_generator(".fib")
save_dpy = save_generator(".dpy")
