import contextlib
from hashlib import md5
import json
import os
from pathlib import Path
import random
from shutil import copyfileobj
import tarfile
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile

import nibabel as nib
import numpy as np
from tqdm.auto import tqdm

from dipy.core.gradients import (
    gradient_table,
    gradient_table_from_gradient_strength_bvecs,
)
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.streamline import load_tractogram
from dipy.utils.deprecator import warning_for_keywords
from dipy.utils.logging import logger
from dipy.utils.optpkg import TripWire, optional_package

# Set a user-writeable file-system location to put files:
if "DIPY_HOME" in os.environ:
    dipy_home = Path(os.environ["DIPY_HOME"])
else:
    dipy_home = Path("~").expanduser() / ".dipy"

# The URL to the University of Washington Researchworks repository:
UW_RW_URL = "https://digital.lib.washington.edu/researchworks/bitstream/handle/"

# Mirror server for DIPY data (fallback when primary sources fail)
DIPY_MIRROR_URL = "https://workshop.dipy.org/services/data/"

# Base URLs that can use the mirror fallback
MIRRORABLE_HOSTS = [
    "ndownloader.figshare.com",
    "zenodo.org",
    "digital.lib.washington.edu",
    "stacks.stanford.edu",
]

# Github release mirror: release tag == local dataset folder name, asset name
# == local filename, so this reproduces `~/.dipy/<folder>/<file>` 1:1.
GITHUB_MIRROR_BASE = "https://github.com/dipy/dipy_datatest/releases/download"

boto3, has_boto3, _ = optional_package("boto3")

HEADER_LIST = [
    {"User-Agent": "Mozilla/5.0 (Windows NT 6.1; Win64; x64)"},
    # Firefox 77 Mac
    {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:77.0) Gecko/20100101 Firefox/77.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://www.google.com/",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    },
    # Firefox 77 Windows
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:77.0) Gecko/20100101 Firefox/77.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://www.google.com/",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    },
    # Chrome 83 Mac
    {
        "Connection": "keep-alive",
        "DNT": "1",
        "Upgrade-Insecure-Requests": "1",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/83.0.4103.97 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Dest": "document",
        "Referer": "https://www.google.com/",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "en-GB,en-US;q=0.9,en;q=0.8",
    },
    # Chrome 83 Windows
    {
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/83.0.4103.97 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-User": "?1",
        "Sec-Fetch-Dest": "document",
        "Referer": "https://www.google.com/",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "en-US,en;q=0.9",
    },
]


class FetcherError(Exception):
    pass


@warning_for_keywords()
def copyfileobj_withprogress(fsrc, fdst, total_length, *, length=16 * 1024):
    for _ in tqdm(
        range(0, int(total_length), length),
        unit=" MB",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}{unit} [{elapsed}]",
    ):
        buf = fsrc.read(length)
        if not buf:
            break
        fdst.write(buf)


def _already_there_msg(folder):
    """
    Log a message indicating that the dataset is already present.

    Parameters
    ----------
    folder : str
        Path to the folder containing the dataset.

    Returns
    -------
    None
    """
    msg = "Dataset is already in place. If you want to fetch it again "
    msg += f"please first remove the folder {folder} "
    logger.info(msg)


def _get_file_md5(filename):
    """Compute the md5 checksum of a file"""
    md5_data = md5()
    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(128 * md5_data.block_size), b""):
            md5_data.update(chunk)
    return md5_data.hexdigest()


@warning_for_keywords()
def check_md5(filename, *, stored_md5=None):
    """
    Computes the md5 of filename and check if it matches with the supplied
    string md5

    Parameters
    ----------
    filename : string
        Path to a file.
    stored_md5 : string, optional
        Known md5 of filename to check against. If None (default), checking is
        skipped
    """
    if stored_md5 is not None:
        computed_md5 = _get_file_md5(filename)
        if stored_md5 != computed_md5:
            msg = f"""The downloaded file, {filename}, does not have the expected md5
   checksum of "{stored_md5}". Instead, the md5 checksum was: "{computed_md5}". This
   could mean that something is wrong with the file or that the upstream file has been
   updated. You can try downloading the file again or updating to the newest version of
   dipy."""
            raise FetcherError(msg)


def _get_mirror_url(original_url):
    """Convert original URL to mirror URL preserving path structure.

    Parameters
    ----------
    original_url : str
        The original download URL.

    Returns
    -------
    str or None
        Mirror URL if original can be mirrored, None otherwise.

    Examples
    --------
    >>> url = "https://stacks.stanford.edu/file/druid:yx282xq2090/dwi.nii.gz"
    >>> _get_mirror_url(url)
    'https://workshop.dipy.org/services/data/file/druid:yx282xq2090/dwi.nii.gz'

    """
    for host in MIRRORABLE_HOSTS:
        if host in original_url:
            parts = original_url.split(host, 1)
            if len(parts) == 2:
                path_after_host = parts[1].lstrip("/")
                mirror_url = DIPY_MIRROR_URL + path_after_host
                logger.debug(f"Mirror URL: {original_url} -> {mirror_url}")
                return mirror_url
    return None


def _get_github_mirror_url(fname):
    """Github Release mirror URL derived from the local destination path.

    Release tag == parent folder name; asset name == local filename, so a
    release that mirrors `~/.dipy/<folder>/<file>` needs no per-file mapping.

    Parameters
    ----------
    fname : str or Path
        The local destination path the file is being downloaded to.

    Returns
    -------
    str
        Github release mirror URL for this file.
    """
    fname = Path(fname)
    return f"{GITHUB_MIRROR_BASE}/{fname.parent.name}/{fname.name}"


def _get_file_data(
    fname, url, *, use_headers=False, timeout=60, max_retries=5, stored_md5=None
):
    """Get data from url and write it to file with retry logic and mirror fallback.

    Parameters
    ----------
    fname : str
        The filename to write the data to.
    url : str
        The URL to get the data from.
    use_headers : bool, optional
        Whether to use headers when downloading files.
    timeout : int, optional
        Timeout in seconds for the HTTP request.
    max_retries : int, optional
        Maximum number of retry attempts.
    stored_md5 : str, optional
        Expected MD5 checksum. If provided, validates after download.

    Raises
    ------
    FetcherError
        If download fails after all retry attempts.

    """
    # Build the ordered list of URLs to cycle through on retries: the
    # original source, the workshop.dipy.org mirror (if applicable), and the
    # github release mirror (if a release exists for this file).
    candidates = [url]
    mirror_url = _get_mirror_url(url)
    if mirror_url:
        candidates.append(mirror_url)
    github_url = _get_github_mirror_url(fname)
    if github_url not in candidates:
        candidates.append(github_url)

    parsed_url = urlparse(url)
    hostname = (parsed_url.hostname or "").lower()
    is_figshare = hostname == "figshare.com" or hostname.endswith(".figshare.com")
    is_zenodo = hostname == "zenodo.org" or hostname.endswith(".zenodo.org")

    if is_figshare or is_zenodo:
        use_headers = True

    if is_figshare or is_zenodo:
        time.sleep(random.uniform(0.5, 2.0))

    last_exception = None
    for attempt in range(max_retries):
        current_url = candidates[attempt % len(candidates)]
        if attempt > 0:
            if current_url == url:
                logger.info(f"Retrying original URL: {url}")
            else:
                logger.info(f"Trying fallback source: {current_url}")

        req = current_url
        if use_headers:
            hdr = random.choice(HEADER_LIST)
            req = Request(current_url, headers=hdr)

        try:
            with contextlib.closing(urlopen(req, timeout=timeout)) as opener:
                try:
                    response_size = opener.headers["content-length"]
                except KeyError:
                    response_size = None

                with open(fname, "wb") as data:
                    if response_size is None:
                        copyfileobj(opener, data)
                    else:
                        copyfileobj_withprogress(opener, data, response_size)

            # Validate MD5 checksum if provided
            if stored_md5 is not None:
                try:
                    check_md5(fname, stored_md5=stored_md5)
                except FetcherError as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"MD5 checksum mismatch for {current_url}. "
                            f"Retrying with alternate source..."
                        )
                        # Remove bad file
                        if Path(fname).exists():
                            os.remove(fname)
                        # Continue to next attempt (will try mirror)
                        continue
                    else:
                        # Last attempt failed, raise the error
                        raise

            # Success - exit the retry loop
            return

        except HTTPError as e:
            last_exception = e
            # Special handling for 403 Forbidden (rate limiting)
            if e.code == 403:
                if attempt < max_retries - 1:
                    # Longer wait for rate limiting (exponential + jitter)
                    base_wait = 2 ** (attempt + 2)  # 4, 8, 16, 32 seconds
                    jitter = random.uniform(1, 5)
                    wait_time = base_wait + jitter
                    logger.warning(
                        f"Download blocked (403 Forbidden) for {current_url}. "
                        f"Likely rate limiting. Waiting {wait_time:.1f}s "
                        f"before retry {attempt + 2}/{max_retries}..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(
                        f"Download blocked after {max_retries} attempts. "
                        f"URL: {current_url}. This may indicate rate limiting."
                    )
            else:
                # Other HTTP errors (404, 500, 504, etc.)
                if attempt < max_retries - 1:
                    wait_time = 2 ** (attempt + 1)
                    logger.warning(
                        f"Download attempt {attempt + 1}/{max_retries} "
                        f"failed for {current_url}: HTTP {e.code}. "
                        f"Retrying in {wait_time} seconds..."
                    )
                    time.sleep(wait_time)

        except (URLError, TimeoutError, OSError) as e:
            last_exception = e
            if attempt < max_retries - 1:
                # Exponential backoff: 2, 4, 8, 16 seconds
                wait_time = 2 ** (attempt + 1)
                logger.warning(
                    f"Download attempt {attempt + 1}/{max_retries} failed "
                    f"for {current_url}: {e}. Retrying in {wait_time} seconds..."
                )
                time.sleep(wait_time)
            else:
                logger.error(
                    f"Download failed after {max_retries} attempts for {current_url}"
                )

    # If we get here, all retries failed
    error_msg = f"Failed to download {url} after {max_retries} attempts."
    if isinstance(last_exception, HTTPError) and last_exception.code == 403:
        error_msg += (
            " Got 403 Forbidden - likely rate limiting. "
            "Try reducing parallel downloads or wait before retrying."
        )
    error_msg += f" Last error: {last_exception}"
    raise FetcherError(error_msg)


@warning_for_keywords()
def fetch_data(
    files, folder, *, data_size=None, use_headers=False, raise_on_error=True
):
    """Downloads files to folder and checks their md5 checksums

    Parameters
    ----------
    files : dictionary
        For each file in `files` the value should be (url, md5). The file will
        be downloaded from url if the file does not already exist or if the
        file exists but the md5 checksum does not match.
    folder : str or Path
        The directory where to save the file, the directory will be created if
        it does not already exist.
    data_size : str, optional
        A string describing the size of the data (e.g. "91 MB") to be logged to
        the screen. Default does not produce any information about data size.
    use_headers : bool, optional
        Whether to use headers when downloading files.
    raise_on_error : bool, optional
        If True (default), raises FetcherError on download/checksum failures.
        If False, logs warnings and continues with remaining files.

    Raises
    ------
    FetcherError
        Raises if raise_on_error is True and the md5 checksum of the file
        does not match the expected value or download fails.

    """
    if not Path(folder).exists():
        logger.info(f"Creating new folder {folder}")
    os.makedirs(folder, exist_ok=True)

    if data_size is not None:
        logger.info(f"Data size is approximately {data_size}")

    all_skip = True
    failed_files = []
    successful_downloads = 0

    for f in files:
        url, md5 = files[f]
        fullpath = Path(folder) / f
        if fullpath.exists() and (md5 is None or _get_file_md5(fullpath) == md5):
            continue
        all_skip = False
        logger.info(f'Downloading "{f}" to {folder}')
        logger.info(f"From: {url}")
        try:
            _get_file_data(fullpath, url, use_headers=use_headers, stored_md5=md5)
            successful_downloads += 1
        except Exception as e:
            failed_files.append((f, url, str(e)))
            # Clean up partial download
            if fullpath.exists():
                try:
                    os.remove(fullpath)
                except OSError:
                    pass
            if raise_on_error:
                raise
            logger.warning(f"Failed to download {f}: {e}")

    if all_skip:
        _already_there_msg(folder)
    else:
        if failed_files:
            logger.warning(
                f"Downloaded {successful_downloads} files successfully, "
                f"but {len(failed_files)} files failed to download."
            )
            for fname, furl, error in failed_files:
                logger.warning(f"  - {fname} from {furl}: {error}")
        else:
            logger.info(f"Files successfully downloaded to {folder}")


@warning_for_keywords()
def _make_fetcher(
    name,
    folder,
    baseurl,
    remote_fnames,
    local_fnames,
    *,
    md5_list=None,
    optional_fnames=None,
    doc="",
    data_size=None,
    msg=None,
    unzip=False,
    use_headers=False,
):
    """Create a new fetcher

    Parameters
    ----------
    name : str
        The name of the fetcher function.
    folder : str or Path
        The full path to the folder in which the files would be placed locally.
        Typically, this is something like 'Path(dipy_home) / 'foo''
    baseurl : str
        The URL from which this fetcher reads files
    remote_fnames : list of strings
        The names of the files in the baseurl location
    local_fnames : list of strings or Paths
        The names of the files to be saved on the local filesystem
    md5_list : list of strings, optional
        The md5 checksums of the files. Used to verify the content of the
        files. Default: None, skipping checking md5.
    optional_fnames : str, optional
        The name of the optional file to be saved on the local filesystem.
    doc : str, optional.
        Documentation of the fetcher.
    data_size : str, optional.
        If provided, is sent as a message to the user before downloading
        starts.
    msg : str, optional.
        A message to print to screen when fetching takes place. Default (None)
        is to print nothing
    unzip : bool, optional
        Whether to unzip the file(s) after downloading them. Supports zip,
        tar.gz, and tar.bz2 files.
    use_headers : bool, optional
        Whether to use headers when downloading files.

    Returns
    -------
    fetcher : function
        A function that, when called, fetches data according to the designated
        inputs
    """
    optional_fnames = optional_fnames or []

    def fetcher(*, include_optional=False):
        files = {}
        for (
            i,
            (f, n),
        ) in enumerate(zip(remote_fnames, local_fnames)):
            if n in optional_fnames and not include_optional:
                continue
            files[str(n)] = (baseurl + f, md5_list[i] if md5_list is not None else None)

        fetch_data(files, folder, data_size=data_size, use_headers=use_headers)

        if msg is not None:
            logger.info(msg)
        if unzip:
            for f in local_fnames:
                p = Path(f)
                if p.suffix in (".gz", ".bz2"):
                    if p.with_suffix("").suffix == ".tar":
                        with tarfile.open(Path(folder) / f) as ar:
                            ar.extractall(path=folder, filter="data")
                    else:
                        raise ValueError("File extension is not recognized")
                elif p.suffix == ".zip":
                    with zipfile.ZipFile(Path(folder) / f, "r") as z:
                        files[str(f)] += (tuple(z.namelist()),)
                        z.extractall(folder)
                else:
                    raise ValueError("File extension is not recognized")

        return files, folder

    fetcher.__name__ = name
    fetcher.__doc__ = doc
    return fetcher


fetch_isbi2013_2shell = _make_fetcher(
    "fetch_isbi2013_2shell",
    dipy_home / "isbi2013",
    UW_RW_URL + "1773/38465/",
    ["phantom64.nii.gz", "phantom64.bval", "phantom64.bvec"],
    [Path("phantom64.nii.gz"), Path("phantom64.bval"), Path("phantom64.bvec")],
    md5_list=[
        "42911a70f232321cf246315192d69c42",
        "90e8cf66e0f4d9737a3b3c0da24df5ea",
        "4b7aa2757a1ccab140667b76e8075cb1",
    ],
    doc="Download a 2-shell software phantom dataset",
    data_size="",
)

fetch_stanford_labels = _make_fetcher(
    "fetch_stanford_labels",
    dipy_home / "stanford_hardi",
    "https://stacks.stanford.edu/file/druid:yx282xq2090/",
    ["aparc-reduced.nii.gz", "label_info.txt"],
    [Path("aparc-reduced.nii.gz"), Path("label_info.txt")],
    md5_list=["742de90090d06e687ce486f680f6d71a", "39db9f0f5e173d7a2c2e51b07d5d711b"],
    doc="Download reduced freesurfer aparc image from stanford web site",
)

fetch_sherbrooke_3shell = _make_fetcher(
    "fetch_sherbrooke_3shell",
    dipy_home / "sherbrooke_3shell",
    DIPY_MIRROR_URL + "researchworks/bitstream/handle/1773/38475/",
    ["HARDI193.nii.gz", "HARDI193.bval", "HARDI193.bvec"],
    [Path("HARDI193.nii.gz"), Path("HARDI193.bval"), Path("HARDI193.bvec")],
    md5_list=[
        "0b735e8f16695a37bfbd66aab136eb66",
        "e9b9bb56252503ea49d31fb30a0ac637",
        "72818d139f803f19ddb032cd011d452f",
    ],
    doc="Download a 3shell HARDI dataset with 192 gradient direction",
)


fetch_stanford_hardi = _make_fetcher(
    "fetch_stanford_hardi",
    dipy_home / "stanford_hardi",
    "https://stacks.stanford.edu/file/druid:yx282xq2090/",
    ["dwi.nii.gz", "dwi.bvals", "dwi.bvecs"],
    [Path("HARDI150.nii.gz"), Path("HARDI150.bval"), Path("HARDI150.bvec")],
    md5_list=[
        "0b18513b46132b4d1051ed3364f2acbc",
        "4e08ee9e2b1d2ec3fddb68c70ae23c36",
        "4c63a586f29afc6a48a5809524a76cb4",
    ],
    doc="Download a HARDI dataset with 160 gradient directions",
)

fetch_resdnn_tf_weights = _make_fetcher(
    "fetch_resdnn_tf_weights",
    dipy_home / "histo_resdnn_weights",
    "https://ndownloader.figshare.com/files/",
    ["22736240"],
    [Path("resdnn_weights_mri_2018.h5")],
    md5_list=["f0e118d72ab804a464494bd9015227f4"],
    doc="Download ResDNN Tensorflow model weights for Nath et. al 2018",
)

fetch_resdnn_torch_weights = _make_fetcher(
    "fetch_resdnn_torch_weights",
    dipy_home / "histo_resdnn_weights",
    "https://ndownloader.figshare.com/files/",
    ["50019429"],
    [Path("histo_weights.pth")],
    md5_list=["ca13692bbbaea725ff8b5df2d3a2779a"],
    doc="Download ResDNN Pytorch model weights for Nath et. al 2018",
)

fetch_synb0_torch_weights = _make_fetcher(
    "fetch_synb0_torch_weights",
    Path(dipy_home) / "synb0",
    "https://ndownloader.figshare.com/files/",
    ["60555227", "60676861", "60555230", "60676858", "60555233"],
    [Path(f"synb0_default_torch_weights{i}.pth") for i in range(1, 6)],
    md5_list=[
        "81c8320d494034538f31dc4e78cb30df",
        "44808a9e4007c6ff3ebdd8fa5f8cb0a0",
        "08e72dc41fcee86e2c5248b9920552cb",
        "0ac4438cbbc63ac8ce4d0f0213e4239a",
        "35bb00294e15bb61a3953dfc92c9ecf9",
    ],
    doc="Download Synb0 PyTorch model weights for Schilling et. al 2019",
)

fetch_synb0_weights = _make_fetcher(
    "fetch_synb0_weights",
    dipy_home / "synb0",
    "https://ndownloader.figshare.com/files/",
    ["36379914", "36379917", "36379920", "36379923", "36379926"],
    [
        Path("synb0_default_weights1.h5"),
        Path("synb0_default_weights2.h5"),
        Path("synb0_default_weights3.h5"),
        Path("synb0_default_weights4.h5"),
        Path("synb0_default_weights5.h5"),
    ],
    md5_list=[
        "a9362c75bc28616167a11a42fe5d004e",
        "9dc9353d6ff741d8e22b8569f157c56e",
        "e548f341e4f12d63dfbed306233fddce",
        "8cb7a3492d08e4c9b8938277d6fd9b75",
        "5e796f892605b3bdb9cb9678f1c6ac11",
    ],
    doc="Download Synb0 model weights for Schilling et. al 2019",
)

fetch_synb0_test = _make_fetcher(
    "fetch_synb0_test",
    dipy_home / "synb0",
    "https://ndownloader.figshare.com/files/",
    ["36379911", "36671850"],
    [Path("test_input_synb0.npz"), Path("test_output_synb0.npz")],
    md5_list=["987203aa73de2dac8770f39ed506dc0c", "515544fbcafd9769785502821b47b661"],
    doc="Download Synb0 test data for Schilling et. al 2019",
)

fetch_deepn4_tf_weights = _make_fetcher(
    "fetch_deepn4_tf_weights",
    dipy_home / "deepn4",
    "https://ndownloader.figshare.com/files/",
    ["44673313"],
    [Path("model_weights.h5")],
    md5_list=["ef264edd554177a180cf99162dbd2745"],
    doc="Download DeepN4 model weights for Kanakaraj et. al 2024",
)

fetch_deepn4_torch_weights = _make_fetcher(
    "fetch_deepn4_torch_weights",
    dipy_home / "deepn4",
    "https://ndownloader.figshare.com/files/",
    ["52285805"],
    [Path("deepn4_torch_weights")],
    md5_list=["97c5a5f8356a3d0eeca1c6bb7949c8b8"],
    doc="Download DeepN4 model weights for Kanakaraj et. al 2024",
)

fetch_deepn4_test = _make_fetcher(
    "fetch_deepn4_test",
    dipy_home / "deepn4",
    "https://ndownloader.figshare.com/files/",
    ["60829657"],
    ["d4_data.npz"],
    md5_list=["d3cc2020107599139fe02bbadacee8ef"],
    doc="Download DeepN4 test data for Kanakaraj et. al 2024",
)

fetch_evac_tf_weights = _make_fetcher(
    "fetch_evac_tf_weights",
    dipy_home / "evac",
    "https://ndownloader.figshare.com/files/",
    ["43037191"],
    [Path("evac_default_weights.h5")],
    md5_list=["491cfa4f9a2860fad6c19f2b71b918e1"],
    doc="Download EVAC+ model weights for Park et. al 2022",
)

fetch_evac_torch_weights = _make_fetcher(
    "fetch_evac_torch_weights",
    dipy_home / "evac",
    "https://ndownloader.figshare.com/files/",
    ["50019432"],
    [Path("evac_weights.pth")],
    md5_list=["b2bab512a0f899f089d9dd9ffc44f65b"],
    doc="Download EVAC+ model weights for Park et. al 2022",
)

fetch_evac_test = _make_fetcher(
    "fetch_evac_test",
    dipy_home / "evac",
    "https://ndownloader.figshare.com/files/",
    ["60829660"],
    ["evac_test_data.npz"],
    md5_list=["d1f0dd6d38b4d358b2ce53a495fae31e"],
    doc="Download EVAC+ test data for Park et. al 2022",
)

fetch_synthseg_torch_weights = _make_fetcher(
    "fetch_synthseg_torch_weights",
    Path(dipy_home) / "synthseg",
    "https://ndownloader.figshare.com/files/",
    ["60274412"],
    ["synthseg_model_weights.pth"],
    md5_list=["83d54a150410bdc1f04d70a84ff8f1ee"],
    doc="Download SynthSeg model weights for Billot et. al 2023",
)

fetch_mindgrab_weights = _make_fetcher(
    "fetch_mindgrab_weights",
    Path(dipy_home) / "mindgrab",
    "https://raw.githubusercontent.com/neuroneural/brainchop-models/"
    "528f2d8d2ca937968b2d4b2b9ef9fa9170f4b9cf/meshnet/mindgrab/",
    ["model.pth"],
    ["mindgrab_weights.pth"],
    md5_list=["eb9457fc5cb825e2c4534434b2e5ff04"],
    doc="Download MindGrab model weights for Fani et al. 2026",
)

fetch_synthseg_test = _make_fetcher(
    "fetch_synthseg_test",
    Path(dipy_home) / "synthseg",
    "https://ndownloader.figshare.com/files/",
    ["60572540"],
    ["synthseg_test_data.npz"],
    md5_list=["70377d1858dc870eca389f30cfc4e193"],
    doc="Download SynthSeg test data for Billot et. al 2023",
)

fetch_stanford_t1 = _make_fetcher(
    "fetch_stanford_t1",
    dipy_home / "stanford_hardi",
    "https://stacks.stanford.edu/file/druid:yx282xq2090/",
    ["t1.nii.gz"],
    ["t1.nii.gz"],
    md5_list=["a6a140da6a947d4131b2368752951b0a"],
)

fetch_stanford_pve_maps = _make_fetcher(
    "fetch_stanford_pve_maps",
    dipy_home / "stanford_hardi",
    "https://stacks.stanford.edu/file/druid:yx282xq2090/",
    ["pve_csf.nii.gz", "pve_gm.nii.gz", "pve_wm.nii.gz"],
    [Path("pve_csf.nii.gz"), Path("pve_gm.nii.gz"), Path("pve_wm.nii.gz")],
    md5_list=[
        "2c498e4fed32bca7f726e28aa86e9c18",
        "1654b20aeb35fc2734a0d7928b713874",
        "2e244983cf92aaf9f9d37bc7716b37d5",
    ],
)

fetch_stanford_tracks = _make_fetcher(
    "fetch_stanford_tracks",
    dipy_home / "stanford_hardi",
    "https://raw.githubusercontent.com/dipy/dipy_datatest/main/",
    [
        "hardi-lr-superiorfrontal.trk",
    ],
    [
        Path("hardi-lr-superiorfrontal.trk"),
    ],
    md5_list=[
        "2d49aaf6ad6c10d8d069bfb319bf3541",
    ],
    doc="Download stanford track for examples",
    data_size="1.4MB",
)

fetch_taiwan_ntu_dsi = _make_fetcher(
    "fetch_taiwan_ntu_dsi",
    dipy_home / "taiwan_ntu_dsi",
    UW_RW_URL + "1773/38480/",
    ["DSI203.nii.gz", "DSI203.bval", "DSI203.bvec", "DSI203_license.txt"],
    [
        Path("DSI203.nii.gz"),
        Path("DSI203.bval"),
        Path("DSI203.bvec"),
        Path("DSI203_license.txt"),
    ],
    md5_list=[
        "950408c0980a7154cb188666a885a91f",
        "602e5cb5fad2e7163e8025011d8a6755",
        "a95eb1be44748c20214dc7aa654f9e6b",
        "7fa1d5e272533e832cc7453eeba23f44",
    ],
    doc="Download a DSI dataset with 203 gradient directions",
    msg="See DSI203_license.txt for LICENSE. For the complete datasets"
    " please visit https://dsi-studio.labsolver.org",
    data_size="91MB",
)

fetch_syn_data = _make_fetcher(
    "fetch_syn_data",
    dipy_home / "syn_test",
    UW_RW_URL + "1773/38476/",
    ["t1.nii.gz", "b0.nii.gz"],
    [Path("t1.nii.gz"), Path("b0.nii.gz")],
    md5_list=["701bda02bb769655c7d4a9b1df2b73a6", "e4b741f0c77b6039e67abb2885c97a78"],
    data_size="12MB",
    doc="Download t1 and b0 volumes from the same session",
)

fetch_mni_template = _make_fetcher(
    "fetch_mni_template",
    dipy_home / "mni_template",
    "https://ndownloader.figshare.com/files/",
    [
        "5572676?private_link=4b8666116a0128560fb5",
        "5572673?private_link=93216e750d5a7e568bda",
        "5572670?private_link=33c92d54d1afb9aa7ed2",
        "5572661?private_link=584319b23e7343fed707",
    ],
    [
        Path("mni_icbm152_t2_tal_nlin_asym_09a.nii"),
        Path("mni_icbm152_t1_tal_nlin_asym_09a.nii"),
        Path("mni_icbm152_t1_tal_nlin_asym_09c_mask.nii"),
        Path("mni_icbm152_t1_tal_nlin_asym_09c.nii"),
    ],
    md5_list=[
        "f41f2e1516d880547fbf7d6a83884f0d",
        "1ea8f4f1e41bc17a94602e48141fdbc8",
        "a243e249cd01a23dc30f033b9656a786",
        "3d5dd9b0cd727a17ceec610b782f66c1",
    ],
    doc="fetch the MNI 2009a T1 and T2, and 2009c T1 and T1 mask files",
    data_size="70MB",
)

fetch_buan_bundle_profiles = _make_fetcher(
    "fetch_buan_bundle_profiles",
    dipy_home / "buan_bundle_profiles",
    "https://ndownloader.figshare.com/files/",
    [
        "61064704",
        "61064707",
        "61064710",
        "61064713",
    ],
    [
        Path("AF_L_recognized_orig.trk"),
        Path("AF_L_recognized.trk"),
        Path("AF_L.trk"),
        Path("fa.nii.gz"),
    ],
    md5_list=[
        "17181c2cbbf517918a2c9a4f3a6934e1",
        "bde75f00359273520193a23cd6100c09",
        "4079e761c567d678f49303beda61ab22",
        "e113da515c0d44f4aea015915b4260f2",
    ],
    doc="Download BUAN bundle profiles tutorial dataset.",
    data_size="15.5MB",
)

fetch_scil_b0 = _make_fetcher(
    "fetch_scil_b0",
    dipy_home,
    UW_RW_URL + "1773/38479/",
    ["datasets_multi-site_all_companies.zip"],
    [Path("datasets_multi-site_all_companies.zip")],
    md5_list=["e9810fa5bf21b99da786647994d7d5b7"],
    doc="Download b=0 datasets from multiple MR systems (GE, Philips, "
    "Siemens) and different magnetic fields (1.5T and 3T)",
    data_size="9.2MB",
    unzip=True,
)

fetch_bundles_2_subjects = _make_fetcher(
    "fetch_bundles_2_subjects",
    dipy_home / "exp_bundles_and_maps",
    UW_RW_URL + "1773/38477/",
    ["bundles_2_subjects.tar.gz"],
    [Path("bundles_2_subjects.tar.gz")],
    md5_list=["97756fbef11ce2df31f1bedf1fc7aac7"],
    data_size="234MB",
    doc="Download 2 subjects from the SNAIL dataset with their bundles",
    unzip=True,
)

fetch_ivim = _make_fetcher(
    "fetch_ivim",
    dipy_home / "ivim",
    "https://ndownloader.figshare.com/files/",
    ["5305243", "5305246", "5305249"],
    [Path("ivim.nii.gz"), Path("ivim.bval"), Path("ivim.bvec")],
    md5_list=[
        "cda596f89dc2676af7d9bf1cabccf600",
        "f03d89f84aa9a9397103a400e43af43a",
        "fb633a06b02807355e49ccd85cb92565",
    ],
    doc="Download IVIM dataset",
)

fetch_cfin_multib = _make_fetcher(
    "fetch_cfin_multib",
    dipy_home / "cfin_multib",
    UW_RW_URL + "/1773/38488/",
    [
        "T1.nii",
        "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.nii",
        "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bval",
        "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bvec",
    ],
    [
        Path("T1.nii"),
        Path("__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.nii"),
        Path("__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bval"),
        Path("__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bvec"),
    ],
    md5_list=[
        "889883b5e7d93a6e372bc760ea887e7c",
        "9daea1d01d68fd0055a3b34f5ffd5f6e",
        "3ee44135fde7ea5c9b8c801414bdde2c",
        "948373391de950e7cc1201ba9f696bf0",
    ],
    doc="Download CFIN multi b-value diffusion data",
    msg=(
        "This data was provided by Brian Hansen and Sune Jespersen"
        " More details about the data are available in their paper: "
        " https://www.nature.com/articles/sdata201672"
    ),
)

fetch_file_formats = _make_fetcher(
    "bundle_file_formats_example",
    dipy_home / "bundle_file_formats_example",
    "https://zenodo.org/record/3352379/files/",
    [
        "cc_m_sub.trk",
        "laf_m_sub.tck",
        "lpt_m_sub.fib",
        "raf_m_sub.vtk",
        "rpt_m_sub.dpy",
        "template0.nii.gz",
    ],
    [
        Path("cc_m_sub.trk"),
        Path("laf_m_sub.tck"),
        Path("lpt_m_sub.fib"),
        Path("raf_m_sub.vtk"),
        Path("rpt_m_sub.dpy"),
        Path("template0.nii.gz"),
    ],
    md5_list=[
        "78ed7bead3e129fb4b4edd6da1d7e2d2",
        "20009796ccd43dc8d2d5403b25dff717",
        "8afa8419e2efe04ede75cce1f53c77d8",
        "9edcbea30c7a83b467c3cdae6ce963c8",
        "42bff2538a650a7ff1e57bfd9ed90ad6",
        "99c37a2134026d2c4bbb7add5088ddc6",
    ],
    doc="Download 5 bundles in various file formats and their reference",
    data_size="25MB",
)

fetch_bundle_atlas_hcp842 = _make_fetcher(
    "fetch_bundle_atlas_hcp842",
    dipy_home / "bundle_atlas_hcp842",
    "https://ndownloader.figshare.com/files/",
    ["13638644"],
    [Path("Atlas_80_Bundles.zip")],
    md5_list=["78331d527a10ec000d4f33bac472e099"],
    doc="Download atlas tractogram from the hcp842 dataset with 80 bundles",
    data_size="300MB",
    unzip=True,
)

fetch_30_bundle_atlas_hcp842 = _make_fetcher(
    "fetch_30_bundle_atlas_hcp842",
    dipy_home / "bundle_atlas_hcp842",
    "https://ndownloader.figshare.com/files/",
    ["26842853"],
    [Path("Atlas_30_Bundles.zip")],
    md5_list=["f3922cdbea4216823798fade128d6782"],
    doc="Download atlas tractogram from the hcp842 dataset with 30 bundles",
    data_size="207.09MB",
    unzip=True,
)

fetch_target_tractogram_hcp = _make_fetcher(
    "fetch_target_tractogram_hcp",
    dipy_home / "target_tractogram_hcp",
    "https://ndownloader.figshare.com/files/",
    ["12871127"],
    [Path("hcp_tractogram.zip")],
    md5_list=["fa25ef19c9d3748929b6423397963b6a"],
    doc="Download tractogram of one of the hcp dataset subjects",
    data_size="541MB",
    unzip=True,
)


fetch_bundle_fa_hcp = _make_fetcher(
    "fetch_bundle_fa_hcp",
    dipy_home / "bundle_fa_hcp",
    "https://ndownloader.figshare.com/files/",
    ["14035265"],
    [Path("hcp_bundle_fa.nii.gz")],
    md5_list=["2d5c0036b0575597378ddf39191028ea"],
    doc=("Download map of FA within two bundles in one of the hcp dataset subjects"),
    data_size="230kb",
)


fetch_qtdMRI_test_retest_2subjects = _make_fetcher(
    "fetch_qtdMRI_test_retest_2subjects",
    dipy_home / "qtdMRI_test_retest_2subjects",
    "https://zenodo.org/record/996889/files/",
    [
        "subject1_dwis_test.nii.gz",
        "subject2_dwis_test.nii.gz",
        "subject1_dwis_retest.nii.gz",
        "subject2_dwis_retest.nii.gz",
        "subject1_ccmask_test.nii.gz",
        "subject2_ccmask_test.nii.gz",
        "subject1_ccmask_retest.nii.gz",
        "subject2_ccmask_retest.nii.gz",
        "subject1_scheme_test.txt",
        "subject2_scheme_test.txt",
        "subject1_scheme_retest.txt",
        "subject2_scheme_retest.txt",
    ],
    [
        Path("subject1_dwis_test.nii.gz"),
        Path("subject2_dwis_test.nii.gz"),
        Path("subject1_dwis_retest.nii.gz"),
        Path("subject2_dwis_retest.nii.gz"),
        Path("subject1_ccmask_test.nii.gz"),
        Path("subject2_ccmask_test.nii.gz"),
        Path("subject1_ccmask_retest.nii.gz"),
        Path("subject2_ccmask_retest.nii.gz"),
        Path("subject1_scheme_test.txt"),
        Path("subject2_scheme_test.txt"),
        Path("subject1_scheme_retest.txt"),
        Path("subject2_scheme_retest.txt"),
    ],
    md5_list=[
        "ebd7441f32c40e25c28b9e069bd81981",
        "dd6a64dd68c8b321c75b9d5fb42c275a",
        "830a7a028a66d1b9812f93309a3f9eae",
        "d7f1951e726c35842f7ea0a15d990814",
        "ddb8dfae908165d5e82c846bcc317cab",
        "5630c06c267a0f9f388b07b3e563403c",
        "02e9f92b31e8980f658da99e532e14b5",
        "6e7ce416e7cfda21cecce3731f81712b",
        "957cb969f97d89e06edd7a04ffd61db0",
        "5540c0c9bd635c29fc88dd599cbbf5e6",
        "5540c0c9bd635c29fc88dd599cbbf5e6",
        "5540c0c9bd635c29fc88dd599cbbf5e6",
    ],
    doc="Downloads test-retest qt-dMRI acquisitions of two C57Bl6 mice.",
    data_size="298.2MB",
)


fetch_gold_standard_io = _make_fetcher(
    "fetch_gold_standard_io",
    dipy_home / "gold_standard_io",
    "https://zenodo.org/record/14538513/files/",
    [
        "gs_streamlines.trk",
        "gs_streamlines.tck",
        "gs_streamlines.trx",
        "gs_streamlines.fib",
        "gs_streamlines.vtk",
        "gs_streamlines.dpy",
        "gs_mesh_faces.txt",
        "gs_mesh.gii",
        "gs_mesh_lpsmm_corner.ply",
        "gs_mesh_lpsmm_center.ply",
        "gs_mesh_rasmm_center.ply",
        "gs_mesh_rasmm_corner.ply",
        "gs_mesh_vox_center.ply",
        "gs_mesh_vox_corner.ply",
        "gs_mesh_voxmm_center.ply",
        "gs_mesh_voxmm_corner.ply",
        "gs_volume.nii",
        "gs_volume_3mm.nii",
        "gs_streamlines_rasmm_space.txt",
        "gs_streamlines_voxmm_space.txt",
        "gs_streamlines_vox_space.txt",
        "gs_mesh_rasmm_corner.txt",
        "gs_mesh_rasmm_center.txt",
        "gs_mesh_lpsmm_corner.txt",
        "gs_mesh_lpsmm_center.txt",
        "gs_mesh_voxmm_corner.txt",
        "gs_mesh_voxmm_center.txt",
        "gs_mesh_vox_corner.txt",
        "gs_mesh_vox_center.txt",
        "points_data.json",
        "streamlines_data.json",
    ],
    [
        Path("gs_streamlines.trk"),
        Path("gs_streamlines.tck"),
        Path("gs_streamlines.trx"),
        Path("gs_streamlines.fib"),
        Path("gs_streamlines.vtk"),
        Path("gs_streamlines.dpy"),
        Path("gs_mesh_faces.txt"),
        Path("gs_mesh.gii"),
        Path("gs_mesh_lpsmm_corner.ply"),
        Path("gs_mesh_lpsmm_center.ply"),
        Path("gs_mesh_rasmm_center.ply"),
        Path("gs_mesh_rasmm_corner.ply"),
        Path("gs_mesh_vox_center.ply"),
        Path("gs_mesh_vox_corner.ply"),
        Path("gs_mesh_voxmm_center.ply"),
        Path("gs_mesh_voxmm_corner.ply"),
        Path("gs_volume.nii"),
        Path("gs_volume_3mm.nii"),
        Path("gs_streamlines_rasmm_space.txt"),
        Path("gs_streamlines_voxmm_space.txt"),
        Path("gs_streamlines_vox_space.txt"),
        Path("gs_mesh_rasmm_corner.txt"),
        Path("gs_mesh_rasmm_center.txt"),
        Path("gs_mesh_lpsmm_corner.txt"),
        Path("gs_mesh_lpsmm_center.txt"),
        Path("gs_mesh_voxmm_corner.txt"),
        Path("gs_mesh_voxmm_center.txt"),
        Path("gs_mesh_vox_corner.txt"),
        Path("gs_mesh_vox_center.txt"),
        Path("points_data.json"),
        Path("streamlines_data.json"),
    ],
    md5_list=[
        "3acf565779f4d5107f96b2ef90578d64",
        "151a30cf356c002060d720bf9d577245",
        "a6587f1a3adc4df076910c4d72eb4161",
        "e9818e07bef5bd605dea0877df14a2b0",
        "e9818e07bef5bd605dea0877df14a2b0",
        "248606297e400d1a9b1786845aad8de3",
        "775852c88be8f8c2c69f0b7fdcb8d310",
        "04889f220a57c43dd955987e516b51b2",
        "cc05be6621e7986061844e2956339af3",
        "d2fc1c7f64c472b95a769b620a33e51f",
        "18a37f374fb13021d115bb2db6b2ab19",
        "f2c95797b5e12a3117619e196138e19d",
        "d2d36eef82aef9897de95d9d38e95eaf",
        "0ed5b7aa807f4c20ba681db76150e3cd",
        "6a1d90454284b31c4e0ec3ce5c3d4ce7",
        "79fcf19eb9c8b9a94f0a47ed833ae901",
        "a2d4d8f62d1de0ab9927782c7d51cb27",
        "217b3ae0712a02b2463b8eedfe9a0a68",
        "ca193a5508d3313d542231aaf262960f",
        "3284de59dfd9ca3130e6e01258ed9022",
        "a2a89c387f45adab733652a92f6602d5",
        "30e36aa7103b7900fc4bb92807975b6b",
        "0a33b20061af68bb22bc4c755702fd4a",
        "617dab59e802f5e30eae6f327df025de",
        "b299f01365b81e588375fc824beb8441",
        "3310302ec55808d52b22544d0b83aabb",
        "c653b6927356c489b81b7124fa9fb375",
        "7bd00557ebddbf261684cefee1e53685",
        "c4969777454d557850fd2cf5d1229acc",
        "4bcca0c6195871fc05e93cdfabec22b4",
        "578f29052ac03a6d8a98580eb7c70d97",
    ],
    doc="Downloads the gold standard for streamlines and meshes io testing.",
    data_size="51.KB",
)


fetch_real_data_io = _make_fetcher(
    "fetch_real_data_io",
    dipy_home / "real_data_io",
    "https://zenodo.org/record/14537772/files/",
    [
        "anat.nii.gz",
        "baf_lh.orig",
        "baf_lh.pial",
        "baf_lh.smoothwm",
        "baf_rh.orig",
        "baf_rh.pial",
        "baf_rh.smoothwm",
        "baf_t1.nii.gz",
        "naf_lh.pial",
        "naf_mni_masked.nii.gz",
        "pial.L.surf.gii",
        "pial.L.surf.gii.gz",
        "saf_lh.orig",
        "saf_lh.pial",
        "saf_lh.smoothwm",
        "saf_rh.orig",
        "saf_rh.pial",
        "saf_rh.smoothwm",
        "saf_t1.nii.gz",
        "smoothwm.L.surf.gii",
        "smoothwm.L.surf.gii.gz",
    ],
    [
        Path("anat.nii.gz"),
        Path("baf_lh.orig"),
        Path("baf_lh.pial"),
        Path("baf_lh.smoothwm"),
        Path("baf_rh.orig"),
        Path("baf_rh.pial"),
        Path("baf_rh.smoothwm"),
        Path("baf_t1.nii.gz"),
        Path("naf_lh.pial"),
        Path("naf_mni_masked.nii.gz"),
        Path("pial.L.surf.gii"),
        Path("pial.L.surf.gii.gz"),
        Path("saf_lh.orig"),
        Path("saf_lh.pial"),
        Path("saf_lh.smoothwm"),
        Path("saf_rh.orig"),
        Path("saf_rh.pial"),
        Path("saf_rh.smoothwm"),
        Path("saf_t1.nii.gz"),
        Path("smoothwm.L.surf.gii"),
        Path("smoothwm.L.surf.gii.gz"),
    ],
    md5_list=[
        "deb754c933076edf360be8a1842d651b",
        "162506eaf2ab8f6c8bb7498b6d3dbe75",
        "7ae3f808e5d497759e16e9c992a99912",
        "211a7c015c1050b338006d2a1b79a1c9",
        "6c2c1e34aecc977e4a02eca42a3da6e2",
        "243f193388473858dbd80acd4f5c1be4",
        "96f58e8fc72f51bc0ea360aefeaa9914",
        "30a270c56730cc60ec7539d493a76e98",
        "8e6087f510a0dfb513ad46c14d82a4bf",
        "ea6c119442d23a25033de19b55c607d3",
        "252928164e241871003190ac6d013cd3",
        "f1b7b0785036903c5ebf8d4ed61e431c",
        "486de9dbbb8250903ad930372f9fb0be",
        "f853d34e01abb68bf1ca2cd3ec18d3c2",
        "a5b25fbe6aad62d36fba77c0a2fb21b0",
        "187ee9b18312d3e4b5c8f13e4acf3d9e",
        "15387c2de6ef710d94374d734593a5bb",
        "f63648f5b8fe2a1517d6f9c034f284bb",
        "3734ce8cbd95e6f1587603dd79b631ef",
        "54aa36961ca4a19f7843d7a5a1e721d0",
        "0b6dbdda2416cf2db2bf56603a154845",
    ],
    doc="Downloads the gold standard for streamlines and meshes io testing.",
    data_size="51.KB",
)


fetch_qte_lte_pte = _make_fetcher(
    "fetch_qte_lte_pte",
    dipy_home / "qte_lte_pte",
    "https://zenodo.org/record/4624866/files/",
    ["lte-pte.nii.gz", "lte-pte.bval", "lte-pte.bvec", "mask.nii.gz"],
    [
        Path("lte-pte.nii.gz"),
        Path("lte-pte.bval"),
        Path("lte-pte.bvec"),
        Path("mask.nii.gz"),
    ],
    md5_list=[
        "f378b2cd9f57625512002b9e4c0f1660",
        "5c25d24dd3df8590582ed690507a8769",
        "31abe55dfda7ef5fdf5015d0713be9b0",
        "1b7b83b8a60295f52d80c3855a12b275",
    ],
    doc="Download QTE data with linear and planar tensor encoding.",
    data_size="41.5 MB",
)


fetch_cti_rat1 = _make_fetcher(
    "fetch_cti_rat1",
    dipy_home / "cti_rat1",
    "https://zenodo.org/record/8276773/files/",
    [
        "Rat1_invivo_cti_data.nii",
        "bvals1.bval",
        "bvec1.bvec",
        "bvals2.bval",
        "bvec2.bvec",
        "Rat1_mask.nii",
    ],
    [
        Path("Rat1_invivo_cti_data.nii"),
        Path("bvals1.bval"),
        Path("bvec1.bvec"),
        Path("bvals2.bval"),
        Path("bvec2.bvec"),
        Path("Rat1_mask.nii"),
    ],
    md5_list=[
        "2f855e7826f359d80cfd6f094d3a7008",
        "1deed2a91e20104ca42d7482cc096a9a",
        "40a4f5131b8a64608d16b0c6c5ad0837",
        "1979c7dc074e00f01103cbdf83ed78db",
        "653d9344060803d5576f43c65ce45ccb",
        "34bc3d5acea9442d05ef185717780440",
    ],
    doc="Download Rat Brain DDE data for CTI reconstruction"
    " (Rat #1 data from Henriques et al. MRM 2021).",
    data_size="152.92 MB",
    msg=(
        "More details about the data are available in the paper: "
        "https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.28938"
    ),
)


fetch_fury_surface = _make_fetcher(
    "fetch_fury_surface",
    dipy_home / "fury_surface",
    "https://raw.githubusercontent.com/fury-gl/fury-data/master/surfaces/",
    ["100307_white_lh.vtk"],
    [Path("100307_white_lh.vtk")],
    md5_list=["dbec91e29af15541a5cb36d80977b26b"],
    doc="Surface for testing and examples",
    data_size="11MB",
)

fetch_DiB_70_lte_pte_ste = _make_fetcher(
    "fetch_DiB_70_lte_pte_ste",
    dipy_home / "DiB_70_lte_pte_ste",
    "https://github.com/filip-szczepankiewicz/Szczepankiewicz_DIB_2019/"
    "raw/master/DATA/brain/NII_Boito_SubSamples/",
    [
        "DiB_70_lte_pte_ste/DiB_70_lte_pte_ste.nii.gz",
        "DiB_70_lte_pte_ste/bval_DiB_70_lte_pte_ste.bval",
        "DiB_70_lte_pte_ste/bvec_DiB_70_lte_pte_ste.bvec",
        "DiB_mask.nii.gz",
    ],
    [
        Path("DiB_70_lte_pte_ste.nii.gz"),
        Path("bval_DiB_70_lte_pte_ste.bval"),
        Path("bvec_DiB_70_lte_pte_ste.bvec"),
        Path("DiB_mask.nii.gz"),
    ],
    doc="Download QTE data with linear, planar, "
    "and spherical tensor encoding. If using this data please cite "
    "F Szczepankiewicz, S Hoge, C-F Westin. Linear, planar and "
    "spherical tensor-valued diffusion MRI data by free waveform "
    "encoding in healthy brain, water, oil and liquid crystals. "
    "Data in Brief (2019),"
    "DOI: https://doi.org/10.1016/j.dib.2019.104208",
    md5_list=[
        "11f2e0d53e19061654eb3cdfc8fe9827",
        "15021885b4967437c8cf441c09045c25",
        "1e6b867182da249f81aa9abd50e8b9f7",
        "2ea48d80b6ae1c3da50cb44e615b09e5",
    ],
    data_size="51.1 MB",
)

fetch_DiB_217_lte_pte_ste = _make_fetcher(
    "fetch_DiB_217_lte_pte_ste",
    dipy_home / "DiB_217_lte_pte_ste",
    "https://github.com/filip-szczepankiewicz/Szczepankiewicz_DIB_2019/"
    "raw/master/DATA/brain/NII_Boito_SubSamples/",
    [
        "DiB_217_lte_pte_ste/DiB_217_lte_pte_ste_1.nii.gz",
        "DiB_217_lte_pte_ste/DiB_217_lte_pte_ste_2.nii.gz",
        "DiB_217_lte_pte_ste/bval_DiB_217_lte_pte_ste.bval",
        "DiB_217_lte_pte_ste/bvec_DiB_217_lte_pte_ste.bvec",
        "DiB_mask.nii.gz",
    ],
    [
        Path("DiB_217_lte_pte_ste_1.nii.gz"),
        Path("DiB_217_lte_pte_ste_2.nii.gz"),
        Path("bval_DiB_217_lte_pte_ste.bval"),
        Path("bvec_DiB_217_lte_pte_ste.bvec"),
        Path("DiB_mask.nii.gz"),
    ],
    doc="Download QTE data with linear, planar, "
    "and spherical tensor encoding. If using this data please cite "
    "F Szczepankiewicz, S Hoge, C-F Westin. Linear, planar and "
    "spherical tensor-valued diffusion MRI data by free waveform "
    "encoding in healthy brain, water, oil and liquid crystals. "
    "Data in Brief (2019),"
    "DOI: https://doi.org/10.1016/j.dib.2019.104208",
    md5_list=[
        "424e9cf75b20bc1f7ae1acde26b26da0",
        "8e70d14fb8f08065a7a0c4d3033179c6",
        "1f657215a475676ce333299038df3a39",
        "4220ca92f2906c97ed4c7287eb62c6f0",
        "2ea48d80b6ae1c3da50cb44e615b09e5",
    ],
    data_size="166.3 MB",
)


fetch_ptt_minimal_dataset = _make_fetcher(
    "fetch_ptt_minimal_dataset",
    dipy_home / "ptt_dataset",
    "https://raw.githubusercontent.com/dipy/dipy_datatest/main/",
    ["ptt_fod.nii", "ptt_seed_coords.txt", "ptt_seed_image.nii"],
    [Path("ptt_fod.nii"), Path("ptt_seed_coords.txt"), Path("ptt_seed_image.nii")],
    md5_list=[
        "6e454f8088b64e7b85218c71010d8dbe",
        "8c2d71fb95020e2bb1743623eb11c2a6",
        "9cb88f88d664019ba80c0b372c8bafec",
    ],
    doc="Download FOD and seeds for PTT testing and examples",
    data_size="203KB",
)


fetch_bundle_warp_dataset = _make_fetcher(
    "fetch_bundle_warp_dataset",
    dipy_home / "bundle_warp",
    "https://ndownloader.figshare.com/files/",
    ["40026343", "40026346"],
    [
        Path("m_UF_L.trk"),
        Path("s_UF_L.trk"),
    ],
    md5_list=["4db38ca1e80c16d6e3a97f88f0611187", "c1499005baccfab865ce38368d7a4c7f"],
    doc="Download Bundle Warp dataset",
)


fetch_disco1_dataset = _make_fetcher(
    "fetch_disco1_dataset",
    dipy_home / "disco" / "disco_1",
    "https://data.mendeley.com/public-files/datasets/fgf86jdfg6/files/",
    [
        "89ead418-d87c-4335-97b0-1b6fba0ac411/file_downloaded",
        "ae173fe6-7d91-4a2f-83e7-f1d50ee6e314/file_downloaded",
        "4b5c6b9d-e156-4708-b352-f9dff0d17917/file_downloaded",
        "b9b992de-02df-4daf-bf66-4d10672bc43a/file_downloaded",
        "fccbd86a-0c50-4d6e-8436-cfca5c94a90c/file_downloaded",
        "0200cf1a-5712-49e5-9da0-a0973f61112a/file_downloaded",
        "a80b1a6a-fe67-4172-90d5-f933d2c747fb/file_downloaded",
        "57f46543-98fe-47c0-8b27-5b909ed7a447/file_downloaded",
        "6b74367a-343c-438d-bbb6-be1fc6d76502/file_downloaded",
        "0b5eadba-b87d-4aac-8c2d-6dbf0261a77b/file_downloaded",
        "e9fe23ce-553d-4887-a531-7b96c8829f60/file_downloaded",
        "1efa9581-3c43-41d5-ab33-e398a320109b/file_downloaded",
        "baa599ba-9cf5-45af-9245-a8544da058e7/file_downloaded",
        "d41af797-2fd5-4a23-bdb8-a0dfa57d8d4f/file_downloaded",
        "bcdf262a-473b-4f72-a2be-7799afb4c41d/file_downloaded",
        "a5e0dc49-337f-4729-a97f-0b63b93d4c32/file_downloaded",
        "9eb300fe-5d5c-4ec7-9479-086f8f0f2018/file_downloaded",
        "302a137a-ef05-4bb2-837f-140eb760a4e6/file_downloaded",
        "930cb73a-0c94-4f72-bff6-cb1d829dae7a/file_downloaded",
        "e0b3e107-a0da-42ae-a3e4-396ed9efeae7/file_downloaded",
        "428d90fd-be6d-45bd-a3b6-5ba35a44639d/file_downloaded",
        "a8978060-9fd6-4764-b7d7-7e9891ec5c8a/file_downloaded",
        "a1ffd9bd-a79d-47cf-9f3c-790c8583376b/file_downloaded",
        "9c17ca67-1fc3-4984-a925-0cf354873979/file_downloaded",
        "e0eb1c1b-6447-4493-a9ee-993c99761383/file_downloaded",
        "fb6ed1e8-7b28-454a-907f-fd927e13ad4b/file_downloaded",
        "26899460-2dee-445e-b140-a54ec8a50541/file_downloaded",
        "8cf97970-48f5-4f4c-a85e-0e7a3b69469a/file_downloaded",
        "9eaf14be-a676-489e-a3bf-1fa9f81d6536/file_downloaded",
        "d0aaa792-2a02-4253-8106-94693938a41a/file_downloaded",
        "c5f668d2-7a0d-4aea-a0ff-0689d526a5f1/file_downloaded",
        "6785767f-9b2b-42ec-a4e5-2db4f90ddfe1/file_downloaded",
        "2c565d05-2480-4872-a580-240c58a7b314/file_downloaded",
        "92c13786-047d-4377-b779-93a8c6e49d98/file_downloaded",
        "4a3a971f-76d1-41b5-a8f9-e8d0f6838413/file_downloaded",
        "c990f824-bed1-4419-9b08-daf3aad018fb/file_downloaded",
        "fd6a99b0-f024-44a7-be8d-ff6719b6dbe6/file_downloaded",
        "2a1481f6-c6b7-45fd-9d61-56d832b48a8a/file_downloaded",
        "66972857-5b5f-4ed5-a9fe-34b4ab64a84f/file_downloaded",
        "bb41e577-99d6-45d2-aa4c-bbeee35dfca6/file_downloaded",
        "d39efc39-b90a-494a-a150-9a19da2d2cbf/file_downloaded",
        "7177f540-4735-43de-acf5-317f911b0094/file_downloaded",
        "3091f471-2506-447e-92e5-01f6928f806f/file_downloaded",
    ],
    [
        Path("DiSCo_gradients.bvals"),
        Path("DiSCo_gradients_dipy.bvecs"),
        Path("DiSCo_gradients_fsl.bvecs"),
        Path("DiSCo_gradients_mrtrix.b"),
        Path("DiSCo_gradients.scheme"),
        Path("lowRes_DiSCo1_DWI_RicianNoise-snr40.nii.gz"),
        Path("lowRes_DiSCo1_ROIs.nii.gz"),
        Path("lowRes_DiSCo1_mask.nii.gz"),
        Path("lowRes_DiSCo1_DWI_RicianNoise-snr50.nii.gz"),
        Path("lowRes_DiSCo1_ROIs-mask.nii.gz"),
        Path("lowRes_DiSCo1_DWI_INTRA.nii.gz"),
        Path("lowRes_DiSCo1_Strand_Bundle_Count.nii.gz"),
        Path("lowRes_DiSCo1_Strand_Count.nii.gz"),
        Path("lowRes_DiSCo1_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("lowRes_DiSCo1_DWI_RicianNoise-snr30.nii.gz"),
        Path("lowRes_DiSCo1_DWI_RicianNoise-snr20.nii.gz"),
        Path("lowRes_DiSCo1_DWI.nii.gz"),
        Path("lowRes_DiSCo1_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("lowRes_DiSCo1_Strand_Average_Diameter.nii.gz"),
        Path("lowRes_DiSCo1_DWI_RicianNoise-snr10.nii.gz"),
        Path("highRes_DiSCo1_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("highRes_DiSCo1_DWI_RicianNoise-snr50.nii.gz"),
        Path("highRes_DiSCo1_DWI.nii.gz"),
        Path("highRes_DiSCo1_ROIs.nii.gz"),
        Path("highRes_DiSCo1_DWI_RicianNoise-snr40.nii.gz"),
        Path("highRes_DiSCo1_mask.nii.gz"),
        Path("highRes_DiSCo1_Strand_Bundle_Count.nii.gz"),
        Path("highRes_DiSCo1_DWI_RicianNoise-snr20.nii.gz"),
        Path("highRes_DiSCo1_DWI_RicianNoise-snr30.nii.gz"),
        Path("highRes_DiSCo1_Strand_Average_Diameter.nii.gz"),
        Path("highRes_DiSCo1_Strand_Streamline_Count.nii.gz"),
        Path("highRes_DiSCo1_DWI_INTRA.nii.gz"),
        Path("highRes_DiSCo1_DWI_RicianNoise-snr10.nii.gz"),
        Path("highRes_DiSCo1_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("highRes_DiSCo1_ROIs-mask.nii.gz"),
        Path("DiSCo1_Connectivity_Matrix_Strands_Count.txt"),
        Path("DiSCo1_Connectivity_Matrix_Cross-Sectional_Area.txt"),
        Path("DiSCo1_Strands_ROIs_Pairs.txt"),
        Path("DiSCo1_Strands_Diameters.txt"),
        Path("DiSCo1_Strands_Trajectories.tck"),
        Path("DiSCo1_Strands_Trajectories.trk"),
        Path("lowRes_DiSCo1_Strand_FOD_SF-repulsion724.nii.gz"),
        Path("highRes_DiSCo1_Strand_FOD_SF-repulsion724.nii.gz"),
    ],
    md5_list=[
        "c03cfec8ee605a54866ef09c3c8ba31d",
        "b8443aee0a2d2b60ee658a2342cccf0f",
        "4ac749bb584e6963851ee170e137e3ec",
        "207d57a6c16cdf230b45d4df5b4e1dee",
        "2346de6ad563a10e40b8ebec3ac4e0ff",
        "317624e212a3d4ede514254e7e901eb0",
        "3b852b824ea71edf1ef16c8c46ddf352",
        "49f547cbfb1546dad3c1b2e7bf036802",
        "0f8a78f5751e8a9576d4b85748bc74e7",
        "0e33ce7e6a740b32b34d17924b14cf83",
        "612bee34da8176df4d9d484adddb00f2",
        "f539e77e345b4bae324df224d6f1edca",
        "34f66df23c00afe8b7682550958f18f6",
        "14dccb402da572c0d79d39eae0b722bb",
        "ff04e3aa75b484942eeaa784f08ff8b4",
        "b784c8289f223a8c455d6d6273051f2f",
        "438980c55c06d16042d9c90e8478a3d6",
        "8f3c9a786a067d184951cbc36150965b",
        "57d40bba3dbf09bee4ce1bc57e06e505",
        "b1154c7c10db53439a86301dd2671dad",
        "32eb79232d3133fb78920ceba7f040b3",
        "5d7bac8737a4543eee60f7aa26073df9",
        "370bdf6571aa061daaa654a107eae6fd",
        "50fd6e201536b4a4815dd102d9c80974",
        "8269aed23fc643bb98c36945462e866a",
        "86becb33b54a3c4291f0cd77ec87bb3e",
        "d240cccd9d84e69bf146a5d06bb898bb",
        "e75a1838ff8e5860bdbde1162e5aa80f",
        "f7d9507884960f86918f6328962d98d2",
        "be4f8221ccdd5a139f16ac18353d12c6",
        "d8d33dbdc820289f5575b5c064c6dfe9",
        "53740e3d2851d5f301d93730268928f2",
        "ed98e0f26abc85af5735fe228cb86b4c",
        "50a9385f567138c23df4ddf333c785c0",
        "2d845131db87b6a2230a325e076bdd7f",
        "c53f6e42cfd796a561b1af434a61c91d",
        "f97730469c53deaa5b827effebef3e78",
        "d34fd49147cd061b9417328118567d1c",
        "f0d28f1d7eec1fad866607ee59686476",
        "e475641a08ebafeecb79a21e618d7081",
        "8c2a338606c0cb7de6e34b8317f59cd6",
        "3f91d1d9bcd99186091257cd5c106947",
        "ca748b144fc3cf311d05067f19b91b91",
    ],
    optional_fnames=[
        "DiSCo_gradients_fsl.bvecs",
        "DiSCo_gradients_mrtrix.b",
        "DiSCo_gradients.scheme",
        "highRes_DiSCo1_DWI.nii.gz",
        "lowRes_DiSCo1_DWI_RicianNoise-snr40.nii.gz",
        "lowRes_DiSCo1_ROIs.nii.gz",
        "lowRes_DiSCo1_mask.nii.gz",
        "lowRes_DiSCo1_DWI_RicianNoise-snr50.nii.gz",
        "lowRes_DiSCo1_ROIs-mask.nii.gz",
        "lowRes_DiSCo1_DWI_INTRA.nii.gz",
        "lowRes_DiSCo1_Strand_Bundle_Count.nii.gz",
        "lowRes_DiSCo1_Strand_Count.nii.gz",
        "lowRes_DiSCo1_Strand_Intra_Volume_Fraction.nii.gz",
        "lowRes_DiSCo1_DWI_RicianNoise-snr30.nii.gz",
        "lowRes_DiSCo1_DWI_RicianNoise-snr20.nii.gz",
        "lowRes_DiSCo1_DWI.nii.gz",
        "lowRes_DiSCo1_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "lowRes_DiSCo1_Strand_Average_Diameter.nii.gz",
        "lowRes_DiSCo1_DWI_RicianNoise-snr10.nii.gz",
        "highRes_DiSCo1_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "highRes_DiSCo1_DWI_RicianNoise-snr50.nii.gz",
        "highRes_DiSCo1_DWI_RicianNoise-snr40.nii.gz",
        "highRes_DiSCo1_Strand_Bundle_Count.nii.gz",
        "highRes_DiSCo1_DWI_RicianNoise-snr20.nii.gz",
        "highRes_DiSCo1_DWI_RicianNoise-snr30.nii.gz",
        "highRes_DiSCo1_Strand_Average_Diameter.nii.gz",
        "highRes_DiSCo1_Strand_Streamline_Count.nii.gz",
        "highRes_DiSCo1_DWI_INTRA.nii.gz",
        "highRes_DiSCo1_Strand_Intra_Volume_Fraction.nii.gz",
        "DiSCo1_Connectivity_Matrix_Strands_Count.txt",
        "DiSCo1_Strands_ROIs_Pairs.txt",
        "DiSCo1_Strands_Diameters.txt",
        "DiSCo1_Strands_Trajectories.trk",
        "lowRes_DiSCo1_Strand_FOD_SF-repulsion724.nii.gz",
        "highRes_DiSCo1_Strand_FOD_SF-repulsion724.nii.gz",
    ],
    doc=(
        "Download DISCO 1 dataset: The Diffusion-Simulated Connectivity "
        "Dataset. DOI: 10.17632/fgf86jdfg6.4"
    ),
    data_size="1.14 GB",
    use_headers=True,
)


fetch_disco2_dataset = _make_fetcher(
    "fetch_disco2_dataset",
    dipy_home / "disco" / "disco_2",
    "https://data.mendeley.com/public-files/datasets/fgf86jdfg6/files/",
    [
        "89ead418-d87c-4335-97b0-1b6fba0ac411/file_downloaded",
        "ae173fe6-7d91-4a2f-83e7-f1d50ee6e314/file_downloaded",
        "4b5c6b9d-e156-4708-b352-f9dff0d17917/file_downloaded",
        "b9b992de-02df-4daf-bf66-4d10672bc43a/file_downloaded",
        "fccbd86a-0c50-4d6e-8436-cfca5c94a90c/file_downloaded",
        "401dcad3-f94e-48da-97eb-b295fb8add15/file_downloaded",
        "0976c670-66a6-4097-9741-602c33a6b6fb/file_downloaded",
        "a9b87388-d90f-4c57-8fae-eed0ff475263/file_downloaded",
        "b594896e-1876-45b6-8b63-29291081b581/file_downloaded",
        "5cf0ef88-915f-4bf2-80b5-8ba67299d182/file_downloaded",
        "2a591799-64d1-46ec-bbd0-036fd7a5a599/file_downloaded",
        "ca1d2e52-e324-4854-8316-47d455c41154/file_downloaded",
        "b9d29734-b18c-4675-a5b5-b57d01eb3c06/file_downloaded",
        "57880f39-f7fe-4c48-b6d6-3d72b72c75b1/file_downloaded",
        "06ea0042-f506-4b33-94c9-364a3c192d02/file_downloaded",
        "bb16b905-bd5e-4d7d-8b2e-2de475733c86/file_downloaded",
        "0190ffe0-0ffd-4115-8136-10251ee6301c/file_downloaded",
        "f24b5f11-ddb7-4355-b018-1ab637717d0a/file_downloaded",
        "a4e8b001-2807-424f-aa5b-be9d64a3594a/file_downloaded",
        "09283d32-58ac-40d2-96a8-344c8353a0d3/file_downloaded",
        "4c54d650-3f27-4726-88d3-fbfaf1c8b5bf/file_downloaded",
        "02cd9392-2beb-4942-aaa8-7295397f78eb/file_downloaded",
        "74d8500c-4766-4f04-b7b3-68385ff4fc72/file_downloaded",
        "ddc27d31-8d1e-4bea-9386-f05b79e25528/file_downloaded",
        "d99ecf9a-2bcb-497e-88e4-b16cd5d65e73/file_downloaded",
        "f5e3348b-6444-4ab9-8c3c-a5151f7fa66c/file_downloaded",
        "919da23a-9a9d-4d90-a89c-0344c3a71804/file_downloaded",
        "4e8f0df1-cbba-4794-94cd-7c1b5ca543f5/file_downloaded",
        "82fc36c8-601a-47ec-9383-e5cab5a83b52/file_downloaded",
        "937920d3-2ef1-4b4d-b4b2-47d3318a148a/file_downloaded",
        "eab86033-1c50-4be6-9323-8cf0b8a613c3/file_downloaded",
        "8a5e4bb6-fb4e-4fdb-9675-eaecc643623e/file_downloaded",
        "9ac81fa5-5656-4409-8bc9-cada3f1ab371/file_downloaded",
        "0a2e2215-9580-4b64-a472-752c5ee85ecb/file_downloaded",
        "b4166991-25df-41b5-afbd-ae8a66422818/file_downloaded",
        "777efaea-0ac1-4578-ae15-c53aa8e6c969/file_downloaded",
        "52728a19-c3ba-4768-81cb-dedb5fe9a30e/file_downloaded",
        "b30577b6-21ae-42f1-b649-fe88bd010e1a/file_downloaded",
        "c5c649f1-0a9a-4626-9938-6eae8d36cbfb/file_downloaded",
        "5a054c5b-84e9-4a13-85aa-828ea5237a75/file_downloaded",
        "c9ec6178-bcb3-4ee3-bbfc-ff45857ba3b0/file_downloaded",
        "a8586a45-30bc-45ae-a340-f67f4801571a/file_downloaded",
        "62d03833-fb60-4482-8653-5de5e6b0d7e4/file_downloaded",
    ],
    [
        Path("DiSCo_gradients.bvals"),
        Path("DiSCo_gradients_dipy.bvecs"),
        Path("DiSCo_gradients_fsl.bvecs"),
        Path("DiSCo_gradients_mrtrix.b"),
        Path("DiSCo_gradients.scheme"),
        Path("lowRes_DiSCo2_DWI_RicianNoise-snr50.nii.gz"),
        Path("lowRes_DiSCo2_Strand_Average_Diameter.nii.gz"),
        Path("lowRes_DiSCo2_DWI_RicianNoise-snr40.nii.gz"),
        Path("lowRes_DiSCo2_DWI.nii.gz"),
        Path("lowRes_DiSCo2_ROIs.nii.gz"),
        Path("lowRes_DiSCo2_mask.nii.gz"),
        Path("lowRes_DiSCo2_DWI_INTRA.nii.gz"),
        Path("lowRes_DiSCo2_ROIs-mask.nii.gz"),
        Path("lowRes_DiSCo2_Strand_Count.nii.gz"),
        Path("lowRes_DiSCo2_DWI_RicianNoise-snr20.nii.gz"),
        Path("lowRes_DiSCo2_DWI_RicianNoise-snr30.nii.gz"),
        Path("lowRes_DiSCo2_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("lowRes_DiSCo2_DWI_RicianNoise-snr10.nii.gz"),
        Path("lowRes_DiSCo2_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("lowRes_DiSCo2_Strand_Bundle_Count.nii.gz"),
        Path("highRes_DiSCo2_DWI_RicianNoise-snr40.nii.gz"),
        Path("highRes_DiSCo2_DWI_RicianNoise-snr50.nii.gz"),
        Path("highRes_DiSCo2_ROIs-mask.nii.gz"),
        Path("highRes_DiSCo2_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("highRes_DiSCo2_Strand_Count.nii.gz"),
        Path("highRes_DiSCo2_ROIs.nii.gz"),
        Path("highRes_DiSCo2_mask.nii.gz"),
        Path("highRes_DiSCo2_Strand_Average_Diameter.nii.gz"),
        Path("highRes_DiSCo2_DWI_RicianNoise-snr30.nii.gz"),
        Path("highRes_DiSCo2_DWI_INTRA.nii.gz"),
        Path("highRes_DiSCo2_DWI_RicianNoise-snr20.nii.gz"),
        Path("highRes_DiSCo2_DWI.nii.gz"),
        Path("highRes_DiSCo2_Strand_Bundle_Count.nii.gz"),
        Path("highRes_DiSCo2_DWI_RicianNoise-snr10.nii.gz"),
        Path("highRes_DiSCo2_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("DiSCo2_Strands_Diameters.txt"),
        Path("DiSCo2_Connectivity_Matrix_Strands_Count.txt"),
        Path("DiSCo2_Strands_Trajectories.trk"),
        Path("DiSCo2_Strands_ROIs_Pairs.txt"),
        Path("DiSCo2_Strands_Trajectories.tck"),
        Path("DiSCo2_Connectivity_Matrix_Cross-Sectional_Area.txt"),
        Path("lowRes_DiSCo2_Strand_FOD_SF-repulsion724.nii.gz"),
        Path("highRes_DiSCo2_Strand_FOD_SF-repulsion724.nii.gz"),
    ],
    md5_list=[
        "c03cfec8ee605a54866ef09c3c8ba31d",
        "b8443aee0a2d2b60ee658a2342cccf0f",
        "4ac749bb584e6963851ee170e137e3ec",
        "207d57a6c16cdf230b45d4df5b4e1dee",
        "2346de6ad563a10e40b8ebec3ac4e0ff",
        "058eb08c26c0680a6ff2ab4f37fb9e99",
        "cda1146f49e0d1673973779c57ec1bea",
        "45d462f2822a9d29e7e76dff8b993c9f",
        "2c27d0d824576f9b051bb44bc21353ec",
        "7ae1b3bbb3ab75cdd7521ebee3a67042",
        "cb44ca6e7bfefa6480ee8b4e57ace304",
        "6fb5895cb517193404a5c43ecad06a89",
        "9d37e1457641e9e3ee1baed29c45eb18",
        "5d9731614b454b3dcc4d2e8cf2fc705d",
        "40a958caeca8a5dcc5dc8d09026af45a",
        "64a54dae00024ebc0e1b851ff0e9e035",
        "fa980f03202e4c1478a119b772bf22b3",
        "74eff51cdaf0aace40bc6a4c1d7c502c",
        "b92d2c4512af118f4fa318878275f1bc",
        "65aec771256a72d9c2631f70b88bfded",
        "77a1f4111eefc01b26d7ec8b6473894d",
        "cde18c2581ced8755958a153332c375a",
        "88b12d4c24bd833430b3125340c96801",
        "b00a550ffaa81527e2678b1f1e3f98cd",
        "c01bb0a1d2bdb95565b92eb022ff2124",
        "31f664676e94280c5ebdf04b544d200f",
        "41a3155f6fb44da50c515bb867006ab1",
        "9494f6a6f5c4e44b88051f0284757517",
        "5d9f8bd4a540891082f2dda976f70478",
        "8e2e5900008ae6923fe56447d7b493c7",
        "e961d27613acc250b6407d29d5020154",
        "ef330fa395d4e48d0286652927116275",
        "00c620b144253ef114fee1fe8e95a87f",
        "7e4cf83496996aefd9f27c6077c71d74",
        "e6be6c73425337e331fda4e4bdcbe749",
        "0b6c1770d48f39f704986ba69970541e",
        "69da5bb232b41dbeeea9d409ca94955f",
        "0b43ffcc46217da86a472a7b1e02ac06",
        "4e774e280cc57b1336e4fa9e479ee4ee",
        "cc5442ea2ff2ddfcd1330016e2a68399",
        "7f276c0276561df13c86008776faf6b2",
        "acb9d0c6e69f4d5d4ef3d17c0f920217",
        "2f3c241ce2944f8f7e6f6632d92ab6c7",
    ],
    optional_fnames=[
        "DiSCo_gradients_fsl.bvecs",
        "DiSCo_gradients_mrtrix.b",
        "DiSCo_gradients.scheme",
        "lowRes_DiSCo2_DWI_RicianNoise-snr50.nii.gz",
        "lowRes_DiSCo2_Strand_Average_Diameter.nii.gz",
        "lowRes_DiSCo2_DWI_RicianNoise-snr40.nii.gz",
        "lowRes_DiSCo2_DWI.nii.gz",
        "lowRes_DiSCo2_ROIs.nii.gz",
        "lowRes_DiSCo2_mask.nii.gz",
        "lowRes_DiSCo2_DWI_INTRA.nii.gz",
        "lowRes_DiSCo2_ROIs-mask.nii.gz",
        "lowRes_DiSCo2_Strand_Count.nii.gz",
        "lowRes_DiSCo2_DWI_RicianNoise-snr20.nii.gz",
        "lowRes_DiSCo2_DWI_RicianNoise-snr30.nii.gz",
        "lowRes_DiSCo2_Strand_Intra_Volume_Fraction.nii.gz",
        "lowRes_DiSCo2_DWI_RicianNoise-snr10.nii.gz",
        "lowRes_DiSCo2_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "lowRes_DiSCo2_Strand_Bundle_Count.nii.gz",
        "highRes_DiSCo2_DWI_RicianNoise-snr40.nii.gz",
        "highRes_DiSCo2_DWI_RicianNoise-snr50.nii.gz",
        "highRes_DiSCo2_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "highRes_DiSCo2_Strand_Count.nii.gz",
        "highRes_DiSCo2_Strand_Average_Diameter.nii.gz",
        "highRes_DiSCo2_DWI_RicianNoise-snr30.nii.gz",
        "highRes_DiSCo2_DWI_INTRA.nii.gz",
        "highRes_DiSCo2_DWI_RicianNoise-snr20.nii.gz",
        "highRes_DiSCo2_Strand_Bundle_Count.nii.gz",
        "highRes_DiSCo2_Strand_Intra_Volume_Fraction.nii.gz",
        "highRes_DiSCo2_DWI.nii.gz",
        "DiSCo2_Strands_Diameters.txt",
        "DiSCo2_Connectivity_Matrix_Strands_Count.txt",
        "DiSCo2_Strands_ROIs_Pairs.txt",
        "DiSCo2_Strands_Trajectories.trk",
        "lowRes_DiSCo2_Strand_FOD_SF-repulsion724.nii.gz",
        "highRes_DiSCo2_Strand_FOD_SF-repulsion724.nii.gz",
    ],
    doc=(
        "Download DISCO 2 dataset: The Diffusion-Simulated Connectivity "
        "Dataset. DOI: 10.17632/fgf86jdfg6.4"
    ),
    data_size="1.14 GB",
    use_headers=True,
)


fetch_disco3_dataset = _make_fetcher(
    "fetch_disco3_dataset",
    dipy_home / "disco" / "disco_3",
    "https://data.mendeley.com/public-files/datasets/fgf86jdfg6/files/",
    [
        "89ead418-d87c-4335-97b0-1b6fba0ac411/file_downloaded",
        "ae173fe6-7d91-4a2f-83e7-f1d50ee6e314/file_downloaded",
        "4b5c6b9d-e156-4708-b352-f9dff0d17917/file_downloaded",
        "b9b992de-02df-4daf-bf66-4d10672bc43a/file_downloaded",
        "fccbd86a-0c50-4d6e-8436-cfca5c94a90c/file_downloaded",
        "d9ee3fe3-ff91-4075-8f92-58a3f7b86208/file_downloaded",
        "bc13c904-3db8-4569-b95b-a8b1119f3876/file_downloaded",
        "55b5c9aa-2a89-4503-9f4f-02f27d7a49ce/file_downloaded",
        "acf7d973-3ab5-4c68-8db5-b62a80ef15d8/file_downloaded",
        "4cc7f778-8358-401f-98b2-6df4ef19a12f/file_downloaded",
        "efc77283-30ec-48a2-b17b-1e0194c00d28/file_downloaded",
        "7ee2ca47-5081-4564-913f-620de116b046/file_downloaded",
        "0e3974db-78af-4ec6-8dc1-39c9c2e75815/file_downloaded",
        "72b5e3c0-2ad3-4aa5-95a0-b0d8b6bb6a5f/file_downloaded",
        "70b98f22-ebde-4f94-a618-3bd0d24678c0/file_downloaded",
        "00053abc-791b-4278-832a-c323d20be046/file_downloaded",
        "57ad23b7-5958-4f64-a0be-4fc993594919/file_downloaded",
        "7f0d14db-4300-4a46-82e3-5e5d5a0d9da5/file_downloaded",
        "b5a7c170-7cb2-4ced-915b-de0795fe4f62/file_downloaded",
        "a6094f8d-5903-4874-9854-4f74f16fe47c/file_downloaded",
        "598b7f24-fb49-47d2-a574-6e5660efb201/file_downloaded",
        "92e4821e-40dc-4372-8958-da01096014ed/file_downloaded",
        "f53ca39d-6aac-4c4e-8daa-71f154149c7e/file_downloaded",
        "6fe07431-a39d-4773-a5e0-ef4f3d269a87/file_downloaded",
        "fc9c80cc-1ff4-42e4-8f95-132bd7675d4d/file_downloaded",
        "e1ec636a-0dcc-4361-b514-c142f3745687/file_downloaded",
        "4128fe79-3838-4515-b4a2-0c8191585c75/file_downloaded",
        "44e2b9bb-4752-4a22-aab6-ea48d1efe682/file_downloaded",
        "36352dba-8f10-400d-8c53-ea4819a21c0b/file_downloaded",
        "5b4bf3d9-2e8f-4dcc-8e55-90e6ec755b87/file_downloaded",
        "d02fa507-2dc3-422d-9603-8c3bd3b0c7ae/file_downloaded",
        "3dfabc9c-ee9d-4a6f-b8a0-f4e4e910d2ed/file_downloaded",
        "787b83fd-43c6-4600-a8d0-6dbf7526495d/file_downloaded",
        "3b5bc5b1-324f-43d6-9f1c-a366ae7442fd/file_downloaded",
        "d5466a31-1f44-46c0-825b-b05b28e9225f/file_downloaded",
        "091b6802-c6b5-4b12-8efd-992eb9aa91bb/file_downloaded",
        "98476865-31eb-4b28-a0f2-a051525c20ca/file_downloaded",
        "df9040d4-fd34-4e35-9b91-07fcdd6c21ac/file_downloaded",
        "490060c3-8881-4d87-87b9-84bd2e6a8be5/file_downloaded",
        "43d97690-ff1c-4849-aa61-5ed40c03c251/file_downloaded",
        "2f0996ba-5518-4e07-b895-3cb33fe2e7a8/file_downloaded",
        "91a90cf1-f4cf-48af-b01a-459d0e98ecd6/file_downloaded",
        "a9a9c17d-bcd2-4dcf-ac26-d3b7a0fb1d66/file_downloaded",
    ],
    [
        Path("DiSCo_gradients.bvals"),
        Path("DiSCo_gradients_dipy.bvecs"),
        Path("DiSCo_gradients_fsl.bvecs"),
        Path("DiSCo_gradients_mrtrix.b"),
        Path("DiSCo_gradients.scheme"),
        Path("lowRes_DiSCo3_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("lowRes_DiSCo3_DWI_RicianNoise-snr10.nii.gz"),
        Path("lowRes_DiSCo3_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("lowRes_DiSCo3_DWI_RicianNoise-snr30.nii.gz"),
        Path("lowRes_DiSCo3_DWI_RicianNoise-snr20.nii.gz"),
        Path("lowRes_DiSCo3_Strand_Average_Diameter.nii.gz"),
        Path("lowRes_DiSCo3_DWI_INTRA.nii.gz"),
        Path("lowRes_DiSCo3_Strand_Count.nii.gz"),
        Path("lowRes_DiSCo3_DWI.nii.gz"),
        Path("lowRes_DiSCo3_Strand_Bundle_Count.nii.gz"),
        Path("lowRes_DiSCo3_ROIs-mask.nii.gz"),
        Path("lowRes_DiSCo3_DWI_RicianNoise-snr40.nii.gz"),
        Path("lowRes_DiSCo3_mask.nii.gz"),
        Path("lowRes_DiSCo3_DWI_RicianNoise-snr50.nii.gz"),
        Path("lowRes_DiSCo3_ROIs.nii.gz"),
        Path("highRes_DiSCo3_DWI_RicianNoise-snr10.nii.gz"),
        Path("highRes_DiSCo3_Strand_Average_Diameter.nii.gz"),
        Path("highRes_DiSCo3_Strand_Count.nii.gz"),
        Path("highRes_DiSCo3_DWI_RicianNoise-snr20.nii.gz"),
        Path("highRes_DiSCo3_DWI.nii.gz"),
        Path("highRes_DiSCo3_DWI_RicianNoise-snr30.nii.gz"),
        Path("highRes_DiSCo3_ROIs-mask.nii.gz"),
        Path("highRes_DiSCo3_Strand_Intra_Volume_Fraction.nii.gz"),
        Path("highRes_DiSCo3_Strand_Bundle_Count.nii.gz"),
        Path("highRes_DiSCo3_DWI_INTRA.nii.gz"),
        Path("highRes_DiSCo3_DWI_RicianNoise-snr50.nii.gz"),
        Path("highRes_DiSCo3_Strand_FOD_SH-mrtrix3basis.nii.gz"),
        Path("highRes_DiSCo3_mask.nii.gz"),
        Path("highRes_DiSCo3_ROIs.nii.gz"),
        Path("highRes_DiSCo3_DWI_RicianNoise-snr40.nii.gz"),
        Path("DiSCo3_Connectivity_Matrix_Cross-Sectional_Area.txt"),
        Path("DiSCo3_Strands_Trajectories.tck"),
        Path("DiSCo3_Strands_Trajectories.trk"),
        Path("DiSCo3_Strands_ROIs_Pairs.txt"),
        Path("DiSCo3_Connectivity_Matrix_Strands_Count.txt"),
        Path("DiSCo3_Strands_Diameters.txt"),
        Path("lowRes_DiSCo3_Strand_FOD_SF-repulsion724.nii.gz"),
        Path("highRes_DiSCo3_Strand_FOD_SF-repulsion724.nii.gz"),
    ],
    md5_list=[
        "c03cfec8ee605a54866ef09c3c8ba31d",
        "b8443aee0a2d2b60ee658a2342cccf0f",
        "4ac749bb584e6963851ee170e137e3ec",
        "207d57a6c16cdf230b45d4df5b4e1dee",
        "2346de6ad563a10e40b8ebec3ac4e0ff",
        "3df8ac9263e55fe1bc016d38274488c4",
        "e198905474235f25efed9f91e9aebff7",
        "b4171aa21e3b2af97dc553b36654d77f",
        "15af6a0ad653060ecd2ff00ca2f714e4",
        "4c38fc05d1e8e2329e723d4ccef8c246",
        "208eb9d1244065424b7b43cb02bdc214",
        "b7b6d6ca7d3d73aebba8fe5641a587a3",
        "0c2ca43e78d5049a23a72a0af8ee7cc4",
        "b291700d60561e9ce554a42daf6b19a0",
        "0ddd1b0cad0c4204a555afca09eb8c71",
        "7d6255ab7a8fde4a43f3d0de6732a422",
        "6a65f9bcd9ad17b5eb1cbcab5d1b917f",
        "fdfc4446cedaaa83841974129052156d",
        "b22f26873156d1a69b56f5e630f27292",
        "8c0eb07d245c4890083339faa1288e9d",
        "aa86d752bec702172a54c1e8efe51d78",
        "df0dde6428f5c5146b5ce8f353865bca",
        "0f0b68b956415bbe06766e497ee77388",
        "44adc18b39d03b8d83f48cc572aaab78",
        "0460e6420739ae31b7076f5e1be5a1f1",
        "80c07379496d0f2aab66d8041a9c53b1",
        "0e3763e51612b56fa8dc933efc8d1971",
        "676f88a792d9034015a9613001c9bf02",
        "6f399bee3158613c74c1330cee5d9b0d",
        "534e64906cc2bf58ff4cf98ecd301dd5",
        "7d0f7513c85d766c45581f9fa8ab34a5",
        "c47bf8b86fb1290c526cb2041402b1d0",
        "2bb5a0b24139f5448cdd51167ce33906",
        "bf6c5a26cb1061be91bec7fa73153cec",
        "e8911b580e7fc7e2d94d238f2c81c43b",
        "647714842c8dea4d192bdd7c2b41fd3b",
        "bba1e4283ed853eb484497db4b6da460",
        "d761384f8fed31c53197ce4916f32296",
        "3b119c1b8487da71412f3275616003dc",
        "47c300fcb48b882c124d69086b224956",
        "9e47185ae517f6f35daa1aa16c51ba45",
        "508d7de5616bcd28aff2cc3f1df71034",
        "e1baa76da9f41c7ad5a2d5dc306edd63",
    ],
    optional_fnames=[
        "DiSCo_gradients_fsl.bvecs",
        "DiSCo_gradients_mrtrix.b",
        "DiSCo_gradients.scheme",
        "lowRes_DiSCo3_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "lowRes_DiSCo3_DWI_RicianNoise-snr10.nii.gz",
        "lowRes_DiSCo3_Strand_Intra_Volume_Fraction.nii.gz",
        "lowRes_DiSCo3_DWI_RicianNoise-snr30.nii.gz",
        "lowRes_DiSCo3_DWI_RicianNoise-snr20.nii.gz",
        "lowRes_DiSCo3_Strand_Average_Diameter.nii.gz",
        "lowRes_DiSCo3_DWI_INTRA.nii.gz",
        "lowRes_DiSCo3_Strand_Count.nii.gz",
        "lowRes_DiSCo3_DWI.nii.gz",
        "lowRes_DiSCo3_Strand_Bundle_Count.nii.gz",
        "lowRes_DiSCo3_ROIs-mask.nii.gz",
        "lowRes_DiSCo3_DWI_RicianNoise-snr40.nii.gz",
        "lowRes_DiSCo3_mask.nii.gz",
        "lowRes_DiSCo3_DWI_RicianNoise-snr50.nii.gz",
        "lowRes_DiSCo3_ROIs.nii.gz",
        "highRes_DiSCo3_Strand_Average_Diameter.nii.gz",
        "highRes_DiSCo3_Strand_Count.nii.gz",
        "highRes_DiSCo3_DWI_RicianNoise-snr20.nii.gz",
        "highRes_DiSCo3_DWI_RicianNoise-snr30.nii.gz",
        "highRes_DiSCo3_Strand_Intra_Volume_Fraction.nii.gz",
        "highRes_DiSCo3_Strand_Bundle_Count.nii.gz",
        "highRes_DiSCo3_DWI_INTRA.nii.gz",
        "highRes_DiSCo3_DWI_RicianNoise-snr50.nii.gz",
        "highRes_DiSCo3_Strand_FOD_SH-mrtrix3basis.nii.gz",
        "highRes_DiSCo3_DWI_RicianNoise-snr40.nii.gz",
        "highRes_DiSCo3_DWI.nii.gz",
        "DiSCo3_Strands_ROIs_Pairs.txt",
        "DiSCo3_Connectivity_Matrix_Strands_Count.txt",
        "DiSCo3_Strands_Diameters.txt",
        "DiSCo3_Strands_Trajectories.trk",
        "lowRes_DiSCo3_Strand_FOD_SF-repulsion724.nii.gz",
        "highRes_DiSCo3_Strand_FOD_SF-repulsion724.nii.gz",
    ],
    doc=(
        "Download DISCO 3 dataset: The Diffusion-Simulated Connectivity "
        "Dataset. DOI: 10.17632/fgf86jdfg6.4"
    ),
    data_size="1.14 GB",
    use_headers=True,
)


_CBIG_SCHAEFER_URL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
    "v0.37.0-Xie2025_LBC/stable_projects/brain_parcellation/"
    "Schaefer2018_LocalGlobal/Parcellations/MNI/"
)

# remote_fnames (URL path fragments) and local_fnames (flat filenames under schaefer_2018/)
# Order: for each n_rois × yeo_networks: 1mm NIfTI, 2mm NIfTI, LUT
_schaefer_remote_fnames = []
_schaefer_local_fnames = []
for _n in [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]:
    for _net in [7, 17]:
        for _res in [1, 2]:
            _nifti = f"Schaefer2018_{_n}Parcels_{_net}Networks_order_FSLMNI152_{_res}mm.nii.gz"
            _schaefer_remote_fnames.append(_nifti)
            _schaefer_local_fnames.append(Path(_nifti))
        _lut = f"Schaefer2018_{_n}Parcels_{_net}Networks_order.lut"
        _schaefer_remote_fnames.append(f"fsleyes_lut/{_lut}")
        _schaefer_local_fnames.append(Path(_lut))

fetch_atlas_schaefer_2018 = _make_fetcher(
    "fetch_atlas_schaefer_2018",
    dipy_home / "schaefer_2018",
    _CBIG_SCHAEFER_URL,
    _schaefer_remote_fnames,
    _schaefer_local_fnames,
    md5_list=[
        "0709e73f84a0cd60687ff4add7f8fd05",
        "6b818c184f05f9f349a01159e8b35de2",
        "86334c261a135d69a84387d073eebf58",
        "52fdf9073096aa55b7196e41619442bb",
        "d9abc22bdda96f8cb46d70d62cb1b070",
        "6efac8a4ef245ac504d5988148b51d55",
        "444769dcc6e40edaa2f0ba8095c95bdd",
        "8417f572d0ca7ab537c49bb675c0e11e",
        "a2efb42c582a7105ddbe186bfb641b78",
        "74b10470e93053e255b8dad06d00c9c4",
        "3275f357163b9764e128771d4ea6ca25",
        "ca893c1b57f39d849bff1e1a7f464950",
        "a72a90d2c948453d8a236d605447a984",
        "5662a875f0655503dff76782a0acae22",
        "340144a3b8712df1326cc0008aa08455",
        "8d18a8f7f0f1c2e4fef9df4b6541b172",
        "c6e4fa64fad3f56a146b9ec9dff565d4",
        "a7952094479be8641ffb60a29f7dc4da",
        "c2d57ded9da1d980fc690e27a3c20954",
        "f1597d576caf3183d3556b4bf95b00bb",
        "44dd784201d0f40ecf80532819e17e15",
        "3189b5377d95ca63f2fa096b266cc940",
        "739d0c514b2ec3bbf0c1cdf4d5587191",
        "b605e30f7faf9339431c74340125aa86",
        "382f24cadded6b4f5a1a9c0bf1ad4d21",
        "1d92d59dce7ede5c11e8616c9379df9b",
        "a9ec00e61e95b5e3d2d56835428fc9e1",
        "102ac3f8c261bed1ae211cf846381b08",
        "496b139c53b9a2dcc34563a6977a6fe3",
        "e9b8cf692595f6d876a7cce2af2d08ed",
        "fd1901b9cbda75f89cb5b4a8a56ded70",
        "9bf5f5689164152985aa2dccd4c4cd3f",
        "c71cd38f2f473c3fded38ac0aadde0b4",
        "4f606a39c85339c4df596606d8bceff2",
        "4c81bca7608f9205317c3b163ad64c30",
        "1a76cb45efe341c88303a6e1103e6314",
        "a3685d898048138d8feddec8f375e03a",
        "ad9cab36f881340a4fe0ff69207856af",
        "0bac154a8156d0c2c09659a1e294506a",
        "54fd2e4cf4121a4316e22a8217f212ef",
        "f4391246c9ca0af8566db4006c4f9df0",
        "7034aec0672208d0cb8c2a458862a891",
        "161c71587aa3d69b3ec258fa01faccce",
        "9c43eeeacd31c1e6d45cf5bff193ace5",
        "c13925708ec43a852d7d6bf69b8e8510",
        "86f995da10cebb10173490ae96e80571",
        "97ac4e218ba80675dbd01c0a24f83cbd",
        "a961d7a3cb8f7e56676d9d10d105efb8",
        "d940f34b46b670f6b66a70ec246f013d",
        "1d249da3a7404b886ef41e1758be3f05",
        "5e8199dec8dbc01b79ef93c23cd31d8d",
        "d38a1fae6c93283d4bcde725fc3c90c6",
        "41ac333929523e7f2db54ba6d690fbda",
        "d9986b919871f65ab1e2cd1808ca46f1",
        "081966bd1041e413f012ac0de159dbc6",
        "75e5529a38b9fc4886e54fffece5fb06",
        "d6c2f3c0765794f22a50fffb81ef0a86",
        "7d0629e04eca724ab5c728ca3d6bcdf3",
        "621626ea22c061034aa6e0a615722c02",
        "389a5d66c13a260993dd8b4f6b36ddaf",
    ],
    doc=(
        "Download the Schaefer 2018 cortical parcellation atlas in MNI152 space "
        "for all combinations of parcellation sizes (100-1000 ROIs), Yeo network "
        "configurations (7 or 17), and resolutions (1mm and 2mm). See "
        "Schaefer et al., Cereb Cortex, 29:3095-3114, 2018."
    ),
    data_size="~80MB",
)

fetch_qtab_dwi = _make_fetcher(
    "fetch_qtab_dwi",
    dipy_home / "qtab_dwi",
    "https://s3.amazonaws.com/openneuro.org/ds004146/sub-0001/ses-01/dwi/",
    [
        "sub-0001_ses-01_dir-AP_run-01_dwi.nii.gz",
        "sub-0001_ses-01_dir-AP_run-01_dwi.bval",
        "sub-0001_ses-01_dir-AP_run-01_dwi.bvec",
        "sub-0001_ses-01_dir-AP_run-01_dwi.json",
        "sub-0001_ses-01_dir-PA_run-01_dwi.nii.gz",
        "sub-0001_ses-01_dir-PA_run-01_dwi.bval",
        "sub-0001_ses-01_dir-PA_run-01_dwi.bvec",
        "sub-0001_ses-01_dir-PA_run-01_dwi.json",
    ],
    [
        Path("sub-0001_ses-01_dir-AP_run-01_dwi.nii.gz"),
        Path("sub-0001_ses-01_dir-AP_run-01_dwi.bval"),
        Path("sub-0001_ses-01_dir-AP_run-01_dwi.bvec"),
        Path("sub-0001_ses-01_dir-AP_run-01_dwi.json"),
        Path("sub-0001_ses-01_dir-PA_run-01_dwi.nii.gz"),
        Path("sub-0001_ses-01_dir-PA_run-01_dwi.bval"),
        Path("sub-0001_ses-01_dir-PA_run-01_dwi.bvec"),
        Path("sub-0001_ses-01_dir-PA_run-01_dwi.json"),
    ],
    md5_list=[
        "714d9dec914e29436e18a738ab8e34d9",
        "f2baee375baa0093048a8a981cf373a3",
        "897964b480fc83682a7fec9a0ca5b85c",
        "15363f00c55ac6291b3a896a3d722c1c",
        "ff1cd6d00ec795384407b974cf37f34c",
        "f2baee375baa0093048a8a981cf373a3",
        "c5896042a47e7d4e8a78cc1a724bc7e3",
        "28a71f0c14e09fa1844167b6fc944060",
    ],
    doc=(
        "Download an opposite phase-encoding (AP and PA) multi-shell diffusion "
        "MRI pair (23 volumes per polarity: 3 b0, 5 b=1000, 15 b=3000 s/mm^2; "
        "2 mm isotropic) with BIDS JSON sidecars from subject sub-0001 "
        "(ses-01, run-01) of the Queensland Twin Adolescent Brain (QTAB) "
        "dataset (OpenNeuro ds004146, CC0). See Strike et al., Scientific Data "
        "10, 195 (2023)."
    ),
    data_size="36 MB",
)

fetch_bold5000_fmri = _make_fetcher(
    "fetch_bold5000_fmri",
    dipy_home / "bold5000_fmri",
    "https://s3.amazonaws.com/openneuro.org/ds001499/sub-CSI1/ses-01/fmap/",
    [
        "sub-CSI1_ses-01_acq-PA_epi.nii.gz",
        "sub-CSI1_ses-01_acq-PA_epi.json",
        "sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.nii.gz",
        "sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.json",
        "sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.nii.gz",
        "sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.json",
    ],
    [
        Path("sub-CSI1_ses-01_acq-PA_epi.nii.gz"),
        Path("sub-CSI1_ses-01_acq-PA_epi.json"),
        Path("sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.nii.gz"),
        Path("sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.json"),
        Path("sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.nii.gz"),
        Path("sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.json"),
    ],
    md5_list=[
        "bb099958e80759eb8dc3bb729baeebb2",
        "04ef21d4d13404b14db78ff0fa8f0eff",
        "1deccfecc62233921406f45750821ce9",
        "ca1f9b1b5aea43cc92dd6cf5416b55ea",
        "d7a8a20439000f270f45551ecc3f1c79",
        "6ed1dda0b2744f2c8419f99b035c0334",
    ],
    doc=(
        "Download a 3-volume gradient-echo BOLD EPI scan (PA) and matched "
        "opposite phase-encoding (AP and PA) spin-echo fieldmaps (2 mm "
        "isotropic) with BIDS JSON sidecars from subject sub-CSI1 (ses-01) "
        "of the BOLD5000 dataset (OpenNeuro ds001499, CC0). See Chang et al., "
        "Scientific Data 6, 49 (2019)."
    ),
    data_size="7.5 MB",
)


def fetch_disco_dataset(*, include_optional=False):
    """Download All DISCO datasets.

    Notes
    -----
    see DOI: 10.17632/fgf86jdfg6.4

    """
    files_1, folder_1 = fetch_disco1_dataset(include_optional=include_optional)
    files_2, folder_2 = fetch_disco2_dataset(include_optional=include_optional)
    files_3, folder_3 = fetch_disco3_dataset(include_optional=include_optional)

    all_path = (
        [Path(folder_1) / f for f in files_1]
        + [Path(folder_2) / f for f in files_2]
        + [Path(folder_3) / f for f in files_3]
    )

    return all_path


@warning_for_keywords()
def get_fnames(*, name="small_64D", include_optional=False):
    """Provide full paths to example or test datasets.

    Parameters
    ----------
    name : str
        the filename/s of which dataset to return, one of:

        - 'small_64D' small region of interest nifti,bvecs,bvals 64 directions
        - 'small_101D' small region of interest nifti, bvecs, bvals
          101 directions
        - 'aniso_vox' volume with anisotropic voxel size as Nifti
        - 'fornix' 300 tracks in Trackvis format (from Pittsburgh
          Brain Competition)
        - 'gqi_vectors' the scanner wave vectors needed for a GQI acquisitions
          of 101 directions tested on Siemens 3T Trio
        - 'small_25' small ROI (10x8x2) DTI data (b value 2000, 25 directions)
        - 'test_piesno' slice of N=8, K=14 diffusion data
        - 'reg_c' small 2D image used for validating registration
        - 'reg_o' small 2D image used for validation registration
        - 'cb_2' two vectorized cingulum bundles
        - 'schaefer_2018_atlas' Schaefer 2018 parcellation atlas
          (400 parcels, 7 networks, 1mm resolution)
        - 'qtab_dwi' opposite phase-encoding (AP and PA) multi-shell DWI pair
          from OpenNeuro ds004146 (QTAB sub-0001, ses-01, run-01)
        - 'bold5000_fmri' 3-volume BOLD EPI (PA) and opposite-PE (AP and PA)
          spin-echo fieldmaps from OpenNeuro ds001499 (BOLD5000 sub-CSI1,
          ses-01)
    include_optional : bool, optional
        If True, include optional datasets.

    Returns
    -------
    fnames : tuple
        filenames for dataset

    Examples
    --------
    >>> import numpy as np
    >>> from dipy.io.image import load_nifti
    >>> from dipy.data import get_fnames
    >>> fimg, fbvals, fbvecs = get_fnames(name='small_101D')
    >>> bvals=np.loadtxt(fbvals)
    >>> bvecs=np.loadtxt(fbvecs).T
    >>> data, affine = load_nifti(fimg)
    >>> data.shape == (6, 10, 10, 102)
    True
    >>> bvals.shape == (102,)
    True
    >>> bvecs.shape == (102, 3)
    True

    """
    DATA_DIR = Path(__file__).parent / "files"
    if name == "small_64D":
        fbvals = Path(DATA_DIR) / "small_64D.bval"
        fbvecs = Path(DATA_DIR) / "small_64D.bvec"
        fimg = Path(DATA_DIR) / "small_64D.nii"
        return fimg, fbvals, fbvecs
    if name == "55dir_grad":
        fbvals = Path(DATA_DIR) / "55dir_grad.bval"
        fbvecs = Path(DATA_DIR) / "55dir_grad.bvec"
        return fbvals, fbvecs
    if name == "small_101D":
        fbvals = Path(DATA_DIR) / "small_101D.bval"
        fbvecs = Path(DATA_DIR) / "small_101D.bvec"
        fimg = Path(DATA_DIR) / "small_101D.nii.gz"
        return fimg, fbvals, fbvecs
    if name == "aniso_vox":
        return Path(DATA_DIR) / "aniso_vox.nii.gz"
    if name == "ascm_test":
        return Path(DATA_DIR) / "ascm_out_test.nii.gz"
    if name == "fornix":
        return Path(DATA_DIR) / "tracks300.trk"
    if name == "gqi_vectors":
        return Path(DATA_DIR) / "ScannerVectors_GQI101.txt"
    if name == "dsi515btable":
        return Path(DATA_DIR) / "dsi515_b_table.txt"
    if name == "dsi4169btable":
        return Path(DATA_DIR) / "dsi4169_b_table.txt"
    if name == "grad514":
        return Path(DATA_DIR) / "grad_514.txt"
    if name == "small_25":
        fbvals = Path(DATA_DIR) / "small_25.bval"
        fbvecs = Path(DATA_DIR) / "small_25.bvec"
        fimg = Path(DATA_DIR) / "small_25.nii.gz"
        return fimg, fbvals, fbvecs
    if name == "small_25_streamlines":
        fstreamlines = Path(DATA_DIR) / "EuDX_small_25.trk"
        return fstreamlines
    if name == "S0_10":
        fimg = Path(DATA_DIR) / "S0_10slices.nii.gz"
        return fimg
    if name == "test_piesno":
        fimg = Path(DATA_DIR) / "test_piesno.nii.gz"
        return fimg
    if name == "reg_c":
        return Path(DATA_DIR) / "C.npy"
    if name == "reg_o":
        return Path(DATA_DIR) / "circle.npy"
    if name == "cb_2":
        return Path(DATA_DIR) / "cb_2.npz"
    if name == "minimal_bundles":
        return Path(DATA_DIR) / "minimal_bundles.zip"
    if name == "t1_coronal_slice":
        return Path(DATA_DIR) / "t1_coronal_slice.npy"
    if name == "t-design":
        N = 45
        return Path(DATA_DIR) / f"tdesign{N}.txt"
    if name == "scil_b0":
        files, folder = fetch_scil_b0()
        files = files["datasets_multi-site_all_companies.zip"][2]
        files = [Path(folder) / f for f in files]
        return [f for f in files if f.is_file()]
    if name == "stanford_hardi":
        files, folder = fetch_stanford_hardi()
        fraw = Path(folder) / "HARDI150.nii.gz"
        fbval = Path(folder) / "HARDI150.bval"
        fbvec = Path(folder) / "HARDI150.bvec"
        return fraw, fbval, fbvec
    if name == "taiwan_ntu_dsi":
        files, folder = fetch_taiwan_ntu_dsi()
        fraw = Path(folder) / "DSI203.nii.gz"
        fbval = Path(folder) / "DSI203.bval"
        fbvec = Path(folder) / "DSI203.bvec"
        return fraw, fbval, fbvec
    if name == "sherbrooke_3shell":
        files, folder = fetch_sherbrooke_3shell()
        fraw = Path(folder) / "HARDI193.nii.gz"
        fbval = Path(folder) / "HARDI193.bval"
        fbvec = Path(folder) / "HARDI193.bvec"
        return fraw, fbval, fbvec
    if name == "isbi2013_2shell":
        files, folder = fetch_isbi2013_2shell()
        fraw = Path(folder) / "phantom64.nii.gz"
        fbval = Path(folder) / "phantom64.bval"
        fbvec = Path(folder) / "phantom64.bvec"
        return fraw, fbval, fbvec
    if name == "stanford_labels":
        files, folder = fetch_stanford_labels()
        return Path(folder) / "aparc-reduced.nii.gz"
    if name == "syn_data":
        files, folder = fetch_syn_data()
        t1_name = Path(folder) / "t1.nii.gz"
        b0_name = Path(folder) / "b0.nii.gz"
        return t1_name, b0_name
    if name == "stanford_t1":
        files, folder = fetch_stanford_t1()
        return Path(folder) / "t1.nii.gz"
    if name == "stanford_pve_maps":
        files, folder = fetch_stanford_pve_maps()
        f_pve_csf = Path(folder) / "pve_csf.nii.gz"
        f_pve_gm = Path(folder) / "pve_gm.nii.gz"
        f_pve_wm = Path(folder) / "pve_wm.nii.gz"
        return f_pve_csf, f_pve_gm, f_pve_wm
    if name == "ivim":
        files, folder = fetch_ivim()
        fraw = Path(folder) / "ivim.nii.gz"
        fbval = Path(folder) / "ivim.bval"
        fbvec = Path(folder) / "ivim.bvec"
        return fraw, fbval, fbvec
    if name == "tissue_data":
        files, folder = fetch_tissue_data()
        t1_name = Path(folder) / "t1_brain.nii.gz"
        t1d_name = Path(folder) / "t1_brain_denoised.nii.gz"
        ap_name = Path(folder) / "power_map.nii.gz"
        return t1_name, t1d_name, ap_name
    if name == "cfin_multib":
        files, folder = fetch_cfin_multib()
        t1_name = Path(folder) / "T1.nii"
        fraw = Path(folder) / "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.nii"
        fbval = Path(folder) / "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bval"
        fbvec = Path(folder) / "__DTI_AX_ep2d_2_5_iso_33d_20141015095334_4.bvec"
        return fraw, fbval, fbvec, t1_name
    if name == "target_tractrogram_hcp":
        files, folder = fetch_target_tractogram_hcp()
        return (
            Path(folder) / "target_tractogram_hcp",
            "hcp_tractogram",
            "streamlines.trk",
        )
    if name == "bundle_atlas_hcp842":
        files, folder = fetch_bundle_atlas_hcp842()
        return get_bundle_atlas_hcp842()
    if name == "30_bundle_atlas_hcp842":
        files, folder = fetch_30_bundle_atlas_hcp842()
        return get_bundle_atlas_hcp842(size=30)
    if name == "qte_lte_pte":
        _, folder = fetch_qte_lte_pte()
        fdata = Path(folder) / "lte-pte.nii.gz"
        fbval = Path(folder) / "lte-pte.bval"
        fbvec = Path(folder) / "lte-pte.bvec"
        fmask = Path(folder) / "mask.nii.gz"
        return fdata, fbval, fbvec, fmask
    if name == "cti_rat1":
        _, folder = fetch_cti_rat1()
        fdata = Path(folder) / "Rat1_invivo_cti_data.nii"
        fbval1 = Path(folder) / "bvals1.bval"
        fbvec1 = Path(folder) / "bvec1.bvec"
        fbval2 = Path(folder) / "bvals2.bval"
        fbvec2 = Path(folder) / "bvec2.bvec"
        fmask = Path(folder) / "Rat1_mask.nii"
        return fdata, fbval1, fbvec1, fbval2, fbvec2, fmask
    if name == "fury_surface":
        files, folder = fetch_fury_surface()
        surface_name = Path(folder) / "100307_white_lh.vtk"
        return surface_name
    if name == "histo_resdnn_tf_weights":
        files, folder = fetch_resdnn_tf_weights()
        wraw = Path(folder) / "resdnn_weights_mri_2018.h5"
        return wraw
    if name == "histo_resdnn_torch_weights":
        files, folder = fetch_resdnn_torch_weights()
        wraw = Path(folder) / "histo_weights.pth"
        return wraw
    if name == "mni_templates":
        files, folder = fetch_mni_template()
        t2 = Path(folder) / "mni_icbm152_t2_tal_nlin_asym_09a.nii"
        t1 = Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09a.nii"
        t1_mask = Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09c_mask.nii"
        t1c = Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09c.nii"
        return t1, t2, t1_mask, t1c
    if name == "synb0_default_weights":
        _, folder = fetch_synb0_weights()
        w1 = Path(folder) / "synb0_default_weights1.h5"
        w2 = Path(folder) / "synb0_default_weights2.h5"
        w3 = Path(folder) / "synb0_default_weights3.h5"
        w4 = Path(folder) / "synb0_default_weights4.h5"
        w5 = Path(folder) / "synb0_default_weights5.h5"
        return w1, w2, w3, w4, w5
    if name == "synb0_default_torch_weights":
        _, folder = fetch_synb0_torch_weights()
        return tuple(
            Path(folder) / f"synb0_default_torch_weights{i}.pth" for i in range(1, 6)
        )
    if name == "synb0_test_data":
        files, folder = fetch_synb0_test()
        input_array = Path(folder) / "test_input_synb0.npz"
        target_array = Path(folder) / "test_output_synb0.npz"
        return input_array, target_array
    if name == "deepn4_default_tf_weights":
        _, folder = fetch_deepn4_tf_weights()
        w1 = Path(folder) / "model_weights.h5"
        return w1
    if name == "deepn4_default_torch_weights":
        _, folder = fetch_deepn4_torch_weights()
        w1 = Path(folder) / "deepn4_torch_weights"
        return w1
    if name == "deepn4_test_data":
        files, folder = fetch_deepn4_test()
        test_data = Path(folder) / "d4_data.npz"
        return test_data
    if name == "evac_default_tf_weights":
        files, folder = fetch_evac_tf_weights()
        weight = Path(folder) / "evac_default_weights.h5"
        return weight
    if name == "evac_default_torch_weights":
        files, folder = fetch_evac_torch_weights()
        weight = Path(folder) / "evac_weights.pth"
        return weight
    if name == "evac_test_data":
        files, folder = fetch_evac_test()
        test_data = Path(folder) / "evac_test_data.npz"
        return test_data
    if name == "synthseg_torch_weights":
        _, folder = fetch_synthseg_torch_weights()
        w1 = Path(folder) / "synthseg_model_weights.pth"
        return w1
    if name == "mindgrab_weights":
        _, folder = fetch_mindgrab_weights()
        return Path(folder) / "mindgrab_weights.pth"
    if name == "synthseg_test_data":
        files, folder = fetch_synthseg_test()
        test_data = Path(folder) / "synthseg_test_data.npz"
        return test_data
    if name == "DiB_70_lte_pte_ste":
        _, folder = fetch_DiB_70_lte_pte_ste()
        fdata = Path(folder) / "DiB_70_lte_pte_ste.nii.gz"
        fbval = Path(folder) / "bval_DiB_70_lte_pte_ste.bval"
        fbvec = Path(folder) / "bvec_DiB_70_lte_pte_ste.bvec"
        fmask = Path(folder) / "DiB_mask.nii.gz"
        return fdata, fbval, fbvec, fmask
    if name == "DiB_217_lte_pte_ste":
        _, folder = fetch_DiB_217_lte_pte_ste()
        fdata_1 = Path(folder) / "DiB_217_lte_pte_ste_1.nii.gz"
        fdata_2 = Path(folder) / "DiB_217_lte_pte_ste_2.nii.gz"
        fbval = Path(folder) / "bval_DiB_217_lte_pte_ste.bval"
        fbvec = Path(folder) / "bvec_DiB_217_lte_pte_ste.bvec"
        fmask = Path(folder) / "DiB_mask.nii.gz"
        return fdata_1, fdata_2, fbval, fbvec, fmask
    if name == "ptt_minimal_dataset":
        files, folder = fetch_ptt_minimal_dataset()
        fod_name = Path(folder) / "ptt_fod.nii"
        seed_coords_name = Path(folder) / "ptt_seed_coords.txt"
        seed_image_name = Path(folder) / "ptt_seed_image.nii"
        return fod_name, seed_coords_name, seed_image_name
    if name == "gold_standard_io":
        filepath_dix = {}
        files, folder = fetch_gold_standard_io()
        for filename in files:
            filepath_dix[filename] = Path(folder) / filename

        with open(filepath_dix["points_data.json"]) as json_file:
            points_data = dict(json.load(json_file))

        with open(filepath_dix["streamlines_data.json"]) as json_file:
            streamlines_data = dict(json.load(json_file))

        return filepath_dix, points_data, streamlines_data
    if name == "real_data_io":
        filepath_dix = {}
        files, folder = fetch_real_data_io()
        for filename in files:
            filepath_dix[filename] = folder / filename

        return filepath_dix
    if name in ["disco", "disco1", "disco2", "disco3"]:
        local_fetcher = globals().get(f"fetch_{name}_dataset")
        files, folder = local_fetcher(include_optional=include_optional)
        return [Path(folder) / f for f in files]
    if name == "buan_bundle_profiles":
        _, folder = fetch_buan_bundle_profiles()
        af_orig = Path(folder) / "AF_L_recognized_orig.trk"
        af_mni = Path(folder) / "AF_L_recognized.trk"
        af_model = Path(folder) / "AF_L.trk"
        fa = Path(folder) / "fa.nii.gz"
        return af_orig, af_mni, af_model, fa
    if name == "schaefer_2018_atlas":
        fetch_atlas_schaefer_2018()
        return get_atlas_schaefer_2018()
    if name == "qtab_dwi":
        _, folder = fetch_qtab_dwi()
        ap_nii = Path(folder) / "sub-0001_ses-01_dir-AP_run-01_dwi.nii.gz"
        ap_bval = Path(folder) / "sub-0001_ses-01_dir-AP_run-01_dwi.bval"
        ap_bvec = Path(folder) / "sub-0001_ses-01_dir-AP_run-01_dwi.bvec"
        pa_nii = Path(folder) / "sub-0001_ses-01_dir-PA_run-01_dwi.nii.gz"
        pa_bval = Path(folder) / "sub-0001_ses-01_dir-PA_run-01_dwi.bval"
        pa_bvec = Path(folder) / "sub-0001_ses-01_dir-PA_run-01_dwi.bvec"
        return ap_nii, ap_bval, ap_bvec, pa_nii, pa_bval, pa_bvec
    if name == "bold5000_fmri":
        _, folder = fetch_bold5000_fmri()
        bold_nii = Path(folder) / "sub-CSI1_ses-01_acq-PA_epi.nii.gz"
        fmap_ap_nii = (
            Path(folder) / "sub-CSI1_ses-01_acq-spinechopf68_dir-AP_epi.nii.gz"
        )
        fmap_pa_nii = (
            Path(folder) / "sub-CSI1_ses-01_acq-spinechopf68_dir-PA_epi.nii.gz"
        )
        return bold_nii, fmap_ap_nii, fmap_pa_nii


def read_qtdMRI_test_retest_2subjects():
    r"""Load test-retest qt-dMRI acquisitions of two C57Bl6 mice.

    These datasets were used to study test-retest reproducibility of
    time-dependent q-space indices (q$\tau$-indices) in the corpus callosum of
    two mice :footcite:p:`Fick2018`. The data itself and its details are
    publicly available and can be cited at :footcite:p:`Wassermann2017`.

    The test-retest diffusion MRI spin echo sequences were acquired from two
    C57Bl6 wild-type mice on an 11.7 Tesla Bruker scanner. The test and retest
    acquisition were taken 48 hours from each other. The (processed) data
    consists of 80x160x5 voxels of size 110x110x500μm. Each data set consists
    of 515 Diffusion-Weighted Images (DWIs) spread over 35 acquisition shells.
    The shells are spread over 7 gradient strength shells with a maximum
    gradient strength of 491 mT/m, 5 pulse separation shells between
    [10.8 - 20.0]ms, and a pulse length of 5ms. We manually created a brain
    mask and corrected the data from eddy currents and motion artifacts using
    FSL's eddy. A region of interest was then drawn in the middle slice in the
    corpus callosum, where the tissue is reasonably coherent.

    Returns
    -------
    data : list of length 4
        contains the dwi datasets ordered as
        (subject1_test, subject1_retest, subject2_test, subject2_retest)
    cc_masks : list of length 4
        contains the corpus callosum masks ordered in the same order as data.
    gtabs : list of length 4
        contains the qt-dMRI gradient tables of the data sets.

    References
    ----------
    .. footbibliography::
    """
    data = []
    data_names = [
        "subject1_dwis_test.nii.gz",
        "subject1_dwis_retest.nii.gz",
        "subject2_dwis_test.nii.gz",
        "subject2_dwis_retest.nii.gz",
    ]
    for data_name in data_names:
        data_loc = dipy_home / "qtdMRI_test_retest_2subjects" / data_name
        data.append(load_nifti_data(data_loc))

    cc_masks = []
    mask_names = [
        "subject1_ccmask_test.nii.gz",
        "subject1_ccmask_retest.nii.gz",
        "subject2_ccmask_test.nii.gz",
        "subject2_ccmask_retest.nii.gz",
    ]
    for mask_name in mask_names:
        mask_loc = dipy_home / "qtdMRI_test_retest_2subjects" / mask_name
        cc_masks.append(load_nifti_data(mask_loc))

    gtabs = []
    gtab_txt_names = [
        "subject1_scheme_test.txt",
        "subject1_scheme_retest.txt",
        "subject2_scheme_test.txt",
        "subject2_scheme_retest.txt",
    ]
    for gtab_txt_name in gtab_txt_names:
        txt_loc = dipy_home / "qtdMRI_test_retest_2subjects" / gtab_txt_name
        qtdmri_scheme = np.loadtxt(txt_loc, skiprows=1)
        bvecs = qtdmri_scheme[:, 1:4]
        G = qtdmri_scheme[:, 4] / 1e3  # because dipy takes T/mm not T/m
        small_delta = qtdmri_scheme[:, 5]
        big_delta = qtdmri_scheme[:, 6]
        gtab = gradient_table_from_gradient_strength_bvecs(
            G, bvecs, big_delta, small_delta
        )
        gtabs.append(gtab)

    return data, cc_masks, gtabs


def read_scil_b0():
    """Load GE 3T b0 image form the scil b0 dataset.

    Returns
    -------
    img : obj,
        Nifti1Image

    """
    fnames = get_fnames(name="scil_b0")
    return nib.load(fnames[0])


def read_siemens_scil_b0():
    """Load Siemens 1.5T b0 image from the scil b0 dataset.

    Returns
    -------
    img : obj,
        Nifti1Image

    """
    fnames = get_fnames(name="scil_b0")
    return nib.load(fnames[1])


def read_isbi2013_2shell():
    """Load ISBI 2013 2-shell synthetic dataset.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec = get_fnames(name="isbi2013_2shell")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs)
    img = nib.load(fraw)
    return img, gtab


def read_sherbrooke_3shell():
    """Load Sherbrooke 3-shell HARDI dataset.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec = get_fnames(name="sherbrooke_3shell")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs)
    img = nib.load(fraw)
    return img, gtab


def read_stanford_labels():
    """Read stanford hardi data and label map."""
    # First get the hardi data
    hard_img, gtab = read_stanford_hardi()
    # Fetch and load
    labels_file = get_fnames(name="stanford_labels")
    labels_img = nib.load(labels_file)
    return hard_img, gtab, labels_img


def read_stanford_hardi():
    """Load Stanford HARDI dataset.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec = get_fnames(name="stanford_hardi")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs)
    img = nib.load(fraw)
    return img, gtab


def read_stanford_t1():
    f_t1 = get_fnames(name="stanford_t1")
    img = nib.load(f_t1)
    return img


def read_stanford_pve_maps():
    f_pve_csf, f_pve_gm, f_pve_wm = get_fnames(name="stanford_pve_maps")
    img_pve_csf = nib.load(f_pve_csf)
    img_pve_gm = nib.load(f_pve_gm)
    img_pve_wm = nib.load(f_pve_wm)
    return img_pve_csf, img_pve_gm, img_pve_wm


def read_taiwan_ntu_dsi():
    """Load Taiwan NTU dataset.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec = get_fnames(name="taiwan_ntu_dsi")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    bvecs[1:] = bvecs[1:] / np.sqrt(np.sum(bvecs[1:] * bvecs[1:], axis=1))[:, None]
    gtab = gradient_table(bvals, bvecs=bvecs)
    img = nib.load(fraw)
    return img, gtab


def read_syn_data():
    """Load t1 and b0 volumes from the same session.

    Returns
    -------
    t1 : obj,
        Nifti1Image
    b0 : obj,
        Nifti1Image

    """
    t1_name, b0_name = get_fnames(name="syn_data")
    t1 = nib.load(t1_name)
    b0 = nib.load(b0_name)
    return t1, b0


def fetch_tissue_data(*, include_optional=False):
    """Download images to be used for tissue classification"""

    t1 = "https://ndownloader.figshare.com/files/6965969"
    t1d = "https://ndownloader.figshare.com/files/6965981"
    ap = "https://ndownloader.figshare.com/files/6965984"

    folder = dipy_home / "tissue_data"

    md5_list = [
        "99c4b77267a6855cbfd96716d5d65b70",  # t1
        "4b87e1b02b19994fbd462490cc784fa3",  # t1d
        "c0ea00ed7f2ff8b28740f18aa74bff6a",
    ]  # ap

    url_list = [t1, t1d, ap]
    fname_list = ["t1_brain.nii.gz", "t1_brain_denoised.nii.gz", "power_map.nii.gz"]

    if not folder.exists():
        logger.info(f"Creating new directory {folder}")
        os.makedirs(folder)
        msg = "Downloading 3 Nifti1 images (9.3MB)..."
        logger.info(msg)

        for i in range(len(md5_list)):
            _get_file_data(Path(folder) / fname_list[i], url_list[i])
            check_md5(Path(folder) / fname_list[i], md5_list[i])

        logger.info("Done.")
        logger.info(f"Files copied in folder {folder}")
    else:
        _already_there_msg(folder)

    return fname_list, folder


@warning_for_keywords()
def read_tissue_data(*, contrast="T1"):
    """Load images to be used for tissue classification

    Parameters
    ----------
    contrast : str
        'T1', 'T1 denoised' or 'Anisotropic Power'

    Returns
    -------
    image : obj,
        Nifti1Image

    """
    folder = dipy_home / "tissue_data"
    t1_name = Path(folder) / "t1_brain.nii.gz"
    t1d_name = Path(folder) / "t1_brain_denoised.nii.gz"
    ap_name = Path(folder) / "power_map.nii.gz"

    md5_dict = {
        "t1": "99c4b77267a6855cbfd96716d5d65b70",
        "t1d": "4b87e1b02b19994fbd462490cc784fa3",
        "ap": "c0ea00ed7f2ff8b28740f18aa74bff6a",
    }

    check_md5(t1_name, md5_dict["t1"])
    check_md5(t1d_name, md5_dict["t1d"])
    check_md5(ap_name, md5_dict["ap"])

    if contrast == "T1 denoised":
        return nib.load(t1d_name)
    elif contrast == "Anisotropic Power":
        return nib.load(ap_name)
    else:
        return nib.load(t1_name)


mni_notes = """
    Notes
    -----
    The templates were downloaded from the MNI (McGill University)
    `website <https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009>`_
    in July 2015.

    The following publications should be referenced when using these templates:

    - :footcite:t:`Fonov2013`
    - :footcite:t:`Fonov2009`

    **License for the MNI templates:**

    Copyright (C) 1993-2004, Louis Collins McConnell Brain Imaging Centre,
    Montreal Neurological Institute, McGill University. Permission to use,
    copy, modify, and distribute this software and its documentation for any
    purpose and without fee is hereby granted, provided that the above
    copyright notice appear in all copies. The authors and McGill University
    make no representations about the suitability of this software for any
    purpose. It is provided "as is" without express or implied warranty. The
    authors are not responsible for any data loss, equipment damage, property
    loss, or injury to subjects or patients resulting from the use or misuse
    of this software package.

    References
    ----------
    .. footbibliography::
"""


@warning_for_keywords()
def read_mni_template(*, version="a", contrast="T2"):
    """Read the MNI template from disk.

    Parameters
    ----------
    version: string
        There are two MNI templates 2009a and 2009c, so options available are:
        "a" and "c".
    contrast : list or string, optional
        Which of the contrast templates to read. For version "a" two contrasts
        are available: "T1" and "T2". Similarly for version "c" there are two
        options, "T1" and "mask". You can input contrast as a string or a list

    Returns
    -------
    list : contains the nibabel.Nifti1Image objects requested, according to the
        order they were requested in the input.

    Examples
    --------
    >>> # Get only the T1 file for version c:
    >>> T1 = read_mni_template("c", contrast = "T1") # doctest: +SKIP
    >>> # Get both files in this order for version a:
    >>> T1, T2 = read_mni_template(contrast = ["T1", "T2"]) # doctest: +SKIP

    """
    files, folder = fetch_mni_template()
    file_dict_a = {
        "T1": Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09a.nii",
        "T2": Path(folder) / "mni_icbm152_t2_tal_nlin_asym_09a.nii",
    }

    file_dict_c = {
        "T1": Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09c.nii",
        "mask": Path(folder) / "mni_icbm152_t1_tal_nlin_asym_09c_mask.nii",
    }

    if contrast == "T2" and version == "c":
        raise ValueError("No T2 image for MNI template 2009c")

    if contrast == "mask" and version == "a":
        raise ValueError("No template mask available for MNI 2009a")

    if not isinstance(contrast, str) and version == "c":
        for k in contrast:
            if k == "T2":
                raise ValueError("No T2 image for MNI template 2009c")

    if version == "a":
        if isinstance(contrast, str):
            return nib.load(file_dict_a[contrast])
        else:
            out_list = [nib.load(file_dict_a[k]) for k in contrast]
    elif version == "c":
        if isinstance(contrast, str):
            return nib.load(file_dict_c[contrast])
        else:
            out_list = [nib.load(file_dict_c[k]) for k in contrast]
    else:
        raise ValueError("Only 2009a and 2009c versions are available")
    return out_list


# Add the references to both MNI-related functions:
read_mni_template.__doc__ += mni_notes
fetch_mni_template.__doc__ += mni_notes


@warning_for_keywords()
def fetch_cenir_multib(*, with_raw=False, **kwargs):
    """Fetch 'HCP-like' data, collected at multiple b-values.

    Parameters
    ----------
    with_raw : bool
        Whether to fetch the raw data. Per default, this is False, which means
        that only eddy-current/motion corrected data is fetched
    """
    folder = dipy_home / "cenir_multib"

    fname_list = [
        "4D_dwi_eddycor_B200.nii.gz",
        "dwi_bvals_B200",
        "dwi_bvecs_B200",
        "4D_dwieddycor_B400.nii.gz",
        "bvals_B400",
        "bvecs_B400",
        "4D_dwieddycor_B1000.nii.gz",
        "bvals_B1000",
        "bvecs_B1000",
        "4D_dwieddycor_B2000.nii.gz",
        "bvals_B2000",
        "bvecs_B2000",
        "4D_dwieddycor_B3000.nii.gz",
        "bvals_B3000",
        "bvecs_B3000",
    ]

    md5_list = [
        "fd704aa3deb83c1c7229202cb3db8c48",
        "80ae5df76a575fe5bf9f1164bb0d4cfb",
        "18e90f8a3e6a4db2457e5b1ba1cc98a9",
        "3d0f2b8ef7b6a4a3aa5c4f7a90c9cfec",
        "c38056c40c9cc42372232d6e75c47f54",
        "810d79b4c30cb7dff3b2000017d5f72a",
        "dde8037601a14436b2173f4345b5fd17",
        "97de6a492ae304f39e0b418b6ebac64c",
        "f28a0faa701bdfc66e31bde471a5b992",
        "c5e4b96e3afdee99c0e994eff3b2331a",
        "9c83b8d5caf9c3def240f320f2d2f56c",
        "05446bd261d57193d8dbc097e06db5ff",
        "f0d70456ce424fda2cecd48e64f3a151",
        "336accdb56acbbeff8dac1748d15ceb8",
        "27089f3baaf881d96f6a9da202e3d69b",
    ]
    if with_raw:
        fname_list.extend(
            [
                "4D_dwi_B200.nii.gz",
                "4D_dwi_B400.nii.gz",
                "4D_dwi_B1000.nii.gz",
                "4D_dwi_B2000.nii.gz",
                "4D_dwi_B3000.nii.gz",
            ]
        )
        md5_list.extend(
            [
                "a8c36e76101f2da2ca8119474ded21d5",
                "a0e7939f6d977458afbb2f4659062a79",
                "87fc307bdc2e56e105dffc81b711a808",
                "7c23e8a5198624aa29455f0578025d4f",
                "4e4324c676f5a97b3ded8bbb100bf6e5",
            ]
        )

    files = {}
    baseurl = UW_RW_URL + "1773/33311/"
    for f, m in zip(fname_list, md5_list):
        files[f] = (baseurl + f, m)

    fetch_data(files, folder)
    return files, folder


@warning_for_keywords()
def read_cenir_multib(*, bvals=None):
    """Read CENIR multi b-value data.

    Parameters
    ----------
    bvals : list or int
        The b-values to read from file (200, 400, 1000, 2000, 3000).

    Returns
    -------
    gtab : a GradientTable class instance
    img : nibabel.Nifti1Image

    """
    files, folder = fetch_cenir_multib(with_raw=False)
    if bvals is None:
        bvals = [200, 400, 1000, 2000, 3000]
    if isinstance(bvals, int):
        bvals = [bvals]
    file_dict = {
        200: {
            "DWI": Path(folder) / "4D_dwi_eddycor_B200.nii.gz",
            "bvals": Path(folder) / "dwi_bvals_B200",
            "bvecs": Path(folder) / "dwi_bvecs_B200",
        },
        400: {
            "DWI": Path(folder) / "4D_dwieddycor_B400.nii.gz",
            "bvals": Path(folder) / "bvals_B400",
            "bvecs": Path(folder) / "bvecs_B400",
        },
        1000: {
            "DWI": Path(folder) / "4D_dwieddycor_B1000.nii.gz",
            "bvals": Path(folder) / "bvals_B1000",
            "bvecs": Path(folder) / "bvecs_B1000",
        },
        2000: {
            "DWI": Path(folder) / "4D_dwieddycor_B2000.nii.gz",
            "bvals": Path(folder) / "bvals_B2000",
            "bvecs": Path(folder) / "bvecs_B2000",
        },
        3000: {
            "DWI": Path(folder) / "4D_dwieddycor_B3000.nii.gz",
            "bvals": Path(folder) / "bvals_B3000",
            "bvecs": Path(folder) / "bvecs_B3000",
        },
    }
    data = []
    bval_list = []
    bvec_list = []
    for bval in bvals:
        data.append(load_nifti_data(file_dict[bval]["DWI"]))
        bval_list.extend(np.loadtxt(file_dict[bval]["bvals"]))
        bvec_list.append(np.loadtxt(file_dict[bval]["bvecs"]))

    # All affines are the same, so grab the last one:
    aff = nib.load(file_dict[bval]["DWI"]).affine
    return (
        nib.Nifti1Image(np.concatenate(data, -1), aff),
        gradient_table(bval_list, bvecs=np.concatenate(bvec_list, -1)),
    )


CENIR_notes = """
    Notes
    -----
    Details of the acquisition and processing, and additional meta-data are
    available through UW researchworks:

    https://digital.lib.washington.edu/researchworks/handle/1773/33311
    """

fetch_cenir_multib.__doc__ += CENIR_notes
read_cenir_multib.__doc__ += CENIR_notes


@warning_for_keywords()
def read_bundles_2_subjects(
    *, subj_id="subj_1", metrics=("fa",), bundles=("af.left", "cst.right", "cc_1")
):
    r"""Read images and streamlines from 2 subjects of the SNAIL dataset.

    See :footcite:p:`Renauld2016` and :footcite:p:`Garyfallidis2015` for further
    details about the dataset and processing pipeline.

    Parameters
    ----------
    subj_id : string
        Either ``subj_1`` or ``subj_2``.
    metrics : array-like
        Either ['fa'] or ['t1'] or ['fa', 't1']
    bundles : array-like
        E.g., ['af.left', 'cst.right', 'cc_1']. See all the available bundles
        in the ``exp_bundles_maps/bundles_2_subjects`` directory of your
        ``DIPY_HOME`` of ``$HOME/.dipy`` folder.

    Returns
    -------
    dix : dict
        Dictionary with data of the metrics and the bundles as keys.

    Notes
    -----
    If you are using these datasets please cite the following publications.

    References
    ----------
    .. footbibliography::

    """
    dname = dipy_home / "exp_bundles_and_maps" / "bundles_2_subjects"

    from dipy.tracking.streamline import Streamlines

    res = {}

    if "t1" in metrics:
        data, affine = load_nifti(Path(dname) / subj_id / "t1_warped.nii.gz")
        res["t1"] = data

    if "fa" in metrics:
        fa, affine = load_nifti(Path(dname) / subj_id / "fa_1x1x1.nii.gz")
        res["fa"] = fa

    res["affine"] = affine
    for bun in bundles:
        streams = load_tractogram(
            Path(dname) / subj_id / "bundles" / f"bundles_{bun}.trk",
            "same",
            bbox_valid_check=False,
        ).streamlines

        streamlines = Streamlines(streams)
        res[bun] = streamlines
    return res


def read_ivim():
    """Load IVIM dataset.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec = get_fnames(name="ivim")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
    img = nib.load(fraw)
    return img, gtab


def read_cfin_dwi():
    """Load CFIN multi b-value DWI data.

    Returns
    -------
    img : obj,
        Nifti1Image
    gtab : obj,
        GradientTable

    """
    fraw, fbval, fbvec, _ = get_fnames(name="cfin_multib")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs)
    img = nib.load(fraw)
    return img, gtab


def read_cfin_t1():
    """Load CFIN T1-weighted data.

    Returns
    -------
    img : obj,
        Nifti1Image

    """
    _, _, _, fraw = get_fnames(name="cfin_multib")
    img = nib.load(fraw)
    return img  # , gtab


def get_file_formats():
    """
    Get example bundle files and their reference anatomy image.

    Returns
    -------
    bundles_list : list of Path
        List of bundle file paths in different formats.
    ref_anat : Path
        Path to the reference anatomical image.
    """
    ref_anat = dipy_home / "bundle_file_formats_example" / "template0.nii.gz"
    bundles_list = [
        dipy_home / "bundle_file_formats_example" / filename
        for filename in [
            "cc_m_sub.trk",
            "laf_m_sub.tck",
            "lpt_m_sub.fib",
            "raf_m_sub.vtk",
            "rpt_m_sub.dpy",
        ]
    ]

    return bundles_list, ref_anat


@warning_for_keywords()
def get_bundle_atlas_hcp842(*, size=80):
    """
    Get paths to the HCP842 bundle atlas files.

    Parameters
    ----------
    size : int, optional
        Atlas size. Must be either 80 or 30 bundles.

    Returns
    -------
    file1 : Path
        Path to whole brain tractogram.
    file2 : Path
        Path pattern to individual bundle tractograms.
    """
    size = 80 if size not in [80, 30] else size

    file1 = (
        dipy_home
        / "bundle_atlas_hcp842"
        / f"Atlas_{size}_Bundles"
        / "whole_brain"
        / "whole_brain_MNI.trk"
    )

    file2 = (
        dipy_home
        / "bundle_atlas_hcp842"
        / f"Atlas_{size}_Bundles"
        / "bundles"
        / "*.trk"
    )

    return file1, file2


def get_two_hcp842_bundles():
    """
    Get paths to two example bundles from the HCP842 atlas.

    Returns
    -------
    file1 : Path
        Path to left arcuate fasciculus bundle.
    file2 : Path
        Path to left corticospinal tract bundle.
    """
    file1 = (
        dipy_home / "bundle_atlas_hcp842" / "Atlas_80_Bundles" / "bundles" / "AF_L.trk"
    )

    file2 = (
        dipy_home / "bundle_atlas_hcp842" / "Atlas_80_Bundles" / "bundles" / "CST_L.trk"
    )

    return file1, file2


def get_atlas_schaefer_2018(*, n_rois=400, yeo_networks=7, resolution_mm=1):
    """Get paths to Schaefer 2018 parcellation atlas files.

    Downloads the atlas if not already present locally.

    Parameters
    ----------
    n_rois : int, optional
        Number of regions of interest. Must be one of 100, 200, 300, 400,
        500, 600, 700, 800, 900, or 1000.
    yeo_networks : {7, 17}, optional
        Number of Yeo networks used for parcellation.
    resolution_mm : {1, 2}, optional
        Spatial resolution of the atlas image in mm.

    Returns
    -------
    nifti_path : Path
        Path to the NIfTI parcellation atlas file.
    labels_path : Path
        Path to the FreeSurfer LUT labels file.
    """
    valid_n_rois = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    valid_yeo_networks = [7, 17]
    valid_resolution_mm = [1, 2]

    if n_rois not in valid_n_rois:
        raise ValueError(f"n_rois must be one of {valid_n_rois}, got {n_rois}.")
    if yeo_networks not in valid_yeo_networks:
        raise ValueError(
            f"yeo_networks must be one of {valid_yeo_networks}, got {yeo_networks}."
        )
    if resolution_mm not in valid_resolution_mm:
        raise ValueError(
            f"resolution_mm must be one of {valid_resolution_mm}, got {resolution_mm}."
        )

    fetch_atlas_schaefer_2018()

    folder = dipy_home / "schaefer_2018"
    nifti_path = (
        folder / f"Schaefer2018_{n_rois}Parcels_{yeo_networks}Networks_order_FSLMNI152"
        f"_{resolution_mm}mm.nii.gz"
    )
    labels_path = (
        folder / f"Schaefer2018_{n_rois}Parcels_{yeo_networks}Networks_order.lut"
    )

    return nifti_path, labels_path


def get_target_tractogram_hcp():
    """
    Get path to example HCP tractogram.

    Returns
    -------
    file1 : Path
        Path to tractogram file.
    """
    file1 = dipy_home / "target_tractogram_hcp" / "hcp_tractogram" / "streamlines.trk"

    return file1


def read_qte_lte_pte():
    """Read q-space trajectory encoding data with linear and planar tensor
    encoding.

    Returns
    -------
    data_img : nibabel.nifti1.Nifti1Image
        dMRI data image.
    mask_img : nibabel.nifti1.Nifti1Image
        Brain mask image.
    gtab : dipy.core.gradients.GradientTable
        Gradient table.
    """
    fdata, fbval, fbvec, fmask = get_fnames(name="qte_lte_pte")
    data_img = nib.load(fdata)
    mask_img = nib.load(fmask)
    bvals = np.loadtxt(fbval)
    bvecs = np.loadtxt(fbvec)
    btens = np.array(["LTE" for i in range(61)] + ["PTE" for i in range(61)])
    gtab = gradient_table(bvals, bvecs=bvecs, btens=btens)
    return data_img, mask_img, gtab


def read_DiB_70_lte_pte_ste():
    """Read q-space trajectory encoding data with 70 between linear, planar,
    and spherical tensor encoding measurements.

    Returns
    -------
    data_img : nibabel.nifti1.Nifti1Image
        dMRI data image.
    mask_img : nibabel.nifti1.Nifti1Image
        Brain mask image.
    gtab : dipy.core.gradients.GradientTable
        Gradient table.
    """
    fdata, fbval, fbvec, fmask = get_fnames(name="DiB_70_lte_pte_ste")
    data_img = nib.load(fdata)
    mask_img = nib.load(fmask)
    bvals = np.loadtxt(fbval)
    bvecs = np.loadtxt(fbvec)
    btens = np.array(
        ["LTE" for i in range(1)]
        + ["LTE" for i in range(4)]
        + ["PTE" for i in range(3)]
        + ["STE" for i in range(3)]
        + ["STE" for i in range(4)]
        + ["LTE" for i in range(8)]
        + ["PTE" for i in range(5)]
        + ["STE" for i in range(5)]
        + ["LTE" for i in range(21)]
        + ["PTE" for i in range(10)]
        + ["STE" for i in range(6)]
    )
    gtab = gradient_table(bvals, bvecs=bvecs, btens=btens)
    return data_img, mask_img, gtab


def read_DiB_217_lte_pte_ste():
    """Read q-space trajectory encoding data with 217 between linear,
    planar, and spherical tensor encoding.

    Returns
    -------
    data_img : nibabel.nifti1.Nifti1Image
        dMRI data image.
    mask_img : nibabel.nifti1.Nifti1Image
        Brain mask image.
    gtab : dipy.core.gradients.GradientTable
        Gradient table.
    """
    fdata_1, fdata_2, fbval, fbvec, fmask = get_fnames(name="DiB_217_lte_pte_ste")
    _, folder = fetch_DiB_217_lte_pte_ste()
    if Path(Path(folder) / "DiB_217_lte_pte_ste.nii.gz").is_file():
        data_img = nib.load(Path(folder) / "DiB_217_lte_pte_ste.nii.gz")
    else:
        data_1, affine = load_nifti(fdata_1)
        data_2, _ = load_nifti(fdata_2)
        data = np.concatenate((data_1, data_2), axis=3)
        save_nifti(Path(folder) / "DiB_217_lte_pte_ste.nii.gz", data, affine)
        data_img = nib.load(Path(folder) / "DiB_217_lte_pte_ste.nii.gz")
    mask_img = nib.load(fmask)
    bvals = np.loadtxt(fbval)
    bvecs = np.loadtxt(fbvec)
    btens = np.array(
        ["LTE" for i in range(13)]
        + ["LTE" for i in range(10)]
        + ["PTE" for i in range(10)]
        + ["STE" for i in range(10)]
        + ["LTE" for i in range(10)]
        + ["PTE" for i in range(10)]
        + ["STE" for i in range(10)]
        + ["LTE" for i in range(16)]
        + ["PTE" for i in range(16)]
        + ["STE" for i in range(10)]
        + ["LTE" for i in range(46)]
        + ["PTE" for i in range(46)]
        + ["STE" for i in range(10)]
    )
    gtab = gradient_table(bvals, bvecs=bvecs, btens=btens)
    return data_img, mask_img, gtab


def extract_example_tracts(out_dir):
    """Extract 5 'AF_L','CST_R' and 'CC_ForcepsMajor' trk files in out_dir
    folder.

    Parameters
    ----------
    out_dir : str
        Folder in which to extract the files.

    """

    fname = get_fnames(name="minimal_bundles")

    with zipfile.ZipFile(fname, "r") as zip_obj:
        zip_obj.extractall(out_dir)


def read_five_af_bundles():
    """Load 5 small left arcuate fasciculus bundles.

    Returns
    -------
    bundles: list of ArraySequence
        List with loaded bundles.

    """

    subjects = ["sub_1", "sub_2", "sub_3", "sub_4", "sub_5"]

    with tempfile.TemporaryDirectory() as temp_dir:
        extract_example_tracts(temp_dir)

        bundles = []
        for sub in subjects:
            fname = Path(temp_dir) / sub / "AF_L.trk"
            bundle_obj = load_tractogram(fname, "same", bbox_valid_check=False)
            bundles.append(bundle_obj.streamlines)

    return bundles


@warning_for_keywords()
def to_bids_description(
    path, *, fname="dataset_description.json", BIDSVersion="1.4.0", **kwargs
):
    """Dumps a dict into a bids description at the given location"""
    kwargs.update({"BIDSVersion": BIDSVersion})
    desc_file = Path(path) / fname
    with open(desc_file, "w") as outfile:
        json.dump(kwargs, outfile)


@warning_for_keywords()
def fetch_hcp(
    subjects,
    *,
    hcp_bucket="hcp-openaccess",
    profile_name="hcp",
    path=None,
    study="HCP_1200",
    aws_access_key_id=None,
    aws_secret_access_key=None,
):
    """
    Fetch HCP diffusion data and arrange it in a manner that resembles the
    BIDS specification.

    See :footcite:p:`Gorgolewski2016` for details about the BIDS specification.

    Parameters
    ----------
    subjects : list
        Each item is an integer, identifying one of the HCP subjects
    hcp_bucket : string, optional
        The name of the HCP S3 bucket.
    profile_name : string, optional
        The name of the AWS profile used for access.
    path : string, optional
        Path to save files into. Defaults to the value of the ``DIPY_HOME``
        environment variable is set; otherwise, defaults to ``$HOME/.dipy``.
    study : string, optional
        Which HCP study to grab.
    aws_access_key_id : string, optional
        AWS credentials to HCP AWS S3. Will only be used if `profile_name` is
        set to False.
    aws_secret_access_key : string, optional
        AWS credentials to HCP AWS S3. Will only be used if `profile_name` is
        set to False.

    Returns
    -------
    dict with remote and local names of these files,
    path to BIDS derivative dataset

    Notes
    -----
    To use this function with its default setting, you need to have a
    file '~/.aws/credentials', that includes a section:

    [hcp]
    AWS_ACCESS_KEY_ID=XXXXXXXXXXXXXXXX
    AWS_SECRET_ACCESS_KEY=XXXXXXXXXXXXXXXX

    The keys are credentials that you can get from HCP
    (see https://wiki.humanconnectome.org/docs/How%20to%20Get%20Access%20to%20the%20HCP%20OpenAccess%20Amazon%20S3%20Bucket.md)

    Local filenames are changed to match our expected conventions.

    References
    ----------
    .. footbibliography::
    """
    if not has_boto3:
        raise ValueError(
            "'fetch_hcp' requires boto3 and it is"
            " not currently installed. Please install"
            "it using `pip install boto3`. "
        )

    if profile_name:
        boto3.setup_default_session(profile_name=profile_name)
    elif aws_access_key_id is not None and aws_secret_access_key is not None:
        boto3.setup_default_session(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )
    else:
        raise ValueError(
            "Must provide either a `profile_name` or ",
            "both `aws_access_key_id` and ",
            "`aws_secret_access_key` as input to 'fetch_hcp'",
        )

    s3 = boto3.resource("s3")
    bucket = s3.Bucket(hcp_bucket)

    if path is None:
        if not dipy_home.exists():
            os.mkdir(dipy_home)
        my_path = dipy_home
    else:
        my_path = path

    base_dir = Path(my_path) / study / "derivatives" / "hcp_pipeline"

    if not Path(base_dir).exists():
        os.makedirs(base_dir, exist_ok=True)

    data_files = {}
    # If user provided incorrect input, these are typical failures that
    # are easy to recover from:
    if isinstance(subjects, (int, str)):
        subjects = [subjects]

    for subject in subjects:
        sub_dir = Path(base_dir) / f"sub-{subject}"
        if not Path(sub_dir).exists():
            os.makedirs(Path(sub_dir) / "dwi", exist_ok=True)
            os.makedirs(Path(sub_dir) / "anat", exist_ok=True)
        data_files[Path(sub_dir) / "dwi" / f"sub-{subject}_dwi.bval"] = (
            f"{study}/{subject}/T1w/Diffusion/bvals"
        )
        data_files[Path(sub_dir) / "dwi" / f"sub-{subject}_dwi.bvec"] = (
            f"{study}/{subject}/T1w/Diffusion/bvecs"
        )
        data_files[Path(sub_dir) / "dwi" / f"sub-{subject}_dwi.nii.gz"] = (
            f"{study}/{subject}/T1w/Diffusion/data.nii.gz"
        )
        data_files[Path(sub_dir) / "anat" / f"sub-{subject}_T1w.nii.gz"] = (
            f"{study}/{subject}/T1w/T1w_acpc_dc.nii.gz"
        )
        data_files[Path(sub_dir) / "anat" / f"sub-{subject}_aparc+aseg_seg.nii.gz"] = (
            f"{study}/{subject}/T1w/aparc+aseg.nii.gz"
        )

    download_files = {}
    for k in data_files.keys():
        if not Path(k).exists():
            download_files[k] = data_files[k]
    if len(download_files.keys()):
        with tqdm(total=len(download_files.keys())) as pbar:
            for k in download_files.keys():
                pbar.set_description_str(f"Downloading {k}")
                bucket.download_file(download_files[k], k)
                pbar.update()

    # Create the BIDS dataset description file text
    hcp_acknowledgements = (
        "Data were provided by the Human Connectome Project, WU-Minn Consortium"
        " (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657)"
        " funded by the 16 NIH Institutes and Centers that support the NIH Blueprint"
        " for Neuroscience Research; and by the McDonnell Center for Systems"
        " Neuroscience at Washington University.",
    )
    to_bids_description(
        Path(my_path) / study,
        **{
            "Name": study,
            "Acknowledgements": hcp_acknowledgements,
            "Subjects": subjects,
        },
    )

    # Create the BIDS derivatives description file text
    to_bids_description(
        base_dir,
        **{
            "Name": study,
            "Acknowledgements": hcp_acknowledgements,
            "GeneratedBy": [{"Name": "hcp_pipeline"}],
        },
    )

    return data_files, Path(my_path) / study


def _hbn_downloader(my_path, derivative, subjects, client):
    base_dir = Path(my_path) / "HBN" / "derivatives" / derivative

    if not base_dir.exists():
        os.makedirs(base_dir, exist_ok=True)

    data_files = {}

    for subject in subjects:
        initial_query = client.list_objects(
            Bucket="fcp-indi", Prefix=f"data/Projects/HBN/BIDS_curated/sub-{subject}/"
        )
        ses = initial_query.get("Contents", None)
        if ses is None:
            raise ValueError(f"Could not find data for subject {subject}")
        else:
            ses = ses[0]["Key"].split("/")[5]

        query = client.list_objects(
            Bucket="fcp-indi",
            Prefix=f"data/Projects/HBN/BIDS_curated/derivatives/{derivative}/sub-{subject}/",
        )
        query_content = query.get("Contents", None)
        if query_content is None:
            raise ValueError(f"Could not find derivatives data for subject {subject}")
        file_list = [kk["Key"] for kk in query["Contents"]]
        sub_dir = base_dir / f"sub-{subject}"
        ses_dir = sub_dir / ses
        if derivative == "qsiprep":
            if not sub_dir.exists():
                os.makedirs(sub_dir / "anat", exist_ok=True)
                os.makedirs(sub_dir / "figures", exist_ok=True)
                os.makedirs(ses_dir / "dwi", exist_ok=True)
                os.makedirs(ses_dir / "anat", exist_ok=True)
        if derivative == "afq":
            if not sub_dir.exists():
                os.makedirs(ses_dir / "bundles", exist_ok=True)
                os.makedirs(ses_dir / "clean_bundles", exist_ok=True)
                os.makedirs(ses_dir / "ROIs", exist_ok=True)
                os.makedirs(ses_dir / "tract_profile_plots", exist_ok=True)
                os.makedirs(ses_dir / "viz_bundles", exist_ok=True)

        for remote in file_list:
            full = remote.split("Projects")[-1][1:].replace("/BIDS_curated", "")
            local = Path(my_path) / full
            data_files[local] = remote

    download_files = {}
    for k in data_files.keys():
        if not Path(k).exists():
            download_files[k] = data_files[k]

    if len(download_files.keys()):
        with tqdm(total=len(download_files.keys())) as pbar:
            for k in download_files.keys():
                pbar.set_description_str(f"Downloading {k}")
                client.download_file("fcp-indi", download_files[k], k)
                pbar.update()

    # Create the BIDS dataset description file text
    to_bids_description(
        str(Path(my_path) / "HBN"), **{"Name": "HBN", "Subjects": subjects}
    )

    # Create the BIDS derivatives description file text
    to_bids_description(
        str(base_dir), **{"Name": "HBN", "PipelineDescription": {"Name": "qsiprep"}}
    )

    return data_files


def fetch_hbn(subjects, *, path=None, include_afq=False):
    """
    Fetch preprocessed data from the Healthy Brain Network POD2 study.


    See :footcite:p:`Alexander2017` and :footcite:p:`RichieHalford2022` for
    further details about the study and processing pipeline.

    Parameters
    ----------
    subjects : list
        Identifiers of the subjects to download.
        For example: ["NDARAA948VFH", "NDAREK918EC2"].

    path : string, optional
        Path to save files into. Defaults to the value of the ``DIPY_HOME``
        environment variable is set; otherwise, defaults to ``$HOME/.dipy``.

    include_afq : bool, optional
        Whether to include pyAFQ derivatives

    Returns
    -------
    dict with remote and local names of these files,
    path to BIDS derivative dataset

    References
    ----------
    .. footbibliography::

    """

    if has_boto3:
        from botocore import UNSIGNED
        from botocore.client import Config
    else:
        TripWire(
            "The `fetch_hbn` function requires the boto3"
            " library, but that is not installed."
        )

    # Anonymous access:
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    if path is None:
        if not dipy_home.exists():
            os.mkdir(dipy_home)
        my_path = dipy_home
    else:
        my_path = path

    # If user provided incorrect input, these are typical failures that
    # are easy to recover from:
    if isinstance(subjects, (int, str)):
        subjects = [subjects]

    data_files = _hbn_downloader(my_path, "qsiprep", subjects, client)

    if include_afq:
        data_files.update(_hbn_downloader(my_path, "afq", subjects, client))

    return data_files, Path(my_path) / "HBN"
