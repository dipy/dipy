"""Function for determining the effective number of processes to be used."""

from multiprocessing import cpu_count
import os
import subprocess
import sys


def determine_num_processes(num_processes):
    """Determine the effective number of processes for parallelization.

    Uses :func:`get_usable_cpu_affinity` so that CPU affinity limits set by
    containers, cgroups, or job schedulers (such as SLURM) are respected.

    - For ``num_processes = None``, return the number of usable CPU cores.
    - For ``num_processes > 0``, return this value.
    - For ``num_processes < 0``, return the number of usable CPU cores minus
      ``abs(num_processes) - 1`` (clamped to at least 1). In particular,
      ``num_processes = -1`` uses all usable cores.
    - For ``num_processes = 0``, raise a ``ValueError``.

    Parameters
    ----------
    num_processes : int or None
        Desired number of processes to be used.

    Returns
    -------
    int
        Effective number of processes to spawn.

    Raises
    ------
    TypeError
        If ``num_processes`` is neither an ``int`` nor ``None``.
    ValueError
        If ``num_processes`` is ``0``.

    See Also
    --------
    get_usable_cpu_affinity : Return the CPU core IDs available to this process.
    """
    if not isinstance(num_processes, int) and num_processes is not None:
        raise TypeError("num_processes must be an int or None")

    if num_processes == 0:
        raise ValueError("num_processes cannot be 0")

    if num_processes is None:
        return len(get_usable_cpu_affinity())

    if num_processes < 0:
        return max(1, len(get_usable_cpu_affinity()) + num_processes + 1)

    return num_processes


def get_usable_cpu_affinity():
    """Return the set of CPU core IDs available to the current process.

    ``os.cpu_count()`` reports every core on the machine, which overcounts on
    an HPC node or in a container where the process is pinned to a subset.
    Sizing a thread or process pool from it then oversubscribes the cores and
    slows the job down. This looks at the affinity mask where the platform
    exposes one, and falls back to the machine core count otherwise.

    Returns
    -------
    set of int
        Usable CPU core IDs (never empty).

    See Also
    --------
    determine_num_processes : Resolve an effective process count.
    """
    # Native Unix/Linux affinity, honours cgroups and taskset.
    if hasattr(os, "sched_getaffinity"):
        try:
            return os.sched_getaffinity(0)
        except Exception:
            pass

    # Python 3.13+ multiplatform standard API.
    if hasattr(os, "process_cpu_count"):
        proc_count = os.process_cpu_count()
        if proc_count:
            return set(range(proc_count))

    # macOS: query the system core count.
    if sys.platform == "darwin":
        try:
            res = subprocess.check_output(["sysctl", "-n", "hw.ncpu"]).strip()
            return set(range(int(res)))
        except Exception:
            pass

    # Windows and generic fallback.
    try:
        return set(range(cpu_count()))
    except Exception:
        return set(range(os.cpu_count() or 1))
