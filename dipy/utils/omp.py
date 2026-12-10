"""Deprecated location of :mod:`dipy.accel.omp`.

Accessing its functions from this module raises a ``DeprecationWarning`` until
DIPY 1.15, and an ``ExpiredDeprecationError`` afterwards.
"""

import dipy.accel.omp as _omp
from dipy.utils.deprecator import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "cpu_count": (_omp, "dipy.accel.omp.cpu_count"),
        "default_threads": (_omp, "dipy.accel.omp.default_threads"),
        "determine_num_threads": (_omp, "dipy.accel.omp.determine_num_threads"),
        "have_openmp": (_omp, "dipy.accel.omp.have_openmp"),
        "thread_count": (_omp, "dipy.accel.omp.thread_count"),
    },
    reason="Compute backends moved to dipy.accel.",
    since="1.13",
    until="1.15",
)
