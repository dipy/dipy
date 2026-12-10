"""Deprecated location of :mod:`dipy.accel.multiproc`.

Accessing its functions from this module raises a ``DeprecationWarning`` until
DIPY 1.15, and an ``ExpiredDeprecationError`` afterwards.
"""

import dipy.accel.multiproc as _multiproc
from dipy.utils.deprecator import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "determine_num_processes": (
            _multiproc,
            "dipy.accel.multiproc.determine_num_processes",
        ),
        "get_usable_cpu_affinity": (
            _multiproc,
            "dipy.accel.multiproc.get_usable_cpu_affinity",
        ),
    },
    reason="Compute backends moved to dipy.accel.",
    since="1.13",
    until="1.15",
)
