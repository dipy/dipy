"""Deprecated location of :mod:`dipy.accel.parallel`.

Accessing its functions from this module raises a ``DeprecationWarning`` until
DIPY 1.15, and an ``ExpiredDeprecationError`` afterwards.
"""

import dipy.accel.parallel as _parallel
from dipy.utils.deprecator import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "auto_ray_chunk_size": (_parallel, "dipy.accel.parallel.auto_ray_chunk_size"),
        "paramap": (_parallel, "dipy.accel.parallel.paramap"),
        "threadpool_controller": (
            _parallel,
            "dipy.accel.parallel.threadpool_controller",
        ),
    },
    reason="Compute backends moved to dipy.accel.",
    since="1.13",
    until="1.15",
)
