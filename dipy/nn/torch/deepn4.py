"""Deprecated location of the DeepN4 model, which moved to
:mod:`dipy.nn.deepn4`.

Accessing ``DeepN4`` or ``UNet3D`` from this module raises a
``DeprecationWarning`` until DIPY 1.15, and an ``ExpiredDeprecationError``
afterwards.
"""

import warnings

import dipy.nn.deepn4 as _deepn4
import dipy.nn.torch.unet3d as _unet3d
from dipy.utils.deprecator import ExpiredDeprecationError, is_bad_version

_MOVED = {
    "DeepN4": (_deepn4, "dipy.nn.deepn4.DeepN4"),
    "UNet3D": (_unet3d, "dipy.nn.torch.unet3d.UNet3D"),
}
_SINCE = "1.13"
_UNTIL = "1.15"


def __getattr__(name):
    """Return a moved object, with a deprecation warning.

    The warning is raised here rather than at import time so that
    ``stacklevel=2`` attributes it to the code using the deprecated name:
    Python only shows a ``DeprecationWarning`` raised in ``__main__`` by
    default.

    Parameters
    ----------
    name : str
        Attribute name.

    Returns
    -------
    object
        The object now found in its new module.

    Raises
    ------
    AttributeError
        If ``name`` was never part of this module.
    ExpiredDeprecationError
        If the deprecation period is over.
    """
    if name not in _MOVED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, new_path = _MOVED[name]
    message = (
        f"`dipy.nn.torch.deepn4.{name}` is deprecated since DIPY {_SINCE}: "
        f"DeepN4 no longer needs PyTorch. Use `{new_path}` instead."
    )
    if is_bad_version(_UNTIL):
        raise ExpiredDeprecationError(f"{message} It was removed in DIPY {_UNTIL}.")
    warnings.warn(
        f"{message} It will be removed in DIPY {_UNTIL}.",
        DeprecationWarning,
        stacklevel=2,
    )
    return getattr(module, name)
