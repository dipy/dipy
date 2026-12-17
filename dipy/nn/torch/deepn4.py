"""Deprecated location of the DeepN4 model, which moved to
:mod:`dipy.nn.deepn4`.

Accessing ``DeepN4`` or ``UNet3D`` from this module raises a
``DeprecationWarning`` until DIPY 1.15, and an ``ExpiredDeprecationError``
afterwards.
"""

import dipy.nn.deepn4 as _deepn4
import dipy.nn.torch.unet3d as _unet3d
from dipy.utils.deprecator import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "DeepN4": (_deepn4, "dipy.nn.deepn4.DeepN4"),
        "UNet3D": (_unet3d, "dipy.nn.torch.unet3d.UNet3D"),
    },
    reason="DeepN4 no longer needs PyTorch.",
    since="1.13",
    until="1.15",
)
