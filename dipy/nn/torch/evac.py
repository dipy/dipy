"""Deprecated location of the EVAC+ model, which moved to :mod:`dipy.nn.evac`.

Accessing the objects of this module raises a ``DeprecationWarning`` until
DIPY 1.15, and an ``ExpiredDeprecationError`` afterwards.
"""

import dipy.nn.evac as _evac
import dipy.nn.torch.vnet3d as _vnet3d
from dipy.utils.deprecator import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "EVACPlus": (_evac, "dipy.nn.evac.EVACPlus"),
        "prepare_img": (_evac, "dipy.nn.evac.prepare_img"),
        **{
            name: (_vnet3d, f"dipy.nn.torch.vnet3d.{name}")
            for name in ("Add", "Block", "ChannelSum", "Model", "MoveDimLayer")
        },
    },
    reason="EVAC+ no longer needs PyTorch.",
    since="1.13",
    until="1.15",
)
