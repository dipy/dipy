"""Fixtures shared by the Skyline tests."""

import numpy as np
import pytest

from dipy.utils.optpkg import optional_package

_, has_fury, _ = optional_package("fury", min_version="2.2.0")


@pytest.fixture
def rectangle():
    """Closed 3 x 2 voxel stroke, covering six voxel centres."""
    return np.array([[1.5, 1.5], [4.5, 1.5], [4.5, 3.5], [1.5, 3.5]])


@pytest.fixture
def draw_stroke():
    """Return a function driving a stroke on an ``Image3D`` through pygfx events."""
    if not has_fury:
        pytest.skip("Requires fury>=2.2.0")
    from fury.lib import PointerEvent, gfx

    def draw(image, points, *, axis=2, index=4, window=None, release=True):
        """Drive a stroke; ``None`` in ``points`` is a pointer off the slice.

        With a ``window``, events go through its renderer at the pixels of the
        points, as from a user, so fury's drawing mode sees them too.
        """
        root = gfx.RootEventHandler() if window is None else window.renderer
        plane = image.actor.children[axis]
        u_axis, v_axis = (axis + 1) % 3, (axis + 2) % 3
        affine = np.eye(4) if image.affine is None else image.affine
        pixel = [0.0, 0.0]

        def send(kind, point):
            pick_info = {"world_object": plane}
            if point is not None:
                voxel = np.zeros(3)
                voxel[[u_axis, v_axis]] = point
                voxel[axis] = index
                rounded = np.floor(voxel + 0.5)
                pick_info.update(
                    index=tuple(rounded.astype(int)), voxel_coord=voxel - rounded
                )
                if window is not None:
                    pixel[:] = _project(window, affine[:3, :3] @ voxel + affine[:3, 3])
            root.dispatch_event(
                PointerEvent(
                    type=kind,
                    x=pixel[0],
                    y=pixel[1],
                    button=1,
                    buttons=(1,),
                    target=plane,
                    root=root,
                    pick_info=pick_info,
                )
            )

        send("pointer_down", points[0])
        for point in points[1:]:
            send("pointer_move", point)
        if release:
            send("pointer_up", None)

    return draw


def _project(window, point):
    """Return the logical pixel of a world point on the first screen."""
    screen = window.screens[0]
    x, y, width, height = screen.viewport.rect
    view = np.linalg.inv(screen.camera.world.matrix)
    clip = np.r_[point, 1] @ (screen.camera.projection_matrix @ view).T
    return (
        x + (clip[0] / clip[3] + 1) / 2 * width,
        y + (1 - clip[1] / clip[3]) / 2 * height,
    )
