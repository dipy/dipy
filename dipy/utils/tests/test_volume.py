"""Testing volumes"""

import numpy as np
import numpy.testing as npt

from dipy.utils.volume import adjacency_calc, neighbor_graph


def test_adjacency_calc():
    """
    Test adjacency_calc function, which calculates indices of adjacent voxels
    """

    cutoff = 1.99
    for img_shape in [(50, 50), (50, 50, 5)]:
        mask = None
        adj = adjacency_calc(img_shape, mask=mask, cutoff=cutoff)
        # check that adj in the first voxel is correct
        adj[0].sort()
        if len(img_shape) == 2:
            npt.assert_equal(adj[0], [0, 1, 50, 51])
        if len(img_shape) == 3:
            npt.assert_equal(adj[0], [0, 1, 5, 6, 250, 251, 255, 256])

        mask = np.zeros(img_shape, dtype=int)
        if len(img_shape) == 2:
            mask[10:40, 20:30] = 1
        if len(img_shape) == 3:
            mask[10:40, 20:30, :] = 1
        adj = adjacency_calc(img_shape, mask=mask, cutoff=cutoff)
        # check that adj in the first voxel is correct
        if len(img_shape) == 2:
            npt.assert_equal(adj[0], [0, 1, 10, 11])
        if len(img_shape) == 3:
            npt.assert_equal(adj[0], [0, 1, 5, 6, 50, 51, 55, 56])
        # test that adj only corresponds to flattened and masked data
        npt.assert_equal(len(adj), mask.sum())


def test_neighbor_graph():
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = mask[1, 1, 2] = mask[2, 2, 2] = True
    graph = neighbor_graph(mask, (1.0, 1.0, 2.0))
    assert graph["nbr"].shape == (3, 26)
    k_z = np.flatnonzero((graph["unit"] == [0, 0, 1]).all(axis=1))[0]
    # Voxel 0 = (1,1,1): +z neighbor is voxel 1, the diagonal (2,2,2) is voxel 2.
    assert graph["nbr"][0, k_z] == 1
    assert 2 in graph["nbr"][0]
    assert np.count_nonzero(graph["nbr"][0] >= 0) == 2
    npt.assert_allclose(np.linalg.norm(graph["unit"], axis=1), 1.0)
    # Along z the voxels are twice as far apart; (1, 1, 1) is sqrt(6) away.
    npt.assert_allclose(graph["weight"][k_z], 0.25)
    k_diag = np.flatnonzero((graph["unit"] > 0).all(axis=1))[0]
    npt.assert_allclose(graph["unit"][k_diag], np.array([1, 1, 2]) / np.sqrt(6))
    npt.assert_allclose(graph["weight"][k_diag], 1 / 6)
    # Neighbors never share a color.
    color = np.empty(3, dtype=int)
    for c in range(8):
        color[graph["order"][graph["color_start"][c] : graph["color_start"][c + 1]]] = c
    for v, row in enumerate(graph["nbr"]):
        assert not np.any(color[row[row >= 0]] == color[v])
    npt.assert_raises(ValueError, neighbor_graph, mask[0], (1, 1, 1))
    npt.assert_raises(ValueError, neighbor_graph, mask, (1, 0, 1))
