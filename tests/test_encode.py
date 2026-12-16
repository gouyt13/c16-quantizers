import itertools

import numpy as np

from c16.codebooks import GAMMA, RHO, RSLM1, U, c16
from c16.sources import sample


def test_codebook_structure():
    C = c16()
    norms = np.linalg.norm(C, axis=1)
    assert norms[0] == 0
    np.testing.assert_allclose(norms[1:7], RHO)
    np.testing.assert_allclose(norms[7:], np.sqrt(2) * GAMMA)
    # Inherited 15-direction Gram values (paper Section 3.1).
    V = C[1:] / norms[1:, None]
    G = V @ V.T
    # Axis vertex (u_0, 0) against product points with j = 0, 1, 2 (codes 7, 10, 13).
    np.testing.assert_allclose(G[0, [6, 9, 12]], [-1 / np.sqrt(2), 1 / (2 * np.sqrt(2)), 1 / (2 * np.sqrt(2))])
    for (p, (j, k)), (q, (l, m)) in itertools.combinations(
            enumerate(itertools.product(range(3), range(3))), 2):
        agree = (j == l) + (k == m)
        expect = {0: -0.5, 1: 0.25}[agree]
        np.testing.assert_allclose(G[6 + p, 6 + q], expect, atol=1e-15)


def test_rslm1_table_shape():
    assert RSLM1.shape == (16, 4)
    np.testing.assert_allclose(RSLM1[1], [-0.000491, -0.000645, -0.001313, -0.002269])




def test_triangle_directions():
    np.testing.assert_allclose(U @ U.T, [[1, -.5, -.5], [-.5, 1, -.5], [-.5, -.5, 1]], atol=1e-15)


def test_sources_general_p_and_mean_abs():
    from c16.sources import mean_abs_coordinate
    rng = np.random.default_rng(3)
    for p in (1, 2, 3, 4):
        X = sample(rng, 400_000, 1536, p)
        assert X.shape == (400_000, p)
        np.testing.assert_allclose((X ** 2).mean(), 1.0, atol=5e-3)
    X = sample(rng, 2_000_000, 1536, 1)
    np.testing.assert_allclose(np.abs(X).mean(), mean_abs_coordinate(1536), rtol=2e-3)
    np.testing.assert_allclose(mean_abs_coordinate(10 ** 6), np.sqrt(2 / np.pi), rtol=1e-6)


def test_c16_2d_structure():
    from c16.codebooks import C16_2D_PARAMS, RSLM2, c16_2d
    C = c16_2d()
    s1, s2, s3, qx, qy = C16_2D_PARAMS
    norms = np.linalg.norm(C, axis=1)
    np.testing.assert_allclose(norms[1:10], np.repeat(np.abs([s1, s2, s3]), 3))
    np.testing.assert_allclose(norms[10:], np.hypot(qx, qy))
    assert RSLM2.shape == (16, 2)
