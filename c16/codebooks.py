"""Codebooks: C16-4D (triangular product, 1 bit/dim), C16-2D (D3-symmetric planar code,
2 bits/dim) and the official RSLM1 and RSLM2 tables."""

import numpy as np

# C16-Gaussian-v1 radii: the certified Gaussian family optimum rounded to six decimals
# (experiments/certified/, paper Section sec:c16-4d).
RHO = 1.697850
GAMMA = 1.208010

_S3 = np.sqrt(3.0) / 2.0
# Planar triangle directions u_0, u_1, u_2.
U = np.array([[1.0, 0.0], [-0.5, _S3], [-0.5, -_S3]])


def c16(rho=RHO, gamma=GAMMA):
    """Return the 16x4 C16 codebook in canonical code order.

    code 0          : origin
    code 1 + j      : (rho u_j, 0)
    code 4 + j      : (0, rho u_j)
    code 7 + 3j + k : (-gamma u_j, -gamma u_k)
    """
    C = np.zeros((16, 4))
    for j in range(3):
        C[1 + j, :2] = rho * U[j]
        C[4 + j, 2:] = rho * U[j]
        for k in range(3):
            C[7 + 3 * j + k, :2] = -gamma * U[j]
            C[7 + 3 * j + k, 2:] = -gamma * U[k]
    return C


# Official RSLM1 4D table (C4D), copied verbatim from the RSLM reference notebook,
# google-research commit 40b1135c9eb083dee0edb513c2723ca65e289e8f, rslm/rslm.ipynb
# (SHA-256 f16c92855f0ae55dd36442cf30f09c18aa5fcceff9b80beb4e9db48aa4a9b315).
# The notebook stores four coordinate columns; rows are zip(*columns).
_RSLM1_COLUMNS = [
    [-0.667223, -0.000491, 1.188668, -0.467725, -0.229568, 0.511224, 1.366460, -0.532846,
     0.698791, 0.173459, -1.366599, -0.683748, -1.431984, 0.013678, 0.228653, 1.178144],
    [-1.156572, -0.000645, -0.673327, 0.209985, -1.455663, -1.060941, -0.348822, 0.303232,
     1.232136, -0.451141, -0.395756, 1.503576, 0.286363, 0.749156, 0.377476, 0.832109],
    [0.867890, -0.001313, 0.886783, -0.069217, -0.377640, -0.839085, -0.473865, -0.567821,
     0.409275, 1.204719, -0.898790, -0.367668, 0.771768, 1.416614, -1.638933, -0.293186],
    [0.619376, -0.002269, 0.485405, 1.624921, -0.769526, 0.904128, -0.835606, -1.482903,
     -0.842221, -1.121391, 0.266300, 0.225374, -0.418472, 0.582220, -0.070251, 0.860906],
]
RSLM1 = np.array(_RSLM1_COLUMNS).T.copy()


# C16-2D: the D3-symmetric planar sixteen-point code at its certified Gaussian optimum,
# rounded to six decimals (experiments/certified/c/planar_optimum.c). Parameters
# (s1, s2, s3, x, y): triangles s_k u_j (s < 0 points the triangle the other way) and the
# six-point orbit of (x, y) under the symmetries of the triangle.
C16_2D_PARAMS = (-0.891481, 0.956348, 2.003005, 1.444707, 1.181511)


def c16_2d(params=C16_2D_PARAMS):
    """Return the 16x2 C16-2D codebook in canonical code order.

    code 0          : origin
    code 1 + 3k + j : s_k u_j            (k = 0, 1, 2)
    code 10 + 2j    : R_j (x, y)
    code 11 + 2j    : R_j (x, -y)        (R_j: rotation by 2 pi j / 3)
    """
    s1, s2, s3, x, y = params
    C = np.zeros((16, 2))
    for k, s in enumerate((s1, s2, s3)):
        C[1 + 3 * k:4 + 3 * k] = s * U
    for j in range(3):
        c, sn = U[j]
        R = np.array([[c, -sn], [sn, c]])
        C[10 + 2 * j] = R @ (x, y)
        C[11 + 2 * j] = R @ (x, -y)
    return C


# Official RSLM2 2D table (C2D), copied verbatim from the same notebook as RSLM1.
_RSLM2_COLUMNS = [
    [-0.495701, -0.867608, -0.972934, 0.137670, -0.003935, 1.302806, -1.734326, 0.936089,
     0.426494, 0.336818, 1.480261, 0.398970, -1.156616, -0.556493, 1.994463, -1.767952],
    [-0.955058, -0.126081, -1.862329, 1.779942, -0.103267, 1.235003, -0.757077, -0.007075,
     -0.856475, 0.714455, -1.110360, -1.914858, 1.603435, 0.716960, 0.116584, 0.495094],
]
RSLM2 = np.array(_RSLM2_COLUMNS).T.copy()
