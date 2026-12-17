"""BF spin operators and rotations into molecular axes."""

from math import sqrt

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import clebsch_gordan_half, norm_reduced_wigner_d_half
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.spin.monomer import MonomerKind


def _raw_wigner_d(two_S: int, two_mu: int, two_sigma: int, theta: NDArray[np.float64]) -> NDArray[np.float64]:
    normalized = norm_reduced_wigner_d_half(two_S, two_mu, two_sigma, theta)
    return np.asarray(normalized, dtype=np.float64) / sqrt((two_S + 1.0) / 2.0)


def _spin_rotation_matrix(
    two_S: int,
    kind: MonomerKind,
    theta: NDArray[np.float64] | None,
    phi: NDArray[np.float64] | None,
) -> NDArray[np.complex128]:
    """Return D^i_{mu, sigma} (Paper §5.1)."""
    n_spin = two_S + 1
    if kind == "atom" or two_S == 0:
        if kind == "atom":
            return np.eye(n_spin, dtype=np.complex128)[None, :, :]
        assert theta is not None
        if phi is None:
            return np.ones((theta.size, 1, 1), dtype=np.complex128)
        return np.ones((theta.size, phi.size, 1, 1), dtype=np.complex128)
    assert theta is not None
    mus = tuple(range(-two_S, two_S + 1, 2))
    d_mat = np.empty((theta.size, n_spin, n_spin), dtype=np.float64)
    for i, mu in enumerate(mus):
        for j, sig in enumerate(mus):
            d_mat[:, i, j] = _raw_wigner_d(two_S, mu, sig, theta)
    if phi is None:
        return d_mat.astype(np.complex128)
    phase = np.exp(-0.5j * np.asarray(mus, dtype=np.float64)[None, :] * phi[:, None])
    return d_mat[:, None, :, :] * phase[None, :, :, None]


def _bf_spin_projector(two_S_X: int, two_S_Y: int, two_S: int) -> NDArray[np.float64]:
    """Return <mu'_X mu'_Y | P_S | mu_X mu_Y> with shape (nX, nY, nX, nY)."""
    mus_X = tuple(range(-two_S_X, two_S_X + 1, 2))
    mus_Y = tuple(range(-two_S_Y, two_S_Y + 1, 2))
    nX, nY = len(mus_X), len(mus_Y)
    P = np.zeros((nX, nY, nX, nY), dtype=np.float64)
    for ix1, mx1 in enumerate(mus_X):
        for iy1, my1 in enumerate(mus_Y):
            M = mx1 + my1
            c1 = clebsch_gordan_half(two_S_X, mx1, two_S_Y, my1, two_S)
            if c1 == 0.0:
                continue
            for ix2, mx2 in enumerate(mus_X):
                my2 = M - mx2
                if abs(my2) > two_S_Y or (two_S_Y - my2) % 2:
                    continue
                iy2 = (my2 + two_S_Y) // 2
                c2 = clebsch_gordan_half(two_S_X, mx2, two_S_Y, my2, two_S)
                if c2 != 0.0:
                    P[ix1, iy1, ix2, iy2] = c1 * c2
    return P


def _bf_ele_ele_operator(two_S_X: int, two_S_Y: int) -> NDArray[np.float64]:
    """Return <mu'_X mu'_Y | O_dd | mu_X mu_Y> (Paper §5.2) with shape (nX, nY, nX, nY)."""
    mus_X = tuple(range(-two_S_X, two_S_X + 1, 2))
    mus_Y = tuple(range(-two_S_Y, two_S_Y + 1, 2))
    nX, nY = len(mus_X), len(mus_Y)
    SX, SY = two_S_X / 2.0, two_S_Y / 2.0
    op = np.zeros((nX, nY, nX, nY), dtype=np.float64)
    for ix, mx in enumerate(mus_X):
        for iy, my in enumerate(mus_Y):
            op[ix, iy, ix, iy] = -2.0 * (mx / 2.0) * (my / 2.0)
            if ix + 1 < nX and iy - 1 >= 0:
                fp = sqrt(SX * (SX + 1.0) - (mx / 2.0) * (mx / 2.0 + 1.0))
                fm = sqrt(SY * (SY + 1.0) - (my / 2.0) * (my / 2.0 - 1.0))
                op[ix + 1, iy - 1, ix, iy] = 0.5 * fp * fm
            if ix - 1 >= 0 and iy + 1 < nY:
                fm = sqrt(SX * (SX + 1.0) - (mx / 2.0) * (mx / 2.0 - 1.0))
                fp = sqrt(SY * (SY + 1.0) - (my / 2.0) * (my / 2.0 + 1.0))
                op[ix - 1, iy + 1, ix, iy] = 0.5 * fm * fp
    return op


def rotate_spin_operator(
    O_bf: NDArray[np.float64],
    two_S_X: int,
    two_S_Y: int,
    kind_X: MonomerKind,
    kind_Y: MonomerKind,
    quadrature: AngularQuadrature,
) -> NDArray[np.complex128]:
    """Evaluate Q[O]_{sigma'_X, sigma'_Y, sigma_X, sigma_Y}(angles) (Paper §5.1).

    Returns shape (nX, nY, nX, nY, n_ang). When O_bf is a scalar multiple of the
    identity (e.g. single total spin when S_X=0 or S_Y=0), n_ang = 1 (angle-independent).
    """
    nX, nY = two_S_X + 1, two_S_Y + 1
    if (kind_X == "atom" and kind_Y == "atom") or (two_S_X == 0 and two_S_Y == 0):
        return O_bf.astype(np.complex128)[..., None]

    # Exact rotational invariance: if O_bf == c * I, then D^\dagger (c I) D == c I for all angles!
    eye = np.eye(nX * nY, dtype=np.float64).reshape(nX, nY, nX, nY)
    if np.allclose(O_bf, O_bf[0, 0, 0, 0] * eye, atol=1e-15, rtol=0.0):
        return O_bf.astype(np.complex128)[..., None]

    both_diatom = kind_X == "diatom" and kind_Y == "diatom"
    DX = _spin_rotation_matrix(two_S_X, kind_X, quadrature.theta_X, quadrature.phi if both_diatom else None)
    DY = _spin_rotation_matrix(two_S_Y, kind_Y, quadrature.theta_Y, None)

    if kind_X == "atom" and kind_Y == "diatom":
        return np.einsum("gby,abde,gez->aydzg", DY.conj(), O_bf, DY, optimize=True)
    if kind_X == "diatom" and kind_Y == "atom":
        return np.einsum("gax,abde,gdw->xbweg", DX.conj(), O_bf, DX, optimize=True)
    temp = np.einsum("ipax,abde,ipdw->ipxwbe", DX.conj(), O_bf, DX, optimize=True)
    Q = np.einsum("ipxwbe,jby,jez->xywzijp", temp, DY.conj(), DY, optimize=True)
    return Q.reshape(nX, nY, nX, nY, -1)
