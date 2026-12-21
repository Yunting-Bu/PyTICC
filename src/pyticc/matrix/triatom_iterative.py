"""Low eigenpairs of a parity-adapted triatomic monomer without a dense product matrix."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from pyticc.basis.podvr import VibPODVR
from pyticc.matrix.triatom import TriatomHamiltonianData, get_hmat_triatom_unsym
from pyticc.pes.radau import Embedding


def _sector_eigenpairs(
    data: TriatomHamiltonianData,
    j: int,
    embedding: Embedding,
    angular_qn: NDArray[np.int64],
    signed_qn: NDArray[np.int64],
    rotation: NDArray[np.float64],
    projection: csr_matrix,
    keep: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Apply H in the product basis and return the lowest eigenpairs in one sector.

    For X[angular,v1,v2], the action in atomic units is
    (E1+E2)X + T1 B X + T2 X C + U^T V_res U X. T1,T2 act on the
    angular index only. B,C act on v1,v2. U uses orthonormal radial
    wavefunctions and quadrature-weighted associated Legendre functions.
    The exchange expansion and its transpose wrap this product.
    """

    # The kinetic operator is linear in the two inverse-square radial matrices.
    unit = VibPODVR(np.ones(1), np.zeros(1), np.ones((1, 1)))
    probe = replace(data, radial_1=unit, radial_2=unit, V_res=np.zeros((1, 1, data.cos_theta.size)))

    def angular(b: float, c: float) -> NDArray[np.float64]:
        block = replace(probe, B=np.array([[b]]), C=np.array([[c]]))
        return rotation.T @ get_hmat_triatom_unsym(block, j, signed_qn, embedding) @ rotation

    t1, t2 = angular(1.0, 0.0), angular(0.0, 1.0)
    first, second = data.radial_1, data.radial_2
    left, right = first.wavefunctions, second.wavefunctions
    energies = (first.energies[:, None] + second.energies).ravel()
    na = len(angular_qn)
    shape = (na, len(first.energies), len(second.energies))
    potential = data.V_res.reshape(-1, data.cos_theta.size).T
    groups = []
    for m in np.unique(angular_qn[:, 1]):
        ix = np.flatnonzero(angular_qn[:, 1] == m)
        legendre = np.sqrt(data.theta_weights)[:, None] * data.angular[m][:, angular_qn[ix, 0]]
        groups.append((ix, legendre))

    def apply(vector: NDArray[np.float64]) -> NDArray[np.float64]:
        x = (projection @ vector).reshape(shape)
        y = x.reshape(na, -1) * energies
        y += t1 @ (data.B @ x).reshape(na, -1)
        y += t2 @ (x @ data.C).reshape(na, -1)
        grid = (left @ x @ right.T).reshape(na, -1)
        for ix, legendre in groups:
            grid[ix] = legendre.T @ (potential * (legendre @ grid[ix]))
        y += (left.T @ grid.reshape(na, len(left), len(right)) @ right).reshape(na, -1)
        return back @ y.ravel()

    back = projection.T
    size = projection.shape[1]
    if keep >= size - 1:
        matrix = np.column_stack([apply(v) for v in np.eye(size)])
        vals, vecs = np.linalg.eigh(matrix)
        return vals[:keep], vecs[:, :keep]
    op = LinearOperator((size, size), matvec=apply, dtype=np.float64)
    vals, vecs = eigsh(op, k=keep, which="SA", tol=1e-12, v0=np.random.default_rng(42).normal(size=size))
    return vals, vecs
